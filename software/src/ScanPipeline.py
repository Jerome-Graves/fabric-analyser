"""Two-phase scan orchestration: capture then process.

``run_scan`` drives a full specimen scan given a :class:`ScanConfig`:

  * **capture** (:func:`_capture_only`) walks the (yaw, pitch, roll) grid in
    serpentine order, moves the gimbal, saves one lossless WebP per pose under
    ``raw/``, and logs a metadata CSV row.
  * **process** (:func:`_process_only`) reads each raw frame back and applies the
    calibration (undistort -> homography -> ring mask), writing ``processed/`` and
    ``debug/`` frames.

Both phases resume automatically: already-captured or already-processed frames
are detected on disk and skipped. A :class:`ScanProgress` object can be passed in
so a GUI thread can watch progress while the scan runs on a worker thread.

This module coordinates the other components; the actual serial I/O lives in
:mod:`.IceGimbal`, the imaging/geometry in :mod:`.ImageTools`, and the pose
ordering in :mod:`.CalibrationTools`.
"""

from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from .IceGimbal import IceGimbal, IceGimbalError, IceGimbalProtocolError
from .ImageTools import (
    CameraConfig,
    SystemCalibration,
    capture_single_frame,
    ensure_dir,
    map_sample_axes_to_gimbal,
    open_camera,
    process_frame_with_pipeline,
    save_webp,
    stabilise_camera_settings,
)
from .CalibrationTools import generate_serpentine_positions


@dataclass
class ScanConfig:
    """All parameters for one scan, loaded from ``config/scan_config.json``.

    ``mode`` is ``"capture_only"``, ``"process_only"``, or ``"all"``. The
    ``*_angles`` tuples define the pose grid; the camera fields configure
    acquisition; ``calibration_file`` points at the merged
    ``full_system_calibration.npz`` used during processing.
    """
    mode: str
    output_root: str
    light_percent: float
    settle_seconds: float
    axis_rotation_mode: str
    yaw_angles: tuple[int, ...]
    pitch_angles: tuple[int, ...]
    roll_angles: tuple[int, ...]
    max_positions: Optional[int]
    calibration_file: str
    camera_index: int
    camera_backend: Optional[int]
    width: int
    height: int
    fps: int
    focus: float
    auto_settle_seconds: float
    auto_settle_flush_frames: int
    use_autofocus_for_settle: bool
    manual_focus_override: Optional[float]
    manual_exposure_override: Optional[float]
    manual_gain_override: Optional[float]
    rectified_size: int
    use_intrinsics: bool = True
    use_homography: bool = True


_POSE_RE = re.compile(r"yaw(?P<yaw>-?\d+)_pitch(?P<pitch>[+-]\d+)_roll(?P<roll>[+-]\d+)_raw", re.IGNORECASE)


@dataclass
class ScanProgress:
    """Shared state written by the scan thread, read by the GUI thread."""
    total: int = 0              # total positions to visit
    done: int = 0               # positions fully processed (captured + pre-skipped)
    captured: int = 0           # new images captured this run
    skipped: int = 0            # images that already existed (resume)
    t_loop_start: float = 0.0   # wall time when the main capture loop began
    done_at_loop_start: int = 0 # done count at loop start (equals skipped from pre-count)
    phase: str = "idle"         # "idle" | "capture" | "process" | "done" | "stopped"
    process_total: int = 0      # raw images to post-process
    process_done: int = 0       # raw images processed so far
    last_raw_path: str = ""     # absolute path of most recently saved raw image


def _camera_config_from_scan(cfg: ScanConfig) -> CameraConfig:
    return CameraConfig(
        camera_index=cfg.camera_index,
        backend=cfg.camera_backend,
        width=cfg.width,
        height=cfg.height,
        fps=cfg.fps,
        focus=cfg.focus,
        auto_wb_off=False,
        warmup_seconds=1.0,
        settle_seconds=0.2,
        exposure_lock_settle_seconds=1.5,
        exposure_lock_flush_frames=60,
        post_lock_flush_frames=30,
        auto_settle_seconds=cfg.auto_settle_seconds,
        auto_settle_flush_frames=cfg.auto_settle_flush_frames,
        use_autofocus_for_settle=cfg.use_autofocus_for_settle,
        manual_focus_override=cfg.manual_focus_override,
        manual_exposure_override=cfg.manual_exposure_override,
        manual_gain_override=cfg.manual_gain_override,
    )


def _iter_targets(cfg: ScanConfig):
    count = 0
    for pose in generate_serpentine_positions(cfg.yaw_angles, cfg.pitch_angles, cfg.roll_angles):
        count += 1
        if cfg.max_positions is not None and count > cfg.max_positions:
            break
        yield count, pose


def _process_saved_frame(
    raw_frame,
    calibration: Optional[SystemCalibration],
    yaw: float,
    pitch: float,
    roll: float,
    out_size: int,
    use_intrinsics: bool = True,
    use_homography: bool = True,
):
    result = process_frame_with_pipeline(
        raw_frame=raw_frame,
        out_size=out_size,
        yaw_reference_deg=float(yaw),
        pitch_reference_deg=float(pitch),
        roll_reference_deg=float(roll),
        calibration=calibration,
        use_intrinsics=use_intrinsics,
        use_homography=use_homography,
        use_boundary_refine=False,
        use_detected_center=False,
    )
    return result.disk_found, result.error_message, result.debug_overlay, result.masked_frame


def _write_metadata_header(writer):
    writer.writerow([
        "index",
        "yaw_target_deg",
        "pitch_target_deg",
        "roll_target_deg",
        "yaw_reported_deg",
        "pitch_reported_deg",
        "roll_reported_deg",
        "light_percent",
        "exposure",
        "gain",
        "focus",
        "wb_temperature",
        "timestamp",
        "raw_file",
        "processed_file",
        "debug_file",
        "disk_found",
        "error_message",
    ])


def _capture_only(cfg: ScanConfig, calibration: Optional[SystemCalibration], output_dir: Path,
                   stop_event=None, progress: Optional[ScanProgress] = None) -> None:
    """Capture phase: connect, freeze camera settings, then for each pose move the
    gimbal (with retries), capture a frame, and save it plus a metadata row.
    Skips poses already on disk so an interrupted scan can resume."""
    raw_dir = output_dir / "raw"
    ensure_dir(raw_dir)
    metadata_path = output_dir / "metadata_capture.csv"

    total_positions = len(cfg.yaw_angles) * len(cfg.pitch_angles) * len(cfg.roll_angles)
    if cfg.max_positions is not None:
        total_positions = min(total_positions, cfg.max_positions)

    if progress is not None:
        progress.total = total_positions
        progress.phase = "capture"

    # Count pre-existing files so the bar starts at the right position (resume)
    n_existing = sum(
        1 for _, (yaw, pitch, roll) in _iter_targets(cfg)
        if (raw_dir / f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}_raw.webp").exists()
    )
    if n_existing:
        print(f"  Resume: {n_existing}/{total_positions} images already captured — skipping.")
        if progress is not None:
            progress.done    = n_existing
            progress.skipped = n_existing

    if n_existing >= total_positions:
        print("  All positions already captured.")
        if progress is not None:
            progress.done = total_positions
        return

    cam_cfg = _camera_config_from_scan(cfg)
    cap = open_camera(cam_cfg)
    try:
        with IceGimbal(auto_connect=True, timeout=1.0, move_timeout=25.0, reset_delay_s=2.0) as g:
            print("Handshake:", g.handshake("run_scan_capture_only"))
            g.set_light(cfg.light_percent)
            frozen = stabilise_camera_settings(cap, cam_cfg)
            print(f"Frozen settings: {frozen}")
            g.zero_yaw()

            # Append new rows when resuming so existing metadata is preserved
            open_mode = "a" if n_existing else "w"
            with metadata_path.open(open_mode, newline="", encoding="utf-8") as fcsv:
                writer = csv.writer(fcsv)
                if not n_existing:
                    _write_metadata_header(writer)

                if progress is not None:
                    progress.t_loop_start      = time.time()
                    progress.done_at_loop_start = n_existing

                t0 = time.time()
                n_captured_this_run = 0
                for idx, (yaw, pitch, roll) in _iter_targets(cfg):
                    if stop_event is not None and stop_event.is_set():
                        print("=== Scan stopped by user ===")
                        break

                    base     = f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}"
                    raw_path = raw_dir / f"{base}_raw.webp"

                    if raw_path.exists():
                        continue  # already counted in n_existing

                    cmd_pitch, cmd_roll = map_sample_axes_to_gimbal(
                        float(pitch), float(roll), rotation_mode=cfg.axis_rotation_mode)
                    print(f"[{idx}/{total_positions}] Target Y={yaw}, P={pitch}, R={roll}"
                          f" -> Command P={cmd_pitch:.1f}, R={cmd_roll:.1f}")
                    move_ok = False
                    last_move_err = None
                    for attempt in range(1, 11):
                        try:
                            g.move(cmd_pitch, cmd_roll, float(yaw))
                            move_ok = True
                            break
                        except IceGimbalProtocolError as move_err:
                            last_move_err = move_err
                            print(f"  [RETRY {attempt}/10] Move failed: {move_err}")
                            time.sleep(2.0)

                    if not move_ok:
                        print(f"  [SKIP] Move failed after 10 attempts at Y={yaw}, P={pitch}, R={roll}")
                        writer.writerow([
                            idx, yaw, pitch, roll,
                            "", "", "", "",
                            frozen.exposure, frozen.gain, frozen.focus, frozen.wb_temperature,
                            time.strftime("%Y-%m-%d %H:%M:%S"),
                            "", "", "", False, f"MOVE_FAILED: {last_move_err}",
                        ])
                        if progress is not None:
                            progress.done += 1
                        continue

                    time.sleep(cfg.settle_seconds)
                    status = g.get_status()

                    frame = capture_single_frame(cap, flush_count=5)
                    save_webp(raw_path, frame)

                    n_captured_this_run += 1
                    if progress is not None:
                        progress.done          += 1
                        progress.captured      += 1
                        progress.last_raw_path  = str(raw_path)

                    writer.writerow([
                        idx, yaw, pitch, roll,
                        status.yaw_deg, status.pitch_deg, status.roll_deg,
                        status.light_percent,
                        frozen.exposure, frozen.gain, frozen.focus, frozen.wb_temperature,
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        raw_path.name, "", "", "", "",
                    ])

                    elapsed = time.time() - t0
                    rate    = n_captured_this_run / elapsed if elapsed > 0 else 0.0
                    print(f"  Saved. Avg rate: {rate:.3f} poses/s")

            g.home()
            g.lights_off()
    except IceGimbalError as e:
        print(f"\nIceGimbal error:\n{e}")
    finally:
        cap.release()


def _process_only(cfg: ScanConfig, calibration: Optional[SystemCalibration], output_dir: Path,
                   stop_event=None, progress: Optional[ScanProgress] = None) -> None:
    """Process phase: for each raw frame, parse its pose from the filename, apply
    the calibration pipeline, and write the masked ``processed/`` image and a
    ``debug/`` overlay. Skips frames whose debug output already exists."""
    raw_dir = output_dir / "raw"
    debug_dir = output_dir / "debug"
    processed_dir = output_dir / "processed"
    ensure_dir(debug_dir)
    ensure_dir(processed_dir)

    metadata_path = output_dir / "metadata_process.csv"
    raw_paths = sorted(raw_dir.glob("*_raw.webp")) + sorted(raw_dir.glob("*_raw.png")) + sorted(raw_dir.glob("*_raw.jpg"))
    if not raw_paths:
        print(f"[WARN] No raw images found in {raw_dir} — skipping processing.")
        return

    # Identify already-processed images so we can resume
    n_skip = sum(
        1 for rp in raw_paths
        if (debug_dir / f"{rp.stem.replace('_raw', '')}_debug.webp").exists()
    )
    if n_skip:
        print(f"  Resume: {n_skip}/{len(raw_paths)} images already processed — skipping.")

    if progress is not None:
        progress.phase         = "process"
        progress.process_total = len(raw_paths)
        progress.process_done  = n_skip

    # Append to existing CSV when resuming, write header only for fresh runs
    csv_mode = "a" if n_skip and metadata_path.exists() else "w"
    with metadata_path.open(csv_mode, newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        if csv_mode == "w":
            _write_metadata_header(writer)
        for idx, raw_path in enumerate(raw_paths, start=1):
            if stop_event is not None and stop_event.is_set():
                print("=== Processing stopped by user ===")
                break

            base = raw_path.stem.replace("_raw", "")
            debug_path = debug_dir / f"{base}_debug.webp"
            processed_path = processed_dir / f"{base}_proc.webp"

            if debug_path.exists():
                # Already processed on a previous run — skip
                continue

            if progress is not None:
                progress.process_done = n_skip + (idx - n_skip)

            m = _POSE_RE.search(raw_path.stem)
            if not m:
                print(f"[WARN] Could not parse pose from {raw_path.name}; skipping")
                continue
            yaw = int(m.group("yaw"))
            pitch = int(m.group("pitch"))
            roll = int(m.group("roll"))
            raw_frame = cv2.imread(str(raw_path))
            if raw_frame is None:
                print(f"[WARN] Could not read {raw_path}")
                continue

            disk_found, error_message, debug_overlay, masked_frame = _process_saved_frame(
                raw_frame=raw_frame,
                calibration=calibration,
                yaw=yaw,
                pitch=pitch,
                roll=roll,
                out_size=cfg.rectified_size,
                use_intrinsics=cfg.use_intrinsics,
                use_homography=cfg.use_homography,
            )

            save_webp(debug_path, debug_overlay)
            processed_name = ""
            if disk_found and masked_frame is not None:
                save_webp(processed_path, masked_frame)
                processed_name = processed_path.name
            else:
                print(f"[WARN] {base}: {error_message}")

            if progress is not None:
                progress.process_done = idx

            writer.writerow([
                idx, yaw, pitch, roll,
                "", "", "", "", "", "", "", "",
                time.strftime("%Y-%m-%d %H:%M:%S"),
                raw_path.name,
                processed_name,
                debug_path.name,
                disk_found,
                error_message,
            ])


def run_scan(cfg: ScanConfig, stop_event=None, progress: Optional[ScanProgress] = None) -> None:
    """Entry point: load the calibration (if any) and dispatch the requested
    phase(s). ``stop_event`` (a ``threading.Event``) lets a GUI cancel between
    poses; ``progress`` receives live counts."""
    output_dir = Path(cfg.output_root)
    ensure_dir(output_dir)

    calibration = None
    if cfg.calibration_file:
        calibration_path = Path(cfg.calibration_file)
        if calibration_path.exists():
            calibration = SystemCalibration.load(calibration_path)
        else:
            print(f"[WARN] Calibration file not found: {calibration_path}")

    stopped = lambda: stop_event is not None and stop_event.is_set()

    mode = cfg.mode.lower().strip()
    if mode == "capture_only":
        _capture_only(cfg, calibration, output_dir, stop_event, progress)
    elif mode == "process_only":
        _process_only(cfg, calibration, output_dir, stop_event, progress)
    elif mode == "all":
        _capture_only(cfg, calibration, output_dir, stop_event, progress)
        if not stopped():
            _process_only(cfg, calibration, output_dir, stop_event, progress)
    else:
        raise ValueError(f"Unknown scan mode: {cfg.mode}")

    if progress is not None:
        progress.phase = "stopped" if stopped() else "done"
