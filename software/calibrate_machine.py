"""Stage-4 "machine" calibration and motion tuning for a 3-axis gimbal instrument.

This is the CLI entry point for machine-first calibration of the gimbal. It tunes
the stepper motion profile (fast/creep step periods and approach window) from
streamed TRACE telemetry, then finds the pitch/roll mechanical zeros and the yaw
steps-per-revolution scale using pure 2-D checkerboard geometry (no camera
intrinsics / no solvePnP). Mechanical zeros are located by sweeping an axis and
maximising a 2-D checkerboard-symmetry metric (opposite-side square spacings match
when the board is level); yaw scale is fit from the checkerboard's image-plane
rotation versus commanded yaw.

Modes (selected with ``--mode``):
    tune_motion         Tune pitch/roll stepper motion only (no camera).
    calibrate_geometry  Reuse motion tuning from a prior summary, then run the
                        camera-based pitch/roll zero and yaw scale calibration.
    full                Tune motion, then run the full geometry calibration
                        (default).
    verify              No changes: read back current firmware settings and
                        motion config into the summary.
    tune_only           Tune motion and run the geometry sweep, but do NOT apply
                        the discovered pitch/roll zeros (yaw is still applied).

Inputs:
    - JSON config (``--config``, default ``config/calibration_config.json``),
      whose ``machine_calibration`` / ``intrinsics`` sections supply board
      geometry, scan angles, yaw targets, camera config, and tuning candidates.
    - Live device over serial via ``src/IceGimbal.py``; board detection helpers
      from ``src/CalibrationTools.py`` and ``src/ImageTools.py``.

Outputs:
    - Calibration values and motion settings written to the firmware (saved on
      exit for non-verify modes).
    - Summary JSON at ``calibration/out/machine_calibration_summary.json``.
    - Annotated per-step debug images under the configured debug directory.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.CalibrationTools import _detect_checkerboard_sb
from src.IceGimbal import IceGimbal, TraceResult
from src.ImageTools import CameraConfig, FrozenCameraSettings, capture_single_frame, open_camera, flush_frames


def load_existing_summary(path: Path) -> dict:
    """Load a previously written summary JSON, returning {} if missing or unreadable."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def apply_motion_from_summary(g: IceGimbal, summary: dict) -> bool:
    """Push previously tuned pitch/roll motion parameters from a summary onto the device.

    Reads the ``motion_tuning`` section of ``summary`` and applies the selected
    fast/creep step periods and approach windows for whichever axes are present.
    Returns True if any axis was applied, False on missing data or error.
    """
    motion = summary.get("motion_tuning", {}) if isinstance(summary, dict) else {}
    pitch = motion.get("pitch", {}) if isinstance(motion, dict) else {}
    roll = motion.get("roll", {}) if isinstance(motion, dict) else {}
    try:
        if pitch:
            g.set_step_period_us("P", float(pitch["selected_fast_period_us"]))
            g.set_creep_period_us("P", float(pitch["selected_creep_period_us"]))
            g.set_approach_window_deg("P", float(pitch["selected_approach_window_deg"]))
        if roll:
            g.set_step_period_us("R", float(roll["selected_fast_period_us"]))
            g.set_creep_period_us("R", float(roll["selected_creep_period_us"]))
            g.set_approach_window_deg("R", float(roll["selected_approach_window_deg"]))
        return bool(pitch or roll)
    except Exception:
        return False


def run_geometry_calibration(g: IceGimbal, cap, *, board_cols: int, board_rows: int, square_size_mm: float, settle_seconds: float, flush_count: int, pitch_scan: list[float], roll_scan: list[float], yaw_targets: list[float], yaw_min_valid: int, debug_dir: Path, board_size_candidates, roi_frac: float, camera_matrix, dist_coeffs, post_move_capture_delay: float, yaw_nominal_steps_per_rev: float, yaw_min_bootstrap_steps_per_rev: float, apply_zero: bool = True, apply_yaw: bool = True) -> dict:
    """Run the full camera-based geometry calibration: pitch zero, roll zero, yaw scale.

    Sweeps pitch then roll to find mechanical zeros (optionally writing PZERO/RZERO
    to the firmware when ``apply_zero``), then fits yaw steps-per-revolution and
    direction sign (optionally writing YSPR/YDIR when ``apply_yaw`` and the fit
    succeeds). Returns a dict with keys ``pitch_zero``, ``roll_zero`` and ``yaw``.
    """
    pitch_zero = refine_axis_zero(g, cap, "P", pitch_scan, board_cols, board_rows, square_size_mm, settle_seconds, flush_count, debug_dir, board_size_candidates, roi_frac, camera_matrix, dist_coeffs, post_move_capture_delay=post_move_capture_delay)
    if apply_zero:
        g.set_calibration_value("PZERO", pitch_zero["zero_abs_deg"])
    roll_zero = refine_axis_zero(g, cap, "R", roll_scan, board_cols, board_rows, square_size_mm, settle_seconds, flush_count, debug_dir, board_size_candidates, roi_frac, camera_matrix, dist_coeffs, post_move_capture_delay=post_move_capture_delay)
    if apply_zero:
        g.set_calibration_value("RZERO", roll_zero["zero_abs_deg"])
    yaw = calibrate_yaw_scale(g, cap, board_cols, board_rows, square_size_mm, settle_seconds, flush_count, yaw_targets, debug_dir, board_size_candidates, roi_frac, camera_matrix, dist_coeffs, post_move_capture_delay=post_move_capture_delay, min_valid=yaw_min_valid, nominal_yaw_steps_per_rev=yaw_nominal_steps_per_rev, min_bootstrap_steps_per_rev=yaw_min_bootstrap_steps_per_rev)
    if yaw.get("success") and apply_yaw:
        g.set_calibration_value("YSPR", yaw["new_yaw_steps_per_rev"])
        g.set_calibration_value("YDIR", yaw.get("yaw_direction_sign", 1))
    else:
        print(f"Yaw calibration skipped: {yaw.get('reason', 'unknown reason')}" )
    return {"pitch_zero": pitch_zero, "roll_zero": roll_zero, "yaw": yaw}


def _backend_from_config(value):
    """Map a config backend value (int, or name like "CAP_DSHOW"/"MSMF") to an OpenCV backend id, or None."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        lookup = {
            "CAP_DSHOW": cv2.CAP_DSHOW,
            "CAP_MSMF": cv2.CAP_MSMF,
            "CAP_ANY": cv2.CAP_ANY,
            "DSHOW": cv2.CAP_DSHOW,
            "MSMF": cv2.CAP_MSMF,
            "ANY": cv2.CAP_ANY,
        }
        return lookup.get(value, None)
    return None


def build_cam_cfg(section: dict) -> CameraConfig:
    """Build a CameraConfig from a config section, applying defaults for absent keys."""
    return CameraConfig(
        camera_index=int(section.get("camera_index", 1)),
        backend=_backend_from_config(section.get("camera_backend", None)),
        width=int(section.get("width", 1280)),
        height=int(section.get("height", 720)),
        fps=int(section.get("fps", 30)),
        focus=float(section.get("focus", 255.0)),
        auto_settle_seconds=float(section.get("auto_settle_seconds", 2.0)),
        auto_settle_flush_frames=int(section.get("auto_settle_flush_frames", 60)),
        use_autofocus_for_settle=bool(section.get("use_autofocus_for_settle", True)),
        manual_focus_override=section.get("manual_focus_override", None),
        manual_exposure_override=section.get("manual_exposure_override", None),
        manual_gain_override=section.get("manual_gain_override", None),
    )


def ensure_dir(path: Path) -> Path:
    """Create the directory (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def unique_sorted(values, reverse: bool = False):
    """Return the unique float values sorted ascending (or descending if reverse)."""
    return sorted({float(v) for v in values}, reverse=reverse)


@dataclass
class BoardObs:
    """One checkerboard observation from a captured frame.

    ``rz_deg``/``rx_deg``/``ry_deg`` hold the machine-first 2-D geometry metrics
    (see ``observe_board``): image-plane rotation, roll asymmetry, pitch asymmetry.
    """
    found: bool
    sharpness: float
    rz_deg: float
    rx_deg: float
    ry_deg: float
    corners: Optional[np.ndarray]
    detector_name: str = "none"
    board_size_used: Optional[tuple[int, int]] = None
    roi_rect: Optional[tuple[int, int, int, int]] = None
    frame: Optional[np.ndarray] = None


@dataclass
class TraceMetrics:
    """Summary metrics extracted from a single axis-move TRACE telemetry stream."""
    duration_ms: float
    overshoot_deg: float
    settle_ms: float
    ringing_deg: float
    final_error_deg: float
    peak_error_deg: float
    mean_step_period_us: float


def build_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
    """Build the planar (Z=0) object-point grid of the checkerboard in millimetres."""
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm
    return objp


def _rmat_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Decompose a 3x3 rotation matrix into XYZ Euler angles (degrees), handling the gimbal-lock singularity."""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0.0
    return math.degrees(x), math.degrees(y), math.degrees(z)


def resolve_existing_path(path: Optional[str], base_dir: Optional[Path] = None) -> Optional[Path]:
    """Resolve ``path`` to an existing file, trying it relative to ``base_dir`` then cwd.

    Returns the first candidate that exists, or the first candidate otherwise, or
    None when no path is given.
    """
    if not path:
        return None
    raw = Path(path)
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        if base_dir is not None:
            candidates.append((base_dir / raw).resolve())
        candidates.append((Path.cwd() / raw).resolve())
        candidates.append(raw.resolve())
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0] if candidates else None


def load_intrinsics_from_npz(path: Optional[str], base_dir: Optional[Path] = None) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], Optional[str]]:
    """Load camera intrinsics from an .npz file, tolerant of key-name variations.

    Tries several common key names for the camera matrix and distortion
    coefficients. Returns ``(camera_matrix, dist_coeffs, resolved_path, error)``
    where ``error`` is None on success and a human-readable string otherwise.
    (Not used in machine-first geometry mode, which runs without intrinsics.)
    """
    resolved = resolve_existing_path(path, base_dir=base_dir)
    if resolved is None:
        return None, None, None, "no path provided"
    if not resolved.exists():
        return None, None, str(resolved), "file not found"
    try:
        with np.load(str(resolved), allow_pickle=False) as data:
            key_candidates = ["camera_matrix", "mtx", "K", "intrinsic_matrix"]
            dist_candidates = ["dist_coeffs", "distortion_coefficients", "dist", "distCoeffs", "D"]
            camera_matrix = None
            dist_coeffs = None
            for key in key_candidates:
                if key in data and getattr(data[key], "size", 0):
                    camera_matrix = data[key]
                    break
            for key in dist_candidates:
                if key in data and getattr(data[key], "size", 0):
                    dist_coeffs = data[key]
                    break
            if camera_matrix is None:
                return None, None, str(resolved), f"camera matrix key missing; keys={list(data.keys())}"
            if dist_coeffs is None:
                dist_coeffs = np.zeros((5, 1), dtype=np.float64)
            camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
            dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64)
            if camera_matrix.shape != (3, 3):
                return None, None, str(resolved), f"camera matrix has wrong shape {camera_matrix.shape}"
            if dist_coeffs.ndim == 1:
                dist_coeffs = dist_coeffs.reshape(-1, 1)
            return camera_matrix, dist_coeffs, str(resolved), None
    except Exception as e:
        return None, None, str(resolved), f"np.load failed: {type(e).__name__}: {e}"


def build_board_size_candidates(section: dict, intr: dict, board_cols: int, board_rows: int) -> list[tuple[int, int]]:
    """Build the deduplicated list of (cols, rows) inner-corner sizes to try when detecting the board.

    Uses ``board_size_candidates`` from the config section if present, otherwise
    falls back to the single (board_cols, board_rows). Sizes with a dimension <= 1
    are dropped.
    """
    sizes: list[tuple[int, int]] = []
    extra = section.get("board_size_candidates")
    if isinstance(extra, list):
        for item in extra:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                sizes.append((int(item[0]), int(item[1])))
    if not sizes:
        sizes.append((int(board_cols), int(board_rows)))
    out = []
    seen = set()
    for s in sizes:
        if s[0] > 1 and s[1] > 1 and s not in seen:
            out.append(s)
            seen.add(s)
    return out


def _extract_center_roi(gray: np.ndarray, frac: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop a centred region covering fraction ``frac`` (clamped to 0.2..1.0) of the image.

    Returns the crop and its rectangle ``(x0, y0, w, h)`` in the original frame.
    """
    h, w = gray.shape[:2]
    frac = max(0.2, min(float(frac), 1.0))
    rw = int(round(w * frac))
    rh = int(round(h * frac))
    x0 = max(0, (w - rw) // 2)
    y0 = max(0, (h - rh) // 2)
    return gray[y0:y0 + rh, x0:x0 + rw], (x0, y0, rw, rh)


def _prepare_gray_variants(gray: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Produce named grayscale variants (raw, CLAHE-equalised, CLAHE+blur) to widen detection chances."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    return [
        ("gray", gray),
        ("clahe", clahe),
        ("clahe_blur", blur),
    ]


def _detect_board_multi(gray: np.ndarray, board_sizes: list[tuple[int, int]], roi_frac: float) -> tuple[bool, Optional[np.ndarray], str, Optional[tuple[int, int]], Optional[tuple[int, int, int, int]]]:
    """Search for a checkerboard across center/full ROIs, gray variants and candidate sizes.

    On the first hit, corner coordinates are offset back into full-frame space.
    Returns ``(found, corners, detector_name, board_size_used, roi_rect)``.
    """
    rois = [(gray, (0, 0, gray.shape[1], gray.shape[0]), "full")]
    if roi_frac < 0.999:
        roi_img, roi_rect = _extract_center_roi(gray, roi_frac)
        rois.insert(0, (roi_img, roi_rect, "center"))

    for roi_img, roi_rect, roi_name in rois:
        for prep_name, prep_gray in _prepare_gray_variants(roi_img):
            for board_size in board_sizes:
                found, corners, detector = _detect_checkerboard_sb(prep_gray, board_size)
                if found and corners is not None:
                    x0, y0, _, _ = roi_rect
                    corners = corners.copy()
                    corners[:, 0, 0] += x0
                    corners[:, 0, 1] += y0
                    return True, corners, f"{detector}:{roi_name}:{prep_name}", board_size, roi_rect
    return False, None, "none", None, None



def _segment_angles_deg(vectors: np.ndarray) -> float:
    """Return the circular-mean orientation (degrees) of a set of 2-D vectors."""
    if vectors.size == 0:
        return 0.0
    ang = np.arctan2(vectors[..., 1], vectors[..., 0])
    s = float(np.sin(ang).mean())
    c = float(np.cos(ang).mean())
    return float(np.degrees(np.arctan2(s, c)))


def _spacing_ratio_metric(a: float, b: float) -> float:
    """Signed, zero-symmetric measure of the imbalance between two spacings a and b.

    Returns 0 when a == b and grows with the log-ratio; used so opposite-side
    square spacings drive the pitch/roll zero to where the board looks level.
    """
    a = max(float(a), 1e-6)
    b = max(float(b), 1e-6)
    return float(np.degrees(np.arctan(np.log(b / a))))


def _checkerboard_2d_metrics(corners: np.ndarray, board_size: tuple[int, int]) -> tuple[float, float, float]:
    """Compute the machine-first 2-D symmetry metrics from detected corners.

    Measures mean square spacing along the top/bottom rows and left/right columns,
    then returns ``(roll_metric, pitch_metric, yaw_metric)``: opposite-side spacing
    imbalance for roll and pitch, and the image-plane checkerboard rotation for yaw.
    """
    cols, rows = board_size
    grid = corners.reshape(rows, cols, 2).astype(np.float32)

    hseg = np.linalg.norm(grid[:, 1:, :] - grid[:, :-1, :], axis=2) if cols >= 2 else np.zeros((rows, 0), dtype=np.float32)
    vseg = np.linalg.norm(grid[1:, :, :] - grid[:-1, :, :], axis=2) if rows >= 2 else np.zeros((0, cols), dtype=np.float32)

    top_rows = min(2, hseg.shape[0]) if hseg.ndim == 2 else 0
    bot_rows = min(2, hseg.shape[0]) if hseg.ndim == 2 else 0
    left_cols = min(2, vseg.shape[1]) if vseg.ndim == 2 else 0
    right_cols = min(2, vseg.shape[1]) if vseg.ndim == 2 else 0

    top_spacing = float(hseg[:top_rows, :].mean()) if top_rows and hseg.shape[1] else 0.0
    bottom_spacing = float(hseg[-bot_rows:, :].mean()) if bot_rows and hseg.shape[1] else 0.0
    left_spacing = float(vseg[:, :left_cols].mean()) if left_cols and vseg.shape[0] else 0.0
    right_spacing = float(vseg[:, -right_cols:].mean()) if right_cols and vseg.shape[0] else 0.0

    # Machine-first zero calibration metrics: if the board is mechanically level, opposite-side spacings match.
    pitch_metric = _spacing_ratio_metric(top_spacing, bottom_spacing)
    roll_metric = _spacing_ratio_metric(left_spacing, right_spacing)

    # Image-plane rotation of the checkerboard for yaw; base-relative difference gives yaw response.
    row_vecs = (grid[:, -1, :] - grid[:, 0, :]).reshape(-1, 2)
    yaw_metric = _segment_angles_deg(row_vecs)

    return float(roll_metric), float(pitch_metric), float(yaw_metric)


def unwrap_angle_deg(a: float) -> float:
    """Wrap an angle in degrees into the (-180, 180] range."""
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def get_board_angle_2d(corners: np.ndarray, board_cols: int) -> float:
    """Return the image-plane angle (degrees) of the board's first row (corner 0 to corner cols-1)."""
    pts = corners.reshape(-1, 2)
    p0 = pts[0]
    p1 = pts[board_cols - 1]
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    return float(math.degrees(math.atan2(dy, dx)))


def choose_wrapped_angle_near_target(raw_deg: float, target_deg: float) -> float:
    """Resolve the 180-degree checkerboard ambiguity by picking the raw+180*k value closest to target."""
    candidates = [raw_deg + 180.0 * k for k in range(-2, 3)]
    return float(min(candidates, key=lambda v: abs(v - target_deg)))


def observe_board(
    frame: np.ndarray,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
    board_size_candidates: Optional[list[tuple[int, int]]] = None,
    roi_frac: float = 0.72,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
) -> BoardObs:
    """Detect the checkerboard in a frame and package a BoardObs of its 2-D geometry.

    Measures Laplacian-variance sharpness, then runs multi-ROI/multi-size detection.
    The intrinsics args are accepted for signature compatibility but unused here:
    this stage uses pure 2-D geometry (no solvePnP). Returns a BoardObs with
    ``found=False`` when no board is detected.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    board_sizes = board_size_candidates or [(board_cols, board_rows)]
    found, corners, detector_name, board_size_used, roi_rect = _detect_board_multi(gray, board_sizes, roi_frac)
    if not found or corners is None or board_size_used is None:
        return BoardObs(False, sharpness, 0.0, 0.0, 0.0, None, detector_name, None, roi_rect, frame)

    # Machine-first calibration before intrinsics: pure 2D checkerboard geometry.
    # Compatibility mapping:
    #   rx_deg -> roll asymmetry metric
    #   ry_deg -> pitch asymmetry metric
    #   rz_deg -> image-plane checkerboard rotation
    rx, ry, rz = _checkerboard_2d_metrics(corners, board_size_used)
    return BoardObs(True, sharpness, rz, rx, ry, corners, detector_name, board_size_used, roi_rect, frame)


def capture_obs(cap, board_cols, board_rows, square_size_mm, board_size_candidates=None, roi_frac=0.72, camera_matrix=None, dist_coeffs=None, flush_count=5) -> BoardObs:
    """Grab a single (flushed) frame from the camera and return its BoardObs via observe_board."""
    frame = capture_single_frame(cap, flush_count=flush_count)
    return observe_board(
        frame,
        board_cols,
        board_rows,
        square_size_mm,
        board_size_candidates=board_size_candidates,
        roi_frac=roi_frac,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )


def save_board_debug(obs: BoardObs, out_path: Path, board_cols: int, board_rows: int, title: str) -> None:
    """Write an annotated debug image (ROI box, detected corners, status text) for an observation."""
    if obs.frame is None:
        return
    overlay = obs.frame.copy()
    if obs.roi_rect is not None:
        x, y, w, h = obs.roi_rect
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 180, 0), 2)
    if obs.corners is not None and obs.board_size_used is not None:
        cv2.drawChessboardCorners(overlay, obs.board_size_used, obs.corners, obs.found)
    status = "FOUND" if obs.found else "MISS"
    lines = [
        title,
        f"{status}  det={obs.detector_name}",
        f"size={obs.board_size_used} sharp={obs.sharpness:.1f}",
    ]
    y = 30
    for line in lines:
        cv2.putText(overlay, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
        y += 28
    cv2.imwrite(str(out_path), overlay)


def analyse_trace(trace: TraceResult, tol_deg: float) -> TraceMetrics:
    """Derive step-response metrics (overshoot, settle time, ringing, errors) from a move trace.

    Settle time is the first sample after which the error stays within ``tol_deg``;
    ringing is the peak-to-peak of the settled tail. Raises if the trace is empty.
    """
    if not trace.samples:
        raise RuntimeError(f"Trace {trace.axis} -> {trace.target_deg} returned no samples")

    t = np.array([s.t_ms for s in trace.samples], dtype=float)
    y = np.array([s.measured_deg for s in trace.samples], dtype=float)
    err = np.array([s.error_deg for s in trace.samples], dtype=float)
    period = np.array([s.step_period_us for s in trace.samples], dtype=float)

    start = float(y[0])
    target = float(trace.target_deg)
    direction = 1.0 if (target - start) >= 0 else -1.0
    overshoot = float(max(0.0, np.max(direction * (y - target))))
    final_error = float(abs(y[-1] - target))
    peak_error = float(np.max(np.abs(err)))
    duration_ms = float(t[-1])

    first_in_tol = None
    for i in range(len(err)):
        if abs(err[i]) <= tol_deg:
            first_in_tol = i
            break
    if first_in_tol is None:
        settle_ms = duration_ms
        tail = y[-min(len(y), 5):]
    else:
        settle_index = len(err) - 1
        for i in range(first_in_tol, len(err)):
            if np.all(np.abs(err[i:]) <= tol_deg):
                settle_index = i
                break
        settle_ms = float(t[settle_index])
        tail = y[settle_index:]
    ringing = float(np.ptp(tail)) if len(tail) >= 2 else 0.0

    return TraceMetrics(
        duration_ms=duration_ms,
        overshoot_deg=overshoot,
        settle_ms=settle_ms,
        ringing_deg=ringing,
        final_error_deg=final_error,
        peak_error_deg=peak_error,
        mean_step_period_us=float(np.mean(period)),
    )


def trace_metrics_to_dict(m: TraceMetrics) -> dict:
    """Serialise a TraceMetrics dataclass into a plain dict for the summary JSON."""
    return {
        "duration_ms": m.duration_ms,
        "overshoot_deg": m.overshoot_deg,
        "settle_ms": m.settle_ms,
        "ringing_deg": m.ringing_deg,
        "final_error_deg": m.final_error_deg,
        "peak_error_deg": m.peak_error_deg,
        "mean_step_period_us": m.mean_step_period_us,
    }


def evaluate_motion_candidate(g: IceGimbal, axis: str, fast_period_us: float, creep_period_us: float, approach_window_deg: float, move_amp_deg: float, repeats: int, tol_deg: float) -> dict:
    """Apply one motion parameter set, run repeated out-and-back traced moves, and score it.

    The scalar ``score`` combines mean duration with weighted penalties on
    overshoot, ringing, final error, and the period values (lower is better).
    Returns a dict of the parameters, mean metrics, score, and raw trace samples.
    """
    axis = axis.upper()
    g.set_step_period_us(axis, fast_period_us)
    g.set_creep_period_us(axis, creep_period_us)
    g.set_approach_window_deg(axis, approach_window_deg)
    time.sleep(0.1)

    traces = []
    metrics = []
    for rep in range(int(repeats)):
        g.home()
        time.sleep(0.15)
        t_out = g.trace_axis_move(axis, move_amp_deg)
        t_back = g.trace_axis_move(axis, 0.0)
        traces.append(t_out)
        traces.append(t_back)
        metrics.append(analyse_trace(t_out, tol_deg))
        metrics.append(analyse_trace(t_back, tol_deg))

    settle = statistics.mean(m.settle_ms for m in metrics)
    overshoot = statistics.mean(m.overshoot_deg for m in metrics)
    ringing = statistics.mean(m.ringing_deg for m in metrics)
    final_error = statistics.mean(m.final_error_deg for m in metrics)
    duration = statistics.mean(m.duration_ms for m in metrics)
    score = duration + 160.0 * overshoot + 120.0 * ringing + 260.0 * final_error + 0.02 * float(fast_period_us) + 0.005 * float(creep_period_us)

    return {
        "axis": axis,
        "fast_period_us": float(fast_period_us),
        "creep_period_us": float(creep_period_us),
        "approach_window_deg": float(approach_window_deg),
        "move_amp_deg": float(move_amp_deg),
        "repeats": int(repeats),
        "mean_settle_ms": float(settle),
        "mean_overshoot_deg": float(overshoot),
        "mean_ringing_deg": float(ringing),
        "mean_final_error_deg": float(final_error),
        "mean_duration_ms": float(duration),
        "score": float(score),
        "trace_metrics": [trace_metrics_to_dict(m) for m in metrics],
        "trace_samples": [{"axis": tr.axis, "target_deg": tr.target_deg, "final_deg": tr.final_deg, "samples": [asdict(s) for s in tr.samples]} for tr in traces],
    }


def tune_axis_motion(g: IceGimbal, axis: str, section: dict) -> dict:
    """Greedily tune one axis's motion profile: fast period, then creep period, then approach window.

    Each parameter is swept over its candidate list (from ``section``) while
    holding the others at the best-so-far value, picking the lowest-scoring
    candidate. The winning combination is applied to the device and returned
    along with the per-pass evaluations.
    """
    axis = axis.upper()
    motion_cfg = g.get_motion_config()
    current_fast = motion_cfg.pitch_fast_period_us if axis == "P" else motion_cfg.roll_fast_period_us
    current_creep = motion_cfg.pitch_creep_period_us if axis == "P" else motion_cfg.roll_creep_period_us
    current_approach = motion_cfg.pitch_approach_window_deg if axis == "P" else motion_cfg.roll_approach_window_deg

    fast_candidates = unique_sorted(section.get("fast_step_period_candidates_us", [current_fast]), reverse=True)
    creep_candidates = unique_sorted(section.get("creep_step_period_candidates_us", [current_creep]), reverse=True)
    approach_candidates = unique_sorted(section.get("approach_window_candidates_deg", [current_approach]))
    move_amp_deg = float(section.get("move_amp_deg", 8.0))
    repeats = int(section.get("repeats", 2))
    tol_deg = float(section.get("settle_tolerance_deg", 0.5))

    print(f"\nTuning {axis} axis motion from analogue traces...")
    fast_pass = [evaluate_motion_candidate(g, axis, fast, current_creep, current_approach, move_amp_deg, repeats, tol_deg) for fast in fast_candidates]
    best_fast = min(fast_pass, key=lambda row: row["score"])
    g.set_step_period_us(axis, best_fast["fast_period_us"])

    creep_pass = [evaluate_motion_candidate(g, axis, best_fast["fast_period_us"], creep, current_approach, move_amp_deg, repeats, tol_deg) for creep in creep_candidates]
    best_creep = min(creep_pass, key=lambda row: row["score"])
    g.set_creep_period_us(axis, best_creep["creep_period_us"])

    approach_pass = [evaluate_motion_candidate(g, axis, best_fast["fast_period_us"], best_creep["creep_period_us"], window, move_amp_deg, repeats, tol_deg) for window in approach_candidates]
    best_approach = min(approach_pass, key=lambda row: row["score"])

    g.set_step_period_us(axis, best_fast["fast_period_us"])
    g.set_creep_period_us(axis, best_creep["creep_period_us"])
    g.set_approach_window_deg(axis, best_approach["approach_window_deg"])

    selected = {
        "axis": axis,
        "selected_fast_period_us": float(best_fast["fast_period_us"]),
        "selected_creep_period_us": float(best_creep["creep_period_us"]),
        "selected_approach_window_deg": float(best_approach["approach_window_deg"]),
        "fast_pass": fast_pass,
        "creep_pass": creep_pass,
        "approach_pass": approach_pass,
    }
    print(f"  Selected {axis}: fast={selected['selected_fast_period_us']:.0f} us, creep={selected['selected_creep_period_us']:.0f} us, approach={selected['selected_approach_window_deg']:.2f} deg")
    return selected


def refine_axis_zero(g: IceGimbal, cap, axis: str, scan_values: list[float], board_cols: int, board_rows: int, square_size_mm: float, settle_seconds: float, flush_count: int, debug_dir: Path, board_size_candidates, roi_frac, camera_matrix, dist_coeffs, post_move_capture_delay: float = 0.30) -> dict:
    """Find the mechanical zero of one axis by sweeping it and minimising board tilt.

    At each commanded angle the board is observed; the score rewards low combined
    pitch/roll asymmetry (``tilt``) plus a small sharpness bonus. The device is
    moved back to the best angle and its absolute encoder reading is captured.
    Returns the best observation augmented with ``zero_abs_deg`` and all
    ``observations``. Raises if the board is never found.
    """
    axis = axis.upper()
    best = None
    observations = []
    for v in scan_values:
        if axis == "P":
            g.move(v, 0.0, 0.0)
        else:
            g.move(0.0, v, 0.0)
        time.sleep(settle_seconds)
        time.sleep(post_move_capture_delay)
        obs = capture_obs(cap, board_cols, board_rows, square_size_mm, board_size_candidates=board_size_candidates, roi_frac=roi_frac, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, flush_count=flush_count)
        save_board_debug(obs, debug_dir / f"zero_{axis}_{v:+05.1f}.png", board_cols, board_rows, f"{axis} {v:+.1f} deg")
        if not obs.found:
            observations.append({"command_deg": float(v), "found": False, "sharpness": float(obs.sharpness), "detector": obs.detector_name, "board_size_used": obs.board_size_used})
            continue
        tilt = math.hypot(obs.rx_deg, obs.ry_deg)
        score = -tilt + 0.002 * obs.sharpness
        item = {"command_deg": float(v), "tilt_deg": float(tilt), "sharpness": float(obs.sharpness), "rx_deg": float(obs.rx_deg), "ry_deg": float(obs.ry_deg), "score": float(score), "found": True, "detector": obs.detector_name, "board_size_used": obs.board_size_used}
        observations.append(item)
        if best is None or item["score"] > best["score"]:
            best = item
    if best is None:
        raise RuntimeError(f"Checkerboard not found while refining {axis} zero.")
    if axis == "P":
        g.move(best["command_deg"], 0.0, 0.0)
    else:
        g.move(0.0, best["command_deg"], 0.0)
    time.sleep(settle_seconds)
    raw = g.get_status_raw()
    zero_abs = raw.pitch_abs_deg if axis == "P" else raw.roll_abs_deg
    return {**best, "zero_abs_deg": float(zero_abs), "observations": observations}




def calibrate_yaw_scale(g: IceGimbal, cap, board_cols: int, board_rows: int, square_size_mm: float, settle_seconds: float, flush_count: int, yaw_targets: list[float], debug_dir: Path, board_size_candidates, roi_frac, camera_matrix, dist_coeffs, post_move_capture_delay: float = 0.30, min_valid: int = 2, nominal_yaw_steps_per_rev: float = 2048.0, min_bootstrap_steps_per_rev: float = 10.0) -> dict:
    """Calibrate yaw steps-per-revolution and direction from observed vs commanded rotation.

    Commands a series of yaw angles, measures the board's image-plane rotation
    relative to the yaw-zero baseline, rejects outliers, and linearly fits observed
    vs commanded angle. The fitted slope rescales the (possibly bootstrapped)
    effective YSPR and its sign gives the direction. If yaw was bootstrapped to a
    nominal value and calibration cannot proceed, the original YSPR is restored.
    Returns a result dict with ``success`` plus either the fit or a ``reason``.
    """
    current = g.get_status_raw()
    current_yspr = float(current.yaw_steps_per_rev)
    effective_yspr = current_yspr
    bootstrap_applied = False

    # If the device has no sane YSPR yet, bootstrap a nominal value so commanded
    # yaw moves actually rotate (restored later if calibration fails).
    if (not math.isfinite(effective_yspr)) or abs(effective_yspr) < float(min_bootstrap_steps_per_rev):
        effective_yspr = float(nominal_yaw_steps_per_rev)
        g.set_calibration_value("YSPR", effective_yspr)
        bootstrap_applied = True
        time.sleep(0.15)

    rows = []
    attempts = []

    g.move(0.0, 0.0, 0.0)
    time.sleep(settle_seconds)
    time.sleep(post_move_capture_delay)

    base = capture_obs(
        cap,
        board_cols,
        board_rows,
        square_size_mm,
        board_size_candidates=board_size_candidates,
        roi_frac=roi_frac,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        flush_count=flush_count,
    )
    save_board_debug(base, debug_dir / "yaw_base.png", board_cols, board_rows, "yaw 0")

    if not base.found:
        if bootstrap_applied:
            g.set_calibration_value("YSPR", current_yspr)
        return {"success": False, "reason": "Checkerboard not found at yaw zero."}

    base_rz = float(base.rz_deg)

    filtered_targets = sorted({float(v) for v in yaw_targets if abs(float(v)) > 1e-6})

    for y_cmd in filtered_targets:
        g.move(0.0, 0.0, float(y_cmd))
        time.sleep(settle_seconds)
        time.sleep(post_move_capture_delay)

        obs = capture_obs(
            cap,
            board_cols,
            board_rows,
            square_size_mm,
            board_size_candidates=board_size_candidates,
            roi_frac=roi_frac,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            flush_count=flush_count,
        )
        save_board_debug(obs, debug_dir / f"yaw_{y_cmd:+05.1f}.png", board_cols, board_rows, f"yaw {y_cmd:+.1f}")

        rec = {
            "commanded_deg": float(y_cmd),
            "found": bool(obs.found),
            "sharpness": float(obs.sharpness),
            "detector": obs.detector_name,
            "board_size_used": obs.board_size_used,
        }

        if obs.found:
            # Board rotation relative to yaw-zero, then resolve the 180-deg ambiguity toward the command.
            observed_raw = float(unwrap_angle_deg(float(obs.rz_deg) - base_rz))
            observed = choose_wrapped_angle_near_target(observed_raw, float(y_cmd))
            rec["observed_raw_deg"] = observed_raw
            rec["observed_deg"] = float(observed)
            rec["error_vs_command_deg"] = float(observed - float(y_cmd))

            if abs(observed - float(y_cmd)) > 75.0:
                rec["rejected"] = True
                rec["reject_reason"] = "observed angle too far from commanded absolute yaw"
            else:
                rows.append((float(y_cmd), float(observed)))

        attempts.append(rec)

    g.move(0.0, 0.0, 0.0)

    if len(rows) < int(min_valid):
        if bootstrap_applied:
            g.set_calibration_value("YSPR", current_yspr)
        return {"success": False, "reason": f"Not enough valid observations ({len(rows)})", "samples": attempts}

    x = np.array([r[0] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows], dtype=float)

    if x.size < 2:
        if bootstrap_applied:
            g.set_calibration_value("YSPR", current_yspr)
        return {"success": False, "reason": "Not enough valid observations after filtering.", "samples": attempts}

    # Linear fit of observed vs commanded yaw; slope near 1 means YSPR is already correct.
    m, b = np.polyfit(x, y, 1)

    if abs(float(m)) < 0.3:
        if bootstrap_applied:
            g.set_calibration_value("YSPR", current_yspr)
        return {
            "success": False,
            "reason": f"slope too small ({float(m):.3f})",
            "samples": attempts,
            "slope": float(m),
            "intercept_deg": float(b),
        }

    direction_sign = -1 if float(m) < 0.0 else 1
    new_yspr = abs(float(effective_yspr) / float(m))

    return {
        "success": True,
        "slope": float(m),
        "intercept_deg": float(b),
        "yaw_direction_sign": int(direction_sign),
        "direction_inverted": bool(direction_sign < 0),
        "new_yaw_steps_per_rev": float(new_yspr),
        "samples": attempts,
    }


def settle_camera_for_calibration(
    cap: cv2.VideoCapture,
    cfg: CameraConfig,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
    board_size_candidates: list,
    roi_frac: float,
    camera_matrix,
    dist_coeffs,
    flush_count: int,
    debug_dir: Path,
    probe_focus_values: Optional[list] = None,
    probe_exposure_values: Optional[list] = None,
) -> FrozenCameraSettings:
    """Open with auto-exposure/WB active, probe focus then exposure until the board is found."""

    def _get(prop):
        try:
            v = cap.get(prop)
            return float(v) if v is not None else None
        except Exception:
            return None

    def _set(prop, val):
        try:
            cap.set(prop, float(val))
        except Exception:
            pass

    print("Camera: enabling auto-exposure and auto-WB for board search...")
    _set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    _set(cv2.CAP_PROP_AUTO_WB, 1)
    _set(cv2.CAP_PROP_AUTOFOCUS, 1)
    time.sleep(cfg.auto_settle_seconds)
    flush_frames(cap, cfg.auto_settle_flush_frames)

    obs = capture_obs(cap, board_cols, board_rows, square_size_mm,
                      board_size_candidates=board_size_candidates, roi_frac=roi_frac,
                      camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, flush_count=flush_count)
    save_board_debug(obs, debug_dir / "cam_settle_auto.png", board_cols, board_rows, "auto-settle")

    if obs.found:
        print("Board found with auto settings.")
    else:
        if probe_focus_values:
            print(f"Board not found. Probing {len(probe_focus_values)} focus values...")
            _set(cv2.CAP_PROP_AUTOFOCUS, 0)
            for fv in probe_focus_values:
                _set(cv2.CAP_PROP_FOCUS, fv)
                time.sleep(0.4)
                flush_frames(cap, 10)
                obs = capture_obs(cap, board_cols, board_rows, square_size_mm,
                                  board_size_candidates=board_size_candidates, roi_frac=roi_frac,
                                  camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, flush_count=flush_count)
                save_board_debug(obs, debug_dir / f"cam_settle_focus_{int(fv)}.png",
                                 board_cols, board_rows, f"focus={fv}")
                if obs.found:
                    print(f"Board found at focus={fv}.")
                    break

        if not obs.found and probe_exposure_values:
            print(f"Board not found. Probing {len(probe_exposure_values)} exposure values...")
            _set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            for ev in probe_exposure_values:
                _set(cv2.CAP_PROP_EXPOSURE, ev)
                time.sleep(0.4)
                flush_frames(cap, 10)
                obs = capture_obs(cap, board_cols, board_rows, square_size_mm,
                                  board_size_candidates=board_size_candidates, roi_frac=roi_frac,
                                  camera_matrix=camera_matrix, dist_coeffs=dist_coeffs, flush_count=flush_count)
                save_board_debug(obs, debug_dir / f"cam_settle_exp_{str(ev).replace('-', 'n')}.png",
                                 board_cols, board_rows, f"exp={ev}")
                if obs.found:
                    print(f"Board found at exposure={ev}.")
                    break

        if not obs.found:
            print("WARNING: board not found after all camera probes — proceeding with current settings.")

    return FrozenCameraSettings(
        exposure=_get(cv2.CAP_PROP_EXPOSURE),
        gain=_get(cv2.CAP_PROP_GAIN),
        focus=_get(cv2.CAP_PROP_FOCUS),
        wb_temperature=_get(cv2.CAP_PROP_WB_TEMPERATURE),
        autoexposure_readback=_get(cv2.CAP_PROP_AUTO_EXPOSURE),
        autofocus_readback=_get(cv2.CAP_PROP_AUTOFOCUS),
        autowb_readback=_get(cv2.CAP_PROP_AUTO_WB),
    )


def main() -> None:
    """CLI entry point: parse args, connect to the gimbal, run the selected mode, write the summary.

    Loads config and board/scan/camera parameters, connects to the device and
    verifies its filesystem is mounted, then dispatches on ``--mode`` (see the
    module docstring). For non-verify modes it tunes motion and/or runs the
    camera geometry calibration, homes, reads back settings, saves them to the
    firmware, and turns the light off. Always writes the summary JSON at the end.
    """
    parser = argparse.ArgumentParser(description="Machine-first calibration: tune motion from analogue traces, then calibrate pitch/roll zero and yaw from pure 2D checkerboard geometry (no intrinsics / no solvePnP).")
    parser.add_argument("--config", type=str, default="config/calibration_config.json", help="Path to the calibration config JSON.")
    parser.add_argument("--mode", type=str, default="full", choices=["tune_motion", "calibrate_geometry", "full", "verify", "tune_only"], help="Which calibration stage(s) to run.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    section = cfg.get("machine_calibration", {})
    intr = cfg.get("intrinsics", {})
    cam_cfg = build_cam_cfg(section if section else intr)
    board_cols = int(section.get("board_cols", intr.get("board_cols", 9)))
    board_rows = int(section.get("board_rows", intr.get("board_rows", 6)))
    square_size_mm = float(section.get("square_size_mm", intr.get("square_size_mm", 10.0)))
    light_percent = float(section.get("light_percent", intr.get("light_percent", 100.0)))
    settle_seconds = float(section.get("settle_seconds", 0.8))
    flush_count = int(section.get("flush_count", 5))
    pitch_scan = [float(v) for v in section.get("pitch_scan_deg", [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10])]
    roll_scan = [float(v) for v in section.get("roll_scan_deg", [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10])]
    yaw_targets = [float(v) for v in section.get("yaw_targets_deg", [-60, -45, -30, -15, 15, 30, 45, 60])]
    yaw_min_valid = int(section.get("yaw_min_valid_observations", 2))
    yaw_nominal_steps_per_rev = float(section.get("yaw_nominal_steps_per_rev_for_calibration", 2048.0))
    yaw_min_bootstrap_steps_per_rev = float(section.get("yaw_min_bootstrap_steps_per_rev", 10.0))
    roi_frac = float(section.get("checker_roi_fraction", 0.72))
    post_move_capture_delay = float(section.get("post_move_capture_delay", 0.35))
    board_size_candidates = build_board_size_candidates(section, intr, board_cols, board_rows)
    summary_file = Path(section.get("summary_file", "calibration/out/machine_calibration_summary.json"))
    debug_dir = ensure_dir(Path(section.get("debug_dir", "calibration/debug/machine")))
    ensure_dir(summary_file.parent)

    intrinsics_path = section.get("intrinsics_file", intr.get("output_file", "calibration/out/intrinsics.npz"))
    intrinsics_base_dir = Path(args.config).resolve().parent.parent if str(args.config) else Path.cwd()
    intrinsics_resolved_path = str(resolve_existing_path(intrinsics_path, base_dir=intrinsics_base_dir)) if intrinsics_path else None
    intrinsics_load_error = "disabled_for_machine_first_geometry"
    camera_matrix = None
    dist_coeffs = None

    existing_summary = load_existing_summary(summary_file)
    mode = args.mode
    needs_camera = mode in {"calibrate_geometry", "full", "tune_only"}
    prompt = section.get("prompt", "Insert the 9x9 checkerboard target, center it on the sample plane, keep it flat, then press Enter to start machine-first calibration...")
    if needs_camera:
        input(prompt)

    cap = None
    summary: dict = {
        "config_file": str(args.config),
        "mode": mode,
        "post_move_capture_delay": post_move_capture_delay,
        "intrinsics_file_used": intrinsics_path,
        "intrinsics_file_resolved": intrinsics_resolved_path,
        "intrinsics_load_error": intrinsics_load_error,
        "using_real_intrinsics": False,
        "machine_first_geometry": True,
        "board_size_candidates": board_size_candidates,
        "checker_roi_fraction": roi_frac,
    }
    if existing_summary:
        summary["previous_summary_loaded"] = True

    with IceGimbal(auto_connect=True) as g:
        handshake = g.handshake("machine_calibration")
        fsinfo = g.get_filesystem_info()
        print(f"Machine calibration handshake: {handshake}")
        print(f"Filesystem info: {fsinfo}")
        summary["handshake"] = {"hello": handshake["hello"], "ping": handshake["ping"], "id": handshake["id"], "status": asdict(handshake["status"]), "filesystem": asdict(fsinfo)}
        if not fsinfo.ready:
            raise RuntimeError("Firmware filesystem is not mounted. FSINFO returned ready=0.")

        if mode == "verify":
            summary["final_settings"] = g.get_settings()
            if "geometry_calibration" in summary and isinstance(summary["geometry_calibration"], dict):
                yaw_info = summary["geometry_calibration"].get("yaw", {})
                if isinstance(yaw_info, dict) and "yaw_direction_sign" in yaw_info:
                    summary["final_settings"]["yaw_direction_sign"] = int(yaw_info.get("yaw_direction_sign", 1))
            summary["motion_config"] = asdict(g.get_motion_config())
        else:
            g.set_light(light_percent)
            time.sleep(0.2)

            if mode in {"tune_motion", "full", "tune_only"}:
                motion_summary = {
                    "pitch": tune_axis_motion(g, "P", section.get("pitch_motion", {})),
                    "roll": tune_axis_motion(g, "R", section.get("roll_motion", {})),
                    "final_motion_config": asdict(g.get_motion_config()),
                }
                summary["motion_tuning"] = motion_summary
            else:
                reused = apply_motion_from_summary(g, existing_summary)
                summary["motion_reused_from_summary"] = bool(reused)
                summary["motion_config_before_geometry"] = asdict(g.get_motion_config())

            if needs_camera:
                print("\nOpening camera for geometric calibration...")
                cap = open_camera(cam_cfg)
                probe_focus = [float(v) for v in section.get("camera_probe_focus_values", [])]
                probe_exposure = [float(v) for v in section.get("camera_probe_exposure_values", [])]
                frozen = settle_camera_for_calibration(
                    cap, cam_cfg,
                    board_cols=board_cols, board_rows=board_rows, square_size_mm=square_size_mm,
                    board_size_candidates=board_size_candidates, roi_frac=roi_frac,
                    camera_matrix=camera_matrix, dist_coeffs=dist_coeffs,
                    flush_count=flush_count, debug_dir=debug_dir,
                    probe_focus_values=probe_focus or None,
                    probe_exposure_values=probe_exposure or None,
                )
                print(f"Camera settled: {frozen}")
                summary["camera"] = asdict(frozen)
                summary["geometry_method"] = "2d_checkerboard_symmetry_no_intrinsics"
                summary["apply_zero"] = bool(mode != "tune_only")
                summary["geometry_calibration"] = run_geometry_calibration(
                    g, cap,
                    board_cols=board_cols,
                    board_rows=board_rows,
                    square_size_mm=square_size_mm,
                    settle_seconds=settle_seconds,
                    flush_count=flush_count,
                    pitch_scan=pitch_scan,
                    roll_scan=roll_scan,
                    yaw_targets=yaw_targets,
                    yaw_min_valid=yaw_min_valid,
                    debug_dir=debug_dir,
                    board_size_candidates=board_size_candidates,
                    roi_frac=roi_frac,
                    camera_matrix=None,
                    dist_coeffs=None,
                    post_move_capture_delay=post_move_capture_delay,
                    yaw_nominal_steps_per_rev=yaw_nominal_steps_per_rev,
                    yaw_min_bootstrap_steps_per_rev=yaw_min_bootstrap_steps_per_rev,
                    apply_zero=(mode != "tune_only"),
                    apply_yaw=True,
                )

            g.home()
            time.sleep(0.2)
            summary["final_settings"] = g.get_settings()
            if "geometry_calibration" in summary and isinstance(summary["geometry_calibration"], dict):
                yaw_info = summary["geometry_calibration"].get("yaw", {})
                if isinstance(yaw_info, dict) and "yaw_direction_sign" in yaw_info:
                    summary["final_settings"]["yaw_direction_sign"] = int(yaw_info.get("yaw_direction_sign", 1))
            summary["motion_config"] = asdict(g.get_motion_config())
            g.save()
            g.lights_off()

    if cap is not None:
        cap.release()

    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Machine calibration summary written to: {summary_file}")


if __name__ == "__main__":
    main()
