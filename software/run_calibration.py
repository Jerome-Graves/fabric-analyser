"""Camera-side calibration driver: intrinsics, homography, boundary, full build.

This runs stages 1-3 and 5 of the calibration procedure (stage 4, machine
zeroing, lives in ``calibrate_machine.py``). See ``../docs/CALIBRATION.md`` for
the full write-up.

Usage::

    python run_calibration.py --mode all          # capture + calculate + build
    python run_calibration.py --mode all --reuse  # reuse existing images
    python run_calibration.py --mode calculate_intrinsics

``--mode`` selects a single stage or ``all``; each stage either *captures*
images (prompting you to insert the checkerboard or yellow sample) or
*calculates* a ``.npz`` from images already on disk. ``--reuse`` skips capture
and computes from existing images. All paths and parameters come from
``config/calibration_config.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.CalibrationTools import (
    build_full_system_calibration,
    calibrate_boundary_from_images,
    calibrate_homography_from_images,
    calibrate_intrinsics,
    capture_boundary_with_machine,
    capture_homography_with_machine,
    capture_intrinsics_with_machine,
)
from src.ImageTools import CameraConfig


def _backend_from_config(value):
    """Map an OpenCV backend name (e.g. "CAP_DSHOW") to its integer flag;
    pass through an int or None; unknown names -> None."""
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
    """Build a CameraConfig from a config section, applying sensible defaults
    for any missing camera fields."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture and compute camera intrinsics, homography, and sample boundary calibration files.")
    parser.add_argument("--config", type=str, default="config/calibration_config.json")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing captured images instead of taking a new capture set.")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=[
            "all",
            "capture_intrinsics",
            "capture_homography",
            "capture_boundary",
            "calculate_intrinsics",
            "calculate_homography",
            "calculate_boundary",
            "build_full",
        ],
        help="Select which calibration stage to run.",
    )
    args = parser.parse_args()

    # Config has one section per stage: intrinsics, homography (optional), boundary.
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    intr = cfg["intrinsics"]
    hom = cfg.get("homography", None)
    bnd = cfg["boundary"]

    intr_cam_cfg = build_cam_cfg(intr)

    mode = args.mode

    if mode in {"all", "capture_intrinsics"}:
        if not args.reuse:
            input("Insert the checkerboard target centred on the 100 mm disk plane, then press Enter to start intrinsics capture...")
            capture_intrinsics_with_machine(
                images_dir=Path(intr["images_dir"]),
                debug_dir=Path(intr["debug_dir"]),
                light_percent=float(intr.get("light_percent", 100.0)),
                settle_seconds=float(intr.get("settle_seconds", 0.8)),
                yaw_angles=tuple(int(v) for v in intr.get("yaw_angles", [0, 30, 60, 90, 120, 150])),
                pitch_angles=tuple(int(v) for v in intr.get("pitch_angles", [-44, -20, 0, 20, 44])),
                roll_angles=tuple(int(v) for v in intr.get("roll_angles", [-44, -20, 0, 20, 44])),
                axis_rotation_mode=str(intr.get("axis_rotation_mode", "cw90")),
                cam_cfg=intr_cam_cfg,
                flush_count=int(intr.get("flush_count", 5)),
                image_format=str(intr.get("image_format", "png")),
            )
            print("Intrinsics image capture complete.")
        else:
            print("Reusing existing intrinsics images from:", intr["images_dir"])
        if mode == "capture_intrinsics":
            return


    if mode in {"all", "capture_homography"}:
        if hom is None:
            raise KeyError("Config is missing a 'homography' section.")
        if not args.reuse:
            input("Insert the checkerboard target centred on the 100 mm disk plane, then press Enter to start homography capture...")
            capture_homography_with_machine(
                images_dir=Path(hom["images_dir"]),
                debug_dir=Path(hom["debug_dir"]),
                light_percent=float(hom.get("light_percent", intr.get("light_percent", 100.0))),
                settle_seconds=float(hom.get("settle_seconds", intr.get("settle_seconds", 0.8))),
                yaw_angles=tuple(int(v) for v in hom.get("yaw_angles", [0])),
                pitch_angles=tuple(int(v) for v in hom.get("pitch_angles", [0])),
                roll_angles=tuple(int(v) for v in hom.get("roll_angles", [0])),
                axis_rotation_mode=str(hom.get("axis_rotation_mode", intr.get("axis_rotation_mode", "cw90"))),
                cam_cfg=build_cam_cfg(hom if any(k in hom for k in ["camera_index", "camera_backend", "width", "height", "fps"]) else intr),
                board_cols=int(hom.get("board_cols", intr.get("board_cols", 9))),
                board_rows=int(hom.get("board_rows", intr.get("board_rows", 9))),
                flush_count=int(hom.get("flush_count", intr.get("flush_count", 5))),
                image_format=str(hom.get("image_format", intr.get("image_format", "png"))),
            )
            print("Homography image capture complete.")
        else:
            print("Reusing existing homography images from:", hom["images_dir"])
        if mode == "capture_homography":
            return

    if mode in {"all", "capture_boundary"}:
        if not args.reuse:
            input("Insert the solid yellow sample centred on the 100 mm disk plane, then press Enter to start boundary capture...")
            capture_boundary_with_machine(
                images_dir=Path(bnd["images_dir"]),
                debug_dir=Path(bnd["debug_dir"]),
                light_percent=float(bnd.get("light_percent", intr.get("light_percent", 100.0))),
                settle_seconds=float(bnd.get("settle_seconds", intr.get("settle_seconds", 0.8))),
                yaw_angles=tuple(int(v) for v in bnd.get("yaw_angles", intr.get("yaw_angles", [0, 30, 60, 90, 120, 150]))),
                pitch_angles=tuple(int(v) for v in bnd.get("pitch_angles", intr.get("pitch_angles", [-44, -20, 0, 20, 44]))),
                roll_angles=tuple(int(v) for v in bnd.get("roll_angles", intr.get("roll_angles", [-44, -20, 0, 20, 44]))),
                axis_rotation_mode=str(bnd.get("axis_rotation_mode", intr.get("axis_rotation_mode", "cw90"))),
                cam_cfg=build_cam_cfg(bnd if any(k in bnd for k in ["camera_index", "camera_backend", "width", "height", "fps"]) else intr),
                flush_count=int(bnd.get("flush_count", intr.get("flush_count", 5))),
                image_format=str(bnd.get("image_format", intr.get("image_format", "png"))),
            )
            print("Boundary image capture complete.")
        else:
            print("Reusing existing boundary images from:", bnd["images_dir"])
        if mode == "capture_boundary":
            return

    if mode in {"all", "calculate_intrinsics"}:
        calibrate_intrinsics(
            images_dir=Path(intr["images_dir"]),
            debug_dir=Path(intr["debug_dir"]),
            output_file=Path(intr["output_file"]),
            summary_file=Path(intr["summary_file"]),
            board_cols=int(intr["board_cols"]),
            board_rows=int(intr["board_rows"]),
            square_size_mm=float(intr["square_size_mm"]),
        )
        print("Intrinsics calibration complete.")
        if mode == "calculate_intrinsics":
            return


    if mode in {"all", "calculate_homography"}:
        if hom is None:
            raise KeyError("Config is missing a 'homography' section.")
        ref = hom.get("reference_pose", {})
        calibrate_homography_from_images(
            images_dir=Path(hom["images_dir"]),
            debug_dir=Path(hom["debug_dir"]),
            output_file=Path(hom["output_file"]),
            summary_file=Path(hom["summary_file"]),
            intrinsics_file=Path(intr["output_file"]),
            board_cols=int(hom.get("board_cols", intr.get("board_cols", 9))),
            board_rows=int(hom.get("board_rows", intr.get("board_rows", 9))),
            square_size_mm=float(hom.get("square_size_mm", intr.get("square_size_mm", 10.0))),
            reference_yaw_deg=float(ref.get("yaw_deg", 0.0)),
            reference_pitch_deg=float(ref.get("pitch_deg", 0.0)),
            reference_roll_deg=float(ref.get("roll_deg", 0.0)),
        )
        print("Homography calibration complete.")
        if mode == "calculate_homography":
            return

    if mode in {"all", "calculate_boundary"}:
        calibrate_boundary_from_images(
            images_dir=Path(bnd["images_dir"]),
            debug_dir=Path(bnd["debug_dir"]),
            output_file=Path(bnd["output_file"]),
            summary_file=Path(bnd["summary_file"]),
            intrinsics_file=Path(intr["output_file"]),
            homography_file=Path(hom["output_file"]) if hom is not None and hom.get("output_file") else None,
            board_cols=int(bnd.get("board_cols", intr.get("board_cols", 9))),
            board_rows=int(bnd.get("board_rows", intr.get("board_rows", 9))),
            square_size_mm=float(bnd.get("square_size_mm", intr.get("square_size_mm", 10.0))),
            disk_diameter_mm=float(bnd.get("disk_diameter_mm", 100.0)),
            method=str(bnd.get("method", "yellow_blob_raw")),
        )
        print("Boundary calibration complete.")
        if mode == "calculate_boundary":
            return

    if mode in {"all", "build_full"}:
        build_full_system_calibration(
            intrinsics_file=Path(intr["output_file"]),
            homography_file=Path(hom["output_file"]) if hom is not None and hom.get("output_file") else None,
            boundary_file=Path(bnd["output_file"]),
            output_file=Path(cfg["full_system_output_file"]),
            summary_file=Path(cfg["full_system_summary_file"]),
        )
        print("Full system calibration file built.")


if __name__ == "__main__":
    main()
