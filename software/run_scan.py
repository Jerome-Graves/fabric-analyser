"""Run a specimen scan from ``config/scan_config.json``.

Usage::

    python run_scan.py

Loads the JSON config into a :class:`ScanConfig` and calls
:func:`src.ScanPipeline.run_scan`, which captures and/or processes frames
depending on the config ``mode`` ("capture_only" | "process_only" | "all").
Edit ``config/scan_config.json`` to change the pose grid, camera, light level,
or which calibration file to load -- no code changes needed. For interactive
acquisition with a live preview, use ``GUI_OM.py`` instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from src.ScanPipeline import ScanConfig, run_scan


def _backend_from_config(value):
    """Map an OpenCV backend name from the config (e.g. "CAP_DSHOW") to its
    integer flag. Accepts an int or None unchanged; unknown names -> None."""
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


def main() -> None:
    """Read the scan config JSON, build a ScanConfig, and run the scan."""
    cfg_json = json.loads(Path("config/scan_config.json").read_text(encoding="utf-8"))
    cfg = ScanConfig(
        mode=str(cfg_json.get("mode", "all")),
        output_root=cfg_json["output_root"],
        light_percent=float(cfg_json["light_percent"]),
        settle_seconds=float(cfg_json["settle_seconds"]),
        axis_rotation_mode=str(cfg_json["axis_rotation_mode"]),
        yaw_angles=tuple(int(v) for v in cfg_json["yaw_angles"]),
        pitch_angles=tuple(int(v) for v in cfg_json["pitch_angles"]),
        roll_angles=tuple(int(v) for v in cfg_json["roll_angles"]),
        max_positions=cfg_json.get("max_positions"),
        calibration_file=str(cfg_json["calibration_file"]),
        camera_index=int(cfg_json["camera_index"]),
        camera_backend=_backend_from_config(cfg_json.get("camera_backend", None)),
        width=int(cfg_json["width"]),
        height=int(cfg_json["height"]),
        fps=int(cfg_json["fps"]),
        focus=float(cfg_json["focus"]),
        auto_settle_seconds=float(cfg_json.get("auto_settle_seconds", 2.0)),
        auto_settle_flush_frames=int(cfg_json.get("auto_settle_flush_frames", 60)),
        use_autofocus_for_settle=bool(cfg_json.get("use_autofocus_for_settle", True)),
        manual_focus_override=cfg_json.get("manual_focus_override", None),
        manual_exposure_override=cfg_json.get("manual_exposure_override", None),
        manual_gain_override=cfg_json.get("manual_gain_override", None),
        rectified_size=int(cfg_json.get("rectified_size", 1400)),
        use_intrinsics=bool(cfg_json.get("use_intrinsics", True)),
        use_homography=bool(cfg_json.get("use_homography", True)),
    )
    run_scan(cfg)


if __name__ == "__main__":
    main()
