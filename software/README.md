# Software

Python control, calibration, and acquisition stack for the Fabric Analyser. It talks to the
`ICEGIMBAL` firmware (see [`../firmware`](../firmware)) over USB serial, captures polarised
images across a pose grid, and rectifies them into a common specimen-plane frame for downstream
fabric analysis.

```
pip install -r requirements.txt      # numpy, opencv-python, pyserial (+ stdlib tkinter)
```

## Architecture

The stack is layered so each piece has one job. Higher layers depend on lower ones; nothing
lower reaches back up.

```
  CLI / GUI            run_calibration.py   run_scan.py   calibrate_machine.py
  entry points         GUI_OM.py (acquire)  GUI_Process.py (offline)
        |                       |                 |
        v                       v                 v
  orchestration        src/ScanPipeline.py  ......  capture + process phases
        |                       |
        +-----------+-----------+
        v           v           v
  building     src/CalibrationTools.py   src/ImageTools.py
  blocks       (5-stage calibration)     (camera, undistort, homography, mask)
        |                                         |
        +--------------------+--------------------+
                             v
  hardware link      src/IceGimbal.py  <--USB serial-->  ICEGIMBAL firmware
```

### Modules (`src/`)

| Module | Responsibility |
| --- | --- |
| `IceGimbal.py` | The **only** code that touches the serial port. Wraps the firmware's text protocol in typed methods (`move`, `set_light`, `trace_axis_move`, `set_calibration_value`, ...) and dataclasses (`GimbalStatus`, `MotionConfig`, `TraceResult`, ...). Swap this out to target different motion hardware. |
| `ImageTools.py` | Camera I/O and per-frame geometry: open/capture/flush frames, freeze camera settings for repeatability, detect the ring boundary, and apply undistort -> homography -> rectify -> mask. Also the calibration data containers (`SystemCalibration`). |
| `CalibrationTools.py` | The five calibration computations (intrinsics, boundary, homography, machine zeroing, full-system build), checkerboard detection, serpentine pose generation, and motion-trace tuning. |
| `ScanPipeline.py` | Orchestrates a scan in two phases: **capture** (drive the gimbal over the pose grid, save raw frames + metadata) and **process** (apply the calibration to each frame). Handles serpentine ordering and resume. |

### Entry points (top level)

| Script | What it does | Reads |
| --- | --- | --- |
| `run_calibration.py` | Camera intrinsics, boundary, homography, and full-system build (stages 1-3, 5). Modes: `all`, `capture_*`, `calculate_*`, `build_full`; `--reuse` skips re-capture. | `config/calibration_config.json` |
| `calibrate_machine.py` | Machine zeroing + motion tuning (stage 4). Modes: `tune_motion`, `calibrate_geometry`, `full`, `verify`, `tune_only`. | `config/calibration_config.json` |
| `run_scan.py` | Batch specimen scan (capture and/or process). | `config/scan_config.json` |
| `GUI_OM.py` | Tk GUI for interactive acquisition (live preview, pose ranges, progress). | `gui_settings.json` |
| `GUI_Process.py` | Tk GUI to re-process an existing scan folder offline (no hardware). | - |
| `fix_usb_serial.py` | Windows-only USB-serial stability tweaks (run as admin). | - |

## Data flow

1. **Calibrate** (`run_calibration.py`, `calibrate_machine.py`) -> writes `.npz` calibration
   files, merged into `full_system_calibration.npz`. See
   [`../docs/CALIBRATION.md`](../docs/CALIBRATION.md) for the full procedure.
2. **Capture** (`run_scan.py` / `GUI_OM.py`) -> for each (yaw, pitch, roll) grid point, moves
   the gimbal via `IceGimbal`, flushes frames, and saves a lossless WebP under `raw/` plus a
   metadata CSV.
3. **Process** (`ScanPipeline`, or `GUI_Process.py` after the fact) -> undistort, homography-warp
   into the 1400x1400 specimen plane, and mask to the 100 mm ring, writing `processed/` and
   `debug/` frames.
4. **Analyse** (downstream) -> segment grains from the rotation stack and extract per-grain
   extinction azimuths and specimen-level fabric metrics.

## Configuration

Acquisition and calibration are data-driven via JSON in `config/`:

- `calibration_config.json` - camera, checkerboard, pose grids, and motion-tuning candidates
  for each calibration stage; output file paths.
- `scan_config.json` - scan mode, pose grids, light level, settle time, camera overrides,
  rectified size, and which calibration file to load.

Change these rather than editing code to retarget a different camera, board size, or pose grid.

## The firmware contract

`IceGimbal.py` is the boundary between this software and the hardware. It speaks the line-based
ASCII protocol documented at the top of
[`../firmware/Fabric_Analyser_2_Firmware.ino`](../firmware/Fabric_Analyser_2_Firmware.ino):
one command per line, replies begin `OK ...` or `ERR <reason>`. If you port the firmware or the
electronics, keep that protocol identical or update `IceGimbal.py` to match.
