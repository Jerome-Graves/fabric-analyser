# Fabric Analyser 2 — Repository Dossier

Compiled 2026-07-01 from local code/firmware/hardware and the PhD thesis (Chapter 4 + Appendix B).

> Note: this is a scientific instrument for **ice**, not textiles. "Fabric" here means
> *crystal orientation fabric* (COF) — the distribution of ice-crystal c-axes. The
> firmware even identifies itself as `ICEGIMBAL`. It measures predominant c-axis
> orientation in ice-core thin sections, non-destructively, as an optical reference
> for ultrasonic fabric measurements.

---

## 1. What it is (one paragraph for the README top)

The Fabric Analyser 2 is an automated, gimbal-based cross-polarised optical scanner
that measures the crystal orientation fabric (COF) of ice-core thin sections. A thin
section held in a 100 mm registration ring is imaged between crossed polarisers while a
3-axis gimbal rotates it in-plane in 5° steps (72 positions). Each ice grain reaches
optical extinction at an angle that encodes its c-axis orientation; a temporal-clustering
image pipeline segments grains, extracts per-grain extinction azimuths, and reduces them
to a specimen-level predominant azimuth (theta_opt) and 2-D eigenvalues (lambda_1,
lambda_2). It was built to provide a co-registered, non-destructive 2-D optical reference
for validating ultrasonic (P-wave) fabric measurements on the same specimen.

## 2. Repository layout (proposed)

```
fabric-analyser/
  README.md
  LICENSE
  firmware/            <- Fabric_Analyser_2_Firmware.ino (+ platformio.ini / arduino notes)
  software/            <- current Fabric_Analyser_2_Python contents
    src/               IceGimbal.py, ImageTools.py, CalibrationTools.py, ScanPipeline.py
    config/            calibration_config.json, scan_config.json
    run_calibration.py, run_scan.py, calibrate_machine.py
    GUI_OM.py, GUI_Process.py, fix_usb_serial.py
    requirements.txt
  hardware/            <- KiCad PCB (from v1), AS5600 daughter board, CNC DXF, STEP  [FETCH FROM CLOUD]
  mechanical/          <- gimbal frame / mounts / light-box CAD (STEP/STL)           [FETCH FROM CLOUD]
  docs/                method write-up, figures, calibration procedure
  examples/            <- one sample scan + expected grain map output (optional)
```

Source today lives at: `D:\My Drive\LSBU\PhD\Hardware\Fabric Analyser 2\`
- `Fabric_Analyser_2_Firmware\Fabric_Analyser_2_Firmware.ino`
- `Fabric_Analyser_2_Python\` (src/, config/, run_*.py, GUI_*.py, requirements.txt)

Predecessor (v1), source of the PCB/CAD/mechanical the v2 inherits:
`D:\My Drive\LSBU\PhD\Hardware\Fabric Analyser\` (KiCad project + .step + CNC DXF, AS5600 daughter board)

---

## 3. Measurement principle (from thesis)

- Cross-polariser arrangement: fixed lower polariser in the light-box lid, rotating
  circular polariser on the camera, crossed (~90°) by minimising transmitted intensity
  with no specimen present.
- Thin section rotated **in-plane** in 5° steps, 0°–355° (72 images). Each grain's
  intensity varies sinusoidally; the angle of minimum intensity is its in-plane
  extinction azimuth g_i in [0°, 90°).
- Specimen predominant azimuth via **doubled-angle circular mean** (axial data, 90°
  period):  theta_opt = (90/pi)*arg( mean(exp(2i*pi*g_i/90)) ) mod 90°.
- 2-D eigenvalues from resultant length r:  lambda_1 = (1+r)/2, lambda_2 = (1-r)/2.
- Only in-plane (2-D) analysis used in the final comparison; tilt/3-D capability was
  built (pitch/roll axes) but not used for the published results.

## 4. Mechanical design (from thesis)

- Frame: 20 mm aluminium extrusion + printed ABS housings. ~450 x 350 mm footprint,
  ~500 mm tall. Backlit stage below, gimbal mid-height, camera on top looking down.
- Specimen holder: 100 mm white ABS ring, 3 retaining tabs, doubles as the geometric
  registration reference (visible in every image, used for masking).
- Light source: custom LED light box (~25 x 25 cm) + diffuser; lower polariser film in
  the lid; upper circular polariser on the camera lens.
- Three axes:
  - **Yaw** (specimen azimuth): 1.8° stepper, 15:1 belt, ~0.12° full-step at specimen;
    calibrated YSPR ~ 106,440 microsteps/rev. Used for the 72-position flat rotation.
  - **Pitch** (forward tilt, ±45°): 1.8° stepper, 3:1 belt, ~0.6° full-step. Zero = PZERO.
  - **Roll** (lateral tilt, ±45°): 1.8° stepper, 3:1 belt, ~0.6° full-step. Zero = RZERO.
    Magnetic absolute encoder (~0.1°) for verification.

## 5. Electronics / control

- MCU: **Raspberry Pi Pico 2 W (RP2350)**, 3.3 V, USB CDC serial @ 115200 baud. (Confirmed from board photo + firmware id `pico2-motion`; earlier notes said RP2040.)
- 3x **TMC2209** stepper drivers (UART configured, R_SENSE 0.11 Ω):
  - Yaw: step 4 / dir 5, 4x microstep, 75 mA run / 5 mA hold
  - Pitch: step 12 / dir 13, 32x microstep, 500 mA run / 300 mA hold
  - Roll: step 8 / dir 9, 32x microstep, 400 mA run / 100 mA hold
- Absolute angle feedback: 12-bit ADC, pitch pin 26 (zero 90°), roll pin 27 (zero 180°,
  inverted). Yaw is logical/open-loop, tuned by calibration.
- LED: PWM on pin 14, 20 kHz, 12-bit, commanded 0–100%.
- Calibration persisted to LittleFS on Pico flash: `/machine_cal.txt`.
- Motion: two-phase fast->creep (fast ~800–1000 us/step, creep ~1500–2200 us/step,
  switch inside a ~2.5° approach window), EMA-filtered ADC (alpha 0.1), settle tol ~1.5°,
  5 consecutive stable reads to confirm, 20 s move timeout.

### Serial command protocol (firmware v1.3-pico2-motion, device id ICEGIMBAL)
Text commands, newline-terminated, case-insensitive. Replies `OK ...` / `ERR <reason>`.
- Info: `PING`->`PONG`, `ID`, `HELLO [token]`, `STATUS`, `STATUSRAW`, `MOTIONCFG`, `FSINFO`, `ADCRAW`
- Motion: `HOME`, `M <p> <r> <y>`, `P <deg>`, `R <deg>`, `Y <deg>`, `YZERO`, `L <percent>`,
  `TRACE P|R <deg>` (streams per-step telemetry)
- Calibration: `PZEROHERE`, `RZEROHERE`, `CAL PZERO|RZERO|YSPR|YDIR <v>`, `SPD P|R|Y <us>`,
  `CRP P|R <us>`, `APW P|R <deg>`, `SAVE`

## 6. Python software (file-by-file)

Entry points:
- `run_calibration.py` — CLI for optical calibration (modes: all / capture_* / calculate_* /
  build_full; `--reuse` to skip captures). Reads `config/calibration_config.json`.
- `run_scan.py` — CLI batch scan; reads `config/scan_config.json`, connects, runs pipeline.
- `calibrate_machine.py` — machine-first geometry + motion tuning (modes: tune_motion,
  calibrate_geometry, full, verify, tune_only). Outputs `machine_calibration_summary.json`.
- `GUI_OM.py` — Tkinter acquisition GUI (live preview, pose ranges, progress). Catppuccin theme.
- `GUI_Process.py` — Tkinter post-processing GUI (no hardware needed).
- `fix_usb_serial.py` — Windows USB-serial stability (run as admin).

src/ modules:
- `IceGimbal.py` — serial client + dataclasses (GimbalStatus, GimbalRawStatus, MotionConfig,
  TraceResult...). connect/handshake/move/trace/set_calibration_value/get_settings.
- `ImageTools.py` — camera open/capture/flush, settings freeze, disk (ring) detection via
  colour blob + ellipse fit, undistort + homography warp + rectify + mask pipeline, WebP save.
- `CalibrationTools.py` — checkerboard detection (findChessboardCornersSB), intrinsics,
  homography table, boundary detection, serpentine pose generation, machine-first zeroing
  (2-D board-symmetry, no solvePnP), yaw-scale calibration, motion-trace tuning.
- `ScanPipeline.py` — capture loop over serpentine poses, metadata CSV, optional per-frame
  post-processing (undistort/homography/boundary), writes raw/ processed/ debug/.

Dependencies (`requirements.txt`): numpy, opencv-python, pyserial (+ stdlib tkinter, PIL optional).

## 7. Calibration pipeline

Five stages (thesis Appendix B), producing `.npz`:
1. **Camera intrinsics** — 9x9 checkerboard, 6 mm squares, over a yaw/pitch/roll grid;
   OpenCV calibrateCamera. Reported RMS reprojection error 0.458 px (mean 0.048 px).
2. **Boundary** — 100 mm ABS ring, colour-blob detection -> centre + radius (`boundary.npz`).
3. **Homography** — dense 2° checkerboard grid over ±44° pitch/roll (up to 45x45) ->
   pose-indexed homography table (`homography.npz`).
4. **Machine zeroing** — sweep pitch/roll, maximise board symmetry -> PZERO, RZERO; yaw
   scale by commanding ±15/30/45° and fitting true YSPR.
5. **Full-system build** — merge into `full_system_calibration.npz` loaded at scan start.

Config highlights (`calibration_config.json`): camera_index 2, 1280x720@30, focus 255,
board 9x9 @ 6 mm, intrinsics yaw [-60,0,60] pitch [-44,-20,0,20,44] roll [-44,0,44],
light 100%, settle 0.8 s; boundary disk 100 mm yellow_blob_rectified_global_crop;
homography dense 45x45; yaw nominal 106440 steps/rev.

Scan config (`scan_config.json`): light 15%, settle 0.2 s, rectified_size 1400,
manual focus 440 / exposure -6 / gain 0, WebP output, raw/processed/debug dirs.

## 8. Image-processing workflow (thesis, per specimen)

1. Load rectified RGB stack + circular mask; undistort (intrinsics) and homography-warp
   each pose into a common specimen-plane frame; mask outside the ring.
2. Light Gaussian denoise / angular stacking for a sharp segmentation reference.
3. Per-pixel temporal feature vector across the N-image stack (HSV + first differences),
   normalised to unit variance.
4. k-means temporal clustering (k ~ 12–30) -> grain segmentation; clean up by min-area,
   morphological close, merge similar neighbours, smooth boundaries.
5. Per grain: extinction azimuth g_i = argmin_k intensity.
6. Specimen metrics: theta_opt (doubled-angle circular mean), lambda_1/lambda_2, grain
   count, ECD grain sizes.
7. Register to the ultrasonic frame using a physical sidewall index mark.

## 9. Results / validation (thesis Ch5, specimens B001–B005)

| Specimen | theta_opt | grains | lambda1-lambda2 | best az. error |
|----------|-----------|--------|-----------------|----------------|
| B001 | 44.5° | 158 | 0.651 | 19.1° |
| B002 | 51.9° | 132 | 0.598 | 8.8° |
| B003 | 51.9° | 154 | 0.688 | 16.0° |
| B004 | 36.1° | 151 | 0.574 | 13.8° |
| B005 | 39.0° | 121 | 0.670 | 4.3° |

- Ultrasonic-vs-optical azimuth agreement improved with longer pulser width (lower
  effective frequency): mean |dtheta| 27.4° @ 0.2 us -> 19.4° @ 0.4 us -> 13.4° @ 0.5 us.
- Spec-derived optical angular uncertainty ~ ±3.0° (k=2): grid sampling 2.5°/sqrt(3) ~ 1.44°
  combined with settle 0.7°/sqrt(3) ~ 0.40°.
- Thin sections ~2.0 ± 0.5 mm, no glass substrate, no polishing; measured at -10 ± 2.5 °C.

## 10. Thesis figures to reuse (paths under Documents\GitHub\PhD-Thesis-Jerome-Graves\)

- `chapters/ch04/figures/fabric_analyser.pdf` — instrument render/photo
- `chapters/ch04/figures/Image-processing workflow for optical fabric extraction.pdf`
- `chapters/ch04/figures/Thin-section registration and coordinate transfer.pdf`
- `chapters/ch04/figures/flatrot_B003_45deg.png` — raw crossed-polariser frame at 45°
- `chapters/ch04/figures/B003-ID_grainMap.pdf` — final grain map + azimuth/eigenvalues
- `appendices/B Method/figures/optical_machine_basic.pdf` — annotated CAD render
- `appendices/B Method/figures/cal_*` and `scan_*` — calibration/scan illustrations
- `chapters/ch05/figures/reflection/*` — grain maps, histograms, velocity fits, error summary

Also: `Desktop\Fabric Analyser PCB.pdf` (schematic/PCB export), the Cold Regions Science
& Technology paper and the ultrasonics journal/conference material for citing the method.

## 11. Gaps — to fetch from cloud / add before publishing

- Mechanical CAD (gimbal frame, mounts, light box) — STEP/STL, cloud only.
- Hardware: copy the KiCad PCB + AS5600 daughter board + CNC DXF from v1 folder; export a
  schematic PDF and a BOM with part numbers.
- Confirm whether v2 has PCB/mechanical revisions beyond v1 (v2 folder only had firmware+python).
- Firmware: TMC2209 UART pins aren't in the .ino excerpt; confirm the Serial1 pin mapping.
- README, LICENSE, and `.gitignore` (exclude calibration/raw, calibration/out, scans/,
  __pycache__, *.pyc, gui_settings.json, large WebP stacks).
- Optional: a small example scan + expected grain-map output for reproducibility.
- IP check: this is LSBU PhD work — confirm no embargo before making the repo public.
```
