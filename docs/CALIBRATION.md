# Calibration and scanning procedure

The instrument is calibrated in **five stages** before use with a new specimen holder or
after any mechanical adjustment. The stages are implemented in `calibrate_machine.py`
(stage 4) and `run_calibration.py` (stages 1-3 and 5), with the computation in
`src/CalibrationTools.py`. Together they establish the camera intrinsic model, the
image-to-world scale, the specimen location, and the mechanical axis zeros.

![Annotated CAD render of the instrument](figures/machine_annotated.png)
*Principal components: aluminium extrusion frame, LED light box (below), three-axis gimbal
(yaw, pitch, roll), and the downward-looking camera aperture (top).*

Targets used:
- **9x9 checkerboard**, 6 mm squares, seated in the 100 mm ABS registration ring (stages 1, 3, 4).
- **The 100 mm ABS ring itself** (stage 2), for boundary detection.

## Stage 1 - Camera intrinsics
`run_calibration.py --mode capture_intrinsics` then `--mode calculate_intrinsics`

The checkerboard is imaged across a grid of poses so it occupies different positions and
orientations in the field of view: yaw {-60, 0, +60}, pitch {-44, -20, 0, +20, +44}, roll
{-44, 0, +44} degrees, at 100% LED intensity with a 0.8 s settle. Corner detection uses the
OpenCV symmetric-binary (SB) detector; frames with failed detections or visible blur are
rejected. The system used in the thesis achieved **RMS reprojection error 0.458 px**
(mean 0.048 px). Outputs are the camera matrix (fx, fy, cx, cy) and radial/tangential
distortion coefficients, stored as `intrinsics.npz`.

| Raw checkerboard capture (level pose) | Detected corners at extreme pose (+44, +44) |
| --- | --- |
| ![Raw checkerboard image](figures/cal_intrinsics_raw.jpg) | ![Detected checkerboard corners](figures/calibration_checkerboard.jpg) |

## Stage 2 - Boundary calibration
`run_calibration.py --mode capture_boundary` then `--mode calculate_boundary`

The checkerboard is replaced by the actual 100 mm ABS ring, imaged at pitch/roll {-20, 0, +20}
degrees at yaw 0 (9 images). The bright ring boundary is detected in the undistorted images by
colour-blob detection (`yellow_blob_rectified_global_crop`): the ring centre (u0, v0) and
radius r0 in pixels are fitted and stored as `boundary.npz`. These locate the specimen within
every subsequent image and define the registration coordinate system.

![Boundary calibration image](figures/cal_boundary.jpg)
*Illuminated 100 mm registration ring; the circular boundary is fitted in image coordinates.*

## Stage 3 - Homography
`run_calibration.py --mode calculate_homography`

A dense homography is computed by imaging the checkerboard at every 2 degree pitch and roll
step from -44 to +44 degrees at yaw 0 (45x45 = 2025 images). At each pose the detected
checkerboard gives a direct pixel-to-world mapping in the specimen plane. The per-pose
homography grid is stored as `homography.npz` and converts detected pixel features to physical
positions for all analysis passes.

## Stage 4 - Machine zeroing
`calibrate_machine.py --mode calibrate_geometry` (or `--mode full`)

The pitch and roll mechanical zeros (`PZERO`, `RZERO`) are found by sweeping each axis over
+/-12 degrees in 2 degree steps while imaging the checkerboard. At each step the board symmetry
is scored with a 2-D checkerboard-symmetry criterion that does not need the full camera model;
the zero is the angle that maximises symmetry (settle tolerance 0.7 degrees). The yaw
steps-per-revolution (`YSPR` ~ 106,440 microsteps/rev) is calibrated separately by commanding
the axis to +/-15, +/-30, +/-45 degrees and fitting the true scale from the measured poses.

![Pitch-axis zeroing sweep](figures/cal_pitch_sweep.jpg)
*Checkerboard imaged at pitch = -12 degrees during the zero search. The overlay reports the
detected board size (9x9) and a sharpness metric; the zero is the pitch that maximises symmetry.*

## Stage 5 - Full-system build
`run_calibration.py --mode build_full`

The intrinsics, boundary, and homography outputs are merged into a single
`full_system_calibration.npz`, loaded once at the start of every scan so post-processing can
apply geometric correction, boundary registration, and coordinate mapping in one consistent step.

---

## Scan pipeline

`run_scan.py` (or the `GUI_OM.py` interface) runs the scan in two phases:

1. **Capture** - the gimbal traverses all (yaw, pitch, roll) grid points in serpentine order to
   minimise travel. At each point 20 frames are flushed, then one lossless WebP is saved.
   Previously captured positions are skipped, so interrupted scans resume automatically.
2. **Process** - each raw frame is undistorted (stage 1), warped into the common
   1400x1400 px specimen-plane frame via the per-pose homography (stage 3), and masked to the
   ring boundary (stage 2). A processed image and a debug overlay (detected boundary + centre)
   are written per frame.

The example below is a tilted pose (yaw 0, pitch -44, roll 0): the ring appears elliptical in
the raw capture, is rectified and boundary-detected in the debug view, then masked to the
specimen only.

| Raw capture | Debug overlay (rectified + boundary) | Processed output |
| --- | --- | --- |
| ![Raw capture at tilted pose](figures/scan_raw.jpg) | ![Debug overlay with detected boundary](figures/scan_debug.jpg) | ![Boundary-masked processed output](figures/scan_proc.jpg) |

Output files per specimen are organised into `raw/`, `processed/`, and `debug/`, named
`yaw{YYY}_pitch{+/-PP}_roll{+/-RR}_{raw|proc|debug}.webp`.

## Measurement resolution (specification-derived)

These are specification-derived limits, not an independently measured uncertainty budget.

- **Angular sampling:** 5 degree grid on all axes; the raw extinction minimum is located within
  +/-2.5 degrees of the true minimum (local fitting around the minimum reduces this).
- **Pitch/roll positioning:** settle tolerance 0.7 degrees; magnetic encoder ~0.1 degrees;
  motor full-step at the specimen 0.6 degrees (3:1 reduction).
- **Yaw positioning:** motor full-step at the specimen 0.12 degrees (15:1 reduction); resolution
  set by the calibrated `YSPR`.
- **Image geometric accuracy:** RMS reprojection error 0.458 px (mean 0.048 px), the primary
  bound on the homography-corrected stack.
- **Combined estimate:** grid sampling u = 2.5/sqrt(3) ~ 1.44 deg combined with pitch/roll settle
  u = 0.7/sqrt(3) ~ 0.40 deg gives uc ~ 1.49 deg; expanded uncertainty (k = 2) U ~ +/-3.0 deg on
  the extinction-angle minimum.
