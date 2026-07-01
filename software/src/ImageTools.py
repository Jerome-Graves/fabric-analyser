"""Camera I/O and per-frame geometry for the fabric-analyser optical instrument.

This module sits one level below ``ScanPipeline`` in the software stack and is
also consumed by ``CalibrationTools``. It owns everything to do with getting a
repeatable image off the camera and turning that raw frame into a rectified,
masked view of the circular specimen ring.

Responsibilities grouped roughly by section below:

* Calibration data containers -- :class:`CameraConfig`, :class:`FrozenCameraSettings`,
  :class:`DiskDetectionResult`, :class:`ProcessResult`, and :class:`SystemCalibration`
  (the persisted calibration bundle: intrinsics, per-pose homography table,
  boundary-ellipse table and global crop model).
* Camera I/O -- :func:`open_camera`, :func:`stabilise_camera_settings`,
  :func:`capture_single_frame`, :func:`flush_frames`. These open the device,
  auto-settle then *freeze* exposure/gain/focus/white-balance so successive
  captures are photometrically comparable, and pull single frames on demand.
* Specimen-ring detection -- :func:`detect_disk_simple` and
  :func:`refine_disk_using_rim` locate the circular specimen boundary as an
  ellipse (it appears elliptical when the sample is tilted under the camera).
* Geometry / pipeline -- undistort -> homography -> rectify -> mask. The
  top-level entry points are :func:`process_frame_with_pipeline` (operate on an
  already-captured frame) and :func:`process_pose_image` (capture then process).

Coordinate / angle conventions used throughout:

* Images are OpenCV BGR ``np.ndarray`` with shape ``(h, w, 3)``; pixel access is
  ``img[y, x]`` (row, column).
* Ellipse angles are the major-axis orientation in degrees, periodic modulo 180
  (a bare ellipse fit cannot distinguish an axis from its 180-degree reverse);
  the known gimbal pose is used to resolve that ambiguity when a *directed*
  angle is needed.
* Gimbal pose is described by (yaw, pitch, roll) in degrees.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np


# ======================================================================
# Calibration / result data containers
# ======================================================================


@dataclass
class CameraConfig:
    """Static configuration for opening and settling the camera.

    Bundles the requested capture format (index/resolution/fps), the initial
    focus and white-balance targets, and the various warm-up / settle / flush
    durations used by :func:`open_camera` and :func:`stabilise_camera_settings`
    to let the sensor stabilise before its settings are frozen. The optional
    ``manual_*_override`` fields force a specific exposure/gain/focus instead of
    accepting the camera's auto-settled value.
    """

    camera_index: int = 1
    width: int = 1280
    height: int = 720
    fps: int = 30
    focus: float = 255.0
    auto_wb_off: bool = False
    wb_temperature: float = 4500.0
    backend: Optional[int] = cv2.CAP_DSHOW
    warmup_seconds: float = 1.0
    settle_seconds: float = 0.2
    exposure_lock_settle_seconds: float = 1.5
    exposure_lock_flush_frames: int = 60
    post_lock_flush_frames: int = 30
    auto_settle_seconds: float = 2.0
    auto_settle_flush_frames: int = 60
    use_autofocus_for_settle: bool = True
    manual_focus_override: Optional[float] = None
    manual_exposure_override: Optional[float] = None
    manual_gain_override: Optional[float] = None


@dataclass
class FrozenCameraSettings:
    """Snapshot of the camera settings after auto-settle, once they are locked.

    Returned by :func:`stabilise_camera_settings`. The ``*_readback`` fields are
    the auto-mode flags read back from the driver (e.g. auto-exposure/focus/WB
    on or off) so callers can verify the manual locks actually took effect.
    """

    exposure: Optional[float]
    gain: Optional[float]
    focus: Optional[float]
    wb_temperature: Optional[float]
    autoexposure_readback: Optional[float]
    autofocus_readback: Optional[float]
    autowb_readback: Optional[float]


@dataclass
class DiskDetectionResult:
    """A detected specimen-ring boundary, described as a filled ellipse.

    ``center_xy`` and ``radius_px`` give the coarse circular description while
    ``ellipse_axes_px`` (major, minor diameters) and ``ellipse_angle_deg``
    (major-axis orientation, modulo 180) give the full ellipse. ``contour`` is
    the boundary polygon, ``mask`` is a filled uint8 mask of the interior, and
    ``score`` is a detector-specific confidence/quality value.
    """

    center_xy: Tuple[float, float]
    radius_px: float
    contour: np.ndarray
    mask: np.ndarray
    score: float
    ellipse_found: bool = False
    ellipse_axes_px: Tuple[float, float] = (0.0, 0.0)
    ellipse_angle_deg: float = 0.0


@dataclass
class ProcessResult:
    """Output of the per-frame pipeline (:func:`process_frame_with_pipeline`).

    Carries the untouched ``raw_frame``, a ``debug_overlay`` annotated with the
    detected disk, and (when detection succeeds) the ``rectified_frame`` and
    ``masked_frame`` plus the :class:`DiskDetectionResult`. ``disk_found`` and
    ``error_message`` report whether processing succeeded and why not.
    """

    raw_frame: np.ndarray
    debug_overlay: np.ndarray
    rectified_frame: Optional[np.ndarray]
    masked_frame: Optional[np.ndarray]
    disk_result: Optional[DiskDetectionResult]
    disk_found: bool
    error_message: str = ""


class SystemCalibration:
    """Persisted calibration bundle for the instrument, loaded from a ``.npz`` file.

    Holds the pieces needed to turn a raw frame at a known gimbal pose into a
    rectified, centred view of the specimen ring:

    * camera intrinsics (``camera_matrix``, ``dist_coeffs``, ``image_size``) for
      lens undistortion;
    * ``homography_pose_table`` -- per-(pitch, roll) perspective transforms that
      flatten the tilted sample plane. On construction this is turned into a
      bilinear grid interpolator when the calibration poses form a regular grid,
      otherwise a degree-3 polynomial model, so any pose can be queried even if
      it was not calibrated exactly;
    * ``boundary_pose_table`` -- per-pose boundary-ellipse parameters;
    * ``global_crop_model`` -- how to centre and circularly crop the rectified
      frame;
    * assorted angle conventions (``yaw_sign``, ``camera_mount_offset_deg``,
      ``axis_rotation_mode``, ``ellipse_reference_angle_deg``).

    Use :meth:`load` / :meth:`save` for disk round-trips.
    """

    def __init__(
        self,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None,
        yaw_sign: float = -1.0,
        camera_mount_offset_deg: float = 0.0,
        axis_rotation_mode: str = "cw90",
        ellipse_reference_angle_deg: float = 0.0,
        homography_pose_table: Optional[list[dict[str, Any]]] = None,
        boundary_pose_table: Optional[list[dict[str, float]]] = None,
        global_crop_model: Optional[dict[str, Any]] = None,
    ) -> None:
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.image_size = image_size
        self.yaw_sign = yaw_sign
        self.camera_mount_offset_deg = camera_mount_offset_deg
        self.axis_rotation_mode = axis_rotation_mode
        self.ellipse_reference_angle_deg = ellipse_reference_angle_deg
        self.homography_pose_table = list(homography_pose_table or [])
        self.boundary_pose_table = list(boundary_pose_table or [])
        self.global_crop_model = dict(global_crop_model or {})
        self._new_camera_matrix: Optional[np.ndarray] = None
        self._roi: Optional[Tuple[int, int, int, int]] = None
        self._parametric_homography_model: Optional[dict] = None
        self._grid_homography_model: Optional[dict] = None
        if self.homography_pose_table:
            self._build_grid_interpolator()
            if self._grid_homography_model is None and self.camera_matrix is not None:
                self._fit_parametric_homography_model()

    @classmethod
    def load(cls, path: str | Path) -> "SystemCalibration":
        """Load a calibration bundle from a ``.npz`` file written by :meth:`save`.

        Tables (homography/boundary/global-crop) are stored as JSON strings
        under ``*_json`` keys; legacy object-array keys are also accepted as a
        fallback. Missing/empty entries decode to ``None`` or empty containers.
        """
        data = np.load(str(path), allow_pickle=True)
        width = int(data["image_width"]) if "image_width" in data and int(data["image_width"]) >= 0 else None
        height = int(data["image_height"]) if "image_height" in data and int(data["image_height"]) >= 0 else None

        homography_pose_table: list[dict[str, Any]] = []
        if "homography_pose_table_json" in data:
            raw = data["homography_pose_table_json"]
            if isinstance(raw, np.ndarray):
                raw = raw.item() if raw.shape == () else raw.tolist()
            homography_pose_table = json.loads(raw) if raw else []
        elif "homography_pose_table" in data:
            raw = data["homography_pose_table"]
            if isinstance(raw, np.ndarray):
                raw = raw.tolist()
            homography_pose_table = list(raw or [])

        boundary_pose_table: list[dict[str, float]] = []
        if "boundary_pose_table_json" in data:
            raw = data["boundary_pose_table_json"]
            if isinstance(raw, np.ndarray):
                raw = raw.item() if raw.shape == () else raw.tolist()
            boundary_pose_table = json.loads(raw) if raw else []
        elif "boundary_pose_table" in data:
            raw = data["boundary_pose_table"]
            if isinstance(raw, np.ndarray):
                raw = raw.tolist()
            boundary_pose_table = list(raw or [])

        global_crop_model: dict[str, Any] = {}
        if "global_crop_model_json" in data:
            raw = data["global_crop_model_json"]
            if isinstance(raw, np.ndarray):
                raw = raw.item() if raw.shape == () else raw.tolist()
            global_crop_model = json.loads(raw) if raw else {}
        elif "global_crop_model" in data:
            raw = data["global_crop_model"]
            if isinstance(raw, np.ndarray):
                raw = raw.item() if raw.shape == () else raw.tolist()
            global_crop_model = dict(raw or {})

        return cls(
            camera_matrix=data["camera_matrix"] if "camera_matrix" in data and getattr(data["camera_matrix"], "size", 0) else None,
            dist_coeffs=data["dist_coeffs"] if "dist_coeffs" in data and getattr(data["dist_coeffs"], "size", 0) else None,
            image_size=(width, height) if width is not None and height is not None else None,
            yaw_sign=float(data["yaw_sign"]) if "yaw_sign" in data else -1.0,
            camera_mount_offset_deg=float(data["camera_mount_offset_deg"]) if "camera_mount_offset_deg" in data else 0.0,
            axis_rotation_mode=str(data["axis_rotation_mode"]) if "axis_rotation_mode" in data else "cw90",
            ellipse_reference_angle_deg=float(data["ellipse_reference_angle_deg"]) if "ellipse_reference_angle_deg" in data else 0.0,
            homography_pose_table=homography_pose_table,
            boundary_pose_table=boundary_pose_table,
            global_crop_model=global_crop_model,
        )

    def save(self, path: str | Path, extra: Optional[dict[str, Any]] = None) -> None:
        """Write this calibration to a ``.npz`` file (round-trips with :meth:`load`).

        Tables are serialised to JSON strings; ``extra`` lets callers stash
        additional named arrays/values into the same archive.
        """
        payload = {
            "camera_matrix": self.camera_matrix if self.camera_matrix is not None else np.empty((0, 0)),
            "dist_coeffs": self.dist_coeffs if self.dist_coeffs is not None else np.empty((0,)),
            "image_width": self.image_size[0] if self.image_size else -1,
            "image_height": self.image_size[1] if self.image_size else -1,
            "yaw_sign": float(self.yaw_sign),
            "camera_mount_offset_deg": float(self.camera_mount_offset_deg),
            "axis_rotation_mode": self.axis_rotation_mode,
            "ellipse_reference_angle_deg": float(self.ellipse_reference_angle_deg),
            "homography_pose_table_json": json.dumps(self.homography_pose_table),
            "boundary_pose_table_json": json.dumps(self.boundary_pose_table),
            "global_crop_model_json": json.dumps(self.global_crop_model),
        }
        if extra:
            payload.update(extra)
        np.savez(str(path), **payload)

    # ------------------------------------------------------------------
    # Bilinear grid interpolation of H(pitch, roll)
    # ------------------------------------------------------------------
    def _build_grid_interpolator(self) -> None:
        """Build a bilinear interpolator from the calibration pose table.

        Requires the calibration poses to form a complete regular 2-D grid in
        (pitch, roll).  If that condition holds, every query pose is answered by
        bilinearly blending the four nearest calibrated H matrices — exact at
        calibrated poses and sub-pixel accurate between them.  Falls back to
        the polynomial model if the grid is incomplete or irregular.
        """
        best_by_pr: dict[tuple, dict] = {}
        for row in self.homography_pose_table:
            if row.get("homography") is None:
                continue
            key = (float(row.get("pitch_target_deg", 0.0)),
                   float(row.get("roll_target_deg", 0.0)))
            yaw = abs(float(row.get("yaw_target_deg", 0.0)))
            if key not in best_by_pr or yaw < abs(float(best_by_pr[key].get("yaw_target_deg", 0.0))):
                best_by_pr[key] = row

        pitches_u = sorted({k[0] for k in best_by_pr})
        rolls_u   = sorted({k[1] for k in best_by_pr})

        if len(pitches_u) * len(rolls_u) != len(best_by_pr):
            return  # not a complete grid — fall through to polynomial

        # Check regular spacing (all steps equal within 0.1°)
        p_steps = np.diff(pitches_u)
        r_steps = np.diff(rolls_u)
        if (len(p_steps) and not np.allclose(p_steps, p_steps[0], atol=0.1)) or \
           (len(r_steps) and not np.allclose(r_steps, r_steps[0], atol=0.1)):
            return  # irregular spacing

        ref_out_w = ref_out_h = 0
        np_arr = len(pitches_u)
        nr_arr = len(rolls_u)
        H_grid = np.zeros((np_arr, nr_arr, 9), dtype=np.float64)

        for i, p in enumerate(pitches_u):
            for j, r in enumerate(rolls_u):
                row = best_by_pr.get((p, r))
                if row is None:
                    return  # missing cell — can't interpolate safely
                H = np.array(row["homography"], dtype=np.float64)
                if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
                    return
                H_grid[i, j] = (H / H[2, 2]).flatten()
                w = int(row.get("output_width", 0))
                h_val = int(row.get("output_height", 0))
                if w > 0 and h_val > 0:
                    ref_out_w, ref_out_h = w, h_val

        self._grid_homography_model = {
            "pitches": np.array(pitches_u),
            "rolls":   np.array(rolls_u),
            "H_grid":  H_grid,
            "ref_out_w": ref_out_w,
            "ref_out_h": ref_out_h,
        }
        print(f"[HomographyGrid] Bilinear interpolator built from "
              f"{np_arr}×{nr_arr} grid "
              f"(pitch {pitches_u[0]}°..{pitches_u[-1]}°, "
              f"roll {rolls_u[0]}°..{rolls_u[-1]}°)")

    # Parametric homography model  H(p,r) fitted as degree-3 polynomial
    # ------------------------------------------------------------------
    def _fit_parametric_homography_model(self) -> None:
        """Fit each element of H(p,r) as a degree-3 polynomial in (pitch_rad, roll_rad).

        Outlier rejection uses iterative residual filtering: fit → compute per-entry
        corner reprojection error → remove entries with error > median + 5*MAD →
        refit, until stable.  This correctly handles valid extreme-angle entries whose
        H translation values are legitimately large (thousands of pixels) while still
        discarding failed calibration entries whose H values are physically impossible.
        """
        # Deduplicate: one entry per unique (pitch, roll), prefer closest to yaw=0
        best_by_pr: dict[tuple, dict] = {}
        for row in self.homography_pose_table:
            if row.get("homography") is None:
                continue
            key = (float(row.get("pitch_target_deg", 0.0)),
                   float(row.get("roll_target_deg", 0.0)))
            yaw = abs(float(row.get("yaw_target_deg", 0.0)))
            if key not in best_by_pr or yaw < abs(float(best_by_pr[key].get("yaw_target_deg", 0.0))):
                best_by_pr[key] = row

        pitches_all, rolls_all, H_flat_list = [], [], []
        ref_out_w = ref_out_h = 0
        n_skipped = 0

        for (p, r), row in best_by_pr.items():
            H = np.array(row["homography"], dtype=np.float64)
            if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
                n_skipped += 1
                continue
            H_norm = H / H[2, 2]
            if not np.all(np.isfinite(H_norm)):
                n_skipped += 1
                continue
            H_flat_list.append(H_norm.flatten())
            pitches_all.append(p)
            rolls_all.append(r)
            w = int(row.get("output_width", 0))
            h_val = int(row.get("output_height", 0))
            if w > 0 and h_val > 0:
                ref_out_w, ref_out_h = w, h_val

        n_all = len(H_flat_list)
        print(f"[HomographyFit] {len(self.homography_pose_table)} table entries -> "
              f"{n_all} valid ({n_skipped} degenerate skipped)")

        if n_all < 12:
            print("[HomographyFit] Too few valid entries; skipping fit")
            return

        W = ref_out_w if ref_out_w > 0 else 1280
        Hi = ref_out_h if ref_out_h > 0 else 720
        corners = np.array(
            [[0, W, 0, W], [0, 0, Hi, Hi], [1, 1, 1, 1]], dtype=np.float64
        )

        def _design(pr: np.ndarray, rr: np.ndarray) -> np.ndarray:
            # degree-3 polynomial: 10 basis functions
            return np.column_stack([
                np.ones(len(pr)),
                pr, rr,
                pr * pr, pr * rr, rr * rr,
                pr ** 3, pr ** 2 * rr, pr * rr ** 2, rr ** 3,
            ])

        def _corner_errors(H_true: np.ndarray, H_pred: np.ndarray) -> np.ndarray:
            errs = np.empty(H_true.shape[0])
            for i in range(H_true.shape[0]):
                H_t = H_true[i].reshape(3, 3)
                H_p = H_pred[i].reshape(3, 3)
                h22 = H_p[2, 2]
                if abs(h22) < 1e-9:
                    errs[i] = 1e9
                    continue
                H_p = H_p / h22
                pt = H_t @ corners;  pt = pt[:2] / pt[2]
                pp = H_p @ corners;  pp = pp[:2] / pp[2]
                errs[i] = float(np.max(np.linalg.norm(pt - pp, axis=0)))
            return errs

        H_data = np.array(H_flat_list, dtype=np.float64)
        pr_arr = np.deg2rad(np.array(pitches_all))
        rr_arr = np.deg2rad(np.array(rolls_all))

        # Iterative residual-based outlier rejection (IRLS-style).
        # Stop when fewer than 0.5% of the current set are removed, or after 30 passes.
        n_removed_total = 0
        for iteration in range(30):
            X = _design(pr_arr, rr_arr)
            coeffs, _, _, _ = np.linalg.lstsq(X, H_data, rcond=None)
            errs = _corner_errors(H_data, X @ coeffs)

            med_e = np.median(errs)
            mad_e = np.median(np.abs(errs - med_e)) + 1e-12
            thresh = med_e + 5.0 * mad_e
            thresh = max(thresh, 2.0)

            mask = errs < thresh
            n_removed = int(np.sum(~mask))
            rms_iter = float(np.sqrt(np.mean(errs[mask] ** 2)))
            print(f"[HomographyFit] Iter {iteration + 1}: n={mask.sum()}, "
                  f"median={med_e:.1f}px RMS={rms_iter:.2f}px, "
                  f"removed {n_removed} (thresh={thresh:.1f}px)")

            converged = n_removed <= max(2, int(0.005 * len(errs)))
            n_removed_total += n_removed
            H_data = H_data[mask]
            pr_arr = pr_arr[mask]
            rr_arr = rr_arr[mask]

            if converged:
                break

        n_final = int(H_data.shape[0])
        if n_final < 12:
            print("[HomographyFit] Too few inliers after refinement; skipping fit")
            return

        X_final = _design(pr_arr, rr_arr)
        coeffs_final, _, _, _ = np.linalg.lstsq(X_final, H_data, rcond=None)
        rms_final = float(np.sqrt(np.mean(
            _corner_errors(H_data, X_final @ coeffs_final) ** 2
        )))

        self._parametric_homography_model = {
            "coeffs": coeffs_final.tolist(),
            "ref_out_w": ref_out_w,
            "ref_out_h": ref_out_h,
            "n_poses": n_final,
            "rms_corner_px": rms_final,
            "poly_degree": 3,
        }
        print(f"[HomographyFit] Degree-3 model from {n_final} poses "
              f"(RMS={rms_final:.2f}px, removed {n_removed_total} outliers total)")

    def get_homography_for_pose(
        self,
        pitch_deg: float,
        roll_deg: float,
    ) -> Optional[tuple[np.ndarray, int, int]]:
        """Return (H, out_w, out_h) for (pitch, roll).

        Tries exact table lookup first; falls back to the parametric model
        so every gimbal pose can be processed without needing a calibration image
        at that exact angle.
        """
        # 1. Exact match
        for row in self.homography_pose_table:
            if (float(row.get("pitch_target_deg", 0.0)) == float(pitch_deg)
                    and float(row.get("roll_target_deg", 0.0)) == float(roll_deg)
                    and row.get("homography") is not None):
                H = np.array(row["homography"], dtype=np.float32)
                out_w = int(row.get("output_width", 0))
                out_h = int(row.get("output_height", 0))
                return H, out_w, out_h

        # 2. Bilinear grid interpolation
        gm = self._grid_homography_model
        if gm is not None:
            pitches = gm["pitches"]
            rolls   = gm["rolls"]
            H_grid  = gm["H_grid"]
            p = float(pitch_deg)
            r = float(roll_deg)
            # Clamp to grid extent
            p = float(np.clip(p, pitches[0], pitches[-1]))
            r = float(np.clip(r, rolls[0],   rolls[-1]))
            pi = int(np.searchsorted(pitches, p, side="right")) - 1
            ri = int(np.searchsorted(rolls,   r, side="right")) - 1
            pi = int(np.clip(pi, 0, len(pitches) - 2))
            ri = int(np.clip(ri, 0, len(rolls)   - 2))
            tp = (p - pitches[pi]) / (pitches[pi + 1] - pitches[pi])
            tr = (r - rolls[ri])   / (rolls[ri + 1]   - rolls[ri])
            H_flat = (  (1 - tp) * (1 - tr) * H_grid[pi,     ri    ]
                      + tp       * (1 - tr) * H_grid[pi + 1, ri    ]
                      + (1 - tp) * tr       * H_grid[pi,     ri + 1]
                      + tp       * tr       * H_grid[pi + 1, ri + 1])
            H = H_flat.reshape(3, 3).astype(np.float32)
            H = H / H[2, 2]
            return H, int(gm["ref_out_w"]), int(gm["ref_out_h"])

        # 3. Parametric polynomial fallback
        model = self._parametric_homography_model
        if model is None:
            return None

        pr = np.deg2rad(float(pitch_deg))
        rr = np.deg2rad(float(roll_deg))
        if model.get("poly_degree", 2) == 3:
            x = np.array([1.0, pr, rr,
                          pr*pr, pr*rr, rr*rr,
                          pr**3, pr**2*rr, pr*rr**2, rr**3])
        else:
            x = np.array([1.0, pr, rr, pr * pr, pr * rr, rr * rr])
        coeffs = np.array(model["coeffs"])   # (10, 9) or (6, 9)
        h_flat = coeffs.T @ x               # (9,)
        H = h_flat.reshape(3, 3)
        H = (H / H[2, 2]).astype(np.float32)
        out_w = int(model["ref_out_w"])
        out_h = int(model["ref_out_h"])
        return H, out_w, out_h

    def lookup_boundary_ellipse(self, yaw_deg: float, pitch_deg: float, roll_deg: float) -> Optional[dict[str, float]]:
        """Return the boundary-ellipse table row nearest the given pose.

        Nearest is by squared Euclidean distance in (yaw, pitch, roll) degrees;
        returns ``None`` if the boundary table is empty.
        """
        if not self.boundary_pose_table:
            return None
        best = None
        best_err = None
        for row in self.boundary_pose_table:
            err = (float(row.get("yaw_target_deg", 0.0)) - float(yaw_deg)) ** 2
            err += (float(row.get("pitch_target_deg", 0.0)) - float(pitch_deg)) ** 2
            err += (float(row.get("roll_target_deg", 0.0)) - float(roll_deg)) ** 2
            if best_err is None or err < best_err:
                best = row
                best_err = err
        return best


    def lookup_homography_pose(self, yaw_deg: float, pitch_deg: float, roll_deg: float) -> Optional[dict[str, Any]]:
        """Return a copy of the homography table row nearest the given pose.

        Nearest is by squared Euclidean distance in (yaw, pitch, roll) degrees;
        returns ``None`` if the homography table is empty.
        """
        if not self.homography_pose_table:
            return None
        best = None
        best_err = None
        for row in self.homography_pose_table:
            err = (float(row.get("yaw_target_deg", 0.0)) - float(yaw_deg)) ** 2
            err += (float(row.get("pitch_target_deg", 0.0)) - float(pitch_deg)) ** 2
            err += (float(row.get("roll_target_deg", 0.0)) - float(roll_deg)) ** 2
            if best_err is None or err < best_err:
                best = row
                best_err = err
        return dict(best) if best is not None else None

    def _pose_key_distance(self, row: dict[str, Any], yaw_deg: float, pitch_deg: float, roll_deg: float) -> float:
        # L1 (Manhattan) distance in degrees between a table row's target pose
        # and the query pose; used to rank neighbours for interpolation.
        return float(
            abs(float(row.get("yaw_target_deg", 0.0)) - yaw_deg)
            + abs(float(row.get("pitch_target_deg", 0.0)) - pitch_deg)
            + abs(float(row.get("roll_target_deg", 0.0)) - roll_deg)
        )

    def lookup_boundary_pose(self, yaw_deg: float, pitch_deg: float, roll_deg: float) -> Optional[dict[str, float]]:
        """Return boundary-ellipse parameters for a pose, interpolating if needed.

        An exact (yaw, pitch, roll) match is returned verbatim (tagged
        ``lookup_source="table_exact"``). Otherwise the up-to-4 nearest rows
        (preferring rows at the same yaw) are blended with inverse-distance
        weights: scalar fields are averaged, and the ellipse angle is averaged
        on the doubled angle (to respect its 180-degree periodicity) then halved
        back. The blended result is tagged ``"table_interpolated"``.
        """
        if not self.boundary_pose_table:
            return None

        rows = [dict(r) for r in self.boundary_pose_table]
        # Prefer an exact pose match; fall back to inverse-distance interpolation.
        exact = [r for r in rows if float(r.get("yaw_target_deg", 0.0)) == yaw_deg and float(r.get("pitch_target_deg", 0.0)) == pitch_deg and float(r.get("roll_target_deg", 0.0)) == roll_deg]
        if exact:
            out = dict(exact[0])
            out["lookup_source"] = "table_exact"
            return out

        same_yaw = [r for r in rows if float(r.get("yaw_target_deg", 0.0)) == yaw_deg]
        candidates = same_yaw if same_yaw else rows
        if not candidates:
            return None

        candidates = sorted(candidates, key=lambda r: self._pose_key_distance(r, yaw_deg, pitch_deg, roll_deg))
        neighbours = candidates[: min(4, len(candidates))]
        dists = [max(1e-6, self._pose_key_distance(r, yaw_deg, pitch_deg, roll_deg)) for r in neighbours]
        weights = [1.0 / d for d in dists]
        wsum = sum(weights)
        weights = [w / wsum for w in weights]

        angle_sin = 0.0
        angle_cos = 0.0
        out: dict[str, float] = {
            "yaw_target_deg": float(yaw_deg),
            "pitch_target_deg": float(pitch_deg),
            "roll_target_deg": float(roll_deg),
        }
        for key in ["center_x_px", "center_y_px", "major_diam_px", "minor_diam_px", "circle_radius_mm"]:
            vals = [float(r.get(key, 0.0)) for r in neighbours]
            out[key] = float(sum(w * v for w, v in zip(weights, vals)))
        # Average the ellipse angle on the doubled angle: an axis at theta and at
        # theta+180 are equivalent, so doubling maps both to the same direction
        # before the circular mean, then we halve back into 0..180.
        for w, r in zip(weights, neighbours):
            ang = np.deg2rad(float(r.get("ellipse_angle_deg", 0.0)) * 2.0)
            angle_sin += w * np.sin(ang)
            angle_cos += w * np.cos(ang)
        out["ellipse_angle_deg"] = float((0.5 * np.rad2deg(np.arctan2(angle_sin, angle_cos))) % 180.0)
        out["lookup_source"] = "table_interpolated"
        return out

    def get_global_crop_model(self) -> Optional[dict[str, Any]]:
        """Return a copy of the global crop model, or ``None`` if unset."""
        if not self.global_crop_model:
            return None
        return dict(self.global_crop_model)
    '''
    def undistort(self, image_bgr: np.ndarray, crop: bool = False) -> np.ndarray:
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image_bgr

        h, w = image_bgr.shape[:2]
        if self._new_camera_matrix is None or self._roi is None:
            self._new_camera_matrix, self._roi = cv2.getOptimalNewCameraMatrix(
                self.camera_matrix,
                self.dist_coeffs,
                (w, h),
                1.0,
                (w, h),
            )

        undistorted = cv2.undistort(
            image_bgr,
            self.camera_matrix,
            self.dist_coeffs,
            None,
            self._new_camera_matrix,
        )

        if crop and self._roi is not None:
            x, y, cw, ch = self._roi
            undistorted = undistorted[y:y + ch, x:x + cw]

        return undistorted
    '''

    def undistort(self, image_bgr: np.ndarray, crop: bool = False) -> np.ndarray:
        """Remove lens distortion using the calibrated intrinsics.

        Returns a copy unchanged if no intrinsics are loaded. Reuses the original
        camera matrix as the output matrix (no re-scaling/cropping); the ``crop``
        argument is accepted for API compatibility but not used here.
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image_bgr.copy()

        undistorted = cv2.undistort(
            image_bgr,
            self.camera_matrix,
            self.dist_coeffs,
            None,
            self.camera_matrix,
        )

        return undistorted

# ======================================================================
# Camera I/O: open, settle/freeze, capture
# ======================================================================


def ensure_dir(path: Path) -> None:
    """Create ``path`` (and any missing parents) if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_webp(path: Path, image_bgr: np.ndarray, quality: int = 100) -> None:
    """Write a BGR image to ``path`` as WebP, creating the parent directory.

    Raises ``RuntimeError`` if OpenCV fails to encode/write the file.
    """
    path = Path(path)
    ensure_dir(path.parent)
    ok = cv2.imwrite(str(path), image_bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to save image: {path}")


def flush_frames(cap: cv2.VideoCapture, n: int) -> None:
    """Read and discard ``n`` frames to drain the driver's buffered pipeline.

    Used after changing camera settings so subsequent captures reflect the new
    state rather than stale buffered frames.
    """
    for _ in range(max(0, int(n))):
        cap.read()


def open_camera(cfg: CameraConfig) -> cv2.VideoCapture:
    """Open the camera described by ``cfg`` and configure its capture format.

    Tries the configured backend first, then falls back through DSHOW/MSMF/ANY,
    verifying each candidate can actually grab frames (some backends report
    opened but never stream). Once open, sets resolution/fps/FOURCC and the
    initial focus/white-balance, warms up and flushes. Returns the live
    ``cv2.VideoCapture``; raises ``RuntimeError`` if no backend works.
    """
    print(f"Opening camera index {cfg.camera_index}...")

    backend_candidates = []
    if cfg.backend is not None:
        backend_candidates.append(cfg.backend)
    for b in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
        if b not in backend_candidates:
            backend_candidates.append(b)

    cap = None
    opened_backend = None

    for backend in backend_candidates:
        trial = None
        try:
            print(f"  Trying backend: {backend}")
            trial = cv2.VideoCapture(cfg.camera_index, backend)
            if not trial.isOpened():
                trial.release()
                continue
            # Verify the camera can actually stream — some backends (MSMF) report
            # isOpened()=True but fail to produce any frames.
            grab_ok = False
            for _attempt in range(15):
                if trial.grab():
                    grab_ok = True
                    break
                time.sleep(0.2)
            if grab_ok:
                cap = trial
                opened_backend = backend
                break
            print(f"  Backend {backend} opened but could not grab frames — skipping.")
            trial.release()
            time.sleep(1.0)
        except Exception:
            if trial is not None:
                try:
                    trial.release()
                except Exception:
                    pass
            time.sleep(0.5)

    if cap is None or not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {cfg.camera_index} with any backend "
            f"(tried {backend_candidates})"
        )

    print(f"  Opened camera with backend: {opened_backend}")
    # Set resolution before FOURCC — setting FOURCC first resets some cameras to
    # their MJPG default (typically 640×480), after which the resolution set is ignored.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FOCUS, cfg.focus)
    except Exception:
        pass

    if cfg.auto_wb_off:
        try:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        except Exception:
            pass
        try:
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, cfg.wb_temperature)
        except Exception:
            pass
    else:
        try:
            cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        except Exception:
            pass

    # MSMF backend only reports resolution after the first frame is read.
    # Grab one frame to prime the pipeline before checking actual dimensions.
    cap.grab()

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"  Camera resolution: {actual_w}×{actual_h} @ {actual_fps:.0f} fps "
          f"(requested {cfg.width}×{cfg.height})")
    if actual_w != cfg.width or actual_h != cfg.height:
        print(f"  [WARN] Camera did not accept requested resolution — "
              f"images will be {actual_w}×{actual_h}")

    time.sleep(cfg.warmup_seconds)
    flush_frames(cap, 40)
    return cap


def _safe_get(cap: cv2.VideoCapture, prop: int) -> Optional[float]:
    """Read a ``cv2.CAP_PROP_*`` property, returning ``None`` on any failure."""
    try:
        v = cap.get(prop)
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def stabilise_camera_settings(
    cap: cv2.VideoCapture,
    cfg: CameraConfig,
) -> FrozenCameraSettings:
    """Let the camera auto-adjust, then lock its settings for repeatable capture.

    Runs auto-exposure/white-balance (and optionally autofocus) for a settle
    period, reads back the values the camera converged on, then switches those
    controls to manual and writes the settled (or ``cfg.manual_*_override``)
    values back so they stay fixed across every subsequent capture. Returns the
    frozen values as :class:`FrozenCameraSettings`. Every driver ``set`` is
    wrapped in try/except because not all backends expose all properties.
    """
    print("Starting camera auto-settle...")

    # 0.75 is the V4L2/DSHOW magic value for "auto exposure ON"; 0.25 (below)
    # means "manual/auto OFF". These are driver conventions, not fractions.
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    except Exception:
        pass

    try:
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
    except Exception:
        pass

    if cfg.use_autofocus_for_settle:
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        except Exception:
            pass
    else:
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        except Exception:
            pass
        if cfg.manual_focus_override is not None:
            try:
                cap.set(cv2.CAP_PROP_FOCUS, float(cfg.manual_focus_override))
            except Exception:
                pass

    # Wait for the auto algorithms to converge, then flush stale buffered frames
    # so the read-back below reflects the settled state.
    time.sleep(cfg.auto_settle_seconds)
    flush_frames(cap, cfg.auto_settle_flush_frames)

    # Read back what the camera converged on so we can pin these values manually.
    exposure = _safe_get(cap, cv2.CAP_PROP_EXPOSURE)
    gain = _safe_get(cap, cv2.CAP_PROP_GAIN)
    focus = _safe_get(cap, cv2.CAP_PROP_FOCUS)
    wb_temperature = _safe_get(cap, cv2.CAP_PROP_WB_TEMPERATURE)

    print(f"  Settled exposure: {exposure}")
    print(f"  Settled gain: {gain}")
    print(f"  Settled focus: {focus}")
    print(f"  Settled WB temp: {wb_temperature}")

    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    except Exception:
        pass

    exposure_to_set = float(cfg.manual_exposure_override) if cfg.manual_exposure_override is not None else exposure
    if exposure_to_set is not None:
        try:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure_to_set))
        except Exception:
            pass

    try:
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    except Exception:
        pass
    if wb_temperature is not None:
        try:
            cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb_temperature)
        except Exception:
            pass

    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    except Exception:
        pass

    focus_to_set = float(cfg.manual_focus_override) if cfg.manual_focus_override is not None else focus
    if focus_to_set is not None:
        try:
            cap.set(cv2.CAP_PROP_FOCUS, float(focus_to_set))
        except Exception:
            pass

    gain_to_set = float(cfg.manual_gain_override) if cfg.manual_gain_override is not None else gain
    if gain_to_set is not None:
        try:
            cap.set(cv2.CAP_PROP_GAIN, float(gain_to_set))
        except Exception:
            pass

    time.sleep(cfg.exposure_lock_settle_seconds)
    flush_frames(cap, cfg.post_lock_flush_frames)

    frozen = FrozenCameraSettings(
        exposure=_safe_get(cap, cv2.CAP_PROP_EXPOSURE),
        gain=_safe_get(cap, cv2.CAP_PROP_GAIN),
        focus=_safe_get(cap, cv2.CAP_PROP_FOCUS),
        wb_temperature=_safe_get(cap, cv2.CAP_PROP_WB_TEMPERATURE),
        autoexposure_readback=_safe_get(cap, cv2.CAP_PROP_AUTO_EXPOSURE),
        autofocus_readback=_safe_get(cap, cv2.CAP_PROP_AUTOFOCUS),
        autowb_readback=_safe_get(cap, cv2.CAP_PROP_AUTO_WB),
    )

    print("Frozen camera settings:")
    print(f"  exposure={frozen.exposure}")
    print(f"  gain={frozen.gain}")
    print(f"  focus={frozen.focus}")
    print(f"  wb_temperature={frozen.wb_temperature}")
    print(f"  auto_exposure_readback={frozen.autoexposure_readback}")
    print(f"  autofocus_readback={frozen.autofocus_readback}")
    print(f"  auto_wb_readback={frozen.autowb_readback}")

    return frozen


def capture_single_frame(cap: cv2.VideoCapture, flush_count: int = 5) -> np.ndarray:
    """Read ``flush_count`` frames and return the last, discarding stale buffers.

    Reading several frames flushes the driver's queue so the returned frame is
    current. Raises ``RuntimeError`` if the final read fails.
    """
    frame = None
    ok = False
    for _ in range(max(1, int(flush_count))):
        ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Camera frame capture failed")
    return frame


# ======================================================================
# Specimen-ring (disk) detection and geometry helpers
# ======================================================================


def map_sample_axes_to_gimbal(
    pitch_target_deg: float,
    roll_target_deg: float,
    rotation_mode: str = "cw90",
) -> tuple[float, float]:
    """Convert sample-frame (pitch, roll) into gimbal-frame (pitch, roll).

    The camera can be mounted rotated relative to the sample stage; this applies
    the fixed 0/90/180-degree remap named by ``rotation_mode`` (``"none"``,
    ``"cw90"``, ``"ccw90"``, ``"180"``). Raises ``ValueError`` on an unknown mode.
    """
    if rotation_mode == "none":
        return pitch_target_deg, roll_target_deg
    if rotation_mode == "cw90":
        return roll_target_deg, -pitch_target_deg
    if rotation_mode == "ccw90":
        return -roll_target_deg, pitch_target_deg
    if rotation_mode == "180":
        return -pitch_target_deg, -roll_target_deg
    raise ValueError(f"Unknown rotation_mode: {rotation_mode}")


def _threshold_nonblack_region(gray: np.ndarray) -> np.ndarray:
    """Return a filled mask of the non-black (valid image) region of ``gray``.

    Thresholds away near-zero (border) pixels, morphologically closes/opens to
    remove speckle, then fills the external contours so interior holes are kept.
    """
    _, mask = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=-1)
        return filled
    return mask


def _fit_major_axis_ellipse(contour: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Fit an ellipse to ``contour`` and return ((cx, cy), (major, minor), angle).

    Normalises OpenCV's fit so the first axis is always the *major* diameter and
    the returned angle is that of the major axis, wrapped to 0..180 degrees.
    """
    ((x, y), (d1, d2), angle_deg) = cv2.fitEllipse(contour)
    if d1 >= d2:
        major = float(d1)
        minor = float(d2)
        major_angle_deg = float(angle_deg)
    else:
        major = float(d2)
        minor = float(d1)
        major_angle_deg = float(angle_deg + 90.0)
    return (float(x), float(y)), (major, minor), float(major_angle_deg % 180.0)


def _wrap_to_180_deg(angle_deg: float) -> float:
    """Wrap an angle into the half-open range (-180, 180] degrees."""
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def _signed_angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Return ``a - b`` as a signed angle wrapped to (-180, 180] degrees."""
    return _wrap_to_180_deg(float(a_deg) - float(b_deg))


def _resolve_ellipse_axis_direction_deg(ellipse_angle_deg: float, pitch_deg: float, roll_deg: float) -> float:
    """Resolve an ellipse major-axis angle (0..180 periodic) to a directed 0..360 angle.

    The ellipse fit only gives an *axis*, so theta and theta+180 are identical. Use the
    known pose from the filename to choose a consistent branch, matching the same logic
    used for the rectification basis construction.
    """
    angle = np.deg2rad(float(ellipse_angle_deg))
    u = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)
    v = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float64)

    expected_v = np.array([float(roll_deg), float(-pitch_deg)], dtype=np.float64)
    nrm = float(np.hypot(expected_v[0], expected_v[1]))
    if nrm < 1e-9:
        expected_v = np.array([0.0, -1.0], dtype=np.float64)
    else:
        expected_v /= nrm

    if float(np.dot(v, expected_v)) < 0.0:
        u = -u

    return float(np.rad2deg(np.arctan2(u[1], u[0])) % 360.0)


def _lift_axial_reference_to_direction_deg(reference_axial_deg: float, target_direction_deg: float) -> float:
    """Choose ref or ref+180 so it is closest to the target directional angle."""
    ref0 = float(reference_axial_deg) % 180.0
    ref1 = ref0 + 180.0
    if abs(_signed_angle_diff_deg(target_direction_deg, ref0)) <= abs(_signed_angle_diff_deg(target_direction_deg, ref1)):
        return ref0
    return ref1


def disk_result_from_ellipse_params(
    center_xy: Tuple[float, float],
    major_diam_px: float,
    minor_diam_px: float,
    ellipse_angle_deg: float,
    image_shape: Tuple[int, int],
) -> Optional[DiskDetectionResult]:
    """Build a :class:`DiskDetectionResult` from explicit ellipse parameters.

    Rasterises the ellipse into a filled mask sized to ``image_shape``, extracts
    its contour, and fills in the ``score`` as the ellipse area. Returns ``None``
    if either axis is degenerately small (<= 2 px).
    """
    h, w = image_shape[:2]
    major = float(max(major_diam_px, minor_diam_px))
    minor = float(min(major_diam_px, minor_diam_px))
    if major <= 2.0 or minor <= 2.0:
        return None

    x, y = float(center_xy[0]), float(center_xy[1])
    ellipse_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        ellipse_mask,
        (int(round(x)), int(round(y))),
        (max(1, int(round(major / 2.0))), max(1, int(round(minor / 2.0)))),
        float(ellipse_angle_deg),
        0,
        360,
        255,
        -1,
    )
    contours, _ = cv2.findContours(ellipse_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else np.empty((0, 1, 2), dtype=np.int32)
    return DiskDetectionResult(
        center_xy=(x, y),
        radius_px=float(major * 0.5),
        contour=contour,
        mask=ellipse_mask,
        score=float(np.pi * (major * 0.5) * (minor * 0.5)),
        ellipse_found=True,
        ellipse_axes_px=(major, minor),
        ellipse_angle_deg=float(ellipse_angle_deg) % 180.0,
    )



def detect_disk_simple(image_bgr: np.ndarray) -> Optional[DiskDetectionResult]:
    """Detect the circular specimen ring in a frame as an ellipse.

    Two-stage detector:

    1. Sweep brightness thresholds to find a bright blob, fit a seed ellipse and
       score candidates by area, fill ratio and closeness to image centre.
    2. From the seed centre, cast radial rays and pick the strongest edge (radial
       gradient + gradient magnitude + inner/outer contrast) on each ray to
       sample the outer rim, robustly reject outliers, and refit the ellipse.

    Falls back to the seed ellipse if too few rim points are found, and returns
    ``None`` if no plausible blob exists at all. Result angles are in 0..180.
    """
    h, w = image_bgr.shape[:2]
    # Grayscale + blur: detection works on intensity edges, colour is irrelevant.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 1.5)

    # Step 1: get a rough seed ellipse from bright-region thresholding.
    best = None
    best_score = -1.0
    for th in range(120, 221, 10):
        _, mask = cv2.threshold(blur, th, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.02 * h * w or len(c) < 5:
                continue
            try:
                ((x, y), (d1, d2), angle_deg) = cv2.fitEllipse(c)
            except cv2.error:
                continue

            major = float(max(d1, d2))
            minor = float(min(d1, d2))
            ell_area = np.pi * (major * 0.5) * (minor * 0.5)
            fill_ratio = area / max(ell_area, 1.0)
            center_penalty = 0.0015 * ((x - 0.5 * w) ** 2 + (y - 0.5 * h) ** 2)
            score = area * max(0.0, min(fill_ratio, 1.2)) - center_penalty
            if score > best_score:
                best_score = score
                best = (
                    float(x),
                    float(y),
                    major,
                    minor,
                    float(angle_deg if d1 >= d2 else angle_deg + 90.0),
                    c,
                )

    if best is None:
        return None

    cx, cy, major0, minor0, angle0, seed_contour = best

    # Step 2: sample the OUTER rim directly with radial searches from the seed center.
    # Sobel gives per-pixel image gradients (gx, gy) used to score edge strength.
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    seed_radius = 0.5 * max(major0, minor0)
    r_start = max(20, int(0.55 * seed_radius))
    r_end = min(int(0.95 * np.hypot(w, h)), int(1.65 * seed_radius))

    points = []
    strengths = []

    for theta in np.linspace(0, 2 * np.pi, 360, endpoint=False):
        ux = np.cos(theta)
        uy = np.sin(theta)

        best_local_score = -1e9
        best_pt = None

        for r in range(r_start, r_end):
            x = cx + ux * r
            y = cy + uy * r
            ix = int(round(x))
            iy = int(round(y))
            if ix < 2 or ix >= w - 2 or iy < 2 or iy >= h - 2:
                continue

            radial_grad = abs(float(gx[iy, ix] * ux + gy[iy, ix] * uy))
            grad_mag = float((gx[iy, ix] ** 2 + gy[iy, ix] ** 2) ** 0.5)

            in_x = int(round(cx + ux * max(0, r - 6)))
            in_y = int(round(cy + uy * max(0, r - 6)))
            out_x = int(round(cx + ux * min(r_end - 1, r + 6)))
            out_y = int(round(cy + uy * min(r_end - 1, r + 6)))
            if 0 <= in_x < w and 0 <= in_y < h and 0 <= out_x < w and 0 <= out_y < h:
                contrast = float(gray[in_y, in_x]) - float(gray[out_y, out_x])
            else:
                contrast = 0.0

            score = 1.4 * radial_grad + 0.8 * grad_mag + 1.1 * max(0.0, contrast) + 0.05 * r
            if score > best_local_score:
                best_local_score = score
                best_pt = (float(x), float(y))

        if best_pt is not None and best_local_score > 35:
            points.append(best_pt)
            strengths.append(best_local_score)

    if len(points) < 40:
        # Fall back to the seed ellipse if the rim sampling was weak.
        contour = seed_contour
        ellipse_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            ellipse_mask,
            (int(round(cx)), int(round(cy))),
            (max(1, int(round(major0 / 2.0))), max(1, int(round(minor0 / 2.0)))),
            float(angle0),
            0,
            360,
            255,
            -1,
        )
        return DiskDetectionResult(
            center_xy=(float(cx), float(cy)),
            radius_px=float(max(major0, minor0) * 0.5),
            contour=contour,
            mask=ellipse_mask,
            score=float(best_score),
            ellipse_found=True,
            ellipse_axes_px=(float(major0), float(minor0)),
            ellipse_angle_deg=float(angle0 % 180.0),
        )

    pts = np.array(points, dtype=np.float32)
    strengths = np.array(strengths, dtype=np.float32)

    # Robust outlier rejection: keep rim points whose radius is within a
    # MAD-based band of the median radius, and drop the weakest 35% of edges.
    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    med_r = np.median(radii)
    mad_r = np.median(np.abs(radii - med_r)) + 1e-6
    keep = np.abs(radii - med_r) < max(12.0, 3.0 * mad_r)
    keep &= strengths >= np.quantile(strengths, 0.35)
    pts2 = pts[keep]

    if len(pts2) < 20:
        pts2 = pts

    try:
        ellipse = cv2.fitEllipse(pts2.reshape(-1, 1, 2))
    except cv2.error:
        ellipse = ((cx, cy), (major0, minor0), angle0)

    (ex, ey), (d1, d2), ang = ellipse
    major = float(max(d1, d2))
    minor = float(min(d1, d2))
    angle = float(ang if d1 >= d2 else ang + 90.0)

    contour = pts2.reshape(-1, 1, 2).astype(np.int32)
    ellipse_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        ellipse_mask,
        (int(round(ex)), int(round(ey))),
        (max(1, int(round(major / 2.0))), max(1, int(round(minor / 2.0)))),
        float(angle),
        0,
        360,
        255,
        -1,
    )

    return DiskDetectionResult(
        center_xy=(float(ex), float(ey)),
        radius_px=float(max(major, minor) * 0.5),
        contour=contour,
        mask=ellipse_mask,
        score=float(len(pts2)),
        ellipse_found=True,
        ellipse_axes_px=(float(major), float(minor)),
        ellipse_angle_deg=float(angle % 180.0),
    )





def refine_disk_using_rim(
    image_bgr: np.ndarray,
    initial_disk: Optional[DiskDetectionResult],
    search_half_width_px: int = 26,
    num_angles: int = 360,
    max_fractional_shift: float = 0.18,
) -> Optional[DiskDetectionResult]:
    """Refine an existing disk detection by resampling the rim along its normal.

    Given ``initial_disk``, walk each predicted rim point along the local ellipse
    normal (+/- ``search_half_width_px``) and snap to the strongest gradient edge,
    then robustly refit the ellipse. The refined result is *rejected* (returning
    the original ``initial_disk``) if it would move the centre more than
    ``max_fractional_shift`` of the semi-axis, or rescale the axes outside
    0.82..1.18, or if too few good edge points are found. This keeps a single bad
    frame from blowing up the fit. Returns ``None`` only if ``initial_disk`` is
    ``None``.
    """
    if initial_disk is None:
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.2)

    # Use gradient magnitude rather than only Canny so the rim can dominate the fit.
    gradx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    h, w = gray.shape[:2]
    cx, cy = map(float, initial_disk.center_xy)
    major, minor = map(float, initial_disk.ellipse_axes_px)
    major = max(major, 8.0)
    minor = max(minor, 8.0)
    ang = np.deg2rad(float(initial_disk.ellipse_angle_deg))
    ca, sa = np.cos(ang), np.sin(ang)
    a0 = 0.5 * major
    b0 = 0.5 * minor

    pts = []
    strengths = []

    thetas = np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False)
    for t in thetas:
        ct, st = np.cos(t), np.sin(t)

        # Point on predicted ellipse
        ex = cx + a0 * ct * ca - b0 * st * sa
        ey = cy + a0 * ct * sa + b0 * st * ca

        # Outward normal of rotated ellipse
        nx0 = (ct / max(a0, 1e-6)) * ca - (st / max(b0, 1e-6)) * sa
        ny0 = (ct / max(a0, 1e-6)) * sa + (st / max(b0, 1e-6)) * ca
        nrm = float(np.hypot(nx0, ny0))
        if nrm < 1e-9:
            continue
        nx, ny = nx0 / nrm, ny0 / nrm

        best_score = -1.0
        best_pt = None

        # Search along the local normal, both inward and outward.
        for d in range(-int(search_half_width_px), int(search_half_width_px) + 1):
            x = ex + nx * d
            y = ey + ny * d
            ix = int(round(x))
            iy = int(round(y))
            if ix < 2 or ix >= w - 2 or iy < 2 or iy >= h - 2:
                continue

            # Strong boundary = strong gradient magnitude near the predicted rim.
            gx = float(gradx[iy, ix])
            gy = float(grady[iy, ix])
            gm = (gx * gx + gy * gy) ** 0.5

            # Prefer the outward/inward edge aligned with the ellipse normal.
            normal_align = abs(gx * nx + gy * ny)

            # Penalise large jumps so the fit still respects the seed.
            dist_penalty = 0.8 * abs(float(d))

            score = gm + 1.6 * normal_align - dist_penalty
            if score > best_score:
                best_score = score
                best_pt = (float(x), float(y))

        if best_pt is not None and best_score > 20.0:
            pts.append(best_pt)
            strengths.append(best_score)

    if len(pts) < 70:
        return initial_disk

    pts = np.array(pts, dtype=np.float32)
    strengths = np.array(strengths, dtype=np.float32)

    # Robust outlier rejection relative to the seed ellipse centre.
    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    med_r = float(np.median(radii))
    mad_r = float(np.median(np.abs(radii - med_r))) + 1e-6
    keep = np.abs(radii - med_r) < max(10.0, 3.0 * mad_r)

    # Also keep the strongest edge samples.
    q = float(np.quantile(strengths, 0.35))
    keep &= strengths >= q

    pts = pts[keep]
    if pts.shape[0] < 50:
        return initial_disk

    try:
        (fx, fy), (fd1, fd2), fangle = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    except cv2.error:
        return initial_disk

    major_fit = float(max(fd1, fd2))
    minor_fit = float(min(fd1, fd2))
    angle_fit = float(fangle if fd1 >= fd2 else (fangle + 90.0))

    refined = disk_result_from_ellipse_params(
        center_xy=(float(fx), float(fy)),
        major_diam_px=major_fit,
        minor_diam_px=minor_fit,
        ellipse_angle_deg=angle_fit,
        image_shape=image_bgr.shape[:2],
    )
    if refined is None:
        return initial_disk

    # Clamp unreasonable moves from the seed so bad edge frames do not explode.
    centre_shift = float(np.hypot(refined.center_xy[0] - cx, refined.center_xy[1] - cy))
    if centre_shift > max_fractional_shift * max(a0, b0):
        return initial_disk

    scale_ratio_major = refined.ellipse_axes_px[0] / max(major, 1e-6)
    scale_ratio_minor = refined.ellipse_axes_px[1] / max(minor, 1e-6)
    if not (0.82 <= scale_ratio_major <= 1.18 and 0.82 <= scale_ratio_minor <= 1.18):
        return initial_disk

    return refined




# ======================================================================
# Rectification, cropping and the per-frame processing pipeline
# ======================================================================


def draw_disk_debug_overlay(
    image_bgr: np.ndarray,
    disk_result: Optional[DiskDetectionResult] = None,
    source_label: str = "table",
) -> np.ndarray:
    """Return a copy of ``image_bgr`` annotated with the detected disk.

    Draws an image-centre cross plus, if a disk is given, its contour, ellipse
    outline and centre dot, with a green/red status label naming
    ``source_label``. Purely diagnostic; does not modify the input.
    """
    out = image_bgr.copy()

    h, w = out.shape[:2]
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 30, 2)

    if disk_result is not None:
        x, y = disk_result.center_xy
        if disk_result.contour.size > 0:
            cv2.drawContours(out, [disk_result.contour], -1, (255, 0, 0), 2)

        major, minor = disk_result.ellipse_axes_px
        angle = disk_result.ellipse_angle_deg
        cv2.ellipse(
            out,
            (int(round(x)), int(round(y))),
            (max(1, int(round(major / 2.0))), max(1, int(round(minor / 2.0)))),
            angle,
            0,
            360,
            (0, 255, 0),
            2,
        )
        cv2.circle(out, (int(round(x)), int(round(y))), 5, (0, 0, 255), -1)
        cv2.putText(out, f"DISK: {str(source_label).upper()}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(out, f"DISK: {str(source_label).upper()}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

    return out


def _rotate_image_about_centre(image_bgr: np.ndarray, rotation_deg: float) -> np.ndarray:
    """Rotate an image about its own centre by ``rotation_deg`` (cubic, black fill).

    Returns the input unchanged when the rotation is negligible.
    """
    if abs(rotation_deg) < 1e-12:
        return image_bgr
    h, w = image_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rotation_deg, 1.0)
    return cv2.warpAffine(
        image_bgr,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def rectify_from_disk(
    image_bgr: np.ndarray,
    disk_result: DiskDetectionResult,
    out_size: int = 1400,
    yaw_reference_deg: float = 0.0,
    pitch_reference_deg: float = 0.0,
    roll_reference_deg: float = 0.0,
    yaw_sign: float = -1.0,
    camera_mount_offset_deg: float = 0.0,
    ellipse_reference_angle_deg: float = 0.0,
    remove_ellipse_rotation: bool = True,
) -> np.ndarray:
    """Warp the detected (elliptical) specimen ring into a centred circle.

    Builds a 4-point perspective transform mapping the ellipse's major/minor
    axis endpoints onto a circle of radius ``0.48 * out_size`` centred in an
    ``out_size``-square output, undoing the foreshortening from sample tilt.
    Then applies an in-plane rotation combining the camera mount offset, the
    yaw reference (scaled by ``yaw_sign``) and -- when
    ``remove_ellipse_rotation`` is set -- the residual ellipse-axis rotation
    relative to ``ellipse_reference_angle_deg``, so the output is angularly
    registered. Returns the rectified square BGR image.
    """
    x, y = disk_result.center_xy
    major, minor = disk_result.ellipse_axes_px
    angle = np.deg2rad(disk_result.ellipse_angle_deg)

    a = major / 2.0
    b = minor / 2.0

    # Use the known pose from the filename to resolve the ellipse's 180-degree ambiguity.
    u = np.array([np.cos(angle), np.sin(angle)], dtype=np.float64)   # major axis
    v = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float64)  # minor axis

    expected_v = np.array([float(roll_reference_deg), float(-pitch_reference_deg)], dtype=np.float64)
    nrm = float(np.hypot(expected_v[0], expected_v[1]))
    if nrm < 1e-9:
        expected_v = np.array([0.0, -1.0], dtype=np.float64)
    else:
        expected_v /= nrm

    # Flipping both basis vectors is a 180° rotation, which keeps the ellipse the same
    # but forces a stable "up" direction in the rectified output.
    if float(np.dot(v, expected_v)) < 0.0:
        u = -u
        v = -v

    # Four correspondences: the +/- major and +/- minor axis endpoints of the
    # detected ellipse (src) map to the cardinal points of a circle (dst).
    src = np.array([
        [x + a * u[0], y + a * u[1]],
        [x + b * v[0], y + b * v[1]],
        [x - a * u[0], y - a * u[1]],
        [x - b * v[0], y - b * v[1]],
    ], dtype=np.float32)

    dst = np.array([
        [out_size / 2.0 + 0.48 * out_size, out_size / 2.0],
        [out_size / 2.0, out_size / 2.0 + 0.48 * out_size],
        [out_size / 2.0 - 0.48 * out_size, out_size / 2.0],
        [out_size / 2.0, out_size / 2.0 - 0.48 * out_size],
    ], dtype=np.float32)

    # Solve the ellipse->circle homography from the 4 point pairs and apply it.
    H = cv2.getPerspectiveTransform(src, dst)
    rectified = cv2.warpPerspective(
        image_bgr,
        H,
        (out_size, out_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    ellipse_frame_rotation_deg = 0.0
    if remove_ellipse_rotation:
        resolved_ellipse_angle_deg = _resolve_ellipse_axis_direction_deg(
            disk_result.ellipse_angle_deg,
            pitch_reference_deg,
            roll_reference_deg,
        )
        resolved_reference_angle_deg = _lift_axial_reference_to_direction_deg(
            ellipse_reference_angle_deg,
            resolved_ellipse_angle_deg,
        )
        ellipse_frame_rotation_deg = _signed_angle_diff_deg(
            resolved_ellipse_angle_deg,
            resolved_reference_angle_deg,
        )

    final_rotation_deg = float(camera_mount_offset_deg + yaw_sign * yaw_reference_deg - ellipse_frame_rotation_deg)
    return _rotate_image_about_centre(rectified, final_rotation_deg)


def circular_mask_image(image_bgr: np.ndarray, radius_fraction: float = 0.48) -> np.ndarray:
    """Zero out everything outside a centred circle of ``radius_fraction * min(h, w)``.

    Keeps only the circular specimen region; pixels outside become black.
    """
    h, w = image_bgr.shape[:2]
    radius = int(round(radius_fraction * min(h, w)))
    cx, cy = w // 2, h // 2
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)
    return cv2.bitwise_and(image_bgr, image_bgr, mask=mask)




def _lookup_exact_homography_pose_pitch_roll(
    calibration: Optional[SystemCalibration],
    pitch_deg: float,
    roll_deg: float,
) -> Optional[dict[str, Any]]:
    """Return the homography table row exactly matching (pitch, roll), else ``None``."""
    if calibration is None or not calibration.homography_pose_table:
        return None
    for row in calibration.homography_pose_table:
        if (
            float(row.get("pitch_target_deg", 0.0)) == float(pitch_deg)
            and float(row.get("roll_target_deg", 0.0)) == float(roll_deg)
        ):
            return dict(row)
    return None


def _rotate_image_in_plane(
    image_bgr: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Rotate an image about its centre by ``angle_deg`` (cubic, black borders).

    Like :func:`_rotate_image_about_centre` but always applies the warp (no
    small-angle short-circuit); used for the yaw normalisation step.
    """
    h, w = image_bgr.shape[:2]
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)
    M = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)
    return cv2.warpAffine(
        image_bgr,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _apply_homography_to_frame(
    frame_bgr: np.ndarray,
    calibration: Optional[SystemCalibration],
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> tuple[np.ndarray, str]:
    """Warp a frame by the calibrated (pitch, roll) homography, then de-rotate yaw.

    Looks up (or interpolates) the homography for the pose, rescales it if the
    live frame resolution differs from the calibration resolution, applies the
    perspective warp, then rotates out the yaw. Returns ``(frame, label)`` where
    ``label`` reports the outcome (e.g. ``"homography_missing"``,
    ``"no_calibration"``, or the success tag); on failure the frame is passed
    through unchanged.
    """
    if calibration is None:
        return frame_bgr, "no_calibration"

    result = calibration.get_homography_for_pose(float(pitch_deg), float(roll_deg))
    if result is None:
        return frame_bgr, "homography_missing"

    H, out_w, out_h = result
    if out_w <= 0:
        out_w = frame_bgr.shape[1]
    if out_h <= 0:
        out_h = frame_bgr.shape[0]

    # H was calibrated for a specific input resolution (stored in calibration).
    # If the actual frame is a different size, scale H so coordinates match.
    cal_w = calibration.image_size[0] if calibration.image_size else out_w
    cal_h = calibration.image_size[1] if calibration.image_size else out_h
    frame_h, frame_w = frame_bgr.shape[:2]
    if frame_w != cal_w or frame_h != cal_h:
        # H maps calibration-space input coords → output coords.
        # Scale input coords up from actual frame size to calibration size
        # so that e.g. (320,240) in a 640×480 frame → (640,360) in 1280×720 space.
        sx = float(cal_w) / float(frame_w)
        sy = float(cal_h) / float(frame_h)
        S = np.array([[sx, 0.0, 0.0],
                      [0.0, sy, 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        H = (H.astype(np.float64) @ S).astype(np.float32)

    warped = cv2.warpPerspective(
        frame_bgr,
        H,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # The pitch/roll homography leaves yaw un-corrected; rotate it out in-plane.
    yaw_norm = _rotate_image_in_plane(warped, -float(yaw_deg)) if abs(float(yaw_deg)) > 1e-9 else warped
    return yaw_norm, "homography_pitch_roll_plus_yaw_rotation"

def _draw_global_crop_overlay(
    image_bgr: np.ndarray,
    crop_center_xy: tuple[float, float],
    crop_radius_px: float,
    source_label: str = "global_crop",
) -> np.ndarray:
    """Return a copy annotated with the global-crop circle and centre for debugging."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 30, 2)
    cx, cy = int(round(float(crop_center_xy[0]))), int(round(float(crop_center_xy[1])))
    rr = max(1, int(round(float(crop_radius_px))))
    cv2.circle(out, (cx, cy), rr, (0, 255, 0), 2)
    cv2.circle(out, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(out, f"DISK: {str(source_label).upper()}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def _apply_global_crop_model(
    image_bgr: np.ndarray,
    crop_model: dict[str, Any],
    out_size: int,
) -> tuple[np.ndarray, np.ndarray, DiskDetectionResult]:
    """Centre and circularly crop an already-rectified frame per the crop model.

    Translates the frame so the model's crop centre lands at the frame centre,
    then masks to a circle of ``radius_px = radius * radius_scale + margin``.
    Returns ``(shifted, masked, disk_result)`` where ``disk_result`` describes
    the resulting centred circle. Raises ``RuntimeError`` if the derived disk is
    invalid.
    """
    ref_w = int(round(float(crop_model.get("image_width", crop_model.get("output_width", image_bgr.shape[1])))))
    ref_h = int(round(float(crop_model.get("image_height", crop_model.get("output_height", image_bgr.shape[0])))))
    if ref_w <= 0:
        ref_w = int(image_bgr.shape[1])
    if ref_h <= 0:
        ref_h = int(image_bgr.shape[0])

    # The crop model is defined in the already-rectified checkerboard frame.
    # Do not re-scale to an arbitrary square output here; that breaks the geometry
    # the homography stage just established. Only resize if the incoming frame does
    # not match the calibration frame dimensions.
    if image_bgr.shape[1] != ref_w or image_bgr.shape[0] != ref_h:
        rectified = cv2.resize(image_bgr, (ref_w, ref_h), interpolation=cv2.INTER_CUBIC)
    else:
        rectified = image_bgr.copy()

    cx_ref = float(crop_model.get("center_x_px", 0.5 * ref_w))
    cy_ref = float(crop_model.get("center_y_px", 0.5 * ref_h))
    radius_ref = float(crop_model.get("radius_px", crop_model.get("radius_mean_px", 0.48 * min(ref_w, ref_h))))
    radius_scale = float(crop_model.get("radius_scale", 1.0))
    margin_px = float(crop_model.get("margin_px", 0.0))
    radius_px = max(1.0, radius_ref * radius_scale + margin_px)

    # Translate so the calibrated crop centre moves to the geometric centre.
    target_cx = 0.5 * ref_w
    target_cy = 0.5 * ref_h
    tx = float(target_cx - cx_ref)
    ty = float(target_cy - cy_ref)

    M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
    shifted = cv2.warpAffine(
        rectified,
        M,
        (ref_w, ref_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    # Keep only the circular specimen region; everything outside becomes black.
    mask = np.zeros((ref_h, ref_w), dtype=np.uint8)
    cv2.circle(mask, (int(round(target_cx)), int(round(target_cy))), max(1, int(round(radius_px))), 255, -1)
    masked = cv2.bitwise_and(shifted, shifted, mask=mask)

    disk_result = disk_result_from_ellipse_params(
        center_xy=(target_cx, target_cy),
        major_diam_px=2.0 * radius_px,
        minor_diam_px=2.0 * radius_px,
        ellipse_angle_deg=0.0,
        image_shape=shifted.shape[:2],
    )
    if disk_result is None:
        raise RuntimeError("Global crop model produced an invalid disk result")
    return shifted, masked, disk_result

def _recenter_disk_to_image_center(
    image_bgr: np.ndarray,
    disk_result: DiskDetectionResult,
) -> tuple[np.ndarray, DiskDetectionResult]:
    """Translate the image so the detected disk centre lands at the image centre.

    Returns the shifted image and a copy of ``disk_result`` with its geometry
    updated to the new centre (axes/angle/score preserved).
    """
    h, w = image_bgr.shape[:2]
    cx, cy = map(float, disk_result.center_xy)
    tx = (0.5 * w) - cx
    ty = (0.5 * h) - cy

    M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
    shifted = cv2.warpAffine(
        image_bgr,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    refined = DiskDetectionResult(
        center_xy=(cx + tx, cy + ty),
        radius_px=float(disk_result.radius_px),
        contour=disk_result.contour.copy() if disk_result.contour is not None else np.empty((0, 1, 2), dtype=np.int32),
        mask=disk_result.mask.copy() if disk_result.mask is not None else np.zeros((h, w), dtype=np.uint8),
        score=float(disk_result.score),
        ellipse_found=bool(disk_result.ellipse_found),
        ellipse_axes_px=tuple(map(float, disk_result.ellipse_axes_px)),
        ellipse_angle_deg=float(disk_result.ellipse_angle_deg),
    )
    return shifted, refined


def process_frame_with_pipeline(
    raw_frame: np.ndarray,
    out_size: int = 1400,
    radius_fraction: float = 0.48,
    yaw_reference_deg: float = 0.0,
    pitch_reference_deg: float = 0.0,
    roll_reference_deg: float = 0.0,
    calibration: Optional[SystemCalibration] = None,
    use_intrinsics: bool = True,
    use_homography: bool = True,
    use_boundary_refine: bool = True,
    use_detected_center: bool = True,
) -> ProcessResult:
    """Run the full geometry pipeline on a single raw frame.

    Stages, each gated by its flag: undistort (intrinsics) -> pose homography
    (pitch/roll + yaw) -> global crop model (centre + circular mask). Returns a
    :class:`ProcessResult` carrying the raw frame, a debug overlay, and the
    rectified/masked outputs plus the disk description. If a required stage has
    no calibration data (missing homography or crop model) or the crop fails, it
    returns early with ``disk_found=False`` and an explanatory ``error_message``
    rather than raising.
    """
    work = raw_frame.copy()

    # Stage 1: remove lens distortion using the calibrated intrinsics.
    if use_intrinsics and calibration is not None:
        work = calibration.undistort(work, crop=False)

    # Stage 2: flatten the tilted sample plane via the calibrated homography.
    if use_homography:
        work, h_label = _apply_homography_to_frame(
            work,
            calibration,
            yaw_reference_deg,
            pitch_reference_deg,
            roll_reference_deg,
        )
        if h_label == "homography_missing":
            debug_overlay = draw_disk_debug_overlay(work, disk_result=None, source_label="homography_missing")
            return ProcessResult(
                raw_frame=raw_frame,
                debug_overlay=debug_overlay,
                rectified_frame=None,
                masked_frame=None,
                disk_result=None,
                disk_found=False,
                error_message="No pitch/roll homography calibration match for this pose",
            )

    # Stage 3: centre on and circularly crop the specimen ring via the crop model.
    crop_model = calibration.get_global_crop_model() if calibration is not None else None
    if not crop_model:
        debug_overlay = draw_disk_debug_overlay(work, disk_result=None, source_label="global_crop_missing")
        return ProcessResult(
            raw_frame=raw_frame,
            debug_overlay=debug_overlay,
            rectified_frame=None,
            masked_frame=None,
            disk_result=None,
            disk_found=False,
            error_message="No global crop model is available in the calibration file",
        )

    try:
        rectified, masked, disk_result = _apply_global_crop_model(work, crop_model, out_size=out_size)
    except Exception as exc:
        debug_overlay = draw_disk_debug_overlay(work, disk_result=None, source_label="global_crop_error")
        return ProcessResult(
            raw_frame=raw_frame,
            debug_overlay=debug_overlay,
            rectified_frame=None,
            masked_frame=None,
            disk_result=None,
            disk_found=False,
            error_message=f"Global crop application failed: {exc}",
        )

    debug_overlay = _draw_global_crop_overlay(
        rectified,
        crop_center_xy=disk_result.center_xy,
        crop_radius_px=disk_result.radius_px,
        source_label="rectified_grid_globalcrop",
    )

    return ProcessResult(
        raw_frame=raw_frame,
        debug_overlay=debug_overlay,
        rectified_frame=rectified,
        masked_frame=masked,
        disk_result=disk_result,
        disk_found=True,
        error_message="",
    )


def process_pose_image(
    cap: cv2.VideoCapture,
    flush_count: int = 5,
    out_size: int = 1400,
    radius_fraction: float = 0.48,
    yaw_reference_deg: float = 0.0,
    pitch_reference_deg: float = 0.0,
    roll_reference_deg: float = 0.0,
    calibration: Optional[SystemCalibration] = None,
    remove_ellipse_rotation: bool = True,
    use_intrinsics: bool = True,
    use_homography: bool = True,
    use_boundary_refine: bool = True,
    use_detected_center: bool = True,
) -> ProcessResult:
    """Capture one frame from ``cap`` and run it through :func:`process_frame_with_pipeline`.

    Convenience wrapper for the online (live-camera) case: it grabs a fresh
    frame at the current pose and forwards all pipeline options through. Returns
    the resulting :class:`ProcessResult`.
    """
    raw_frame = capture_single_frame(cap, flush_count=flush_count)
    return process_frame_with_pipeline(
        raw_frame=raw_frame,
        out_size=out_size,
        radius_fraction=radius_fraction,
        yaw_reference_deg=yaw_reference_deg,
        pitch_reference_deg=pitch_reference_deg,
        roll_reference_deg=roll_reference_deg,
        calibration=calibration,
        use_intrinsics=use_intrinsics,
        use_homography=use_homography,
        use_boundary_refine=use_boundary_refine,
        use_detected_center=use_detected_center,
    )
