"""Calibration toolkit for the optical fabric-analyser instrument.

The instrument images a fabric sample mounted on a motorised gimbal (the
``IceGimbal``) under controlled lighting. Calibrating it is a five-stage
pipeline; each stage consumes captured images and writes a self-describing
artefact that later stages (and the runtime) load through
``ImageTools.SystemCalibration``.

The five calibration stages
----------------------------
1. Camera intrinsics: a 9x9 checkerboard is imaged from many gimbal poses and
   OpenCV recovers the camera matrix and distortion coefficients.
   Produced by ``calibrate_intrinsics`` -> ``intrinsics.npz``.
2. Ring-boundary detection: the bright sample-disk rim is located per pose and
   reduced to a single global circular crop model in the rectified frame.
   Produced by ``calibrate_boundary_from_images`` -> ``boundary.npz``.
3. Dense homography: a per-pose planar homography maps each captured
   checkerboard onto a fixed, centred canonical grid.
   Produced by ``calibrate_homography_from_images`` -> ``homography.npz``.
4. Machine-axis zeroing and yaw-scale: the reference-pose ellipse angle and the
   yaw sign / mount offset are recorded so machine axes align with image axes.
   These machine-frame parameters are derived inside the boundary stage (from
   the 0/0/0 reference pose) and carried in ``boundary.npz``; the boundary
   summary JSON also records them for inspection.
5. Merge: the intrinsics, homography and boundary artefacts are combined into a
   single runtime calibration.
   Produced by ``build_full_system_calibration`` -> ``full_system_calibration.npz``.

Capture helpers (drive the gimbal and save raw + debug frames):
``capture_intrinsics_with_machine``, ``capture_homography_with_machine`` and
``capture_boundary_with_machine``.

Other key public helpers
-------------------------
- ``generate_serpentine_positions``: yields (yaw, pitch, roll) targets in a
  boustrophedon/serpentine order so the gimbal never has to fully rewind an
  axis between adjacent samples (minimises travel/backlash during capture).
- ``build_object_points`` / ``normalize_checker_corners_top_left``: checkerboard
  object-point construction and deterministic corner-ordering helpers used by
  the detection routines.

Note: ``calibrate_boundary_with_machine_legacy`` is a retained legacy path that
solves the disk rim from the checkerboard pose via ``solvePnP``; the current
boundary stage uses the yellow-blob detector in the rectified frame instead.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .IceGimbal import IceGimbal
from .ImageTools import (
    CameraConfig,
    SystemCalibration,
    capture_single_frame,
    disk_result_from_ellipse_params,
    draw_disk_debug_overlay,
    ensure_dir,
    map_sample_axes_to_gimbal,
    open_camera,
    save_webp,
    stabilise_camera_settings,
)


# =============================================================================
# Checkerboard geometry and corner-ordering helpers
# =============================================================================


def build_object_points(cols: int, rows: int, square_size_mm: float) -> np.ndarray:
    """Return the planar 3-D object points (Z=0) for a ``cols`` x ``rows`` inner-corner
    checkerboard, spaced ``square_size_mm`` apart, in row-major order (shape (N, 3))."""
    objp = np.zeros((rows * cols, 3), np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * square_size_mm
    return objp




def normalize_checker_corners_top_left(
    corners: np.ndarray,
    board_rows: int,
    board_cols: int,
) -> np.ndarray:
    """
    Force checkerboard corner ordering to:
      - start at top-left
      - proceed left-to-right across each row
      - rows ordered top-to-bottom

    Accepts corners as Nx1x2 or Nx2.
    Returns corners as Nx1x2 float32 for OpenCV compatibility.
    """
    if corners is None:
        return corners

    c = np.asarray(corners, dtype=np.float32)
    if c.ndim == 3 and c.shape[1] == 1 and c.shape[2] == 2:
        pts = c.reshape(-1, 2)
    elif c.ndim == 2 and c.shape[1] == 2:
        pts = c.copy()
    else:
        raise ValueError(f"Unexpected corners shape: {c.shape}")

    expected = board_rows * board_cols
    if pts.shape[0] != expected:
        raise ValueError(f"Corner count mismatch: got {pts.shape[0]}, expected {expected}")

    grid = pts.reshape(board_rows, board_cols, 2)

    # Force first row to run left-to-right.
    if grid[0, 0, 0] > grid[0, -1, 0]:
        grid = grid[:, ::-1, :]

    # Force first column to run top-to-bottom.
    if grid[0, 0, 1] > grid[-1, 0, 1]:
        grid = grid[::-1, :, :]

    # Safety check: if rows are more vertical than horizontal, transpose.
    row_dx = float(np.mean(grid[:, -1, 0] - grid[:, 0, 0]))
    row_dy = float(np.mean(grid[:, -1, 1] - grid[:, 0, 1]))
    col_dx = float(np.mean(grid[-1, :, 0] - grid[0, :, 0]))
    col_dy = float(np.mean(grid[-1, :, 1] - grid[0, :, 1]))

    if abs(row_dy) > abs(row_dx) and abs(col_dx) > abs(col_dy):
        grid = np.transpose(grid, (1, 0, 2))
        if grid[0, 0, 0] > grid[0, -1, 0]:
            grid = grid[:, ::-1, :]
        if grid[0, 0, 1] > grid[-1, 0, 1]:
            grid = grid[::-1, :, :]

    return grid.reshape(-1, 1, 2).astype(np.float32)

def generate_serpentine_positions(
    yaw_angles: tuple[int, ...],
    pitch_angles: tuple[int, ...],
    roll_angles: tuple[int, ...],
) -> Iterator[tuple[int, int, int]]:
    """Yield (yaw, pitch, roll) targets in serpentine (boustrophedon) order.

    The pitch sweep reverses on every other yaw step, and the roll sweep
    reverses on every other pitch step, so consecutive poses stay adjacent in
    the target grid. This minimises gimbal travel and axis reversals during a
    capture run compared with a plain nested-loop raster.
    """
    for iy, y in enumerate(yaw_angles):
        pitch_seq = pitch_angles if iy % 2 == 0 else tuple(reversed(pitch_angles))
        for ip, p in enumerate(pitch_seq):
            roll_seq = roll_angles if ip % 2 == 0 else tuple(reversed(roll_angles))
            for r in roll_seq:
                yield y, p, r


def _detect_checkerboard_sb(
    gray: np.ndarray,
    board_size: tuple[int, int],
) -> tuple[bool, Optional[np.ndarray], str]:
    """Detect checkerboard inner corners in a grayscale image.

    Tries the accurate ``findChessboardCornersSB`` detector first, then falls
    back to the classic adaptive-threshold detector with sub-pixel refinement.
    Corners are normalised to a canonical top-left, row-major ordering.
    Returns (found, corners_or_None, detector_label) where the label is
    "SB", "classic" or "none".
    """
    board_cols, board_rows = board_size

    # Preferred: sector-based detector, robust to blur and uneven lighting.
    found, corners = cv2.findChessboardCornersSB(
        gray,
        board_size,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
    )
    if found:
        corners = normalize_checker_corners_top_left(corners, board_rows, board_cols)
        return True, corners, "SB"

    # Fallback: classic detector plus explicit sub-pixel corner refinement.
    found, corners = cv2.findChessboardCorners(
        gray,
        board_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        corners = normalize_checker_corners_top_left(corners, board_rows, board_cols)
        return True, corners, "classic"

    return False, None, "none"




def _corners_to_grid(corners: np.ndarray, board_size: tuple[int, int]) -> np.ndarray:
    """Reshape flat OpenCV corners (N,1,2) into a (rows, cols, 1, 2) grid."""
    cols, rows = board_size
    return corners.reshape(rows, cols, 1, 2).copy()


def _grid_to_corners(grid: np.ndarray) -> np.ndarray:
    """Flatten a corner grid back to OpenCV's (N,1,2) float32 layout."""
    return grid.reshape(-1, 1, 2).astype(np.float32)


def _corner_ordering_variants(
    corners: np.ndarray,
    board_size: tuple[int, int],
) -> list[tuple[str, np.ndarray]]:
    """Return the four row/column flip variants of a corner set.

    Checkerboard detection is rotationally ambiguous, so downstream code tries
    each labelled variant ("orig"/"flip_cols"/"flip_rows"/"flip_both") and keeps
    whichever produces the most self-consistent geometry.
    """
    grid = _corners_to_grid(corners, board_size)
    return [
        ("orig", _grid_to_corners(grid)),
        ("flip_cols", _grid_to_corners(grid[:, ::-1, :, :])),
        ("flip_rows", _grid_to_corners(grid[::-1, :, :, :])),
        ("flip_both", _grid_to_corners(grid[::-1, ::-1, :, :])),
    ]


def _expected_edge_strength_score(
    gray: np.ndarray,
    ellipse_params: dict[str, float],
    search_half_width_px: int = 18,
    num_angles: int = 240,
) -> tuple[float, Optional[dict[str, float]]]:
    """Score how well a candidate disk ellipse agrees with the visible rim.

    Refines the candidate against the imaged rim, then returns a negative
    penalty (higher is better) weighting centre agreement more heavily than
    axis-length agreement, plus the refined ellipse params. Returns
    (-1e12, None) if refinement is not possible.
    """
    initial_disk = disk_result_from_ellipse_params(
        center_xy=(ellipse_params["center_x_px"], ellipse_params["center_y_px"]),
        major_diam_px=ellipse_params["major_diam_px"],
        minor_diam_px=ellipse_params["minor_diam_px"],
        ellipse_angle_deg=ellipse_params["ellipse_angle_deg"],
        image_shape=gray.shape[:2],
    )
    if initial_disk is None:
        return -1e12, None

    refined = refine_disk_using_rim(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        initial_disk,
        search_half_width_px=search_half_width_px,
        num_angles=num_angles,
        max_fractional_shift=0.18,
    )
    if refined is None:
        return -1e12, None

    pred = np.array([ellipse_params["center_x_px"], ellipse_params["center_y_px"],
                     ellipse_params["major_diam_px"], ellipse_params["minor_diam_px"]], dtype=np.float64)
    refn = np.array([refined.center_xy[0], refined.center_xy[1],
                     refined.ellipse_axes_px[0], refined.ellipse_axes_px[1]], dtype=np.float64)

    # Prefer candidates whose projected boundary agrees with the visible rim
    diff = np.abs(pred - refn)
    score = -(
        2.5 * diff[0] +
        2.5 * diff[1] +
        0.35 * diff[2] +
        0.35 * diff[3]
    )
    ellipse_refined = {
        "center_x_px": float(refined.center_xy[0]),
        "center_y_px": float(refined.center_xy[1]),
        "major_diam_px": float(refined.ellipse_axes_px[0]),
        "minor_diam_px": float(refined.ellipse_axes_px[1]),
        "ellipse_angle_deg": float(refined.ellipse_angle_deg),
        "circle_radius_mm": float(ellipse_params.get("circle_radius_mm", 0.0)),
    }
    return float(score), ellipse_refined



def _solve_checkerboard_pose_with_ordering_and_rim(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    corners: np.ndarray,
    board_size: tuple[int, int],
    object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
    disk_diameter_mm: float,
) -> tuple[Optional[dict[str, float]], str]:
    """Pick the corner-ordering variant that yields the best rectified rim fit.

    For each ordering variant the checkerboard is used only to estimate the
    planar warp; the disk rim is then fitted in the rectified view. Returns the
    best (ellipse_params, variant_name), scoring by how circular the rectified
    fit is (minor/major axis ratio).
    """
    # Try ordering variants. For each, use the checkerboard only to estimate the plane warp,
    # then fit the visible rim in the rectified plane view.
    best_variant = "orig"
    best_ellipse = None
    best_score = -1e18

    for variant_name, variant_corners in _corner_ordering_variants(corners, board_size):
        ellipse_params = _rectified_rim_circle_from_checkerboard(
            image_bgr=image_bgr,
            corners=variant_corners,
            board_cols=board_cols,
            board_rows=board_rows,
            square_size_mm=square_size_mm,
            disk_diameter_mm=disk_diameter_mm,
        )
        if ellipse_params is None:
            continue

        # Score by how circular/stable the rectified fit is and how plausible the mapped ellipse is.
        major = float(ellipse_params["major_diam_px"])
        minor = float(ellipse_params["minor_diam_px"])
        ratio = minor / max(major, 1e-6)
        score = 1000.0 * ratio - 0.05 * abs(major - minor)
        if score > best_score:
            best_score = score
            best_variant = variant_name
            best_ellipse = ellipse_params

    return best_ellipse, best_variant



def _checkerboard_outer_corners_from_inner(
    corners: np.ndarray,
    board_cols: int,
    board_rows: int,
) -> np.ndarray:
    """
    Estimate the four OUTER printed checkerboard corners from the detected inner-corner grid.
    corners: OpenCV inner corners in row-major order, shape (N,1,2)
    Returns four image points ordered TL, TR, BR, BL.
    """
    grid = corners.reshape(board_rows, board_cols, 2).astype(np.float32)

    tl = grid[0, 0]
    tr = grid[0, -1]
    br = grid[-1, -1]
    bl = grid[-1, 0]

    # step vectors along top/bottom rows and left/right cols
    vx_top = grid[0, 1] - grid[0, 0]
    vx_bot = grid[-1, -1] - grid[-1, -2]
    vy_left = grid[1, 0] - grid[0, 0]
    vy_right = grid[-1, -1] - grid[-2, -1]

    outer_tl = tl - 0.5 * vx_top - 0.5 * vy_left
    outer_tr = tr + 0.5 * vx_top - 0.5 * vy_right
    outer_br = br + 0.5 * vx_bot + 0.5 * vy_right
    outer_bl = bl - 0.5 * vx_bot + 0.5 * vy_left

    return np.array([outer_tl, outer_tr, outer_br, outer_bl], dtype=np.float32)


def _rectified_rim_circle_from_checkerboard(
    image_bgr: np.ndarray,
    corners: np.ndarray,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
    disk_diameter_mm: float,
    px_per_mm: float = 12.0,
) -> Optional[dict[str, float]]:
    """
    Use the checkerboard only to estimate the pose-dependent planar warp.
    Then detect the bright disk rim in the rectified plane view and map it back to the image.
    Returns ellipse parameters in ORIGINAL image coordinates.
    """
    h, w = image_bgr.shape[:2]
    outer_img = _checkerboard_outer_corners_from_inner(corners, board_cols, board_rows)

    board_outer_size_mm = float((board_cols + 1) * square_size_mm)  # 10x10 squares for 9x9 inner corners
    disk_radius_mm = 0.5 * float(disk_diameter_mm)

    # Choose a plane-view canvas centered on the disk, large enough to include the full disk.
    pad_mm = 8.0
    plane_size_mm = float(max(disk_diameter_mm + 2.0 * pad_mm, board_outer_size_mm + 2.0 * pad_mm))
    out_size = int(round(plane_size_mm * px_per_mm))
    out_size = max(out_size, 600)

    # Board is centered on the disk in plane coordinates for the PURPOSE of warp estimation only.
    # The actual rim fit will come from the visible rim, not from this nominal center.
    disk_cx_mm = plane_size_mm * 0.5
    disk_cy_mm = plane_size_mm * 0.5
    board_half_mm = 0.5 * board_outer_size_mm

    board_plane = np.array([
        [disk_cx_mm - board_half_mm, disk_cy_mm - board_half_mm],
        [disk_cx_mm + board_half_mm, disk_cy_mm - board_half_mm],
        [disk_cx_mm + board_half_mm, disk_cy_mm + board_half_mm],
        [disk_cx_mm - board_half_mm, disk_cy_mm + board_half_mm],
    ], dtype=np.float32) * float(px_per_mm)

    H = cv2.getPerspectiveTransform(outer_img.astype(np.float32), board_plane.astype(np.float32))
    Hinv = np.linalg.inv(H)

    rect = cv2.warpPerspective(
        image_bgr,
        H,
        (out_size, out_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.2)

    # Bright rim detector in rectified plane: strong gradient ring around a large bright disk.
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    # Seed around the nominal circle, but allow meaningful movement.
    cx0 = disk_cx_mm * px_per_mm
    cy0 = disk_cy_mm * px_per_mm
    r0 = disk_radius_mm * px_per_mm

    pts = []
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    search_half_width = max(18, int(round(0.12 * r0)))
    for t in thetas:
        ct = np.cos(t)
        st = np.sin(t)
        ex = cx0 + r0 * ct
        ey = cy0 + r0 * st
        nx, ny = ct, st

        best_score = -1.0
        best_pt = None
        for d in range(-search_half_width, search_half_width + 1):
            x = ex + nx * d
            y = ey + ny * d
            ix = int(round(x))
            iy = int(round(y))
            if ix < 2 or ix >= out_size - 2 or iy < 2 or iy >= out_size - 2:
                continue
            # Prefer a strong radial gradient, and especially a bright-inside / dark-outside transition.
            gxr = float(gx[iy, ix])
            gyr = float(gy[iy, ix])
            radial = gxr * nx + gyr * ny
            gm = (gxr * gxr + gyr * gyr) ** 0.5

            # intensity contrast just inside vs outside the boundary candidate
            ii = gray[min(out_size - 1, max(0, int(round(y - 3 * ny)))), min(out_size - 1, max(0, int(round(x - 3 * nx))))]
            io = gray[min(out_size - 1, max(0, int(round(y + 3 * ny)))), min(out_size - 1, max(0, int(round(x + 3 * nx))))]
            contrast = float(ii) - float(io)

            score = gm + 1.8 * abs(radial) + 1.2 * max(0.0, contrast) - 0.8 * abs(float(d))
            if score > best_score:
                best_score = score
                best_pt = (float(x), float(y))

        if best_pt is not None and best_score > 25.0:
            pts.append(best_pt)

    if len(pts) < 80:
        return None

    pts = np.asarray(pts, dtype=np.float32)

    # Fit a circle robustly in the rectified plane.
    c_est = np.mean(pts, axis=0)
    radii = np.hypot(pts[:, 0] - c_est[0], pts[:, 1] - c_est[1])
    med_r = float(np.median(radii))
    mad_r = float(np.median(np.abs(radii - med_r))) + 1e-6
    keep = np.abs(radii - med_r) < max(10.0, 3.0 * mad_r)
    pts = pts[keep]
    if pts.shape[0] < 60:
        return None

    c_est = np.mean(pts, axis=0)
    radii = np.hypot(pts[:, 0] - c_est[0], pts[:, 1] - c_est[1])
    r_est = float(np.median(radii))

    # Sample the fitted circle densely and map back to original image.
    circle_t = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    circle_rect = np.column_stack([
        c_est[0] + r_est * np.cos(circle_t),
        c_est[1] + r_est * np.sin(circle_t),
        np.ones_like(circle_t),
    ]).astype(np.float64)

    mapped = (Hinv @ circle_rect.T).T
    mapped_xy = (mapped[:, :2] / mapped[:, 2:3]).astype(np.float32)

    if mapped_xy.shape[0] < 5:
        return None

    try:
        ellipse = cv2.fitEllipse(mapped_xy.reshape(-1, 1, 2))
    except cv2.error:
        return None

    (cx, cy), (d1, d2), angle_deg = ellipse
    if d1 >= d2:
        major, minor, major_angle = float(d1), float(d2), float(angle_deg) % 180.0
    else:
        major, minor, major_angle = float(d2), float(d1), float(angle_deg + 90.0) % 180.0

    return {
        "center_x_px": float(cx),
        "center_y_px": float(cy),
        "major_diam_px": float(major),
        "minor_diam_px": float(minor),
        "ellipse_angle_deg": float(major_angle),
        "circle_radius_mm": float(0.5 * disk_diameter_mm),
        "rectified_circle_center_x_px": float(c_est[0]),
        "rectified_circle_center_y_px": float(c_est[1]),
        "rectified_circle_radius_px": float(r_est),
    }

def _project_disk_ellipse_from_checkerboard_pose(
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
    disk_diameter_mm: float,
    num_circle_points: int = 180,
) -> dict[str, float]:
    """Project the sample-disk circle into the image using a known board pose.

    Given a checkerboard pose (``rvec``/``tvec``) and camera calibration, the
    disk (centred on the board, ``disk_diameter_mm`` across) is sampled as a 3-D
    circle, projected, and fitted as an ellipse. Returns the ellipse params in
    image pixels. Used by the legacy checkerboard-based boundary path.
    """
    center_x_mm = 0.5 * (board_cols - 1) * square_size_mm
    center_y_mm = 0.5 * (board_rows - 1) * square_size_mm
    radius_mm = 0.5 * disk_diameter_mm

    theta = np.linspace(0.0, 2.0 * np.pi, num_circle_points, endpoint=False)
    circle_pts = np.column_stack([
        center_x_mm + radius_mm * np.cos(theta),
        center_y_mm + radius_mm * np.sin(theta),
        np.zeros_like(theta),
    ]).astype(np.float32)

    img_pts, _ = cv2.projectPoints(circle_pts, rvec, tvec, camera_matrix, dist_coeffs)
    img_pts = img_pts.reshape(-1, 2).astype(np.float32)
    ellipse = cv2.fitEllipse(img_pts.reshape(-1, 1, 2))
    (cx, cy), (d1, d2), angle_deg = ellipse
    if d1 >= d2:
        major, minor, major_angle = float(d1), float(d2), float(angle_deg) % 180.0
    else:
        major, minor, major_angle = float(d2), float(d1), float(angle_deg + 90.0) % 180.0

    return {
        "center_x_px": float(cx),
        "center_y_px": float(cy),
        "major_diam_px": major,
        "minor_diam_px": minor,
        "ellipse_angle_deg": major_angle,
        "circle_radius_mm": radius_mm,
    }


def _draw_boundary_checkerboard_debug(
    image_bgr: np.ndarray,
    board_size: tuple[int, int],
    corners: Optional[np.ndarray],
    ellipse_params: Optional[dict[str, float]],
    status_text: str,
) -> np.ndarray:
    """Draw detected corners, the projected disk ellipse and a status caption
    onto a copy of the frame (debug overlay for the legacy boundary path)."""
    out = image_bgr.copy()
    if corners is not None:
        cv2.drawChessboardCorners(out, board_size, corners, True)
    if ellipse_params is not None:
        disk_result = disk_result_from_ellipse_params(
            center_xy=(ellipse_params["center_x_px"], ellipse_params["center_y_px"]),
            major_diam_px=ellipse_params["major_diam_px"],
            minor_diam_px=ellipse_params["minor_diam_px"],
            ellipse_angle_deg=ellipse_params["ellipse_angle_deg"],
            image_shape=out.shape[:2],
        )
        out = draw_disk_debug_overlay(out, disk_result=disk_result, source_label="projected")
    cv2.putText(out, status_text, (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return out


# =============================================================================
# Stage 1 - Camera intrinsics (produces intrinsics.npz)
# =============================================================================


def capture_intrinsics_with_machine(
    images_dir: Path,
    debug_dir: Path,
    light_percent: float,
    settle_seconds: float,
    yaw_angles: tuple[int, ...],
    pitch_angles: tuple[int, ...],
    roll_angles: tuple[int, ...],
    axis_rotation_mode: str,
    cam_cfg: CameraConfig,
    flush_count: int = 5,
    image_format: str = "png",
) -> None:
    """Capture raw intrinsics images by sweeping the gimbal in serpentine order.

    Drives the ``IceGimbal`` through every (yaw, pitch, roll) target, saving one
    frame per pose plus a checkerboard-detection debug overlay. Does not compute
    the calibration itself; the saved images feed ``calibrate_intrinsics``.
    """
    ensure_dir(images_dir)
    ensure_dir(debug_dir)

    cap = open_camera(cam_cfg)
    try:
        with IceGimbal(auto_connect=True, timeout=1.0, move_timeout=25.0, reset_delay_s=2.0) as g:
            print("Intrinsics capture handshake:", g.handshake("intrinsics_capture"))
            print(f"Setting light to {light_percent}%...")
            g.set_light(light_percent)

            frozen = stabilise_camera_settings(cap, cam_cfg)
            print(f"Frozen settings: {frozen}")

            print("Zeroing yaw...")
            g.zero_yaw()

            total_positions = len(yaw_angles) * len(pitch_angles) * len(roll_angles)
            print(f"Total intrinsics capture positions: {total_positions}")

            for idx, (yaw, pitch, roll) in enumerate(
                generate_serpentine_positions(yaw_angles, pitch_angles, roll_angles),
                start=1,
            ):
                cmd_pitch, cmd_roll = map_sample_axes_to_gimbal(
                    float(pitch),
                    float(roll),
                    rotation_mode=axis_rotation_mode,
                )

                print(
                    f"[{idx}/{total_positions}] "
                    f"Target Y={yaw}, P={pitch}, R={roll} -> "
                    f"Command P={cmd_pitch:.1f}, R={cmd_roll:.1f}"
                )

                g.move(cmd_pitch, cmd_roll, float(yaw))
                time.sleep(settle_seconds)

                frame = capture_single_frame(cap, flush_count=flush_count)
                base = f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}"
                raw_path = images_dir / f"{base}.{image_format}"

                if image_format.lower() == "webp":
                    save_webp(raw_path, frame)
                else:
                    ok = cv2.imwrite(str(raw_path), frame)
                    if not ok:
                        raise RuntimeError(f"Failed to save image: {raw_path}")

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                overlay = frame.copy()
                found_any = False
                # Preview only: try several common board sizes so the operator
                # gets feedback even if the exact board size is misconfigured.
                tried_sizes = [(9, 6), (7, 7), (9, 9), (8, 6)]
                for board_size in tried_sizes:
                    found, corners = cv2.findChessboardCorners(
                        gray,
                        board_size,
                        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
                    )
                    if found:
                        cv2.drawChessboardCorners(overlay, board_size, corners, found)
                        found_any = True
                        break

                if not found_any:
                    cv2.putText(
                        overlay,
                        "CHECKERBOARD NOT FOUND (preview)",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imwrite(str(debug_dir / f"{base}_debug.png"), overlay)

            print("Returning home...")
            g.home()
            print("Turning light off...")
            g.lights_off()
            print("Intrinsics image capture complete.")
    finally:
        cap.release()


def calibrate_intrinsics(
    images_dir: Path,
    debug_dir: Path,
    output_file: Path,
    summary_file: Path,
    board_cols: int,
    board_rows: int,
    square_size_mm: float,
) -> None:
    """Stage 1: compute camera intrinsics from captured checkerboard images.

    Detects the board in each image, runs ``cv2.calibrateCamera``, records the
    per-view reprojection error, and writes the camera matrix / distortion
    coefficients to ``intrinsics.npz`` (plus a JSON summary). Requires at least
    8 valid views.
    """
    ensure_dir(debug_dir)
    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    objp = build_object_points(board_cols, board_rows, square_size_mm)
    objpoints = []
    imgpoints = []
    used_files = []
    rejected_files = []
    image_size = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            rejected_files.append({"file": path.name, "reason": "Could not read image"})
            continue

        if image_size is None:
            image_size = (img.shape[1], img.shape[0])

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners, detector_name = _detect_checkerboard_sb(gray, (board_cols, board_rows))

        overlay = img.copy()
        if not found or corners is None:
            rejected_files.append({"file": path.name, "reason": "Checkerboard not found"})
            cv2.putText(overlay, "NOT FOUND", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(debug_dir / f"{path.stem}_reject.png"), overlay)
            continue

        corners_refined = corners if detector_name == "SB" else cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        cv2.drawChessboardCorners(overlay, (board_cols, board_rows), corners_refined, found)
        cv2.putText(overlay, f"Detector: {detector_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imwrite(str(debug_dir / f"{path.stem}_ok.png"), overlay)

        objpoints.append(objp.copy())
        imgpoints.append(corners_refined)
        used_files.append(path.name)

    if len(objpoints) < 8:
        raise RuntimeError(f"Only {len(objpoints)} valid calibration images found. Use at least 8-12 good views.")
    assert image_size is not None

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    reprojection_errors = []
    total_error = 0.0
    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        err = cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
        reprojection_errors.append(float(err))
        total_error += err

    mean_reproj = float(total_error / len(objpoints))
    np.savez(
        str(output_file),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_width=image_size[0],
        image_height=image_size[1],
        rms=float(rms),
        mean_reprojection_error=mean_reproj,
        board_cols=board_cols,
        board_rows=board_rows,
        square_size_mm=float(square_size_mm),
        used_files=np.array(used_files, dtype=object),
        reprojection_errors=np.array(reprojection_errors, dtype=np.float64),
    )
    summary = {
        "output_file": str(output_file),
        "rms": float(rms),
        "mean_reprojection_error": mean_reproj,
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "valid_image_count": len(used_files),
        "rejected_image_count": len(rejected_files),
        "used_files": used_files,
        "rejected_files": rejected_files,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# =============================================================================
# Stage 2 - Ring-boundary detection helpers (produces boundary.npz)
#
# NOTE: several helpers below (_summarise_boundary_pose_table,
# _pose_prior_from_machine, _ellipse_radius_at_angle,
# _boundary_by_machine_pose_rays, _draw_boundary_machine_rays_debug) are defined
# twice. In Python the SECOND definition of each wins at import time, so the
# later copies are the ones actually used. The earlier copies are retained here
# (do not reorder/remove) to keep the diff minimal.
# =============================================================================


def _summarise_boundary_pose_table(rows: list[dict[str, float | int | str | bool]]) -> dict[str, object]:
    """Summarise a boundary pose table: which target poses lack a valid
    detection, and global spread stats (centre std, axis-length ranges) over the
    valid detections. (Superseded by the identical later definition.)"""
    valid = [r for r in rows if r.get("boundary_projected", False)]
    unique_targets = sorted({(int(r.get("yaw_target_deg", 0)), int(r.get("pitch_target_deg", 0)), int(r.get("roll_target_deg", 0))) for r in rows})
    valid_targets = {(int(r.get("yaw_target_deg", 0)), int(r.get("pitch_target_deg", 0)), int(r.get("roll_target_deg", 0))) for r in valid}
    missing = [
        {"yaw_target_deg": y, "pitch_target_deg": p, "roll_target_deg": r}
        for (y, p, r) in unique_targets if (y, p, r) not in valid_targets
    ]
    out = {
        "missing_pose_count": len(missing),
        "missing_poses": missing,
        "interpolated_pose_count_estimate": len(missing),
    }
    if valid:
        centers_x = np.array([float(r["center_x_px"]) for r in valid], dtype=np.float64)
        centers_y = np.array([float(r["center_y_px"]) for r in valid], dtype=np.float64)
        major = np.array([float(r["major_diam_px"]) for r in valid], dtype=np.float64)
        minor = np.array([float(r["minor_diam_px"]) for r in valid], dtype=np.float64)
        out["global_stats"] = {
            "center_x_std_px": float(np.std(centers_x)),
            "center_y_std_px": float(np.std(centers_y)),
            "major_diam_range_px": [float(np.min(major)), float(np.max(major))],
            "minor_diam_range_px": [float(np.min(minor)), float(np.max(minor))],
        }
    return out






def _pose_prior_from_machine(
    image_shape: tuple[int, int],
    pitch_deg: float,
    roll_deg: float,
) -> dict[str, float]:
    """
    Build a deliberately oversized approximate ellipse from the commanded machine orientation.
    This is only a search prior for the ray casting, not the final fitted boundary.
    """
    h, w = image_shape[:2]
    cx = 0.5 * w
    cy = 0.5 * h

    # Base apparent disk size for this camera/setup.
    base_major = 0.43 * w

    # Combined tilt magnitude controls apparent minor axis shrinkage.
    tilt_mag = float(np.hypot(pitch_deg, roll_deg))
    tilt_mag = min(tilt_mag, 70.0)
    minor_scale = max(0.52, math.cos(math.radians(0.95 * tilt_mag)))

    major = 2 * base_major
    minor = 2 * base_major * minor_scale

    # Approximate orientation from machine pitch/roll direction.
    # This is a prior only; final ellipse comes from ray-hit points.
    angle = float((math.degrees(math.atan2(roll_deg if abs(roll_deg) > 1e-6 else 0.0,
                                           pitch_deg if abs(pitch_deg) > 1e-6 else 1e-6)) + 90.0) % 180.0)

    return {
        "center_x_px": float(cx),
        "center_y_px": float(cy),
        "major_diam_px": float(major),
        "minor_diam_px": float(minor),
        "ellipse_angle_deg": float(angle),
    }


def _ellipse_radius_at_angle(major_diam_px: float, minor_diam_px: float, theta_rel: float) -> float:
    """Polar radius of an ellipse at angle ``theta_rel`` relative to its major axis.
    Used to place the ray-search band along the tilted prior ellipse."""
    a = max(1e-6, 0.5 * float(major_diam_px))
    b = max(1e-6, 0.5 * float(minor_diam_px))
    ct = math.cos(theta_rel)
    st = math.sin(theta_rel)
    denom = math.sqrt((b * ct) ** 2 + (a * st) ** 2)
    if denom < 1e-9:
        return max(a, b)
    return (a * b) / denom


def _boundary_by_machine_pose_rays(
    image_bgr: np.ndarray,
    pitch_deg: float,
    roll_deg: float,
) -> tuple[Optional[dict[str, float]], dict[str, object]]:
    """
    Use machine orientation to form an oversized ellipse prior.
    Cast rays FROM THE CENTER toward the edge of that oversized ellipse and only
    use ray-hit points to determine the final boundary ellipse.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    prior = _pose_prior_from_machine((h, w), pitch_deg, roll_deg)
    cx = float(prior["center_x_px"])
    cy = float(prior["center_y_px"])
    major = float(prior["major_diam_px"])
    minor = float(prior["minor_diam_px"])
    angle_deg = float(prior["ellipse_angle_deg"])
    angle_rad = math.radians(angle_deg)

    ray_pts: list[tuple[float, float]] = []
    ray_scores: list[float] = []
    ray_segments: list[tuple[tuple[int, int], tuple[int, int]]] = []

    for theta in np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False):
        ux = math.cos(theta)
        uy = math.sin(theta)

        theta_rel = theta - angle_rad
        r_prior = _ellipse_radius_at_angle(major, minor, theta_rel)

        # Search only near the oversized prior edge.
        r_start = max(10, int(0.84 * r_prior))
        r_end = min(int(1.08 * r_prior), int(0.95 * np.hypot(w, h)))

        ray_segments.append(((int(round(cx)), int(round(cy))),
                             (int(round(cx + ux * r_end)), int(round(cy + uy * r_end)))))

        best_score = -1e9
        best_pt = None

        for r in range(r_start, r_end + 1):
            x = cx + ux * r
            y = cy + uy * r
            ix = int(round(x))
            iy = int(round(y))
            if ix < 2 or ix >= w - 2 or iy < 2 or iy >= h - 2:
                continue

            radial_grad = abs(float(gx[iy, ix] * ux + gy[iy, ix] * uy))
            grad_mag = float((gx[iy, ix] ** 2 + gy[iy, ix] ** 2) ** 0.5)

            in_r = max(0, r - 6)
            out_r = min(r_end, r + 6)
            in_x = int(round(cx + ux * in_r))
            in_y = int(round(cy + uy * in_r))
            out_x = int(round(cx + ux * out_r))
            out_y = int(round(cy + uy * out_r))

            if 0 <= in_x < w and 0 <= in_y < h and 0 <= out_x < w and 0 <= out_y < h:
                contrast = float(gray[in_y, in_x]) - float(gray[out_y, out_x])
            else:
                contrast = 0.0

            score = 1.35 * radial_grad + 0.8 * grad_mag + 1.15 * max(0.0, contrast)

            # If scores are similar, prefer the OUTER hit.
            if score > best_score + 1e-6 or (best_pt is not None and score >= 0.92 * best_score and r > np.hypot(best_pt[0] - cx, best_pt[1] - cy)):
                best_score = score
                best_pt = (float(x), float(y))

        if best_pt is not None and best_score > 28.0:
            ray_pts.append(best_pt)
            ray_scores.append(best_score)

    if len(ray_pts) < 30:
        dbg = {
            "prior": prior,
            "ray_segments": ray_segments,
            "ray_points": [],
            "used_points": [],
            "reason": f"too few ray points: {len(ray_pts)}",
        }
        return None, dbg

    pts = np.array(ray_pts, dtype=np.float32)
    scores = np.array(ray_scores, dtype=np.float32)

    # Robust cleanup around the known center.
    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    med_r = float(np.median(radii))
    mad_r = float(np.median(np.abs(radii - med_r))) + 1e-6
    keep = np.abs(radii - med_r) < max(10.0, 2.5 * mad_r)
    keep &= scores >= np.quantile(scores, 0.30)
    pts2 = pts[keep]
    if pts2.shape[0] < 20:
        pts2 = pts

    try:
        (fx, fy), (d1, d2), fangle = cv2.fitEllipse(pts2.reshape(-1, 1, 2))
    except cv2.error:
        dbg = {
            "prior": prior,
            "ray_segments": ray_segments,
            "ray_points": [tuple(map(float, p)) for p in pts],
            "used_points": [tuple(map(float, p)) for p in pts2],
            "reason": "fitEllipse failed",
        }
        return None, dbg

    major_fit = float(max(d1, d2))
    minor_fit = float(min(d1, d2))
    angle_fit = float(fangle if d1 >= d2 else (fangle + 90.0))

    ellipse_params = {
        "center_x_px": float(fx),
        "center_y_px": float(fy),
        "major_diam_px": major_fit,
        "minor_diam_px": minor_fit,
        "ellipse_angle_deg": float(angle_fit % 180.0),
        "circle_radius_mm": 50.0,
    }
    dbg = {
        "prior": prior,
        "ray_segments": ray_segments,
        "ray_points": [tuple(map(float, p)) for p in pts],
        "used_points": [tuple(map(float, p)) for p in pts2],
        "reason": "",
    }
    return ellipse_params, dbg


def _draw_boundary_machine_rays_debug(
    image_bgr: np.ndarray,
    ellipse_params: Optional[dict[str, float]],
    debug_state: dict[str, object],
    status_text: str,
) -> np.ndarray:
    """Debug overlay for the machine-pose ray boundary finder: draws the prior
    ellipse (blue), the ray-hit points (red), the fitted ellipse (green) and a
    status caption onto a copy of the frame."""
    out = image_bgr.copy()

    prior = debug_state.get("prior", None)
    if isinstance(prior, dict):
        try:
            pcx = int(round(float(prior.get("center_x_px", out.shape[1] * 0.5))))
            pcy = int(round(float(prior.get("center_y_px", out.shape[0] * 0.5))))
            pmaj = int(round(float(prior.get("major_diam_px", 0.0)) / 2.0))
            pmin = int(round(float(prior.get("minor_diam_px", 0.0)) / 2.0))
            pang = float(prior.get("ellipse_angle_deg", 0.0))
            if pmaj > 0 and pmin > 0:
                cv2.ellipse(out, (pcx, pcy), (pmaj, pmin), pang, 0, 360, (255, 0, 0), 2)
        except Exception:
            pass

    for pt in debug_state.get("ray_points", []) or []:
        try:
            x, y = pt
            cv2.circle(out, (int(round(float(x))), int(round(float(y)))), 3, (0, 0, 255), -1)
        except Exception:
            pass

    if ellipse_params is not None and isinstance(ellipse_params, dict):
        try:
            ecx = int(round(float(ellipse_params.get("center_x_px", 0.0))))
            ecy = int(round(float(ellipse_params.get("center_y_px", 0.0))))
            emaj = int(round(float(ellipse_params.get("major_diam_px", 0.0)) / 2.0))
            emin = int(round(float(ellipse_params.get("minor_diam_px", 0.0)) / 2.0))
            eang = float(ellipse_params.get("ellipse_angle_deg", 0.0))
            if emaj > 0 and emin > 0:
                cv2.ellipse(out, (ecx, ecy), (emaj, emin), eang, 0, 360, (0, 255, 0), 2)
        except Exception:
            pass

    cv2.putText(out, status_text, (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return out

# --- Active (second) copies of the boundary helpers; these override the earlier ones ---

def _summarise_boundary_pose_table(rows: list[dict[str, float | int | str | bool]]) -> dict[str, object]:
    """Summarise a boundary pose table (active definition): list target poses
    with no valid detection and report global spread stats (centre std and
    axis-length ranges) over the valid detections."""
    valid = [r for r in rows if r.get("boundary_projected", False)]
    unique_targets = sorted({(int(r.get("yaw_target_deg", 0)), int(r.get("pitch_target_deg", 0)), int(r.get("roll_target_deg", 0))) for r in rows})
    valid_targets = {(int(r.get("yaw_target_deg", 0)), int(r.get("pitch_target_deg", 0)), int(r.get("roll_target_deg", 0))) for r in valid}
    missing = [
        {"yaw_target_deg": y, "pitch_target_deg": p, "roll_target_deg": r}
        for (y, p, r) in unique_targets if (y, p, r) not in valid_targets
    ]
    out = {
        "missing_pose_count": len(missing),
        "missing_poses": missing,
        "interpolated_pose_count_estimate": len(missing),
    }
    if valid:
        centers_x = np.array([float(r["center_x_px"]) for r in valid], dtype=np.float64)
        centers_y = np.array([float(r["center_y_px"]) for r in valid], dtype=np.float64)
        major = np.array([float(r["major_diam_px"]) for r in valid], dtype=np.float64)
        minor = np.array([float(r["minor_diam_px"]) for r in valid], dtype=np.float64)
        out["global_stats"] = {
            "center_x_std_px": float(np.std(centers_x)),
            "center_y_std_px": float(np.std(centers_y)),
            "major_diam_range_px": [float(np.min(major)), float(np.max(major))],
            "minor_diam_range_px": [float(np.min(minor)), float(np.max(minor))],
        }
    return out






def _pose_prior_from_machine(
    image_shape: tuple[int, int],
    pitch_deg: float,
    roll_deg: float,
) -> dict[str, float]:
    """
    Build a deliberately oversized approximate ellipse from the commanded machine orientation.
    This is only a search prior for the ray casting, not the final fitted boundary.
    """
    h, w = image_shape[:2]
    cx = 0.5 * w
    cy = 0.5 * h

    # Base apparent disk size for this camera/setup.
    base_major = 0.5 * w

    # Combined tilt magnitude controls apparent minor axis shrinkage.
    tilt_mag = float(np.hypot(pitch_deg, roll_deg))
    tilt_mag = min(tilt_mag, 70.0)
    minor_scale = max(0.52, math.cos(math.radians(0.95 * tilt_mag)))

    major = 1.10 * base_major
    minor = 1.10 * base_major * minor_scale

    # Approximate orientation from machine pitch/roll direction.
    # This is a prior only; final ellipse comes from ray-hit points.
    # One image axis is mirrored relative to the machine frame.
    # Flip the roll sign when converting the filename pose into the prior-ellipse angle.
    angle = float((math.degrees(math.atan2((-roll_deg) if abs(roll_deg) > 1e-6 else 0.0,
                                           pitch_deg if abs(pitch_deg) > 1e-6 else 1e-6)) + 90.0) % 180.0)

    return {
        "center_x_px": float(cx),
        "center_y_px": float(cy),
        "major_diam_px": float(major),
        "minor_diam_px": float(minor),
        "ellipse_angle_deg": float(angle),
    }


def _ellipse_radius_at_angle(major_diam_px: float, minor_diam_px: float, theta_rel: float) -> float:
    """Polar radius of an ellipse at angle ``theta_rel`` relative to its major axis.
    Used to place the ray-search band along the tilted prior ellipse."""
    a = max(1e-6, 0.5 * float(major_diam_px))
    b = max(1e-6, 0.5 * float(minor_diam_px))
    ct = math.cos(theta_rel)
    st = math.sin(theta_rel)
    denom = math.sqrt((b * ct) ** 2 + (a * st) ** 2)
    if denom < 1e-9:
        return max(a, b)
    return (a * b) / denom


def _boundary_by_machine_pose_rays(
    image_bgr: np.ndarray,
    pitch_deg: float,
    roll_deg: float,
) -> tuple[Optional[dict[str, float]], dict[str, object]]:
    """
    Use machine orientation to form an oversized ellipse prior.
    Cast rays FROM THE CENTER toward the edge of that oversized ellipse and only
    use ray-hit points to determine the final boundary ellipse.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 1.5)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    prior = _pose_prior_from_machine((h, w), pitch_deg, roll_deg)
    cx = float(prior["center_x_px"])
    cy = float(prior["center_y_px"])
    major = float(prior["major_diam_px"])
    minor = float(prior["minor_diam_px"])
    angle_deg = float(prior["ellipse_angle_deg"])
    angle_rad = math.radians(angle_deg)

    ray_pts: list[tuple[float, float]] = []
    ray_scores: list[float] = []
    ray_segments: list[tuple[tuple[int, int], tuple[int, int]]] = []

    for theta in np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False):
        ux = math.cos(theta)
        uy = math.sin(theta)

        theta_rel = theta - angle_rad
        r_prior = _ellipse_radius_at_angle(major, minor, theta_rel)

        # Search only near the oversized prior edge.
        r_start = max(10, int(0.84 * r_prior))
        r_end = min(int(1.08 * r_prior), int(0.95 * np.hypot(w, h)))

        ray_segments.append(((int(round(cx)), int(round(cy))),
                             (int(round(cx + ux * r_end)), int(round(cy + uy * r_end)))))

        best_score = -1e9
        best_pt = None

        for r in range(r_start, r_end + 1):
            x = cx + ux * r
            y = cy + uy * r
            ix = int(round(x))
            iy = int(round(y))
            if ix < 2 or ix >= w - 2 or iy < 2 or iy >= h - 2:
                continue

            radial_grad = abs(float(gx[iy, ix] * ux + gy[iy, ix] * uy))
            grad_mag = float((gx[iy, ix] ** 2 + gy[iy, ix] ** 2) ** 0.5)

            in_r = max(0, r - 6)
            out_r = min(r_end, r + 6)
            in_x = int(round(cx + ux * in_r))
            in_y = int(round(cy + uy * in_r))
            out_x = int(round(cx + ux * out_r))
            out_y = int(round(cy + uy * out_r))

            if 0 <= in_x < w and 0 <= in_y < h and 0 <= out_x < w and 0 <= out_y < h:
                contrast = float(gray[in_y, in_x]) - float(gray[out_y, out_x])
            else:
                contrast = 0.0

            score = 1.35 * radial_grad + 0.8 * grad_mag + 1.15 * max(0.0, contrast)

            # If scores are similar, prefer the OUTER hit.
            if score > best_score + 1e-6 or (best_pt is not None and score >= 0.92 * best_score and r > np.hypot(best_pt[0] - cx, best_pt[1] - cy)):
                best_score = score
                best_pt = (float(x), float(y))

        if best_pt is not None and best_score > 28.0:
            ray_pts.append(best_pt)
            ray_scores.append(best_score)

    if len(ray_pts) < 30:
        dbg = {
            "prior": prior,
            "ray_segments": ray_segments,
            "ray_points": [],
            "used_points": [],
            "reason": f"too few ray points: {len(ray_pts)}",
        }
        return None, dbg

    pts = np.array(ray_pts, dtype=np.float32)
    scores = np.array(ray_scores, dtype=np.float32)

    # Robust cleanup around the known center.
    radii = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    med_r = float(np.median(radii))
    mad_r = float(np.median(np.abs(radii - med_r))) + 1e-6
    keep = np.abs(radii - med_r) < max(10.0, 2.5 * mad_r)
    keep &= scores >= np.quantile(scores, 0.30)
    pts2 = pts[keep]
    if pts2.shape[0] < 20:
        pts2 = pts

    try:
        (fx, fy), (d1, d2), fangle = cv2.fitEllipse(pts2.reshape(-1, 1, 2))
    except cv2.error:
        dbg = {
            "prior": prior,
            "ray_segments": ray_segments,
            "ray_points": [tuple(map(float, p)) for p in pts],
            "used_points": [tuple(map(float, p)) for p in pts2],
            "reason": "fitEllipse failed",
        }
        return None, dbg

    major_fit = float(max(d1, d2))
    minor_fit = float(min(d1, d2))
    angle_fit = float(fangle if d1 >= d2 else (fangle + 90.0))

    ellipse_params = {
        "center_x_px": float(fx),
        "center_y_px": float(fy),
        "major_diam_px": major_fit,
        "minor_diam_px": minor_fit,
        "ellipse_angle_deg": float(angle_fit % 180.0),
        "circle_radius_mm": 50.0,
    }
    dbg = {
        "prior": prior,
        "ray_segments": ray_segments,
        "ray_points": [tuple(map(float, p)) for p in pts],
        "used_points": [tuple(map(float, p)) for p in pts2],
        "reason": "",
    }
    return ellipse_params, dbg


def _draw_boundary_machine_rays_debug(
    image_bgr: np.ndarray,
    ellipse_params: Optional[dict[str, float]],
    debug_state: dict[str, object],
    status_text: str,
) -> np.ndarray:
    """Debug overlay for the machine-pose ray boundary finder: draws the prior
    ellipse (blue), the ray-hit points (red), the fitted ellipse (green) and a
    status caption onto a copy of the frame."""
    out = image_bgr.copy()

    prior = debug_state.get("prior", None)
    if isinstance(prior, dict):
        try:
            pcx = int(round(float(prior.get("center_x_px", out.shape[1] * 0.5))))
            pcy = int(round(float(prior.get("center_y_px", out.shape[0] * 0.5))))
            pmaj = int(round(float(prior.get("major_diam_px", 0.0)) / 2.0))
            pmin = int(round(float(prior.get("minor_diam_px", 0.0)) / 2.0))
            pang = float(prior.get("ellipse_angle_deg", 0.0))
            if pmaj > 0 and pmin > 0:
                cv2.ellipse(out, (pcx, pcy), (pmaj, pmin), pang, 0, 360, (255, 0, 0), 2)
        except Exception:
            pass

    for pt in debug_state.get("ray_points", []) or []:
        try:
            x, y = pt
            cv2.circle(out, (int(round(float(x))), int(round(float(y)))), 3, (0, 0, 255), -1)
        except Exception:
            pass

    if ellipse_params is not None and isinstance(ellipse_params, dict):
        try:
            ecx = int(round(float(ellipse_params.get("center_x_px", 0.0))))
            ecy = int(round(float(ellipse_params.get("center_y_px", 0.0))))
            emaj = int(round(float(ellipse_params.get("major_diam_px", 0.0)) / 2.0))
            emin = int(round(float(ellipse_params.get("minor_diam_px", 0.0)) / 2.0))
            eang = float(ellipse_params.get("ellipse_angle_deg", 0.0))
            if emaj > 0 and emin > 0:
                cv2.ellipse(out, (ecx, ecy), (emaj, emin), eang, 0, 360, (0, 255, 0), 2)
        except Exception:
            pass

    cv2.putText(out, status_text, (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def _detect_yellow_blob_ellipse(
    image_bgr: np.ndarray,
) -> tuple[Optional[dict[str, float]], dict[str, object]]:
    """Detect the yellow sample disk and fit an ellipse to it.

    HSV-thresholds a broad yellow range, cleans the mask morphologically, then
    fits an ellipse to the best contour (scored by area, ellipse fill ratio and
    proximity to the image centre). Returns (ellipse_params_or_None, debug_state).
    This is the detector used by the current (non-legacy) boundary stage.
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Broad yellow range so it still works under imperfect lighting.
    lower = np.array([15, 60, 40], dtype=np.uint8)
    upper = np.array([45, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, {"mask": mask, "reason": "No yellow blob found"}

    best = None
    best_score = -1.0
    min_area = 0.02 * h * w
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or len(c) < 5:
            continue
        try:
            (center, axes, angle_deg) = cv2.fitEllipse(c)
        except cv2.error:
            continue

        x, y = center
        d1, d2 = axes
        major = float(max(d1, d2))
        minor = float(min(d1, d2))
        if major <= 0.0 or minor <= 0.0:
            continue

        ellipse_area = np.pi * 0.25 * major * minor
        fill_ratio = area / max(ellipse_area, 1.0)
        center_penalty = 0.0015 * ((x - 0.5 * w) ** 2 + (y - 0.5 * h) ** 2)
        score = area * min(fill_ratio, 1.25) - center_penalty
        if score > best_score:
            best_score = score
            best = (c, float(x), float(y), major, minor, float(angle_deg if d1 >= d2 else angle_deg + 90.0), area)

    if best is None:
        return None, {"mask": mask, "reason": "Yellow blob found but ellipse fit failed"}

    contour, cx, cy, major, minor, angle_deg, area = best
    ellipse_params = {
        "center_x_px": cx,
        "center_y_px": cy,
        "major_diam_px": major,
        "minor_diam_px": minor,
        "ellipse_angle_deg": float(angle_deg % 180.0),
        "circle_radius_mm": 50.0,
    }
    return ellipse_params, {"mask": mask, "contour": contour, "reason": ""}


def _draw_boundary_blob_debug(
    image_bgr: np.ndarray,
    ellipse_params: Optional[dict[str, float]],
    debug_state: dict[str, object],
    status_text: str,
) -> np.ndarray:
    """Debug overlay for the yellow-blob detector: tints the mask, draws the
    selected contour and fitted ellipse, and adds a status caption."""
    out = image_bgr.copy()

    mask = debug_state.get("mask", None)
    if isinstance(mask, np.ndarray) and mask.size:
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_vis[:, :, 1] = np.maximum(mask_vis[:, :, 1], mask)
        out = cv2.addWeighted(out, 0.8, mask_vis, 0.2, 0.0)

    contour = debug_state.get("contour", None)
    if isinstance(contour, np.ndarray) and contour.size:
        cv2.drawContours(out, [contour.astype(np.int32)], -1, (0, 255, 255), 2)

    if ellipse_params is not None:
        ecx = int(round(float(ellipse_params["center_x_px"])))
        ecy = int(round(float(ellipse_params["center_y_px"])))
        emaj = max(1, int(round(float(ellipse_params["major_diam_px"]) * 0.5)))
        emin = max(1, int(round(float(ellipse_params["minor_diam_px"]) * 0.5)))
        eang = float(ellipse_params["ellipse_angle_deg"])
        cv2.ellipse(out, (ecx, ecy), (emaj, emin), eang, 0, 360, (0, 255, 0), 2)
        cv2.circle(out, (ecx, ecy), 4, (0, 0, 255), -1)

    cv2.putText(out, status_text, (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return out


# =============================================================================
# Stage 3 - Dense homography, and boundary/homography capture routines
# =============================================================================


def capture_homography_with_machine(
    images_dir: Path,
    debug_dir: Path,
    light_percent: float,
    settle_seconds: float,
    yaw_angles: tuple[int, ...],
    pitch_angles: tuple[int, ...],
    roll_angles: tuple[int, ...],
    axis_rotation_mode: str,
    cam_cfg: CameraConfig,
    board_cols: int,
    board_rows: int,
    flush_count: int = 5,
    image_format: str = "png",
) -> None:
    """Capture raw homography images by sweeping the gimbal in serpentine order.

    Saves one checkerboard frame per (yaw, pitch, roll) pose plus a detection
    debug overlay. The images feed ``calibrate_homography_from_images``.
    """
    ensure_dir(images_dir)
    ensure_dir(debug_dir)

    cap = open_camera(cam_cfg)
    try:
        with IceGimbal(auto_connect=True, timeout=1.0, move_timeout=25.0, reset_delay_s=2.0) as g:
            print("Homography capture handshake:", g.handshake("homography_capture"))
            print(f"Setting light to {light_percent}%...")
            g.set_light(light_percent)

            frozen = stabilise_camera_settings(cap, cam_cfg)
            print(f"Frozen settings: {frozen}")

            print("Zeroing yaw...")
            g.zero_yaw()

            total_positions = len(yaw_angles) * len(pitch_angles) * len(roll_angles)
            board_size = (int(board_cols), int(board_rows))
            print(f"Total homography capture positions: {total_positions}")

            for idx, (yaw, pitch, roll) in enumerate(
                generate_serpentine_positions(yaw_angles, pitch_angles, roll_angles),
                start=1,
            ):
                cmd_pitch, cmd_roll = map_sample_axes_to_gimbal(float(pitch), float(roll), rotation_mode=axis_rotation_mode)
                print(f"[{idx}/{total_positions}] Target Y={yaw}, P={pitch}, R={roll} -> Command P={cmd_pitch:.1f}, R={cmd_roll:.1f}")

                g.move(cmd_pitch, cmd_roll, float(yaw))
                time.sleep(settle_seconds)

                frame = capture_single_frame(cap, flush_count=flush_count)
                base = f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}"
                raw_path = images_dir / f"{base}.{image_format}"

                if image_format.lower() == "webp":
                    save_webp(raw_path, frame)
                else:
                    ok = cv2.imwrite(str(raw_path), frame)
                    if not ok:
                        raise RuntimeError(f"Failed to save image: {raw_path}")

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners, detector_name = _detect_checkerboard_sb(gray, board_size)
                overlay = frame.copy()
                if found and corners is not None:
                    cv2.drawChessboardCorners(overlay, board_size, corners, found)
                    status = f"CHECKERBOARD FOUND ({detector_name})"
                else:
                    status = "CHECKERBOARD NOT FOUND"
                cv2.putText(overlay, status, (20, overlay.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imwrite(str(debug_dir / f"{base}_debug.png"), overlay)

            print("Returning home...")
            g.home()
            print("Turning light off...")
            g.lights_off()
            print("Homography image capture complete.")
    finally:
        cap.release()


def capture_boundary_with_machine(
    images_dir: Path,
    debug_dir: Path,
    light_percent: float,
    settle_seconds: float,
    yaw_angles: tuple[int, ...],
    pitch_angles: tuple[int, ...],
    roll_angles: tuple[int, ...],
    axis_rotation_mode: str,
    cam_cfg: CameraConfig,
    flush_count: int = 5,
    image_format: str = "png",
) -> None:
    """Capture raw boundary images by sweeping the gimbal in serpentine order.

    Saves one frame per (yaw, pitch, roll) pose plus a yellow-blob detection
    debug overlay. The images feed ``calibrate_boundary_from_images``.
    """
    ensure_dir(images_dir)
    ensure_dir(debug_dir)

    cap = open_camera(cam_cfg)
    try:
        with IceGimbal(auto_connect=True, timeout=1.0, move_timeout=25.0, reset_delay_s=2.0) as g:
            print("Boundary capture handshake:", g.handshake("boundary_capture"))
            print(f"Setting light to {light_percent}%...")
            g.set_light(light_percent)

            frozen = stabilise_camera_settings(cap, cam_cfg)
            print(f"Frozen settings: {frozen}")

            print("Zeroing yaw...")
            g.zero_yaw()

            total_positions = len(yaw_angles) * len(pitch_angles) * len(roll_angles)
            print(f"Total boundary capture positions: {total_positions}")

            for idx, (yaw, pitch, roll) in enumerate(
                generate_serpentine_positions(yaw_angles, pitch_angles, roll_angles),
                start=1,
            ):
                cmd_pitch, cmd_roll = map_sample_axes_to_gimbal(
                    float(pitch),
                    float(roll),
                    rotation_mode=axis_rotation_mode,
                )

                print(
                    f"[{idx}/{total_positions}] "
                    f"Target Y={yaw}, P={pitch}, R={roll} -> "
                    f"Command P={cmd_pitch:.1f}, R={cmd_roll:.1f}"
                )

                g.move(cmd_pitch, cmd_roll, float(yaw))
                time.sleep(settle_seconds)

                frame = capture_single_frame(cap, flush_count=flush_count)
                base = f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}"
                raw_path = images_dir / f"{base}.{image_format}"

                if image_format.lower() == "webp":
                    save_webp(raw_path, frame)
                else:
                    ok = cv2.imwrite(str(raw_path), frame)
                    if not ok:
                        raise RuntimeError(f"Failed to save image: {raw_path}")

                ellipse_params, debug_state = _detect_yellow_blob_ellipse(frame)
                if ellipse_params is not None:
                    status = "YELLOW BLOB FOUND"
                else:
                    status = f"YELLOW BLOB NOT FOUND: {debug_state.get('reason', '')}"
                overlay = _draw_boundary_blob_debug(frame, ellipse_params, debug_state, status)
                cv2.imwrite(str(debug_dir / f"{base}_debug.png"), overlay)

            print("Returning home...")
            g.home()
            print("Turning light off...")
            g.lights_off()
            print("Boundary image capture complete.")
    finally:
        cap.release()


def calibrate_homography_from_images(
    images_dir: Path,
    debug_dir: Path,
    output_file: Path,
    summary_file: Path,
    intrinsics_file: Optional[Path] = None,
    board_cols: int = 9,
    board_rows: int = 9,
    square_size_mm: float = 10.0,
    reference_yaw_deg: float = 0.0,
    reference_pitch_deg: float = 0.0,
    reference_roll_deg: float = 0.0,
) -> None:
    """Stage 3: fit a per-pose homography onto a fixed canonical grid.

    For each captured image the pose is parsed from the filename, the
    checkerboard is detected (in the raw frame, or the undistorted frame if
    intrinsics are supplied), and a homography is solved that maps its corners
    onto a single centred canonical grid whose square size is fixed by the
    reference pose (or the median observed spacing). Writes the per-pose
    homography table to ``homography.npz`` plus a JSON summary.
    """
    ensure_dir(debug_dir)

    image_paths = sorted(
        [
            p for p in images_dir.iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
        ]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir} for homography calibration.")

    calibration = (
        SystemCalibration.load(intrinsics_file)
        if intrinsics_file and intrinsics_file.exists()
        else None
    )

    board_size = (int(board_cols), int(board_rows))
    pose_re = re.compile(
        r"yaw(?P<yaw>-?\d+)_pitch(?P<pitch>[+-]\d+)_roll(?P<roll>[+-]\d+)",
        re.IGNORECASE,
    )

    results = []
    detections = []
    image_width = -1
    image_height = -1

    def _estimate_step_px(src_grid: np.ndarray) -> float:
        """Mean detected checkerboard square spacing (pixels) from a corner grid,
        averaging row-direction and column-direction neighbour distances."""
        row_steps = []
        col_steps = []
        for rr in range(board_rows):
            for cc in range(board_cols - 1):
                row_steps.append(float(np.linalg.norm(src_grid[rr, cc + 1] - src_grid[rr, cc])))
        for rr in range(board_rows - 1):
            for cc in range(board_cols):
                col_steps.append(float(np.linalg.norm(src_grid[rr + 1, cc] - src_grid[rr, cc])))
        mean_row_step = float(np.mean(row_steps)) if row_steps else 40.0
        mean_col_step = float(np.mean(col_steps)) if col_steps else 40.0
        return float(0.5 * (mean_row_step + mean_col_step))

    # First pass: detect checkerboards and collect the observed spacing.
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue

        if image_width < 0 or image_height < 0:
            image_height, image_width = img.shape[:2]

        pose_match = pose_re.search(path.stem)
        if pose_match is None:
            results.append({
                "source_file": path.name,
                "checkerboard_found": False,
                "detector_name": "none",
                "debug_file": "",
                "reason": f"Could not parse yaw/pitch/roll from filename: {path.stem}",
            })
            continue

        yaw = int(pose_match.group("yaw"))
        pitch = int(pose_match.group("pitch"))
        roll = int(pose_match.group("roll"))

        frame_raw = img.copy()
        gray_raw = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2GRAY)
        found, corners, detector_name = _detect_checkerboard_sb(gray_raw, board_size)
        frame = frame_raw
        detect_path = "raw"

        if (not found or corners is None) and calibration is not None:
            frame_undist = calibration.undistort(img, crop=False)
            gray_undist = cv2.cvtColor(frame_undist, cv2.COLOR_BGR2GRAY)
            found_u, corners_u, detector_name_u = _detect_checkerboard_sb(gray_undist, board_size)
            if found_u and corners_u is not None:
                found, corners, detector_name = found_u, corners_u, detector_name_u
                frame = frame_undist
                detect_path = "undistorted"

        debug_name = f"{path.stem}_homography_debug.webp"

        out = {
            "source_file": path.name,
            "yaw_target_deg": yaw,
            "pitch_target_deg": pitch,
            "roll_target_deg": roll,
            "checkerboard_found": bool(found and corners is not None),
            "detector_name": detector_name,
            "detect_path": detect_path,
            "debug_file": debug_name,
            "reason": "",
        }

        if found and corners is not None:
            src = np.asarray(corners, dtype=np.float32).reshape(board_rows, board_cols, 2)
            step_px_obs = _estimate_step_px(src)
            detections.append({
                "frame": frame,
                "src": src,
                "src_pts": src.reshape(-1, 1, 2).astype(np.float32),
                "debug_name": debug_name,
                "out": out,
                "step_px_obs": float(step_px_obs),
            })
        else:
            out["reason"] = "checkerboard not found in raw or undistorted image"
            overlay = frame.copy()
            cv2.putText(
                overlay,
                out["reason"],
                (20, overlay.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            save_webp(debug_dir / debug_name, overlay)
            results.append(out)

    if not detections:
        raise RuntimeError("No valid homographies were produced from the captured images.")

    # Pick one FIXED canonical square size for every pose.
    ref_detection = None
    for d in detections:
        o = d["out"]
        if (
            int(o["yaw_target_deg"]) == int(reference_yaw_deg)
            and int(o["pitch_target_deg"]) == int(reference_pitch_deg)
            and int(o["roll_target_deg"]) == int(reference_roll_deg)
        ):
            ref_detection = d
            break

    if ref_detection is not None:
        canonical_square_px = float(ref_detection["step_px_obs"])
        canonical_square_source = "reference_pose"
    else:
        canonical_square_px = float(np.median([d["step_px_obs"] for d in detections]))
        canonical_square_source = "median_detected_spacing"

    grid_w = float((board_cols - 1) * canonical_square_px)
    grid_h = float((board_rows - 1) * canonical_square_px)
    origin_x = float(0.5 * (float(image_width) - grid_w))
    origin_y = float(0.5 * (float(image_height) - grid_h))

    dst_pts = []
    for rr in range(board_rows):
        for cc in range(board_cols):
            dst_pts.append([origin_x + cc * canonical_square_px, origin_y + rr * canonical_square_px])
    dst_pts = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 1, 2)

    valid = []
    for d in detections:
        frame = d["frame"]
        src_pts = d["src_pts"]
        debug_name = d["debug_name"]
        out = d["out"]

        # Exact (method=0, all-points) homography from detected corners to the
        # shared canonical grid; RMS reprojection error is recorded per pose.
        H, mask = cv2.findHomography(src_pts, dst_pts, method=0)
        if H is None:
            out["reason"] = "homography solve failed"
            overlay = frame.copy()
            cv2.putText(
                overlay,
                out["reason"],
                (20, overlay.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            save_webp(debug_dir / debug_name, overlay)
            results.append(out)
            continue

        warped = cv2.warpPerspective(
            frame,
            H,
            (int(image_width), int(image_height)),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        proj = cv2.perspectiveTransform(src_pts, H)
        err = float(np.sqrt(np.mean(np.sum((proj - dst_pts) ** 2, axis=2))))

        debug_overlay = warped.copy()
        cv2.drawChessboardCorners(debug_overlay, board_size, dst_pts.copy(), True)
        cv2.putText(
            debug_overlay,
            f"{out['detector_name']}  rms={err:.3f}px",
            (20, max(30, debug_overlay.shape[0] - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        save_webp(debug_dir / debug_name, debug_overlay)

        out["homography"] = H.tolist()
        out["rms_reproj_px"] = err
        out["output_width"] = int(image_width)
        out["output_height"] = int(image_height)
        out["step_px"] = float(canonical_square_px)
        out["step_px_observed"] = float(d["step_px_obs"])
        out["margin_x"] = float(origin_x)
        out["margin_y"] = float(origin_y)
        out["grid_origin_x"] = float(origin_x)
        out["grid_origin_y"] = float(origin_y)
        out["grid_width_px"] = float(grid_w)
        out["grid_height_px"] = float(grid_h)
        valid.append(out)
        results.append(out)

    if not valid:
        raise RuntimeError("No valid homographies were produced from the captured images.")

    np.savez(
        str(output_file),
        image_width=int(image_width),
        image_height=int(image_height),
        board_cols=int(board_cols),
        board_rows=int(board_rows),
        square_size_mm=float(square_size_mm),
        homography_output_width=int(image_width),
        homography_output_height=int(image_height),
        canonical_square_px=float(canonical_square_px),
        canonical_square_source=str(canonical_square_source),
        canonical_grid_origin_x=float(origin_x),
        canonical_grid_origin_y=float(origin_y),
        canonical_grid_width_px=float(grid_w),
        canonical_grid_height_px=float(grid_h),
        reference_pose_json=json.dumps({
            "mode": "flat_checkerboard_grid_centered",
            "yaw_target_deg": reference_yaw_deg,
            "pitch_target_deg": reference_pitch_deg,
            "roll_target_deg": reference_roll_deg,
        }),
        homography_pose_table_json=json.dumps(valid),
    )

    summary = {
        "output_file": str(output_file),
        "images_dir": str(images_dir),
        "valid_homography_count": len(valid),
        "total_images": len(results),
        "mode": "flat_checkerboard_grid_centered",
        "board_cols": int(board_cols),
        "board_rows": int(board_rows),
        "square_size_mm": float(square_size_mm),
        "homography_output_width": int(image_width),
        "homography_output_height": int(image_height),
        "canonical_square_px": float(canonical_square_px),
        "canonical_square_source": str(canonical_square_source),
        "canonical_grid_origin_x": float(origin_x),
        "canonical_grid_origin_y": float(origin_y),
        "canonical_grid_width_px": float(grid_w),
        "canonical_grid_height_px": float(grid_h),
        "results": results,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

def calibrate_boundary_from_images(
    images_dir: Path,
    debug_dir: Path,
    output_file: Path,
    summary_file: Path,
    intrinsics_file: Optional[Path] = None,
    homography_file: Optional[Path] = None,
    board_cols: int = 9,
    board_rows: int = 9,
    square_size_mm: float = 10.0,
    disk_diameter_mm: float = 100.0,
    method: str = "yellow_blob_raw",
    global_crop_strategy: str = "median",
    global_crop_radius_scale: float = 1.0,
    global_crop_margin_px: float = 0.0,
) -> None:
    """Stage 2: detect the sample-disk boundary and derive a global crop model.

    Each image is undistorted (if intrinsics given) and rectified via its
    matching homography, then the yellow disk ellipse is detected. The per-pose
    centres/radii are reduced (median or mean) to one ``rectified_global_circle_crop``
    model, and the reference (0/0/0) pose fixes the machine-frame parameters
    (ellipse reference angle, yaw sign, mount offset). Writes ``boundary.npz``
    plus a JSON summary.
    """
    ensure_dir(debug_dir)

    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}]
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir} for boundary calibration.")

    calibration = SystemCalibration.load(intrinsics_file) if intrinsics_file and intrinsics_file.exists() else None
    homography_calibration = SystemCalibration.load(homography_file) if homography_file and homography_file.exists() else None

    results: list[dict[str, float | int | str | bool]] = []
    pose_re = re.compile(r"yaw(?P<yaw>-?\d+)_pitch(?P<pitch>[+-]\d+)_roll(?P<roll>[+-]\d+)", re.IGNORECASE)
    image_width = -1
    image_height = -1

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            results.append({
                "source_file": path.name,
                "checkerboard_found": False,
                "boundary_projected": False,
                "detector_name": method,
                "ordering_variant": "unused",
                "debug_file": "",
                "reason": "Could not read image",
            })
            continue

        pose_match = pose_re.search(path.stem)
        if pose_match is None:
            results.append({
                "source_file": path.name,
                "checkerboard_found": False,
                "boundary_projected": False,
                "detector_name": method,
                "ordering_variant": "unused",
                "debug_file": "",
                "reason": f"Could not parse yaw/pitch/roll from filename: {path.stem}",
            })
            continue

        yaw = int(pose_match.group("yaw"))
        pitch = int(pose_match.group("pitch"))
        roll = int(pose_match.group("roll"))

        frame = calibration.undistort(img, crop=False) if calibration is not None else img.copy()
        rectified = frame.copy()
        rectified_reason = ""
        if homography_calibration is not None:
            pose_row = homography_calibration.lookup_homography_pose(float(yaw), float(pitch), float(roll))
            if pose_row is None or pose_row.get("homography") is None:
                rectified_reason = "No exact homography calibration match for this pose"
            else:
                H = np.asarray(pose_row.get("homography"), dtype=np.float32)
                out_w = int(pose_row.get("output_width", frame.shape[1]))
                out_h = int(pose_row.get("output_height", frame.shape[0]))
                rectified = cv2.warpPerspective(
                    frame,
                    H,
                    (out_w, out_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )

        if image_width < 0 or image_height < 0:
            image_height, image_width = rectified.shape[:2]

        ellipse_params = None
        debug_state = {"reason": rectified_reason}
        if not rectified_reason:
            ellipse_params, debug_state = _detect_yellow_blob_ellipse(rectified)
        reason = "" if ellipse_params is not None else str(debug_state.get("reason", "yellow blob detection failed"))

        debug_name = f"{path.stem}_boundary_debug.webp"
        status_text = "boundary=global_crop_rectified" if ellipse_params is not None else f"reject: {reason}"
        debug_overlay = _draw_boundary_blob_debug(rectified, ellipse_params, debug_state, status_text)
        save_webp(debug_dir / debug_name, debug_overlay)

        row = {
            "source_file": path.name,
            "yaw_target_deg": int(yaw),
            "pitch_target_deg": int(pitch),
            "roll_target_deg": int(roll),
            "checkerboard_found": False,
            "boundary_projected": ellipse_params is not None,
            "detector_name": method,
            "ordering_variant": "unused",
            "debug_file": debug_name,
            "reason": reason,
        }
        if ellipse_params is not None:
            row.update(ellipse_params)
            row["radius_px"] = float(0.25 * (float(ellipse_params["major_diam_px"]) + float(ellipse_params["minor_diam_px"])))
        results.append(row)

    valid = [r for r in results if r.get("boundary_projected", False)]
    if not valid:
        raise RuntimeError("No valid boundary calibrations were produced from the captured images.")

    centers_x = np.array([float(r["center_x_px"]) for r in valid], dtype=np.float64)
    centers_y = np.array([float(r["center_y_px"]) for r in valid], dtype=np.float64)
    radii = np.array([float(r.get("radius_px", 0.25 * (float(r["major_diam_px"]) + float(r["minor_diam_px"])))) for r in valid], dtype=np.float64)

    strategy = str(global_crop_strategy).strip().lower()
    if strategy not in {"median", "mean"}:
        raise ValueError(f"Unsupported global_crop_strategy: {global_crop_strategy}")
    if strategy == "mean":
        crop_center_x = float(np.mean(centers_x))
        crop_center_y = float(np.mean(centers_y))
        crop_radius = float(np.mean(radii))
    else:
        crop_center_x = float(np.median(centers_x))
        crop_center_y = float(np.median(centers_y))
        crop_radius = float(np.median(radii))

    crop_radius = float(crop_radius) * float(global_crop_radius_scale) + float(global_crop_margin_px)
    if crop_radius <= 0.0:
        raise RuntimeError("Computed global crop radius is non-positive after scale/margin application.")

    global_crop_model = {
        "model_type": "rectified_global_circle_crop",
        "method": method,
        "strategy": strategy,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "center_x_px": crop_center_x,
        "center_y_px": crop_center_y,
        "radius_px": crop_radius,
        "center_x_mean_px": float(np.mean(centers_x)),
        "center_y_mean_px": float(np.mean(centers_y)),
        "radius_mean_px": float(np.mean(radii)),
        "center_x_median_px": float(np.median(centers_x)),
        "center_y_median_px": float(np.median(centers_y)),
        "radius_median_px": float(np.median(radii)),
        "center_x_std_px": float(np.std(centers_x)),
        "center_y_std_px": float(np.std(centers_y)),
        "radius_std_px": float(np.std(radii)),
        "sample_count": int(len(valid)),
        "radius_scale": float(global_crop_radius_scale),
        "margin_px": float(global_crop_margin_px),
    }

    ref_candidates = [r for r in valid if r["yaw_target_deg"] == 0 and r["pitch_target_deg"] == 0 and r["roll_target_deg"] == 0]
    ref = ref_candidates[0] if ref_candidates else valid[0]
    ellipse_reference_angle_deg = float(ref["ellipse_angle_deg"])
    yaw_sign = -1.0
    camera_mount_offset_deg = 0.0

    np.savez(
        str(output_file),
        ellipse_reference_angle_deg=ellipse_reference_angle_deg,
        yaw_sign=yaw_sign,
        camera_mount_offset_deg=camera_mount_offset_deg,
        axis_rotation_mode="cw90",
        image_width=int(image_width),
        image_height=int(image_height),
        boundary_pose_table_json=json.dumps(valid),
        global_crop_model_json=json.dumps(global_crop_model),
        board_cols=int(board_cols),
        board_rows=int(board_rows),
        square_size_mm=float(square_size_mm),
        disk_diameter_mm=float(disk_diameter_mm),
    )

    boundary_metrics = _summarise_boundary_pose_table(valid)
    summary = {
        "output_file": str(output_file),
        "images_dir": str(images_dir),
        "valid_detection_count": len(valid),
        "total_images": len(results),
        "ellipse_reference_angle_deg": ellipse_reference_angle_deg,
        "yaw_sign": yaw_sign,
        "camera_mount_offset_deg": camera_mount_offset_deg,
        "axis_rotation_mode": "cw90",
        "board_cols": int(board_cols),
        "board_rows": int(board_rows),
        "square_size_mm": float(square_size_mm),
        "disk_diameter_mm": float(disk_diameter_mm),
        "method": method,
        "global_crop_strategy": strategy,
        "global_crop_radius_scale": float(global_crop_radius_scale),
        "global_crop_margin_px": float(global_crop_margin_px),
        "reference_pose": {
            "yaw_target_deg": ref["yaw_target_deg"],
            "pitch_target_deg": ref["pitch_target_deg"],
            "roll_target_deg": ref["roll_target_deg"],
        },
        "global_crop_model": global_crop_model,
        "results": results,
        "boundary_metrics": boundary_metrics,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def calibrate_boundary_with_machine_legacy(
    images_dir: Path,
    debug_dir: Path,
    output_file: Path,
    summary_file: Path,
    light_percent: float,
    settle_seconds: float,
    yaw_angles: tuple[int, ...],
    pitch_angles: tuple[int, ...],
    roll_angles: tuple[int, ...],
    axis_rotation_mode: str,
    cam_cfg: CameraConfig,
    intrinsics_file: Optional[Path] = None,
    board_cols: int = 9,
    board_rows: int = 9,
    square_size_mm: float = 10.0,
    disk_diameter_mm: float = 100.0,
    flush_count: int = 5,
) -> None:
    """Legacy boundary calibration: drive the gimbal live and solve the disk rim
    from each checkerboard pose via ``solvePnP`` + ``_project_disk_ellipse_from_checkerboard_pose``.

    Retained for reference; superseded by the two-step
    ``capture_boundary_with_machine`` + ``calibrate_boundary_from_images`` flow.
    Would also write ``boundary.npz`` and a JSON summary. Note: this legacy path
    references some names (e.g. ``homography_file``, ``method``, ``strategy``,
    the ``global_crop_*`` values) that are not parameters here; it is not part of
    the current pipeline and is preserved as-is. Do not rely on it without review.
    """
    ensure_dir(images_dir)
    ensure_dir(debug_dir)

    calibration = SystemCalibration.load(intrinsics_file) if intrinsics_file and intrinsics_file.exists() else None
    homography_calibration = SystemCalibration.load(homography_file) if homography_file and homography_file.exists() else None
    if calibration is None or calibration.camera_matrix is None or calibration.dist_coeffs is None:
        raise RuntimeError("Boundary calibration now requires a valid intrinsics calibration file.")

    board_size = (int(board_cols), int(board_rows))
    object_points = build_object_points(board_cols, board_rows, square_size_mm)
    cap = open_camera(cam_cfg)

    results: list[dict[str, float | int | str | bool]] = []
    try:
        with IceGimbal(auto_connect=True, timeout=1.0, move_timeout=25.0, reset_delay_s=2.0) as g:
            print("Boundary calibration handshake:", g.handshake("boundary_calibration_checkerboard"))
            g.set_light(light_percent)
            frozen = stabilise_camera_settings(cap, cam_cfg)
            print(f"Frozen settings: {frozen}")
            g.zero_yaw()

            total_positions = len(yaw_angles) * len(pitch_angles) * len(roll_angles)
            for idx, (yaw, pitch, roll) in enumerate(generate_serpentine_positions(yaw_angles, pitch_angles, roll_angles), start=1):
                cmd_pitch, cmd_roll = map_sample_axes_to_gimbal(float(pitch), float(roll), rotation_mode=axis_rotation_mode)
                print(f"[{idx}/{total_positions}] Y={yaw} P={pitch} R={roll} -> cmd P={cmd_pitch:.1f} R={cmd_roll:.1f}")
                g.move(cmd_pitch, cmd_roll, float(yaw))
                time.sleep(settle_seconds)

                frame = capture_single_frame(cap, flush_count=flush_count)
                frame = calibration.undistort(frame, crop=False)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners, detector_name = _detect_checkerboard_sb(gray, board_size)
                ellipse_params = None
                reason = ""

                if found and corners is not None:
                    ok, rvec, tvec = cv2.solvePnP(
                        object_points,
                        corners,
                        calibration.camera_matrix,
                        calibration.dist_coeffs,
                        flags=cv2.SOLVEPNP_ITERATIVE,
                    )
                    if ok:
                        ellipse_params = _project_disk_ellipse_from_checkerboard_pose(
                            rvec=rvec,
                            tvec=tvec,
                            camera_matrix=calibration.camera_matrix,
                            dist_coeffs=calibration.dist_coeffs,
                            board_cols=board_cols,
                            board_rows=board_rows,
                            square_size_mm=square_size_mm,
                            disk_diameter_mm=disk_diameter_mm,
                        )
                    else:
                        reason = "solvePnP failed"
                else:
                    reason = "checkerboard not found"

                base = f"yaw{yaw:03d}_pitch{pitch:+03d}_roll{roll:+03d}"
                raw_name = f"{base}_raw.webp"
                debug_name = f"{base}_debug.webp"
                save_webp(images_dir / raw_name, frame)
                status_text = f"boundary=edge+ellipse checkerboard={detector_name}" if ellipse_params is not None else f"reject: {reason}"
                debug_overlay = _draw_boundary_checkerboard_debug(frame, board_size, corners, ellipse_params, status_text)
                save_webp(debug_dir / debug_name, debug_overlay)

                row = {
                    "yaw_target_deg": int(yaw),
                    "pitch_target_deg": int(pitch),
                    "roll_target_deg": int(roll),
                    "checkerboard_found": bool(found),
                    "boundary_projected": ellipse_params is not None,
                    "detector_name": detector_name,
                    "raw_file": raw_name,
                    "debug_file": debug_name,
                    "reason": reason,
                }
                if ellipse_params is not None:
                    row.update(ellipse_params)
                results.append(row)

            g.home()
            g.lights_off()
    finally:
        cap.release()

    valid = [r for r in results if r.get("boundary_projected", False)]
    if not valid:
        raise RuntimeError("No valid checkerboard-based boundary calibrations were produced.")

    ref_candidates = [r for r in valid if r["yaw_target_deg"] == 0 and r["pitch_target_deg"] == 0 and r["roll_target_deg"] == 0]
    ref = ref_candidates[0] if ref_candidates else valid[0]

    ellipse_reference_angle_deg = float(ref["ellipse_angle_deg"])
    yaw_sign = -1.0
    camera_mount_offset_deg = 0.0

    np.savez(
        str(output_file),
        ellipse_reference_angle_deg=ellipse_reference_angle_deg,
        yaw_sign=yaw_sign,
        camera_mount_offset_deg=camera_mount_offset_deg,
        axis_rotation_mode=axis_rotation_mode,
        image_width=cam_cfg.width,
        image_height=cam_cfg.height,
        boundary_pose_table_json=json.dumps(valid),
        board_cols=int(board_cols),
        board_rows=int(board_rows),
        square_size_mm=float(square_size_mm),
        disk_diameter_mm=float(disk_diameter_mm),
    )

    summary = {
        "output_file": str(output_file),
        "valid_detection_count": len(valid),
        "total_positions": len(results),
        "ellipse_reference_angle_deg": ellipse_reference_angle_deg,
        "yaw_sign": yaw_sign,
        "camera_mount_offset_deg": camera_mount_offset_deg,
        "axis_rotation_mode": axis_rotation_mode,
        "board_cols": int(board_cols),
        "board_rows": int(board_rows),
        "square_size_mm": float(square_size_mm),
        "disk_diameter_mm": float(disk_diameter_mm),
        "method": method,
        "global_crop_strategy": strategy,
        "global_crop_radius_scale": float(global_crop_radius_scale),
        "global_crop_margin_px": float(global_crop_margin_px),
        "reference_pose": {
            "yaw_target_deg": ref["yaw_target_deg"],
            "pitch_target_deg": ref["pitch_target_deg"],
            "roll_target_deg": ref["roll_target_deg"],
        },
        "results": results,
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# =============================================================================
# Stage 5 - Merge into a full-system calibration (produces
# full_system_calibration.npz)
# =============================================================================


def build_full_system_calibration(
    intrinsics_file: Path,
    homography_file: Optional[Path],
    boundary_file: Optional[Path],
    output_file: Path,
    summary_file: Path,
) -> None:
    """Stage 5: merge the intrinsics, homography and boundary artefacts.

    Loads whichever of the three ``.npz`` files exist, assembles a single
    ``SystemCalibration`` (camera matrix/distortion, per-pose homography table,
    boundary pose table, global crop model and machine-frame parameters), and
    saves it to ``full_system_calibration.npz`` plus a JSON summary.
    """
    intr = np.load(str(intrinsics_file), allow_pickle=True) if intrinsics_file and intrinsics_file.exists() else {}
    hom = np.load(str(homography_file), allow_pickle=True) if homography_file and homography_file.exists() else {}
    bnd = np.load(str(boundary_file), allow_pickle=True) if boundary_file and boundary_file.exists() else {}

    homography_pose_table: list[dict[str, object]] = []
    if "homography_pose_table_json" in hom:
        raw = hom["homography_pose_table_json"]
        if isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.tolist()
        homography_pose_table = json.loads(raw) if raw else []

    boundary_pose_table: list[dict[str, float]] = []
    if "boundary_pose_table_json" in bnd:
        raw = bnd["boundary_pose_table_json"]
        if isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.tolist()
        boundary_pose_table = json.loads(raw) if raw else []

    global_crop_model: dict[str, object] = {}
    if "global_crop_model_json" in bnd:
        raw = bnd["global_crop_model_json"]
        if isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.tolist()
        global_crop_model = json.loads(raw) if raw else {}

    calibration = SystemCalibration(
        camera_matrix=intr["camera_matrix"] if "camera_matrix" in intr else None,
        dist_coeffs=intr["dist_coeffs"] if "dist_coeffs" in intr else None,
        image_size=(int(intr["image_width"]), int(intr["image_height"])) if "image_width" in intr and "image_height" in intr else None,
        yaw_sign=float(bnd["yaw_sign"]) if "yaw_sign" in bnd else -1.0,
        camera_mount_offset_deg=float(bnd["camera_mount_offset_deg"]) if "camera_mount_offset_deg" in bnd else 0.0,
        axis_rotation_mode=str(bnd["axis_rotation_mode"]) if "axis_rotation_mode" in bnd else "cw90",
        ellipse_reference_angle_deg=float(bnd["ellipse_reference_angle_deg"]) if "ellipse_reference_angle_deg" in bnd else 0.0,
        homography_pose_table=homography_pose_table,
        boundary_pose_table=boundary_pose_table,
        global_crop_model=global_crop_model,
    )
    calibration.save(output_file)

    summary = {
        "output_file": str(output_file),
        "has_intrinsics": bool(intrinsics_file and intrinsics_file.exists()),
        "has_homography": bool(homography_file and homography_file.exists()),
        "has_boundary": bool(boundary_file and boundary_file.exists()),
        "yaw_sign": calibration.yaw_sign,
        "camera_mount_offset_deg": calibration.camera_mount_offset_deg,
        "axis_rotation_mode": calibration.axis_rotation_mode,
        "ellipse_reference_angle_deg": calibration.ellipse_reference_angle_deg,
        "homography_pose_count": len(homography_pose_table),
        "boundary_pose_count": len(boundary_pose_table),
        "has_global_crop_model": bool(global_crop_model),
    }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
