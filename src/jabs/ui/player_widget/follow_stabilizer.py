"""Trajectory stabilization for Auto-Follow viewport camera tracking."""

from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import numpy.typing as npt
import shapely

from jabs.core.pose_protocol import PoseLike

logger = logging.getLogger(__name__)

# Nominal frame rate (frames per second) used when pose metadata omits a valid fps.
DEFAULT_FPS: float = 30.0
# Maximum missing-pose gap (seconds) bridged by linear interpolation.
MAX_INTERPOLATE_GAP_SECONDS: float = 0.5
# Centered median filter duration (seconds) for rejecting 1-2 frame pose spikes.
MEDIAN_WINDOW_SECONDS: float = 0.17
# Gaussian smoothing standard deviation (seconds) for zero-lag jitter suppression.
SMOOTH_SIGMA_SECONDS: float = 0.12
# Physical speed threshold (cm/s) above which inter-frame jumps split smoothing segments.
MAX_STEP_SPEED_CM_PER_SEC: float = 250.0
# Fallback jump threshold (pixels/frame at 30 fps) when cm_per_pixel is unavailable.
FALLBACK_MAX_STEP_PX_AT_30FPS: float = 150.0
# Half-width of the stationary center deadzone as a fraction of cropped viewport size.
FOLLOW_DEADZONE_RATIO: float = 0.08
# Frame jump threshold above which Auto-Follow snaps immediately instead of deadzoning.
SEEK_SNAP_FRAME_GAP: int = 5
# Maximum number of per-identity stabilized tracks cached per player widget.
MAX_CACHED_FOLLOW_TRACKS: int = 16


def _resolve_fps(fps: object) -> float:
    """Return a positive finite frame rate in fps, falling back to DEFAULT_FPS."""
    if isinstance(fps, int | float | np.number) and not isinstance(fps, bool):
        val = float(fps)
        if math.isfinite(val) and val > 0.0:
            return val
    return DEFAULT_FPS


def _resolve_max_step_px(fps: float, cm_per_pixel: object) -> float:
    """Return the per-frame displacement threshold (pixels) for teleport splitting."""
    if isinstance(cm_per_pixel, int | float | np.number) and not isinstance(cm_per_pixel, bool):
        scale = float(cm_per_pixel)
        if math.isfinite(scale) and scale > 0.0:
            return (MAX_STEP_SPEED_CM_PER_SEC / fps) / scale
    return max(75.0, FALLBACK_MAX_STEP_PX_AT_30FPS * (DEFAULT_FPS / fps))


def extract_raw_follow_track(pose: PoseLike, identity: int) -> npt.NDArray[np.float64]:
    """Extract raw per-frame (x, y) centroids for an animal, with bbox fallback.

    Args:
        pose: Pose source implementing ``PoseLike``.
        identity: Target identity index to extract.

    Returns:
        Array of shape ``(F, 2)`` in image pixel coordinates, with ``NaN`` where
        neither a valid convex hull centroid nor a valid bounding box is available.
    """
    hulls = pose.get_identity_convex_hulls(identity)
    raw = np.full((len(hulls), 2), np.nan, dtype=np.float64)
    if hulls:
        hull_arr = np.asarray(hulls, dtype=object)
        geom_mask = shapely.is_geometry(hull_arr)
        valid_geom = geom_mask & ~shapely.is_empty(hull_arr)
        if valid_geom.any():
            raw[valid_geom] = shapely.get_coordinates(shapely.centroid(hull_arr[valid_geom]))

        custom_mask = ~(geom_mask | shapely.is_missing(hull_arr))
        for idx in np.flatnonzero(custom_mask):
            hull = hulls[idx]
            if getattr(hull, "is_empty", False):
                continue
            centroid = hull.centroid
            raw[idx, 0] = float(centroid.x)
            raw[idx, 1] = float(centroid.y)

        non_finite = ~np.isfinite(raw[:, 0]) | ~np.isfinite(raw[:, 1])
        if non_finite.any():
            raw[non_finite] = np.nan

    missing = ~np.isfinite(raw[:, 0])
    if missing.any() and bool(getattr(pose, "has_bounding_boxes", False)):
        bboxes = pose.get_bounding_boxes(identity)
        if bboxes is not None:
            box_arr = np.asarray(bboxes, dtype=np.float64)
            if box_arr.ndim == 3 and box_arr.shape[1:] == (2, 2):
                limit = min(len(raw), len(box_arr))
                sub = box_arr[:limit]
                valid_box = (
                    missing[:limit]
                    & np.all(np.isfinite(sub), axis=(1, 2))
                    & (sub[:, 1, 0] > sub[:, 0, 0])
                    & (sub[:, 1, 1] > sub[:, 0, 1])
                )
                raw[:limit][valid_box] = 0.5 * (sub[valid_box, 0] + sub[valid_box, 1])
    return raw


def _interpolate_short_gaps(
    track: npt.NDArray[np.float64], max_gap_frames: int
) -> npt.NDArray[np.float64]:
    """Linearly interpolate interior missing-pose gaps up to max_gap_frames."""
    out = track.copy()
    finite = np.isfinite(out[:, 0]) & np.isfinite(out[:, 1])
    valid_idx = np.flatnonzero(finite)
    if len(valid_idx) < 2 or max_gap_frames < 1:
        return out

    gaps = np.diff(valid_idx) - 1
    for pos in np.flatnonzero((gaps >= 1) & (gaps <= max_gap_frames)):
        i0 = int(valid_idx[pos])
        i1 = int(valid_idx[pos + 1])
        weights = np.linspace(0.0, 1.0, i1 - i0 + 1)[1:-1, None]
        out[i0 + 1 : i1] = (1.0 - weights) * out[i0] + weights * out[i1]
    return out


def _median_filter_segment(
    segment: npt.NDArray[np.float64], window: int
) -> npt.NDArray[np.float64]:
    """Apply a centered rolling median filter to a contiguous finite (L, 2) segment."""
    length = len(segment)
    odd_window = min(window, length if length % 2 == 1 else length - 1)
    if odd_window < 3:
        return segment.copy()

    half = odd_window // 2
    padded = np.pad(segment, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, odd_window, axis=0)
    return np.median(windows, axis=-1)


def _gaussian_smooth_segment(
    segment: npt.NDArray[np.float64], sigma: float
) -> npt.NDArray[np.float64]:
    """Apply zero-lag symmetric Gaussian smoothing to a contiguous finite (L, 2) segment."""
    length = len(segment)
    if length < 3 or sigma <= 0.0:
        return segment.copy()

    radius = min(max(1, round(2.5 * sigma)), length - 1)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    padded = np.pad(segment, ((radius, radius), (0, 0)), mode="edge")
    smooth_x = np.convolve(padded[:, 0], kernel, mode="valid")
    smooth_y = np.convolve(padded[:, 1], kernel, mode="valid")
    return np.column_stack((smooth_x, smooth_y))


def smooth_follow_track(
    raw_xy: npt.NDArray[np.floating],
    *,
    fps: float | None = None,
    cm_per_pixel: float | None = None,
) -> npt.NDArray[np.float64]:
    """Stabilize a raw (F, 2) trajectory without introducing playback lag.

    Short interior missing-pose gaps are linearly interpolated, long gaps remain
    ``NaN``, 1-2 frame spikes are suppressed with a centered median filter, and
    continuous segments separated by gaps or impossible teleports are smoothed
    independently with a symmetric Gaussian kernel.

    Args:
        raw_xy: Raw ``(F, 2)`` trajectory in image pixels.
        fps: Video frame rate in frames per second, or None to use ``DEFAULT_FPS``.
        cm_per_pixel: Spatial scale in centimeters per pixel, or None when unknown.

    Returns:
        Smoothed ``(F, 2)`` float64 array preserving long ``NaN`` gaps.

    Raises:
        ValueError: If ``raw_xy`` does not have shape ``(F, 2)``.
    """
    arr = np.asarray(raw_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected raw_xy with shape (F, 2), got {arr.shape}")
    if len(arr) == 0:
        return np.empty((0, 2), dtype=np.float64)

    fps_val = _resolve_fps(fps)
    max_gap = math.floor(MAX_INTERPOLATE_GAP_SECONDS * fps_val)
    med_window = max(3, min(9, round(MEDIAN_WINDOW_SECONDS * fps_val) | 1))
    sigma = max(0.5, SMOOTH_SIGMA_SECONDS * fps_val)
    max_step_px = _resolve_max_step_px(fps_val, cm_per_pixel)

    interpolated = _interpolate_short_gaps(arr, max_gap)
    finite = np.isfinite(interpolated[:, 0]) & np.isfinite(interpolated[:, 1])
    out = np.full_like(interpolated, np.nan)
    if not finite.any():
        return out

    padded_mask = np.concatenate(([False], finite, [False]))
    starts = np.flatnonzero(~padded_mask[:-1] & padded_mask[1:])
    ends = np.flatnonzero(padded_mask[:-1] & ~padded_mask[1:])

    for seg_start, seg_end in zip(starts, ends, strict=True):
        med = _median_filter_segment(interpolated[seg_start:seg_end], med_window)
        if len(med) >= 2:
            steps = np.hypot(np.diff(med[:, 0]), np.diff(med[:, 1]))
            split_idx = np.flatnonzero(steps > max_step_px) + 1
            boundaries = [0, *split_idx.tolist(), len(med)]
        else:
            boundaries = [0, len(med)]

        for sub_start, sub_end in itertools.pairwise(boundaries):
            out[seg_start + sub_start : seg_start + sub_end] = _gaussian_smooth_segment(
                med[sub_start:sub_end], sigma
            )

    return out


def build_stabilized_follow_track(pose: PoseLike, identity: int) -> npt.NDArray[np.float64]:
    """Extract and stabilize the per-frame follow trajectory for one identity.

    Args:
        pose: Pose source implementing ``PoseLike``.
        identity: Target identity index.

    Returns:
        Stabilized ``(F, 2)`` float64 array in image pixel coordinates.
    """
    raw = extract_raw_follow_track(pose, identity)
    logger.debug("Built stabilized follow track for identity %s (%d frames)", identity, len(raw))
    return smooth_follow_track(
        raw,
        fps=getattr(pose, "fps", None),
        cm_per_pixel=getattr(pose, "cm_per_pixel", None),
    )


def compute_follow_camera_center(
    *,
    target: tuple[float, float],
    current_center: tuple[float, float] | None,
    crop_width: int,
    crop_height: int,
    img_width: int,
    img_height: int,
    snap: bool,
    deadzone_ratio: float = FOLLOW_DEADZONE_RATIO,
) -> tuple[float, float]:
    """Compute the next clamped camera center using a soft center deadzone.

    Args:
        target: Stabilized animal center ``(x, y)`` in image pixels.
        current_center: Previous camera center ``(x, y)``, or None when uninitialized.
        crop_width: Active cropped viewport width in image pixels.
        crop_height: Active cropped viewport height in image pixels.
        img_width: Full frame width in image pixels.
        img_height: Full frame height in image pixels.
        snap: When True, re-center immediately on ``target`` (used on seek or switch).
        deadzone_ratio: Half-width of the stationary zone relative to viewport size.

    Returns:
        Clamped ``(cx, cy)`` camera center within reachable viewport bounds.
    """
    min_cx = crop_width / 2.0
    max_cx = max(min_cx, img_width - crop_width / 2.0)
    min_cy = crop_height / 2.0
    max_cy = max(min_cy, img_height - crop_height / 2.0)

    tx, ty = target
    if snap or current_center is None:
        cam_x, cam_y = tx, ty
    else:
        cam_x, cam_y = current_center
        dx = tx - cam_x
        dy = ty - cam_y
        if abs(dx) > crop_width * 0.5 or abs(dy) > crop_height * 0.5:
            cam_x, cam_y = tx, ty
        else:
            dz_x = crop_width * deadzone_ratio
            dz_y = crop_height * deadzone_ratio
            if abs(dx) > dz_x:
                cam_x = tx - math.copysign(dz_x, dx)
            if abs(dy) > dz_y:
                cam_y = ty - math.copysign(dz_y, dy)

    clamped_x = min(max_cx, max(min_cx, cam_x))
    clamped_y = min(max_cy, max(min_cy, cam_y))
    return clamped_x, clamped_y
