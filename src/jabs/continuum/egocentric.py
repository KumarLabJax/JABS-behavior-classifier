"""Egocentric pose alignment and affine image warping for Bout Continuum."""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
import numpy.typing as npt

from jabs.core.pose_protocol import PoseLike
from jabs.core.pose_skeleton import MINIMUM_CONFIDENCE, KeypointIndex
from jabs.core.utils import contiguous_true_runs
from jabs.video_reader.video_reader import VideoReader

from .models import AlignmentMode, EgocentricTransform, TemporalSyncMode

logger = logging.getLogger(__name__)

DEFAULT_FPS: float = 30.0
DEFAULT_BODY_LENGTH_CM: float = 9.0
FALLBACK_BODY_LENGTH_PX: float = 75.0
# Extract wider 3.2x body-length baseline so 1.0x zoom shows 2.4x and zoom-out/in stays redecode-free.
CROP_BODY_LENGTH_MULT: float = 3.2
DEFAULT_VISIBLE_BODY_LENGTH_MULT: float = 2.4
ARENA_RADIUS_MULT: float = 2.5
# How far the mouse may drift from the middle of the tile before the onset_12h crop follows it.
# Zoom is applied later, by cutting the middle out of the crop, so this must stay below half of
# what the highest zoom (3.0x) shows: 0.5 * 2.4 / 3.0 = 0.4 body lengths.
_MAX_DRIFT_BODY_LENGTHS: float = 0.25
# How much farther than expected the mouse's center must move between two tracked frames to count
# as a jump. It must be under the 0.5 body lengths the center moves when only the nose is tracked.
_JUMP_BODY_LENGTHS: float = 0.4
# The same limit where nothing is tracked on one side to show if the mouse came back. Following a
# smaller jump by mistake still leaves the mouse inside the 1.2 body lengths a tile shows at 1.0x.
_ONE_SIDED_JUMP_BODY_LENGTHS: float = 1.0
# Walking speed, about 55 cm/s, allowed for the time between tracked frames beyond 1/30 s.
_WALK_BODY_LENGTHS_PER_SEC: float = 6.0
# Longest run of badly tracked frames that the onset_12h crop ignores.
_MAX_GLITCH_FRAMES: int = 2
_MIN_CROP_SIZE_PX: float = 48.0
_SLATE_FILL_BGR: tuple[int, int, int] = (43, 43, 43)


@dataclass(frozen=True, slots=True)
class _PoseAnchor:
    """Single-frame body center and 12 o'clock alignment angle."""

    center_x: float
    center_y: float
    angle_rad: float
    valid: bool
    unrotated_fallback: bool


def positive_finite(value: object) -> float | None:
    """Return a positive finite float or ``None``.

    Args:
        value: Arbitrary numeric or string candidate frame rate or calibration value.

    Returns:
        Positive finite ``float``, or ``None`` if invalid or non-positive.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real | str):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def resolve_pose_and_video_fps(
    pose: PoseLike | None,
    video_reader: VideoReader | None,
) -> float:
    """Resolve unrounded recording frame rate from pose metadata or open video stream.

    Args:
        pose: Open ``PoseLike`` instance for the video, or ``None``.
        video_reader: Open ``VideoReader`` instance for the video, or ``None``.

    Returns:
        Positive finite frame rate in frames per second, defaulting to ``30.0``.
    """
    if pose is not None:
        pose_fps = positive_finite(getattr(pose, "fps", None))
        if pose_fps is not None:
            return pose_fps

    if video_reader is not None:
        stream = getattr(video_reader, "stream", None)
        if stream is not None:
            raw_fps = positive_finite(stream.get(cv2.CAP_PROP_FPS))
            if raw_fps is not None:
                return raw_fps
        reader_fps = positive_finite(getattr(video_reader, "fps", None))
        if reader_fps is not None:
            return reader_fps

    return DEFAULT_FPS


def _point_valid_mask(
    coords_xy: npt.NDArray[np.floating],
    mask_row: npt.NDArray[np.bool_] | npt.NDArray[np.floating],
) -> npt.NDArray[np.bool_]:
    """Return boolean validity mask for keypoint coordinates."""
    finite = np.isfinite(coords_xy[:, 0]) & np.isfinite(coords_xy[:, 1])
    if np.issubdtype(mask_row.dtype, np.floating):
        return finite & (mask_row > MINIMUM_CONFIDENCE)
    return finite & mask_row.astype(bool)


def resolve_body_length_px(
    pose: PoseLike,
    identity: int,
    frame_indices: Sequence[int] | npt.NDArray[np.int32],
) -> float:
    """Estimate median animal body length in pixels for physical-scale cropping.

    Args:
        pose: Open ``PoseLike`` instance.
        identity: Zero-based animal identity index.
        frame_indices: Sampled frame indices around the bout.

    Returns:
        Positive body length in pixels, falling back through trunk segments,
        ``cm_per_pixel`` calibration, and finally ``FALLBACK_BODY_LENGTH_PX``.
    """
    points, mask = pose.get_identity_poses(identity)
    n_frames = len(points)
    nose_i = int(KeypointIndex.NOSE)
    neck_i = int(KeypointIndex.BASE_NECK)
    tail_i = int(KeypointIndex.BASE_TAIL)

    full_lengths: list[float] = []
    trunk_lengths: list[float] = []
    for raw_idx in frame_indices:
        fi = int(raw_idx)
        if not (0 <= fi < n_frames):
            continue
        valid = _point_valid_mask(points[fi], mask[fi])
        if tail_i >= len(valid) or not valid[tail_i]:
            continue
        if nose_i < len(valid) and valid[nose_i]:
            dist = float(np.linalg.norm(points[fi, nose_i] - points[fi, tail_i]))
            if math.isfinite(dist) and dist > 5.0:
                full_lengths.append(dist)
        if neck_i < len(valid) and valid[neck_i]:
            dist = float(np.linalg.norm(points[fi, neck_i] - points[fi, tail_i]))
            if math.isfinite(dist) and dist > 5.0:
                trunk_lengths.append(dist * 1.35)

    if full_lengths:
        return float(np.median(full_lengths))
    if trunk_lengths:
        return float(np.median(trunk_lengths))

    cm_per_px = positive_finite(getattr(pose, "cm_per_pixel", None))
    if cm_per_px is not None:
        return max(20.0, DEFAULT_BODY_LENGTH_CM / cm_per_px)
    return FALLBACK_BODY_LENGTH_PX


def _compute_locomotion_invariant_impulse(
    points_win: npt.NDArray[np.float64],
    mask_win: npt.NDArray[np.bool_] | npt.NDArray[np.floating],
    usable_kps: Sequence[int],
    eff_fps: float,
) -> npt.NDArray[np.float64]:
    """Score internal pose speed plus centroid acceleration without crossing NaN gaps."""
    win_len = len(points_win)
    cent_sum = np.zeros((win_len, 2), dtype=np.float64)
    cent_cnt = np.zeros(win_len, dtype=np.int32)
    valid_per_kp: dict[int, npt.NDArray[np.bool_]] = {}
    for k in usable_kps:
        xy = np.asarray(points_win[:, k, :], dtype=np.float64)
        vk = _point_valid_mask(xy, mask_win[:, k])
        valid_per_kp[k] = vk
        cent_sum[vk] += xy[vk]
        cent_cnt[vk] += 1

    cent_valid = cent_cnt > 0
    centroid = np.zeros((win_len, 2), dtype=np.float64)
    centroid[cent_valid] = cent_sum[cent_valid] / cent_cnt[cent_valid, None]

    body_sum = np.zeros(win_len, dtype=np.float64)
    body_cnt = np.zeros(win_len, dtype=np.int32)
    for k in usable_kps:
        xy = np.asarray(points_win[:, k, :], dtype=np.float64)
        vk = valid_per_kp[k] & cent_valid
        rel_xy = xy - centroid
        for r_s, r_e in contiguous_true_runs(vk):
            if r_e <= r_s:
                continue
            disp = np.linalg.norm(np.diff(rel_xy[r_s : r_e + 1], axis=0), axis=1) * eff_fps
            body_sum[r_s + 1 : r_e + 1] += disp
            body_cnt[r_s + 1 : r_e + 1] += 1

    accel = np.zeros(win_len, dtype=np.float64)
    for r_s, r_e in contiguous_true_runs(cent_valid):
        if r_e - r_s < 2:
            continue
        vel = np.diff(centroid[r_s : r_e + 1], axis=0) * eff_fps
        accel_mag = np.linalg.norm(np.diff(vel, axis=0), axis=1) * eff_fps
        accel[r_s + 2 : r_e + 1] = accel_mag

    mean_body = np.where(body_cnt > 0, body_sum / np.maximum(body_cnt, 1), 0.0)
    max_body = float(np.max(mean_body)) if win_len else 0.0
    max_acc = float(np.max(accel)) if win_len else 0.0
    body_norm = mean_body / max_body if max_body > 1e-6 else np.zeros(win_len, dtype=np.float64)
    acc_norm = accel / max_acc if max_acc > 1e-6 else np.zeros(win_len, dtype=np.float64)
    return body_norm + 0.60 * acc_norm


def _fallback_keypoint_speed(
    points_win: npt.NDArray[np.floating],
    mask_win: npt.NDArray[np.bool_],
    usable_kps: Sequence[int],
    eff_fps: float,
) -> npt.NDArray[np.float64] | None:
    """Fallback per-frame keypoint speed score when internal body motion is zero."""
    win_len = len(points_win)
    speed_sum = np.zeros(win_len, dtype=np.float64)
    speed_cnt = np.zeros(win_len, dtype=np.int32)
    for k in usable_kps:
        xy = np.asarray(points_win[:, k, :], dtype=np.float64)
        vk = _point_valid_mask(xy, mask_win[:, k])
        for run_start, run_end in contiguous_true_runs(vk):
            if run_end <= run_start:
                continue
            disp = np.linalg.norm(np.diff(xy[run_start : run_end + 1], axis=0), axis=1) * eff_fps
            speed_sum[run_start + 1 : run_end + 1] += disp
            speed_cnt[run_start + 1 : run_end + 1] += 1
    if not np.any(speed_cnt > 0):
        return None
    return np.where(speed_cnt > 0, speed_sum / np.maximum(speed_cnt, 1), -1.0)


def compute_peak_motion_frame(
    pose: PoseLike,
    identity: int,
    start_frame: int,
    end_frame: int,
    *,
    sync_mode: TemporalSyncMode,
    fps: float,
) -> int:
    """Find the peak head-and-trunk impulse frame inside a bout without crossing NaN gaps.

    Uses locomotion-invariant internal keypoint motion plus centroid acceleration
    so post-startle running near ``end_frame`` does not override the behavior peak.

    Args:
        pose: Open ``PoseLike`` instance.
        identity: Zero-based animal identity index.
        start_frame: Inclusive bout start frame.
        end_frame: Inclusive bout end frame.
        sync_mode: ``"onset"`` returns ``start_frame``; ``"peak_motion"`` locates peak impulse.
        fps: Actual video frame rate in frames per second.

    Returns:
        Anchor frame index within ``[start_frame, end_frame]``.
    """
    if sync_mode == "onset" or end_frame <= start_frame:
        return int(start_frame)

    points, mask = pose.get_identity_poses(identity)
    if len(points) == 0:
        return int(start_frame)

    lo = max(0, int(start_frame))
    hi = min(len(points) - 1, int(end_frame))
    if hi <= lo:
        return lo

    kp_indices = (
        int(KeypointIndex.NOSE),
        int(KeypointIndex.LEFT_EAR),
        int(KeypointIndex.RIGHT_EAR),
        int(KeypointIndex.BASE_NECK),
        int(KeypointIndex.CENTER_SPINE),
        int(KeypointIndex.BASE_TAIL),
    )
    usable_kps = [k for k in kp_indices if k < points.shape[1]]
    if not usable_kps:
        return lo

    win_len = hi - lo + 1
    eff_fps = positive_finite(fps) or DEFAULT_FPS
    score = _compute_locomotion_invariant_impulse(
        np.asarray(points[lo : hi + 1], dtype=np.float64),
        mask[lo : hi + 1],
        usable_kps,
        eff_fps,
    )
    if float(np.max(score)) <= 1e-6:
        fallback = _fallback_keypoint_speed(
            points[lo : hi + 1], mask[lo : hi + 1], usable_kps, eff_fps
        )
        if fallback is None:
            return lo
        score = fallback
        if float(np.max(score)) <= 1e-6:
            return (lo + hi) // 2

    if win_len >= 4:
        score[-1] *= 0.75
    return lo + int(np.argmax(score))


def _has_kp(valid: npt.NDArray[np.bool_], idx: KeypointIndex) -> bool:
    """Return True when ``idx`` is in bounds and valid for the frame."""
    k = int(idx)
    return k < len(valid) and bool(valid[k])


def _resolve_center_xy(
    coords_xy: npt.NDArray[np.floating],
    valid: npt.NDArray[np.bool_],
    bbox_row: npt.NDArray[np.floating] | None,
) -> tuple[float, float] | None:
    """Resolve frame body center with full-skeleton, NVSN, and bounding-box fallbacks."""
    if _has_kp(valid, KeypointIndex.CENTER_SPINE):
        p = coords_xy[int(KeypointIndex.CENTER_SPINE)]
        return float(p[0]), float(p[1])
    if _has_kp(valid, KeypointIndex.BASE_NECK) and _has_kp(valid, KeypointIndex.BASE_TAIL):
        p = 0.5 * (
            coords_xy[int(KeypointIndex.BASE_NECK)] + coords_xy[int(KeypointIndex.BASE_TAIL)]
        )
        return float(p[0]), float(p[1])
    if _has_kp(valid, KeypointIndex.NOSE) and _has_kp(valid, KeypointIndex.BASE_TAIL):
        p = 0.5 * (coords_xy[int(KeypointIndex.NOSE)] + coords_xy[int(KeypointIndex.BASE_TAIL)])
        return float(p[0]), float(p[1])

    body_kps = [i for i in range(min(10, len(valid))) if valid[i]]
    if body_kps:
        pts = np.asarray(coords_xy[body_kps], dtype=np.float64)
        return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    if bbox_row is not None and np.all(np.isfinite(bbox_row)):
        return (
            float(0.5 * (bbox_row[0, 0] + bbox_row[1, 0])),
            float(0.5 * (bbox_row[0, 1] + bbox_row[1, 1])),
        )
    return None


def _resolve_heading_vec(
    coords_xy: npt.NDArray[np.floating],
    valid: npt.NDArray[np.bool_],
) -> tuple[float, float] | None:
    """Resolve tail-to-head vector with NVSN fallbacks."""
    pairs = (
        (KeypointIndex.BASE_TAIL, KeypointIndex.BASE_NECK),
        (KeypointIndex.BASE_TAIL, KeypointIndex.NOSE),
        (KeypointIndex.CENTER_SPINE, KeypointIndex.NOSE),
    )
    for src_kp, dst_kp in pairs:
        if _has_kp(valid, src_kp) and _has_kp(valid, dst_kp):
            v = np.asarray(coords_xy[int(dst_kp)] - coords_xy[int(src_kp)], dtype=np.float64)
            if float(np.linalg.norm(v)) > 1e-3:
                return float(v[0]), float(v[1])

    if (
        _has_kp(valid, KeypointIndex.BASE_TAIL)
        and _has_kp(valid, KeypointIndex.LEFT_EAR)
        and _has_kp(valid, KeypointIndex.RIGHT_EAR)
    ):
        ear_mid = 0.5 * (
            coords_xy[int(KeypointIndex.LEFT_EAR)] + coords_xy[int(KeypointIndex.RIGHT_EAR)]
        )
        v = np.asarray(ear_mid - coords_xy[int(KeypointIndex.BASE_TAIL)], dtype=np.float64)
        if float(np.linalg.norm(v)) > 1e-3:
            return float(v[0]), float(v[1])
    return None


def _resolve_frame_pose_anchor(
    coords_xy: npt.NDArray[np.floating],
    mask_row: npt.NDArray[np.bool_] | npt.NDArray[np.floating],
    bbox_row: npt.NDArray[np.floating] | None,
) -> _PoseAnchor:
    """Resolve center and 12 o'clock alignment angle for one frame."""
    valid = _point_valid_mask(coords_xy, mask_row)
    center = _resolve_center_xy(coords_xy, valid, bbox_row)
    if center is None or not (math.isfinite(center[0]) and math.isfinite(center[1])):
        return _PoseAnchor(0.0, 0.0, 0.0, valid=False, unrotated_fallback=True)

    vec = _resolve_heading_vec(coords_xy, valid)
    if vec is None:
        return _PoseAnchor(center[0], center[1], 0.0, valid=True, unrotated_fallback=True)

    theta = math.atan2(vec[1], vec[0])
    phi = math.atan2(math.sin(theta + 0.5 * math.pi), math.cos(theta + 0.5 * math.pi))
    return _PoseAnchor(center[0], center[1], phi, valid=True, unrotated_fallback=False)


def _circular_mean(angles: Sequence[float]) -> float:
    """Compute circular mean of angles in radians."""
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


def _find_glitches(
    frames: npt.NDArray[np.int64],
    centers: npt.NDArray[np.float64],
    body_length_px: float,
    fps: float,
) -> npt.NDArray[np.bool_]:
    """Flag tracked frames where the center jumps away from the mouse for a frame or two.

    The frames are split into runs at pose gaps and at jumps, which are moves farther than the
    speed in the surrounding frames and the elapsed time explain. Runs that add up to a frame
    or two beside a jump are a glitch if each frame is a detour from the frames before and
    after them.
    """
    glitch = np.zeros(len(frames), dtype=bool)
    if len(frames) < 2:
        return glitch
    elapsed = np.diff(frames)
    distance = np.hypot(*np.diff(centers, axis=0).T)
    speed = distance / elapsed
    # A low percentile, so that a glitch's own jumps don't pass for the mouse's usual speed.
    k = 2 * _MAX_GLITCH_FRAMES
    nearby = [np.r_[speed[max(0, i - k) : i], speed[i + 1 : i + 1 + k]] for i in range(len(speed))]
    usual_speed = np.array([np.percentile(v, 25) if len(v) else 0.0 for v in nearby])
    walk = _WALK_BODY_LENGTHS_PER_SEC * np.maximum(0.0, elapsed / fps - 1.0 / DEFAULT_FPS)
    excess = (distance - usual_speed * elapsed) / body_length_px - walk
    jump = excess > _JUMP_BODY_LENGTHS

    n_frames = len(frames)
    edges = [0, *(np.flatnonzero(jump | (elapsed > 1)) + 1).tolist(), n_frames]
    # Bad frames in a row can be far from each other, so neighboring runs are also tried together.
    spans = [
        (start, end)
        for i, start in enumerate(edges[:-1])
        for end in edges[i + 1 : i + 1 + _MAX_GLITCH_FRAMES]
        if end - start <= _MAX_GLITCH_FRAMES
    ]
    for start, end in spans:
        # Step ``i`` leads from tracked frame ``i`` to ``i + 1``.
        steps = [i for i in (start - 1, end - 1) if 0 <= i < n_frames - 1]
        neighbors = [centers[i] for i in (start - 1, end) if 0 <= i < n_frames]
        away = [np.hypot(*(centers[start:end] - c).T) for c in neighbors]
        if len(neighbors) == 2:
            detour = away[0] + away[1] - math.dist(*neighbors)
            limit = _JUMP_BODY_LENGTHS
        elif len(neighbors) == 1:
            detour = away[0]
            limit = _ONE_SIDED_JUMP_BODY_LENGTHS
        else:
            continue
        if max(excess[steps]) > limit and detour.min() > limit * body_length_px:
            glitch[start:end] = True
    return glitch if not glitch.all() else np.zeros(n_frames, dtype=bool)


def _steady_anchors(
    anchor_lookup: Callable[[int], _PoseAnchor],
    frame_indices: Sequence[int] | npt.NDArray[np.int32],
    body_length_px: float,
    fps: float,
) -> list[_PoseAnchor]:
    """Return the anchor for each clip frame, with the centers of tracking glitches replaced.

    A glitch's center is interpolated from the good frames on both sides. Other centers are
    kept as tracked, so the crop doesn't lag real movement.
    """
    frames = [int(f) for f in frame_indices]
    if not frames:
        return []
    # Frames just outside the clip show whether a jump at its edge lasts.
    span = range(min(frames) - _MAX_GLITCH_FRAMES, max(frames) + _MAX_GLITCH_FRAMES + 1)
    steady = {f: a for f in span if (a := anchor_lookup(f)).valid}
    tracked = np.array(list(steady), dtype=np.int64)
    centers = np.array([(a.center_x, a.center_y) for a in steady.values()]).reshape(-1, 2)
    glitch = _find_glitches(tracked, centers, body_length_px, fps)
    for f in tracked[glitch].tolist():
        x, y = (float(np.interp(f, tracked[~glitch], c)) for c in centers[~glitch].T)
        steady[f] = replace(steady[f], center_x=x, center_y=y)
    return [steady.get(f, anchor_lookup(f)) for f in frames]


def _follow_centers(
    anchors: Iterable[_PoseAnchor],
    start_xy: tuple[float, float],
    max_drift_px: float,
) -> list[tuple[float, float]]:
    """Move a crop center just enough to stay within ``max_drift_px`` of each valid anchor.

    Distance is measured in a straight line, so the limit is the same whichever way the
    crop is rotated. Frames without a valid pose keep the previous center.
    """
    cx, cy = start_xy
    centers: list[tuple[float, float]] = []
    for anc in anchors:
        if anc.valid:
            dx = anc.center_x - cx
            dy = anc.center_y - cy
            dist = math.hypot(dx, dy)
            if dist > max_drift_px:
                step = (dist - max_drift_px) / dist
                cx += step * dx
                cy += step * dy
        centers.append((cx, cy))
    return centers


def _compute_onset_12h_transforms(
    per_frame_anchors: list[_PoseAnchor],
    anchor_lookup: Callable[[int], _PoseAnchor],
    frame_indices: Sequence[int] | npt.NDArray[np.int32],
    bout_start_frame: int,
    bout_end_frame: int,
    eff_crop: float,
    ref_frame: int | None = None,
    fps: float = DEFAULT_FPS,
) -> list[EgocentricTransform]:
    """Compute fixed-rotation transforms whose center follows the mouse.

    The crop starts centered on the mouse at the anchor frame, then follows it outward in
    both directions so the mouse stays near the middle of the tile for the whole clip. If
    the mouse has no pose around the anchor frame, the crop starts from the closest clip
    frame that has one.
    """
    center_frame = bout_start_frame if ref_frame is None else int(ref_frame)
    anchor_span = range(max(0, center_frame - 1), center_frame + 2)
    onset_valid = [a for a in (anchor_lookup(f) for f in anchor_span) if a.valid]
    if not onset_valid:
        bout_span = range(max(0, bout_start_frame), max(bout_start_frame, bout_end_frame) + 1)
        onset_valid = [a for a in (anchor_lookup(f) for f in bout_span) if a.valid]
    if not onset_valid:
        onset_valid = [a for a in per_frame_anchors if a.valid]
    if not onset_valid:
        return [
            EgocentricTransform(0.0, 0.0, 0.0, eff_crop, valid=False, unrotated_fallback=True)
            for _ in per_frame_anchors
        ]

    body_length_px = eff_crop / CROP_BODY_LENGTH_MULT
    steady_anchors = _steady_anchors(
        anchor_lookup, frame_indices, body_length_px, positive_finite(fps) or DEFAULT_FPS
    )
    tracked = [
        (abs(int(f) - center_frame), a)
        for f, a in zip(frame_indices, steady_anchors, strict=True)
        if a.valid
    ]
    if tracked:
        _, start = min(tracked, key=lambda t: t[0])
        start_xy = (start.center_x, start.center_y)
    else:
        start_xy = (
            float(np.median([a.center_x for a in onset_valid])),
            float(np.median([a.center_y for a in onset_valid])),
        )
    oriented = [a for a in onset_valid if not a.unrotated_fallback]
    ref_angle = _circular_mean([a.angle_rad for a in oriented]) if oriented else 0.0
    unrot = not bool(oriented)

    max_drift_px = _MAX_DRIFT_BODY_LENGTHS * body_length_px
    split = int(np.searchsorted(np.asarray(frame_indices), center_frame))
    before = _follow_centers(reversed(steady_anchors[:split]), start_xy, max_drift_px)
    after = _follow_centers(steady_anchors[split:], start_xy, max_drift_px)
    return [
        EgocentricTransform(cx, cy, ref_angle, eff_crop, valid=True, unrotated_fallback=unrot)
        for cx, cy in [*reversed(before), *after]
    ]


def _compute_spine_locked_transforms(
    per_frame_anchors: list[_PoseAnchor],
    eff_crop: float,
) -> list[EgocentricTransform]:
    """Compute per-frame trunk-vertical transforms, bridging isolated missing-pose frames."""
    valid_window = [a for a in per_frame_anchors if a.valid]
    if not valid_window:
        return [
            EgocentricTransform(0.0, 0.0, 0.0, eff_crop, valid=False, unrotated_fallback=True)
            for _ in per_frame_anchors
        ]

    last_valid = valid_window[0]
    out: list[EgocentricTransform] = []
    n_seq = len(per_frame_anchors)
    for pos, anc in enumerate(per_frame_anchors):
        if anc.valid:
            last_valid = anc
            chosen = anc
        else:
            prev_v = next(
                (
                    per_frame_anchors[j]
                    for j in range(pos - 1, -1, -1)
                    if per_frame_anchors[j].valid
                ),
                None,
            )
            next_v = next(
                (
                    per_frame_anchors[j]
                    for j in range(pos + 1, n_seq)
                    if per_frame_anchors[j].valid
                ),
                None,
            )
            if prev_v is not None and next_v is not None:
                chosen = _PoseAnchor(
                    center_x=0.5 * (prev_v.center_x + next_v.center_x),
                    center_y=0.5 * (prev_v.center_y + next_v.center_y),
                    angle_rad=_circular_mean([prev_v.angle_rad, next_v.angle_rad]),
                    valid=True,
                    unrotated_fallback=prev_v.unrotated_fallback and next_v.unrotated_fallback,
                )
            else:
                chosen = last_valid
        out.append(
            EgocentricTransform(
                chosen.center_x,
                chosen.center_y,
                chosen.angle_rad,
                eff_crop,
                valid=True,
                unrotated_fallback=chosen.unrotated_fallback,
            )
        )
    return out


def compute_egocentric_transforms(
    pose: PoseLike,
    identity: int,
    frame_indices: Sequence[int] | npt.NDArray[np.int32],
    *,
    bout_start_frame: int,
    bout_end_frame: int,
    alignment_mode: AlignmentMode,
    crop_size_px: float,
    anchor_frame: int | None = None,
    fps: float = DEFAULT_FPS,
) -> list[EgocentricTransform]:
    """Compute per-frame 12 o'clock rigid crop transforms for a bout clip window.

    Args:
        pose: Open ``PoseLike`` instance.
        identity: Zero-based animal identity index.
        frame_indices: Ordered frame indices extracted for the clip.
        bout_start_frame: Inclusive labeled or predicted bout start frame.
        bout_end_frame: Inclusive labeled or predicted bout end frame.
        alignment_mode: ``"onset_12h"`` fixes rotation at anchor; ``"spine_locked"`` rotates
            every frame to keep the trunk vertical.
        crop_size_px: Side length of the square source crop window in pixels.
        anchor_frame: Optional behavior peak/onset anchor frame overriding ``bout_start_frame``.
        fps: Actual video frame rate in frames per second.

    Returns:
        List of ``EgocentricTransform`` objects aligned 1-to-1 with ``frame_indices``.
    """
    points, mask = pose.get_identity_poses(identity)
    bboxes = (
        pose.get_bounding_boxes(identity) if getattr(pose, "has_bounding_boxes", False) else None
    )
    n_pose_frames = len(points)
    eff_crop = max(float(crop_size_px), _MIN_CROP_SIZE_PX)
    cache: dict[int, _PoseAnchor] = {}

    def _anchor_for(fi: int) -> _PoseAnchor:
        """Return cached or freshly resolved pose anchor for frame index ``fi``."""
        if fi in cache:
            return cache[fi]
        if not (0 <= fi < n_pose_frames):
            anc = _PoseAnchor(0.0, 0.0, 0.0, valid=False, unrotated_fallback=True)
        else:
            bbox_row = bboxes[fi] if bboxes is not None and fi < len(bboxes) else None
            anc = _resolve_frame_pose_anchor(points[fi], mask[fi], bbox_row)
        cache[fi] = anc
        return anc

    per_frame_anchors = [_anchor_for(int(fi)) for fi in frame_indices]
    if alignment_mode == "onset_12h":
        return _compute_onset_12h_transforms(
            per_frame_anchors,
            _anchor_for,
            frame_indices,
            bout_start_frame,
            bout_end_frame,
            eff_crop,
            ref_frame=anchor_frame,
            fps=fps,
        )
    return _compute_spine_locked_transforms(per_frame_anchors, eff_crop)


def warp_frame_egocentric(
    frame_bgr: npt.NDArray[np.uint8],
    transform: EgocentricTransform,
    tile_size_px: int,
) -> npt.NDArray[np.uint8]:
    """Extract an egocentrically rotated square RGB crop from a BGR video frame.

    Args:
        frame_bgr: Source BGR frame of shape ``(H, W, 3)``.
        transform: Rigid center/angle/size transform from ``compute_egocentric_transforms``.
        tile_size_px: Output square tile size in pixels.

    Returns:
        C-contiguous ``uint8`` RGB array of shape ``(tile_size_px, tile_size_px, 3)``.
    """
    h_src, w_src = frame_bgr.shape[:2]
    cx = transform.center_x if transform.valid else 0.5 * float(w_src)
    cy = transform.center_y if transform.valid else 0.5 * float(h_src)
    crop = max(transform.crop_size_px, _MIN_CROP_SIZE_PX)
    scale = float(tile_size_px) / crop
    cos_a = math.cos(transform.angle_rad)
    sin_a = math.sin(transform.angle_rad)
    a = scale * cos_a
    b = scale * sin_a
    half = 0.5 * float(tile_size_px)
    mat = np.array(
        [[a, b, half - (a * cx + b * cy)], [-b, a, half - (-b * cx + a * cy)]],
        dtype=np.float64,
    )
    warped_bgr = cv2.warpAffine(
        frame_bgr,
        mat,
        (int(tile_size_px), int(tile_size_px)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_SLATE_FILL_BGR,
    )
    return np.ascontiguousarray(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB))


def warp_frame_arena_gray(
    frame_bgr: npt.NDArray[np.uint8],
    transform: EgocentricTransform,
    arena_size_px: int,
    *,
    radius_mult: float = ARENA_RADIUS_MULT,
) -> npt.NDArray[np.uint8]:
    """Extract an unrotated wider grayscale arena-context crop centered on the animal.

    Args:
        frame_bgr: Source BGR frame of shape ``(H, W, 3)``.
        transform: Frame transform providing animal center and baseline crop size.
        arena_size_px: Output square arena tile size in pixels.
        radius_mult: Multiplier over ``transform.crop_size_px`` for wider cage context.

    Returns:
        C-contiguous ``uint8`` grayscale array of shape ``(arena_size_px, arena_size_px)``.
    """
    h_src, w_src = frame_bgr.shape[:2]
    cx = transform.center_x if transform.valid else 0.5 * float(w_src)
    cy = transform.center_y if transform.valid else 0.5 * float(h_src)
    arena_span = max(transform.crop_size_px * float(radius_mult), float(arena_size_px))
    scale = float(arena_size_px) / arena_span
    half = 0.5 * float(arena_size_px)
    mat = np.array(
        [[scale, 0.0, half - scale * cx], [0.0, scale, half - scale * cy]],
        dtype=np.float64,
    )
    warped_bgr = cv2.warpAffine(
        frame_bgr,
        mat,
        (int(arena_size_px), int(arena_size_px)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_SLATE_FILL_BGR,
    )
    return np.ascontiguousarray(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY))
