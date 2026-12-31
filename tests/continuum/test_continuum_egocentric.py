"""Tests for Bout Continuum egocentric alignment, LRU cache, Pre/Post math, and 2-stage decode."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from jabs.bale.models import BoutRecord
from jabs.continuum.clip_cache import ClipBufferCache
from jabs.continuum.clip_extractor import extract_tile_buffers, resolve_adaptive_tile_sizes
from jabs.continuum.egocentric import (
    CROP_BODY_LENGTH_MULT,
    DEFAULT_VISIBLE_BODY_LENGTH_MULT,
    compute_egocentric_transforms,
    compute_peak_motion_frame,
    resolve_body_length_px,
    warp_frame_arena_gray,
    warp_frame_egocentric,
)
from jabs.continuum.models import (
    BufferWindowConfig,
    ClipCacheKey,
    ContinuumSample,
    DecodedClipFrames,
)
from jabs.core.pose_skeleton import KeypointIndex
from jabs.io.pose_estimation.errors import PoseOpenError
from jabs.project import Project


class _StubPose:
    """Minimal in-memory PoseLike stub for analytical geometry and FPS tests."""

    def __init__(
        self,
        points: npt.NDArray[np.float32],
        mask: npt.NDArray[np.bool_],
        *,
        fps: float = 30.0,
        cm_per_pixel: float | None = 0.079,
        bboxes: npt.NDArray[np.float32] | None = None,
    ) -> None:
        self._points = points
        self._mask = mask
        self._fps = fps
        self._cm_per_pixel = cm_per_pixel
        self._bboxes = bboxes
        self.closed = False

    @property
    def num_frames(self) -> int:
        """Frame count."""
        return len(self._points)

    @property
    def fps(self) -> float:
        """Frame rate in fps."""
        return self._fps

    @property
    def cm_per_pixel(self) -> float | None:
        """Spatial calibration in cm/px."""
        return self._cm_per_pixel

    @property
    def has_bounding_boxes(self) -> bool:
        """Whether bounding boxes are present."""
        return self._bboxes is not None

    def get_identity_poses(
        self, identity: int, scale: float | None = None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Return all points and boolean point masks for identity."""
        _ = identity
        pts = self._points * scale if scale is not None else self._points
        return pts, self._mask

    def get_bounding_boxes(self, identity: int) -> npt.NDArray[np.float32] | None:
        """Return bounding boxes if supplied."""
        _ = identity
        return self._bboxes

    def close(self) -> None:
        """Mark handle closed."""
        self.closed = True

    def __enter__(self) -> _StubPose:
        """Support context-manager protocol."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close on context exit."""
        _ = (exc_type, exc, tb)
        self.close()


class _StubVideoManager:
    """Minimal video path resolver stub."""

    def __init__(self, video_dir: Path) -> None:
        self._video_dir = video_dir

    def video_path(self, video_file: str) -> Path:
        """Return full path to video file."""
        return self._video_dir / video_file


class _StubProject:
    """Minimal JABS Project stub supplying pose and video paths."""

    def __init__(self, video_dir: Path, poses_by_name: dict[str, _StubPose]) -> None:
        self.video_manager = _StubVideoManager(video_dir)
        self._poses_by_name = poses_by_name
        self.pose_open_calls: list[str] = []

    def load_pose_est(self, video_path: Path) -> _StubPose:
        """Return stub pose handle for video."""
        name = Path(video_path).name
        self.pose_open_calls.append(name)
        return self._poses_by_name[name]


def _make_pose_frames(
    n_frames: int,
    angles_rad: list[float],
    centers: list[tuple[float, float]],
    *,
    body_len: float = 80.0,
    nvsn_only: bool = False,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Build synthetic 12-keypoint mouse trajectories at exact angles and centers."""
    pts = np.full((n_frames, 12, 2), np.nan, dtype=np.float32)
    mask = np.zeros((n_frames, 12), dtype=bool)
    for fi in range(n_frames):
        ang = angles_rad[fi]
        cx, cy = centers[fi]
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux

        kps_to_set = [
            (KeypointIndex.NOSE, 0.5 * body_len, 0.0),
            (KeypointIndex.LEFT_EAR, 0.35 * body_len, -8.0),
            (KeypointIndex.RIGHT_EAR, 0.35 * body_len, 8.0),
            (KeypointIndex.BASE_TAIL, -0.5 * body_len, 0.0),
        ]
        if not nvsn_only:
            kps_to_set.extend(
                [
                    (KeypointIndex.BASE_NECK, 0.25 * body_len, 0.0),
                    (KeypointIndex.CENTER_SPINE, 0.0, 0.0),
                ]
            )
        for kp, along, lateral in kps_to_set:
            pts[fi, int(kp), 0] = cx + along * ux + lateral * px
            pts[fi, int(kp), 1] = cy + along * uy + lateral * py
            mask[fi, int(kp)] = True
    return pts, mask


def test_analytical_nose_rotates_to_12_oclock_for_all_headings() -> None:
    """Bright pixel at nose lands strictly above center (12 o'clock) across orientations."""
    tile_sz = 160
    crop_sz = 160.0
    body_len = 80.0
    cx, cy = 200.0, 180.0

    for ang in (0.0, 0.25 * math.pi, 0.75 * math.pi, -0.5 * math.pi, math.pi):
        pts, mask = _make_pose_frames(5, [ang] * 5, [(cx, cy)] * 5, body_len=body_len)
        pose = _StubPose(pts, mask)
        txs = compute_egocentric_transforms(
            pose,
            0,
            list(range(5)),
            bout_start_frame=1,
            bout_end_frame=3,
            alignment_mode="onset_12h",
            crop_size_px=crop_sz,
        )
        frame = np.zeros((360, 400, 3), dtype=np.uint8)
        nose_x = round(float(pts[1, int(KeypointIndex.NOSE), 0]))
        nose_y = round(float(pts[1, int(KeypointIndex.NOSE), 1]))
        cv2.circle(frame, (nose_x, nose_y), 3, (0, 0, 255), -1)

        warped_rgb = warp_frame_egocentric(frame, txs[1], tile_sz)
        red_ch = warped_rgb[:, :, 0].astype(np.float64) - warped_rgb[:, :, 2].astype(np.float64)
        ys, xs = np.nonzero(red_ch > 128.0)
        weights = red_ch[ys, xs]
        peak_x = float(np.average(xs, weights=weights))
        peak_y = float(np.average(ys, weights=weights))

        expected_x = tile_sz * 0.5
        expected_y = tile_sz * 0.5 - 0.5 * body_len
        assert abs(peak_x - expected_x) <= 1.5
        assert abs(peak_y - expected_y) <= 1.5


def test_onset_12h_locks_rotation_while_spine_locked_tracks_turn() -> None:
    """Onset 12h preserves a mid-bout turn while Spine-Locked cancels body rotation."""
    angles = [0.0, 0.0, 0.5 * math.pi, 0.5 * math.pi, 0.5 * math.pi]
    centers = [(150.0, 150.0)] * 5
    pts, mask = _make_pose_frames(5, angles, centers)
    pose = _StubPose(pts, mask)

    tx_onset = compute_egocentric_transforms(
        pose,
        0,
        [0, 1, 2, 3, 4],
        bout_start_frame=0,
        bout_end_frame=4,
        alignment_mode="onset_12h",
        crop_size_px=160.0,
    )
    assert all(math.isclose(t.angle_rad, tx_onset[0].angle_rad, abs_tol=1e-6) for t in tx_onset)

    tx_spine = compute_egocentric_transforms(
        pose,
        0,
        [0, 1, 2, 3, 4],
        bout_start_frame=0,
        bout_end_frame=4,
        alignment_mode="spine_locked",
        crop_size_px=160.0,
    )
    assert abs(tx_spine[3].angle_rad - tx_spine[0].angle_rad) > 1.0


@pytest.mark.parametrize("travel_deg", [0.0, 45.0, 90.0, 200.0])
@pytest.mark.parametrize("anchor_frame", [0, 15, 29])
def test_onset_12h_keeps_running_mouse_in_tile_at_every_zoom(
    travel_deg: float, anchor_frame: int
) -> None:
    """A mouse running several body lengths stays inside the tile, even at the highest zoom."""
    n_frames, body_len = 30, 80.0
    step = 0.25 * body_len
    ux, uy = math.cos(math.radians(travel_deg)), math.sin(math.radians(travel_deg))
    centers = [(600.0 + i * step * ux, 600.0 + i * step * uy) for i in range(n_frames)]
    pts, mask = _make_pose_frames(n_frames, [0.6] * n_frames, centers, body_len=body_len)
    crop = CROP_BODY_LENGTH_MULT * body_len
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=0,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=crop,
        anchor_frame=anchor_frame,
    )
    drift = [math.dist((t.center_x, t.center_y), c) for t, c in zip(txs, centers, strict=True)]
    highest_zoom = 3.0
    assert max(drift) < 0.5 * DEFAULT_VISIBLE_BODY_LENGTH_MULT * body_len / highest_zoom
    # At 1.0x the nose and tail base stay in view too, not only the body center.
    assert max(drift) + 0.5 * body_len < 0.5 * DEFAULT_VISIBLE_BODY_LENGTH_MULT * body_len
    assert drift[anchor_frame] <= 0.5 * step + 1e-3
    assert len({t.angle_rad for t in txs}) == 1


def test_onset_12h_ignores_small_movements_and_holds_through_missing_pose() -> None:
    """Small shifts don't move the crop, and frames without a pose keep the last center."""
    centers = [(300.0, 300.0), (300.0, 300.0), (308.0, 295.0), (0.0, 0.0)]
    centers += [(400.0, 300.0)] * 3
    pts, mask = _make_pose_frames(7, [0.0] * 7, centers, body_len=80.0)
    pts[3] = np.nan
    mask[3] = False
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(7)),
        bout_start_frame=0,
        bout_end_frame=6,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * 80.0,
    )
    assert [(t.center_x, t.center_y) for t in txs[:4]] == [(300.0, 300.0)] * 4
    assert txs[4].center_x == pytest.approx(380.0)
    assert all(t.valid for t in txs)


def test_onset_12h_stays_near_mouse_through_pose_gap_at_anchor() -> None:
    """With no pose around the anchor, the crop waits where the mouse was last seen."""
    n_frames, body_len = 71, 80.0
    centers = [(200.0 + 0.1 * body_len * i, 300.0) for i in range(n_frames)]
    pts, mask = _make_pose_frames(n_frames, [0.0] * n_frames, centers, body_len=body_len)
    gap = slice(8, 14)
    pts[gap] = np.nan
    mask[gap] = False
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=10,
        bout_end_frame=60,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
        anchor_frame=10,
    )
    assert [t.center_x for t in txs[gap]] == pytest.approx([centers[7][0]] * 6)


@pytest.mark.parametrize("glitch_frames", [(15,), (15, 16), (4,), (10,), (10, 11)])
@pytest.mark.parametrize("nose_only", [False, True])
def test_onset_12h_ignores_brief_tracking_glitches(
    glitch_frames: tuple[int, ...], nose_only: bool
) -> None:
    """One or two badly tracked frames don't move the crop off a stationary mouse."""
    n_frames, body_len = 30, 80.0
    pts, mask = _make_pose_frames(
        n_frames, [0.0] * n_frames, [(300.0, 300.0)] * n_frames, body_len=body_len
    )
    for frame in glitch_frames:
        if nose_only:
            mask[frame] = False
            mask[frame, int(KeypointIndex.NOSE)] = True
        else:
            pts[frame] += body_len
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=10,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
        anchor_frame=10,
    )
    assert {(t.center_x, t.center_y) for t in txs} == {(300.0, 300.0)}


@pytest.mark.parametrize(
    ("glitch_frames", "gap"),
    [
        ([15], slice(16, 26)),
        ([10], slice(11, 20)),
        ([20], slice(12, 20)),
        ([15, 16], slice(17, 26)),
        ([15], slice(12, 26)),
        ([15, 16], slice(12, 13)),
        ([12], slice(0, 12)),
        ([25], slice(26, 30)),
        ([15, 16, 18, 19], slice(0, 0)),
        ([15, 17], slice(0, 0)),
        ([15, 16, 18], slice(0, 0)),
    ],
    ids=[
        "before",
        "anchor_before",
        "after",
        "two_before",
        "inside",
        "two_after_dropout",
        "after_gap_from_clip_start",
        "before_gap_to_clip_end",
        "flicker",
        "alternating_flicker",
        "uneven_flicker",
    ],
)
@pytest.mark.parametrize("glitch_body_lengths", [1.0, 3.0])
def test_onset_12h_ignores_glitch_near_pose_gap(
    glitch_frames: list[int], gap: slice, glitch_body_lengths: float
) -> None:
    """Badly tracked frames near a gap don't hold the crop off the mouse."""
    n_frames, body_len = 30, 80.0
    pts, mask = _make_pose_frames(
        n_frames, [0.0] * n_frames, [(300.0, 300.0)] * n_frames, body_len=body_len
    )
    glitch_pts, tracked = pts[0] + glitch_body_lengths * body_len, mask[0].copy()
    pts[gap] = np.nan
    mask[gap] = False
    pts[glitch_frames], mask[glitch_frames] = glitch_pts, tracked
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=10,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
        anchor_frame=10,
    )
    assert {(t.center_x, t.center_y) for t in txs} == {(300.0, 300.0)}


@pytest.mark.parametrize("step_body_lengths", [0.2, 0.3, 0.45, 0.6])
def test_onset_12h_keeps_reversing_mouse_in_tile_at_highest_zoom(
    step_body_lengths: float,
) -> None:
    """The glitch filter doesn't lag a mouse that suddenly runs back the way it came."""
    n_frames, body_len = 30, 80.0
    step = step_body_lengths * body_len
    centers = [(300.0 + step * (15 - abs(i - 15)), 300.0) for i in range(n_frames)]
    pts, mask = _make_pose_frames(n_frames, [0.0] * n_frames, centers, body_len=body_len)
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=0,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
    )
    drift = [math.dist((t.center_x, t.center_y), c) for t, c in zip(txs, centers, strict=True)]
    assert max(drift) < 0.5 * DEFAULT_VISIBLE_BODY_LENGTH_MULT * body_len / 3.0


@pytest.mark.parametrize("glitch_frames", [[15], [15, 16]])
@pytest.mark.parametrize("step_body_lengths", [0.15, 0.25, 0.45])
def test_onset_12h_ignores_glitch_while_mouse_runs(
    glitch_frames: list[int], step_body_lengths: float
) -> None:
    """A glitch during a run doesn't throw the crop off the mouse."""
    n_frames, body_len = 30, 80.0
    centers = [(300.0 + step_body_lengths * body_len * i, 300.0) for i in range(n_frames)]
    pts, mask = _make_pose_frames(n_frames, [0.0] * n_frames, centers, body_len=body_len)
    pts[glitch_frames] += 3.0 * body_len
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=0,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
    )
    drift = [math.dist((t.center_x, t.center_y), c) for t, c in zip(txs, centers, strict=True)]
    assert max(drift) < 0.5 * DEFAULT_VISIBLE_BODY_LENGTH_MULT * body_len / 3.0


@pytest.mark.parametrize(
    ("offsets", "fps"),
    [
        ([0.0] * 15 + [1.5, 1.5, None] + [1.5] * 12, 30.0),
        ([0.0] * 15 + [0.8, 1.6] + [None] * 13, 30.0),
        ([0.0] * 10 + [None] * 3 + [1.5, 1.5] + [None] * 3 + [0.0] * 12, 10.0),
    ],
    ids=["hop_before_dropout", "bolt_then_lost", "walk_at_low_frame_rate"],
)
def test_onset_12h_follows_real_movement_near_pose_gaps(
    offsets: list[float | None], fps: float
) -> None:
    """Movement that later frames or the frame rate can explain isn't taken for a glitch."""
    body_len = 80.0
    centers = [(300.0 + (o or 0.0) * body_len, 300.0) for o in offsets]
    pts, mask = _make_pose_frames(len(offsets), [0.0] * len(offsets), centers, body_len=body_len)
    tracked = [i for i, o in enumerate(offsets) if o is not None]
    mask[[i for i, o in enumerate(offsets) if o is None]] = False
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(len(offsets))),
        bout_start_frame=5,
        bout_end_frame=len(offsets) - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
        fps=fps,
    )
    drift = [math.dist((txs[i].center_x, txs[i].center_y), centers[i]) for i in tracked]
    assert max(drift) < 0.3 * body_len


@pytest.mark.parametrize(
    ("glitches", "last_tracked"),
    [
        ({15: 3.0, 16: 3.5}, 29),
        ({15: 3.5, 16: 3.0}, 29),
        ({15: 1.5, 16: 3.0}, 29),
        ({15: 3.0, 16: -3.0}, 29),
        ({15: 3.0, 16: 3.5}, 16),
        ({15: 3.5, 16: 3.0}, 16),
        ({15: 3.0}, 16),
    ],
)
def test_onset_12h_ignores_glitch_frames_at_different_places(
    glitches: dict[int, float], last_tracked: int
) -> None:
    """Two bad frames in a row are ignored even if they are far from each other."""
    n_frames, body_len = 30, 80.0
    centers = [(300.0 + glitches.get(i, 0.0) * body_len, 300.0) for i in range(n_frames)]
    pts, mask = _make_pose_frames(n_frames, [0.0] * n_frames, centers, body_len=body_len)
    mask[last_tracked + 1 :] = False
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=10,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
    )
    assert {(t.center_x, t.center_y) for t in txs} == {(300.0, 300.0)}


def test_onset_12h_follows_mouse_seen_briefly_between_long_gaps() -> None:
    """A mouse that had time to walk somewhere else is followed, even if seen for two frames."""
    n_frames, body_len = 60, 80.0
    centers = [(300.0, 300.0)] * n_frames
    centers[28:30] = [(300.0 + 3.0 * body_len, 300.0)] * 2
    pts, mask = _make_pose_frames(n_frames, [0.0] * n_frames, centers, body_len=body_len)
    for gap in (slice(10, 28), slice(30, 50)):
        pts[gap] = np.nan
        mask[gap] = False
    txs = compute_egocentric_transforms(
        _StubPose(pts, mask),
        0,
        list(range(n_frames)),
        bout_start_frame=5,
        bout_end_frame=n_frames - 1,
        alignment_mode="onset_12h",
        crop_size_px=CROP_BODY_LENGTH_MULT * body_len,
    )
    assert [t.center_x for t in txs[28:30]] == pytest.approx([300.0 + 2.75 * body_len] * 2)


def test_nvsn_reduced_pose_fallback_aligns_cleanly() -> None:
    """Envision/NVSN poses lacking neck and center_spine still orient nose to 12 o'clock."""
    pts, mask = _make_pose_frames(4, [0.0] * 4, [(160.0, 160.0)] * 4, nvsn_only=True)
    pose = _StubPose(pts, mask)
    txs = compute_egocentric_transforms(
        pose,
        0,
        [0, 1, 2, 3],
        bout_start_frame=0,
        bout_end_frame=3,
        alignment_mode="onset_12h",
        crop_size_px=160.0,
    )
    assert all(t.valid and not t.unrotated_fallback for t in txs)
    assert math.isclose(txs[0].angle_rad, 0.5 * math.pi, abs_tol=1e-4)

    body_len = resolve_body_length_px(pose, 0, [0, 1, 2, 3])
    assert math.isclose(body_len, 80.0, rel_tol=0.05)


def test_peak_motion_frame_ignores_nan_gaps() -> None:
    """Peak motion never computes an artificial velocity spike across a NaN pose gap."""
    pts, mask = _make_pose_frames(10, [0.0] * 10, [(100.0 + i * 2.0, 100.0) for i in range(10)])
    mask[4:6, :] = False
    pts[4:6, :, :] = np.nan
    pts[6:, :, 0] += 200.0
    pts[8, int(KeypointIndex.NOSE), 1] += 25.0
    pose = _StubPose(pts, mask, fps=30.0)

    peak_f = compute_peak_motion_frame(pose, 0, 0, 9, sync_mode="peak_motion", fps=30.0)
    assert peak_f == 8
    assert compute_peak_motion_frame(pose, 0, 2, 9, sync_mode="onset", fps=30.0) == 2


def test_arena_gray_crop_and_adaptive_tile_sizes() -> None:
    """Arena context crop returns C-contiguous uint8 grayscale and adaptive sizes scale cleanly."""
    assert resolve_adaptive_tile_sizes(10) == (224, 128)
    assert resolve_adaptive_tile_sizes(16) == (192, 112)
    assert resolve_adaptive_tile_sizes(25) == (160, 96)
    assert resolve_adaptive_tile_sizes(40) == (128, 80)

    pts, mask = _make_pose_frames(3, [0.0] * 3, [(160.0, 160.0)] * 3)
    pose = _StubPose(pts, mask)
    txs = compute_egocentric_transforms(
        pose,
        0,
        [0, 1, 2],
        bout_start_frame=0,
        bout_end_frame=2,
        alignment_mode="onset_12h",
        crop_size_px=120.0,
    )
    frame = np.full((320, 320, 3), 128, dtype=np.uint8)
    gray = warp_frame_arena_gray(frame, txs[0], 128)
    assert gray.shape == (128, 128)
    assert gray.dtype == np.uint8
    assert gray.flags.c_contiguous


def test_clip_buffer_cache_lru_eviction_and_oversize_skip() -> None:
    """ClipBufferCache enforces byte limits with LRU eviction and skips oversized payloads."""
    cache = ClipBufferCache(max_bytes=1000)

    def _entry(tag: int, n_frames: int) -> tuple[ClipCacheKey, DecodedClipFrames]:
        key = ClipCacheKey("v.mp4", 0, tag, tag + 5, "onset_12h", "peak_motion", 500, 500, 10, 10)
        frames = DecodedClipFrames(
            egocentric_rgb=np.zeros((n_frames, 10, 10, 3), dtype=np.uint8),
            arena_gray=np.zeros((n_frames, 10, 10), dtype=np.uint8),
            relative_time_sec=np.zeros(n_frames, dtype=np.float64),
            bout_start_sec=-0.1,
            bout_end_sec=0.1,
            actual_fps=30.0,
            anchor_frame=tag,
            context_start_frame=tag,
            context_end_frame=tag + 5,
            alignment_mode="onset_12h",
            unrotated_fallback=False,
        )
        return key, frames

    k1, f1 = _entry(1, 1)  # ~408 bytes
    k2, f2 = _entry(2, 1)  # ~408 bytes
    k3, f3 = _entry(3, 1)  # inserting k3 after touching k1 should evict k2
    cache.put(k1, f1)
    cache.put(k2, f2)
    assert cache.get(k1) is not None
    cache.put(k3, f3)
    assert cache.get(k2) is None
    assert cache.get(k1) is not None and cache.get(k3) is not None
    assert cache.size_bytes <= 1000

    k_big, f_big = _entry(9, 10)
    cache.put(k_big, f_big)
    assert cache.get(k_big) is None


def _write_test_mp4(path: Path, n_frames: int, fps: float) -> None:
    """Write a synthetic BGR MP4 video for single-pass VideoReader integration tests."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (240, 240))
    for i in range(n_frames):
        img = np.full((240, 240, 3), 40, dtype=np.uint8)
        cv2.putText(img, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(img)
    writer.release()


def test_extract_tile_buffers_pre_post_mixed_fps_and_cache_reuse(tmp_path: Path) -> None:
    """Extraction honors asymmetric Pre/Post buffers, mixed 25/60fps, budget cap, and cache hits."""
    vid25 = tmp_path / "v25.mp4"
    vid60 = tmp_path / "v60.mp4"
    _write_test_mp4(vid25, 60, 25.0)
    _write_test_mp4(vid60, 120, 60.0)

    pts25, mask25 = _make_pose_frames(60, [0.0] * 60, [(120.0, 120.0)] * 60)
    pts60, mask60 = _make_pose_frames(120, [0.5 * math.pi] * 120, [(120.0, 120.0)] * 120)
    pose25 = _StubPose(pts25, mask25, fps=25.0)
    pose60 = _StubPose(pts60, mask60, fps=60.0)
    project = _StubProject(tmp_path, {"v25.mp4": pose25, "v60.mp4": pose60})
    cache = ClipBufferCache()

    s0 = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "v25.mp4", 0, "BodyTwitch", "BodyTwitch", True, 20, 24, 5),
        continuum_score=-1.0,
        rank=1,
        role_tag="pole_a",
        anchor_frame=20,
        fps=25.0,
        context_start_frame=0,
        context_end_frame=50,
    )
    s1 = ContinuumSample(
        bout_index=1,
        record=BoutRecord(1, "labeled", "v60.mp4", 0, "Startle", "Startle", True, 45, 59, 15),
        continuum_score=1.0,
        rank=2,
        role_tag="pole_b",
        anchor_frame=45,
        fps=60.0,
        context_start_frame=0,
        context_end_frame=100,
    )

    win_cfg = BufferWindowConfig(pre_seconds=0.2, post_seconds=0.6)
    buffers = extract_tile_buffers(
        cast(Project, project),
        [s0, s1],
        alignment_mode="onset_12h",
        sync_mode="onset",
        window_config=win_cfg,
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
    )
    assert pose25.closed and pose60.closed
    assert len(buffers) == 2
    assert math.isclose(buffers[0].actual_fps, 25.0, rel_tol=1e-3)
    assert math.isclose(buffers[1].actual_fps, 60.0, rel_tol=1e-3)
    # Verify asymmetric pre=0.2s (5f at 25fps -> start 15) and post=0.6s (15f -> end 39)
    assert buffers[0].sample.context_start_frame == 15
    assert buffers[0].sample.context_end_frame == 39
    assert cache.entry_count == 2

    # Second call with cached entries must not re-open pose files
    project.pose_open_calls.clear()
    buffers_cached = extract_tile_buffers(
        cast(Project, project),
        [s0, s1],
        alignment_mode="onset_12h",
        sync_mode="onset",
        window_config=win_cfg,
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
    )
    assert len(buffers_cached) == 2
    assert project.pose_open_calls == []

    # Tight budget downsampling & cancel check
    tight_budget = 400_000
    buffers_capped = extract_tile_buffers(
        cast(Project, project),
        [s0, s1],
        window_config=BufferWindowConfig(pre_seconds=0.4, post_seconds=0.4),
        tile_size_px=96,
        arena_size_px=80,
        max_buffer_bytes=tight_budget,
    )
    total_bytes = sum(b.egocentric_rgb.nbytes + b.arena_gray.nbytes for b in buffers_capped)
    assert total_bytes <= tight_budget

    cancelled = extract_tile_buffers(
        cast(Project, project),
        [s0, s1],
        cancel_check=lambda: True,
    )
    assert cancelled == []


def test_peak_impulse_ignores_trailing_escape_run_and_anchors_rotation_on_peak() -> None:
    """Peak impulse picks an interior recoil frame and centers/rotates on anchor_frame."""
    # Frames 0..5: head turns/twitches sharply at frame 2, then constant running at frames 3..5.
    angles = [0.0, 0.0, 0.65, 0.70, 0.70, 0.70]
    centers = [
        (150.0, 150.0),
        (150.0, 150.0),
        (170.0, 165.0),
        (185.0, 165.0),
        (200.0, 165.0),
        (215.0, 165.0),
    ]
    pts, mask = _make_pose_frames(6, angles, centers, body_len=80.0)
    # Add a clear internal head whip on frame 2 without adding noise at frame 5
    pts[2, int(KeypointIndex.NOSE), 1] += 22.0
    pose = _StubPose(pts, mask, fps=30.0)

    peak_f = compute_peak_motion_frame(pose, 0, 0, 5, sync_mode="peak_motion", fps=30.0)
    assert peak_f in (1, 2, 3)
    assert peak_f != 5

    # Anchoring onset_12h at frame 4 (rotated 0.70 rad) locks rotation and centers on frame 4
    tx_at_0 = compute_egocentric_transforms(
        pose,
        0,
        list(range(6)),
        bout_start_frame=0,
        bout_end_frame=5,
        alignment_mode="onset_12h",
        crop_size_px=160.0,
        anchor_frame=0,
    )
    tx_at_4 = compute_egocentric_transforms(
        pose,
        0,
        list(range(6)),
        bout_start_frame=0,
        bout_end_frame=5,
        alignment_mode="onset_12h",
        crop_size_px=160.0,
        anchor_frame=4,
    )
    assert abs(tx_at_4[0].angle_rad - tx_at_0[0].angle_rad) > 0.4
    assert math.isclose(tx_at_4[4].center_x, 200.0, abs_tol=5.0)


def test_extract_tile_buffers_equalize_window_eliminates_short_clip_holds(
    tmp_path: Path,
) -> None:
    """Equalized window gives short and long bouts matched [rel_min, rel_max] spans and cache hits."""
    vid = tmp_path / "v30.mp4"
    _write_test_mp4(vid, 150, 30.0)
    pts, mask = _make_pose_frames(150, [0.0] * 150, [(120.0, 120.0)] * 150)
    pose = _StubPose(pts, mask, fps=30.0)
    project = _StubProject(tmp_path, {"v30.mp4": pose})
    cache = ClipBufferCache()

    short_sample = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "v30.mp4", 0, "BodyTwitch", "BodyTwitch", True, 50, 54, 5),
        continuum_score=-1.0,
        rank=1,
        role_tag="pole_a",
        anchor_frame=52,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=149,
    )
    long_sample = ContinuumSample(
        bout_index=1,
        record=BoutRecord(1, "labeled", "v30.mp4", 0, "HTR", "HTR", True, 70, 93, 24),
        continuum_score=1.0,
        rank=2,
        role_tag="pole_b",
        anchor_frame=81,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=149,
    )

    buffers = extract_tile_buffers(
        cast(Project, project),
        [short_sample, long_sample],
        sync_mode="peak_motion",
        window_config=BufferWindowConfig(pre_seconds=0.5, post_seconds=0.5),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
    )
    assert len(buffers) == 2
    assert math.isclose(
        float(buffers[0].relative_time_sec[0]),
        float(buffers[1].relative_time_sec[0]),
        abs_tol=1.0 / 30.0 + 1e-6,
    )
    assert math.isclose(
        float(buffers[0].relative_time_sec[-1]),
        float(buffers[1].relative_time_sec[-1]),
        abs_tol=1.0 / 30.0 + 1e-6,
    )
    assert len(buffers[0].egocentric_rgb) == len(buffers[1].egocentric_rgb)

    project.pose_open_calls.clear()
    cached = extract_tile_buffers(
        cast(Project, project),
        [short_sample, long_sample],
        sync_mode="peak_motion",
        window_config=BufferWindowConfig(pre_seconds=0.5, post_seconds=0.5),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
    )
    assert len(cached) == 2
    assert project.pose_open_calls == []

    # 0.1 s Pre/Post adjustments shift clip bounds immediately even with equalize_window=True
    stepped = extract_tile_buffers(
        cast(Project, project),
        [short_sample, long_sample],
        sync_mode="peak_motion",
        window_config=BufferWindowConfig(pre_seconds=0.6, post_seconds=1.2),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
    )
    assert float(stepped[0].relative_time_sec[0]) < float(buffers[0].relative_time_sec[0]) - 0.05
    assert float(stepped[0].relative_time_sec[-1]) > float(buffers[0].relative_time_sec[-1]) + 0.60
    assert math.isclose(
        float(stepped[0].relative_time_sec[-1]),
        float(stepped[1].relative_time_sec[-1]),
        abs_tol=1.0 / 30.0 + 1e-6,
    )

    # Shrinking back (pre=0.2, post=0.4) slices directly from wider cache in RAM (0 pose opens)
    project.pose_open_calls.clear()
    progress_batches: list[tuple[int, int, int]] = []
    shrunk = extract_tile_buffers(
        cast(Project, project),
        [short_sample, long_sample],
        sync_mode="peak_motion",
        window_config=BufferWindowConfig(pre_seconds=0.2, post_seconds=0.4),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
        on_batch_ready=lambda done, total, batch: progress_batches.append(
            (done, total, len(batch))
        ),
    )
    assert project.pose_open_calls == []
    assert len(shrunk) == 2
    assert len(shrunk[0].egocentric_rgb) < len(stepped[0].egocentric_rgb)
    assert progress_batches == [(2, 2, 2)]

    # Cold extraction across multiple videos streams one batch per completed video
    vid2 = tmp_path / "v30b.mp4"
    _write_test_mp4(vid2, 150, 30.0)
    pose2 = _StubPose(pts, mask, fps=30.0)
    proj2 = _StubProject(tmp_path, {"v30.mp4": pose, "v30b.mp4": pose2})
    s2 = ContinuumSample(
        bout_index=2,
        record=BoutRecord(2, "labeled", "v30b.mp4", 0, "HTR", "HTR", True, 60, 68, 9),
        continuum_score=0.0,
        rank=3,
        role_tag="border",
        anchor_frame=64,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=149,
    )
    cold_batches: list[tuple[int, int, int]] = []
    out_cold = extract_tile_buffers(
        cast(Project, proj2),
        [short_sample, s2],
        window_config=BufferWindowConfig(pre_seconds=0.3, post_seconds=0.3),
        tile_size_px=96,
        arena_size_px=80,
        on_batch_ready=lambda done, total, batch: cold_batches.append((done, total, len(batch))),
    )
    assert len(out_cold) == 2
    assert len(cold_batches) == 2
    assert cold_batches[-1][0] == 2


def test_equalize_window_uses_true_60fps_pose_rate_with_cache_reuse(tmp_path: Path) -> None:
    """Equalized spans use actual 60 fps metadata (2x frame count vs 30 fps) and reuse cache."""

    def _write_mp4(path: Path, n_frames: int, fps: float) -> None:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter.fourcc(*"mp4v"),
            fps,
            (96, 96),
        )
        for frame_i in range(n_frames):
            img = np.full((96, 96, 3), 60 + (frame_i % 30), dtype=np.uint8)
            writer.write(img)
        writer.release()

    vid60 = tmp_path / "v60.mp4"
    _write_mp4(vid60, 240, 60.0)
    pts, mask = _make_pose_frames(
        240,
        [0.0] * 240,
        [(48.0, 48.0)] * 240,
        body_len=28.0,
    )
    pose60 = _StubPose(pts, mask, fps=60.0)
    proj = _StubProject(tmp_path, {"v60.mp4": pose60})

    # Sample deliberately stores wrong placeholder fps=30.0; extractor must use true 60 fps.
    s_short = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "v60.mp4", 0, "HTR", "HTR", True, 90, 95, 6),
        continuum_score=-0.5,
        rank=1,
        role_tag="core",
        anchor_frame=92,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=239,
    )
    s_long = ContinuumSample(
        bout_index=1,
        record=BoutRecord(1, "labeled", "v60.mp4", 0, "HTR", "HTR", True, 140, 159, 20),
        continuum_score=0.5,
        rank=2,
        role_tag="core",
        anchor_frame=150,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=239,
    )

    cache = ClipBufferCache()
    bufs = extract_tile_buffers(
        cast(Project, proj),
        [s_short, s_long],
        sync_mode="onset",
        window_config=BufferWindowConfig(pre_seconds=0.5, post_seconds=0.5),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
    )
    assert len(bufs) == 2
    assert math.isclose(bufs[0].actual_fps, 60.0, rel_tol=1e-3)
    # 0.5 s pre + ~0.33 s (20f @ 60fps) + 0.5 s post -> ~79 frames (> 60), not 30fps placeholder!
    assert len(bufs[0].egocentric_rgb) == len(bufs[1].egocentric_rgb)
    assert len(bufs[0].egocentric_rgb) >= 75

    proj.pose_open_calls.clear()
    cached = extract_tile_buffers(
        cast(Project, proj),
        [s_short, s_long],
        sync_mode="onset",
        window_config=BufferWindowConfig(pre_seconds=0.5, post_seconds=0.5),
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
        equalize_window=True,
    )
    assert len(cached) == 2
    assert proj.pose_open_calls == []


def test_budget_decimation_keeps_anchor_and_skips_cache(tmp_path: Path) -> None:
    """Budget decimation retains anchor_frame at relative t=0 and does not pollute ClipBufferCache."""
    vid = tmp_path / "v_dec.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (96, 96))
    for frame_i in range(60):
        writer.write(np.full((96, 96, 3), 50 + frame_i, dtype=np.uint8))
    writer.release()

    pts, mask = _make_pose_frames(60, [0.0] * 60, [(48.0, 48.0)] * 60, body_len=28.0)
    pose = _StubPose(pts, mask, fps=30.0)
    proj = _StubProject(tmp_path, {"v_dec.mp4": pose})

    # Pre-window of 5 frames @ 30fps (0.17s) puts anchor_frame at odd index 5 before budget decimation
    sample = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "v_dec.mp4", 0, "HTR", "HTR", True, 15, 25, 11),
        continuum_score=0.0,
        rank=1,
        role_tag="core",
        anchor_frame=15,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=59,
    )
    cache = ClipBufferCache()
    bufs = extract_tile_buffers(
        cast(Project, proj),
        [sample],
        sync_mode="onset",
        window_config=BufferWindowConfig(pre_seconds=0.17, post_seconds=0.17),
        tile_size_px=96,
        arena_size_px=80,
        max_buffer_bytes=120_000,  # Forces step >= 2 decimation
        clip_cache=cache,
        equalize_window=False,
    )
    assert len(bufs) == 1
    assert any(abs(t) < 1e-6 for t in bufs[0].relative_time_sec)
    assert cache.entry_count == 0


def test_resolve_fps_handles_pose_open_error_gracefully(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """PoseOpenError in pose manifest probe falls back to sample FPS without loading Pose."""
    from jabs.continuum.clip_extractor import _resolve_samples_with_true_fps

    pose_file = tmp_path / "bad_pose.h5"
    pose_file.write_bytes(b"stub")

    class _BadVm:
        def video_path(self, vid: str) -> Path:
            return tmp_path / vid

        def get_cached_pose_path(self, _vid: str) -> Path:
            return pose_file

    load_pose_calls: list[Path] = []

    class _BadProj:
        video_manager = _BadVm()

        def load_pose_est(self, p: Path) -> object:
            load_pose_calls.append(p)
            raise AssertionError("load_pose_est must not be called for FPS resolution")

    def _raise_reader(p: Path) -> None:
        raise PoseOpenError(p, "corrupt pose file")

    monkeypatch.setattr("jabs.bale.bout_ops.is_unified_pose_file", lambda _p: True)
    monkeypatch.setattr("jabs.bale.bout_ops.ComponentReader", _raise_reader)

    sample = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "bad.mp4", 0, "HTR", "HTR", True, 5, 10, 6),
        continuum_score=0.0,
        rank=1,
        role_tag="core",
        anchor_frame=5,
        fps=42.0,
        context_start_frame=0,
        context_end_frame=20,
    )
    resolved = _resolve_samples_with_true_fps(cast(Project, _BadProj()), [sample], None, None)
    assert len(resolved) == 1
    assert resolved[0].fps == 42.0
    assert load_pose_calls == []


def test_extract_tile_buffers_skips_bad_video_and_returns_good_tiles(tmp_path: Path) -> None:
    """One corrupt/missing pose file on a page never fails the remaining valid videos."""
    vid_ok = tmp_path / "good.mp4"
    _write_test_mp4(vid_ok, 60, 30.0)
    pts, mask = _make_pose_frames(60, [0.0] * 60, [(120.0, 120.0)] * 60)
    pose_ok = _StubPose(pts, mask, fps=30.0)

    class _PartialBadProj(_StubProject):
        def load_pose_est(self, video_path: Path) -> _StubPose:
            name = Path(video_path).name
            if name == "corrupt.mp4":
                raise PoseOpenError(video_path, "corrupt pose file")
            return super().load_pose_est(video_path)

    proj = _PartialBadProj(tmp_path, {"good.mp4": pose_ok})
    s_good = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "good.mp4", 0, "HTR", "HTR", True, 20, 26, 7),
        continuum_score=0.0,
        rank=1,
        role_tag="core",
        anchor_frame=22,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=59,
    )
    s_bad = ContinuumSample(
        bout_index=1,
        record=BoutRecord(1, "labeled", "corrupt.mp4", 0, "HTR", "HTR", True, 10, 16, 7),
        continuum_score=0.1,
        rank=2,
        role_tag="core",
        anchor_frame=12,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=59,
    )
    cache = ClipBufferCache()
    bufs = extract_tile_buffers(
        cast(Project, proj),
        [s_good, s_bad],
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
    )
    assert [b.sample.record.video for b in bufs] == ["good.mp4"]

    # When valid tile is cached and uncached tile fails pose open, cached tile still returns
    bufs_cached = extract_tile_buffers(
        cast(Project, proj),
        [s_good, s_bad],
        tile_size_px=96,
        arena_size_px=80,
        clip_cache=cache,
    )
    assert [b.sample.record.video for b in bufs_cached] == ["good.mp4"]


def test_real_pose_without_manifest_fps_falls_back_to_video_header_60fps(tmp_path: Path) -> None:
    """Unified/legacy Pose whose manifest omits fps must use true 60 fps video rate, not 30 fps."""
    from jabs.io.internal.pose_file import (
        Component,
        HistoryEntry,
        PoseFile,
        Provenance,
        VideoInfo,
        write_pose_file,
    )
    from jabs.io.internal.pose_file.skeletons import JABS_MOUSE12, jabs_mouse12
    from jabs.io.pose_estimation import open_pose_file

    vid60 = tmp_path / "legacy_no_fps.mp4"
    _write_test_mp4(vid60, 120, 60.0)
    pose_h5 = tmp_path / "legacy_no_fps_pose.h5"
    pts_kps, valid_kps = _make_pose_frames(120, [0.0] * 120, [(120.0, 120.0)] * 120)
    pf = PoseFile(
        dimensions={"frame": 120, "slot": 1, "identity": 1},
        video=VideoInfo(frame_count=120, fps=None, cm_per_pixel=0.1),
        skeletons={JABS_MOUSE12: jabs_mouse12()},
        components=(
            Component(
                id="jabs.pose.points",
                axes=("frame", "slot", "keypoint", "coord"),
                data=pts_kps[:, None, :, :],
                missing={"policy": "nan"},
                units="pixel",
                coord_order="xy",
                skeleton=JABS_MOUSE12,
            ),
            Component(
                id="jabs.pose.point_valid",
                axes=("frame", "slot", "keypoint"),
                data=valid_kps[:, None, :],
                missing={"policy": "none"},
                skeleton=JABS_MOUSE12,
            ),
            Component(
                id="jabs.pose.slot_occupied",
                axes=("frame", "slot"),
                data=np.ones((120, 1), dtype=bool),
                missing={"policy": "none"},
            ),
        ),
        provenance=Provenance(
            history=(
                HistoryEntry(
                    operation="convert",
                    tool="test",
                    version="1",
                    time="2026-12-15T00:00:00Z",
                    source={"format": "v6", "content_hash": "blake2b:00", "filename": "v.h5"},
                    synthesized=(),
                ),
            )
        ),
    )
    write_pose_file(pf, pose_h5, created="2026-12-15T00:00:00Z")

    class _VmWithPose:
        def video_path(self, vid: str) -> Path:
            return tmp_path / vid

        def get_cached_pose_path(self, vid: str) -> Path:
            _ = vid
            return pose_h5

    class _RealPoseProj:
        video_manager = _VmWithPose()

        def load_pose_est(self, _vp: Path) -> object:
            return open_pose_file(pose_h5, cache_dir=tmp_path)

    sample = ContinuumSample(
        bout_index=0,
        record=BoutRecord(0, "labeled", "legacy_no_fps.mp4", 0, "HTR", "HTR", True, 50, 50, 1),
        continuum_score=0.0,
        rank=1,
        role_tag="core",
        anchor_frame=50,
        fps=30.0,
        context_start_frame=0,
        context_end_frame=119,
    )
    bufs = extract_tile_buffers(
        cast(Project, _RealPoseProj()),
        [sample],
        sync_mode="onset",
        window_config=BufferWindowConfig(pre_seconds=0.2, post_seconds=0.2),
        tile_size_px=96,
        arena_size_px=80,
        equalize_window=False,
    )
    assert len(bufs) == 1
    assert math.isclose(bufs[0].actual_fps, 60.0, rel_tol=1e-3)
    # 0.2 s @ 60 fps = 12 frames before and 12 frames after frame 50 -> 25 frames total
    assert len(bufs[0].egocentric_rgb) == 25
    assert bufs[0].sample.context_start_frame == 38
    assert bufs[0].sample.context_end_frame == 62
