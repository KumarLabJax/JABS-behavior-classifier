"""Headless unit tests for Auto-Follow trajectory stabilization and deadzone logic."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from jabs.io.pose_estimation import open_pose_file

try:
    from jabs.ui.player_widget.follow_stabilizer import (
        FOLLOW_DEADZONE_RATIO,
        build_stabilized_follow_track,
        compute_follow_camera_center,
        extract_raw_follow_track,
        smooth_follow_track,
    )

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as exc:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {exc}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


def test_smooth_follow_track_preserves_linear_ramp_without_lag() -> None:
    """Zero-lag smoothing preserves a constant-velocity ramp inside boundaries."""
    num_frames = 60
    t = np.arange(num_frames, dtype=np.float64)
    raw = np.column_stack((100.0 + 4.0 * t, 200.0 - 2.5 * t))

    smoothed = smooth_follow_track(raw, fps=30.0, cm_per_pixel=0.08)

    assert smoothed.shape == raw.shape
    np.testing.assert_allclose(smoothed[12:-12], raw[12:-12], rtol=0.0, atol=1e-6)


def test_smooth_follow_track_rejects_one_and_two_frame_spikes() -> None:
    """Centered median filter removes 1-frame and 2-frame pose outliers."""
    raw = np.tile([300.0, 250.0], (40, 1))
    raw[10] = [520.0, 410.0]
    raw[25] = [120.0, 90.0]
    raw[26] = [125.0, 95.0]

    smoothed = smooth_follow_track(raw, fps=30.0, cm_per_pixel=0.08)

    np.testing.assert_allclose(smoothed, np.tile([300.0, 250.0], (40, 1)), rtol=0.0, atol=1e-6)


def test_smooth_follow_track_gap_interpolation_and_nan_isolation() -> None:
    """Short gaps <= 0.5 s interpolate; long gaps stay NaN and do not bleed across."""
    raw = np.full((80, 2), np.nan, dtype=np.float64)
    # Leading NaNs [0:5], valid [5:15] at y=100, short gap [15:25] (10 frames <= 15),
    # valid [25:40] at y=100, long gap [40:60] (20 frames > 15), valid [60:75] at y=400,
    # trailing NaNs [75:80].
    raw[5:15] = [100.0, 100.0]
    raw[25:40] = [100.0, 100.0]
    raw[60:75] = [400.0, 400.0]

    smoothed = smooth_follow_track(raw, fps=30.0, cm_per_pixel=0.08)

    assert np.all(np.isnan(smoothed[:5]))
    assert np.all(np.isnan(smoothed[75:]))
    assert np.all(np.isnan(smoothed[40:60]))
    assert np.all(np.isfinite(smoothed[15:25]))
    # Segments on either side of the long gap must stay isolated (no cross-gap blending).
    np.testing.assert_allclose(smoothed[5:40], 100.0, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(smoothed[60:75], 400.0, rtol=0.0, atol=1e-6)


def test_smooth_follow_track_low_fps_respects_half_second_gap_limit() -> None:
    """Low-fps videos use floor(0.5 * fps) so > 0.5 s gaps are never interpolated."""
    raw = np.array([[100.0, 100.0], [np.nan, np.nan], [200.0, 200.0]], dtype=np.float64)

    # At 1 fps a 1-frame missing gap is > 0.5 s (max_gap = 0) -> must stay NaN.
    low_fps = smooth_follow_track(raw, fps=1.0, cm_per_pixel=0.08)
    assert np.all(np.isnan(low_fps[1]))

    # At 2 fps floor(0.5 * 2) == 1 -> 1-frame gap interpolates cleanly.
    two_fps = smooth_follow_track(raw, fps=2.0, cm_per_pixel=0.08)
    assert np.all(np.isfinite(two_fps[1]))
    assert two_fps[1].tolist() == pytest.approx([150.0, 150.0])


@pytest.mark.parametrize(
    ("cm_per_pixel", "jump_px", "should_split"),
    [
        (0.079, 130.0, True),  # 250 / 30 / 0.079 = 105.5 px threshold -> splits
        (0.02, 130.0, False),  # 250 / 30 / 0.02 = 416.7 px threshold -> stays smooth
        (None, 200.0, True),  # fallback 150 px threshold -> splits
        (None, 80.0, False),  # fallback 150 px threshold -> stays smooth
    ],
)
def test_smooth_follow_track_physical_scale_teleport_split(
    cm_per_pixel: float | None, jump_px: float, should_split: bool
) -> None:
    """Physical cm_per_pixel scales the teleport split threshold accurately."""
    raw = np.zeros((30, 2), dtype=np.float64)
    raw[:15] = [200.0, 200.0]
    raw[15:] = [200.0 + jump_px, 200.0]

    smoothed = smooth_follow_track(raw, fps=30.0, cm_per_pixel=cm_per_pixel)

    if should_split:
        assert smoothed[14, 0] == pytest.approx(200.0, abs=1e-6)
        assert smoothed[15, 0] == pytest.approx(200.0 + jump_px, abs=1e-6)
    else:
        assert smoothed[14, 0] > 205.0
        assert smoothed[15, 0] < 200.0 + jump_px - 5.0


def test_smooth_follow_track_handles_empty_and_invalid_shape() -> None:
    """Empty (0, 2) arrays return empty; invalid rank raises ValueError."""
    empty = smooth_follow_track(np.empty((0, 2), dtype=np.float32))
    assert empty.shape == (0, 2)
    assert empty.dtype == np.float64

    with pytest.raises(ValueError, match="shape"):
        smooth_follow_track(np.zeros((5, 3), dtype=np.float64))


def test_extract_raw_follow_track_bbox_fallback_and_invalid_box_guard() -> None:
    """Missing hulls fall back to valid bounding boxes and skip NaN/degenerate boxes."""
    hulls = [
        box(90.0, 90.0, 110.0, 110.0),  # centroid (100, 100)
        None,  # valid bbox -> (300, 200)
        Polygon(),  # empty geometry + degenerate bbox -> stays NaN
        None,  # NaN bbox -> stays NaN
    ]
    bboxes = np.array(
        [
            [[0.0, 0.0], [10.0, 10.0]],
            [[280.0, 180.0], [320.0, 220.0]],
            [[100.0, 100.0], [100.0, 120.0]],
            [[np.nan, 10.0], [30.0, 40.0]],
        ],
        dtype=np.float32,
    )
    pose = mock.Mock(identities=[0], has_bounding_boxes=True, fps=30.0, cm_per_pixel=None)
    pose.get_identity_convex_hulls.return_value = hulls
    pose.get_bounding_boxes.return_value = bboxes

    raw = extract_raw_follow_track(pose, 0)

    assert raw[0].tolist() == pytest.approx([100.0, 100.0])
    assert raw[1].tolist() == pytest.approx([300.0, 200.0])
    assert np.all(np.isnan(raw[2]))
    assert np.all(np.isnan(raw[3]))


def test_compute_follow_camera_center_deadzone_snap_and_edge_clamping() -> None:
    """Deadzone holds still inside threshold, glides outside, snaps on jump, and clamps."""
    # Inside 8% deadzone of 200x200 crop (16 px) -> holds center at (400, 400).
    cx, cy = compute_follow_camera_center(
        target=(412.0, 390.0),
        current_center=(400.0, 400.0),
        crop_width=200,
        crop_height=200,
        img_width=800,
        img_height=800,
        snap=False,
    )
    assert (cx, cy) == (400.0, 400.0)

    # Move past deadzone (dx = +30 > 16) -> trails target by exactly deadzone width.
    dz = 200 * FOLLOW_DEADZONE_RATIO
    cx, cy = compute_follow_camera_center(
        target=(430.0, 400.0),
        current_center=(400.0, 400.0),
        crop_width=200,
        crop_height=200,
        img_width=800,
        img_height=800,
        snap=False,
    )
    assert cx == pytest.approx(430.0 - dz)
    assert cy == pytest.approx(400.0)

    # Out-of-viewport jump -> snaps immediately even when snap=False.
    cx, cy = compute_follow_camera_center(
        target=(650.0, 600.0),
        current_center=(414.0, 400.0),
        crop_width=200,
        crop_height=200,
        img_width=800,
        img_height=800,
        snap=False,
    )
    assert (cx, cy) == (650.0, 600.0)

    # Edge clamping at top-left corner prevents center going below crop/2.
    cx, cy = compute_follow_camera_center(
        target=(20.0, 30.0),
        current_center=None,
        crop_width=200,
        crop_height=200,
        img_width=800,
        img_height=800,
        snap=True,
    )
    assert (cx, cy) == (100.0, 100.0)


def test_build_stabilized_follow_track_reduces_jitter_on_real_pose_file() -> None:
    """Stabilizer cuts p95 frame-to-frame acceleration by >50% on real JABS pose data."""
    pose_path = Path(__file__).resolve().parents[1] / "data" / "sample_pose_est_v6.h5"
    with open_pose_file(pose_path) as pose:
        for identity in pose.identities:
            raw = extract_raw_follow_track(pose, identity)
            stabilized = build_stabilized_follow_track(pose, identity)

            assert stabilized.shape == raw.shape
            raw_accel = np.linalg.norm(np.diff(raw, n=2, axis=0), axis=1)
            stab_accel = np.linalg.norm(np.diff(stabilized, n=2, axis=0), axis=1)

            raw_p95 = float(np.nanpercentile(raw_accel, 95))
            stab_p95 = float(np.nanpercentile(stab_accel, 95))
            assert stab_p95 < raw_p95 * 0.5
