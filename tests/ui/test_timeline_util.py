"""Tests for the shared detail-bar geometry helpers in jabs.ui."""

import math
from unittest import mock

import numpy as np
import pytest

from jabs.behavior_search import SearchHit

try:
    from jabs.ui.behavior_timeline.track_widgets.timeline_util import (
        detail_x_to_frame,
        frame_edge_x,
        frame_pixel_widths,
        overview_x_to_frame,
        render_search_hits,
        window_frame_count,
        window_geometry,
    )

    SKIP_UI_TESTS = False
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


def test_window_geometry_fully_in_bounds() -> None:
    """A window well inside the video has no padding and spans the full width."""
    geometry = window_geometry(
        current_frame=500, window_size=100, num_frames=1000, frame_width=2.0
    )

    assert (geometry.start, geometry.end) == (400, 600)
    assert (geometry.slice_start, geometry.slice_end) == (400, 600)
    assert geometry.n_in_bounds == 201
    assert geometry.n_start_pad == 0
    assert (geometry.x0, geometry.width_px) == (0, 402)
    assert geometry.has_in_bounds_content


def test_window_geometry_pads_before_video_start() -> None:
    """A window centered near frame zero pads the frames before the video."""
    geometry = window_geometry(current_frame=10, window_size=100, num_frames=1000, frame_width=2.0)

    assert geometry.start == -90
    assert geometry.n_start_pad == 90
    assert (geometry.slice_start, geometry.slice_end) == (0, 110)
    assert geometry.n_in_bounds == 111
    assert (geometry.x0, geometry.width_px) == (180, 222)


def test_window_geometry_clamps_to_last_frame() -> None:
    """A window centered near the end stops at the video's last frame."""
    geometry = window_geometry(
        current_frame=990, window_size=100, num_frames=1000, frame_width=2.0
    )

    assert geometry.end == 1090
    assert geometry.slice_end == 999
    assert geometry.n_in_bounds == 110
    assert geometry.n_start_pad == 0
    assert (geometry.x0, geometry.width_px) == (0, 220)


def test_window_geometry_no_frames() -> None:
    """A video with no frames yields no in-bounds content."""
    geometry = window_geometry(current_frame=0, window_size=100, num_frames=0, frame_width=2.0)

    assert geometry.n_in_bounds <= 0
    assert not geometry.has_in_bounds_content


def test_window_geometry_subpixel_frames_have_no_content() -> None:
    """A window narrower than one pixel per frame can still occupy zero pixels."""
    geometry = window_geometry(current_frame=0, window_size=100, num_frames=1, frame_width=0.4)

    assert geometry.n_in_bounds == 1
    assert geometry.width_px == 0
    assert not geometry.has_in_bounds_content


@pytest.mark.parametrize(
    ("frame_width", "num_frames"),
    [(2.0, 1000), (0.37, 1000), (1.0, 1000), (3.25, 1000), (0.5, 211)],
    ids=["wide", "subpixel", "exact", "fractional", "half"],
)
def test_frame_pixel_widths_tile_the_region(frame_width: float, num_frames: int) -> None:
    """Per-frame widths cover the in-bounds region exactly, with no gap or overlap."""
    geometry = window_geometry(
        current_frame=50, window_size=100, num_frames=num_frames, frame_width=frame_width
    )
    widths = frame_pixel_widths(geometry, frame_width)

    assert widths.shape == (geometry.n_in_bounds,)
    assert np.all(widths >= 0)
    assert widths.sum() == geometry.width_px


def test_frame_pixel_widths_uniform_when_frame_width_is_integral() -> None:
    """An integral pixels-per-frame gives every frame the same width."""
    geometry = window_geometry(
        current_frame=500, window_size=100, num_frames=1000, frame_width=3.0
    )

    assert np.all(frame_pixel_widths(geometry, 3.0) == 3)


@pytest.mark.parametrize(("window_size", "expected"), [(0, 1), (1, 3), (100, 201)])
def test_window_frame_count_includes_current_frame(window_size: int, expected: int) -> None:
    """A window spans its frames on both sides plus the current frame."""
    assert window_frame_count(window_size) == expected


# a 201 frame window (window size 100) starting at frame 400, as a detail bar paints it
_WINDOW_START = 400
_WINDOW_FRAMES_TOTAL = 201
_BAR_HEIGHT = 32
_FRAME_WIDTH = 2.0


def _hit(start_frame: int, end_frame: int) -> SearchHit:
    """Build a search hit covering an inclusive frame range."""
    return SearchHit(
        file="video.avi",
        identity="0",
        behavior="walking",
        start_frame=start_frame,
        end_frame=end_frame,
    )


def _render(hit: SearchHit) -> mock.Mock:
    """Render one hit onto a recording painter and return the painter."""
    painter = mock.Mock()
    render_search_hits(
        painter,
        [hit],
        0,
        _WINDOW_START,
        _FRAME_WIDTH,
        _BAR_HEIGHT,
        _WINDOW_FRAMES_TOTAL,
    )
    return painter


def _drew_anything(painter: mock.Mock) -> bool:
    """Whether the painter was asked to draw a hit marker or either end diamond."""
    return bool(painter.drawLine.call_args_list or painter.drawPolygon.call_args_list)


@pytest.mark.parametrize(
    ("start_frame", "end_frame"),
    [
        (_WINDOW_START - 10, _WINDOW_START - 1),
        (_WINDOW_START - 1, _WINDOW_START - 1),
        (_WINDOW_START + _WINDOW_FRAMES_TOTAL, _WINDOW_START + _WINDOW_FRAMES_TOTAL + 10),
        (_WINDOW_START + _WINDOW_FRAMES_TOTAL + 5, _WINDOW_START + _WINDOW_FRAMES_TOTAL + 5),
    ],
    ids=["before", "ends-one-frame-before", "starts-one-frame-after", "well-after"],
)
def test_render_search_hits_skips_hits_outside_the_window(
    start_frame: int, end_frame: int
) -> None:
    """A hit that does not overlap the window draws nothing, not a marker at the edge."""
    assert not _drew_anything(_render(_hit(start_frame, end_frame)))


@pytest.mark.parametrize(
    ("start_frame", "end_frame"),
    [
        (_WINDOW_START, _WINDOW_START),
        (_WINDOW_START - 10, _WINDOW_START),
        (_WINDOW_START + _WINDOW_FRAMES_TOTAL - 1, _WINDOW_START + _WINDOW_FRAMES_TOTAL + 10),
        (_WINDOW_START - 50, _WINDOW_START + _WINDOW_FRAMES_TOTAL + 50),
    ],
    ids=["first-frame", "overlaps-start", "last-frame", "spans-window"],
)
def test_render_search_hits_draws_hits_overlapping_the_window(
    start_frame: int, end_frame: int
) -> None:
    """A hit sharing even one frame with the window is drawn."""
    assert _drew_anything(_render(_hit(start_frame, end_frame)))


@pytest.mark.parametrize(
    ("x", "width", "num_frames", "expected"),
    [
        (0.0, 1000, 1800, 0),
        (500.0, 1000, 1800, 900),
        (999.9, 1000, 1800, 1799),
        (-10.0, 1000, 1800, 0),
        (1200.0, 1000, 1800, 1799),
    ],
)
def test_overview_x_to_frame_maps_and_clamps(
    x: float, width: int, num_frames: int, expected: int
) -> None:
    """Overview click positions map linearly across [0, num_frames - 1] with clamping."""
    assert overview_x_to_frame(x, width, num_frames) == expected


@pytest.mark.parametrize(
    ("x", "width", "num_frames"),
    [
        (10.0, 0, 1800),
        (10.0, -5, 1800),
        (10.0, 500, 0),
        (math.nan, 500, 1800),
        (math.inf, 500, 1800),
    ],
)
def test_overview_x_to_frame_returns_none_on_invalid_inputs(
    x: float, width: int, num_frames: int
) -> None:
    """Non-positive geometry, empty video, or non-finite coordinates return None."""
    assert overview_x_to_frame(x, width, num_frames) is None


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.0, 9),
        (2.99, 9),
        (3.0, 10),
        (3.2, 10),
        (5.99, 10),
        (6.0, 11),
        (6.5, 11),
        (9.99, 11),
    ],
)
def test_detail_x_to_frame_matches_drawn_pixel_boundaries(x: float, expected: int) -> None:
    """Floored frame_edge_x boundaries map to the slot actually painted at that pixel."""
    # width=10, window_size=1 -> frame_width = 10/3, so frame_edge_x is 0, 3, 6, 10.
    assert detail_x_to_frame(x, width=10, current_frame=10, window_size=1, num_frames=100) == (
        expected
    )
    assert detail_x_to_frame(5.0, width=10, current_frame=10, window_size=0, num_frames=100) == 10


@pytest.mark.parametrize("window_size", [1, 100])
@pytest.mark.parametrize("width", [10, 180, 600, 1005, 1213])
def test_detail_x_to_frame_matches_frame_pixel_widths_every_pixel(
    width: int, window_size: int
) -> None:
    """Every widget pixel column seeks to the exact frame draw_frame_colors paints there."""
    current_frame = 500
    num_frames = 1800
    window_frames = window_frame_count(window_size)
    frame_width = width / window_frames
    geometry = window_geometry(current_frame, window_size, num_frames, frame_width)
    painted_slots = np.repeat(np.arange(window_frames), frame_pixel_widths(geometry, frame_width))
    assert len(painted_slots) == width

    for px, expected_slot in enumerate(painted_slots):
        expected_frame = geometry.start + int(expected_slot)
        assert (
            detail_x_to_frame(float(px), width, current_frame, window_size, num_frames)
            == expected_frame
        )
        assert (
            detail_x_to_frame(px + 0.5, width, current_frame, window_size, num_frames)
            == expected_frame
        )


@pytest.mark.parametrize("width", [1005, 600, 1213])
@pytest.mark.parametrize("window_offset", [0, 50, 100, 150, 200])
def test_detail_x_to_frame_inverts_frame_edge_x(width: int, window_offset: int) -> None:
    """Clicking the left edge, midpoint, or rightmost pixel of a slot recovers its frame."""
    window_size = 100
    current_frame = 500
    num_frames = 1800
    fw = width / window_frame_count(window_size)
    left = frame_edge_x(window_offset, fw)
    right = frame_edge_x(window_offset + 1, fw)
    assert right > left

    expected_frame = (current_frame - window_size) + window_offset
    for click_x in (float(left), (left + right) / 2.0, float(right - 1)):
        assert (
            detail_x_to_frame(click_x, width, current_frame, window_size, num_frames)
            == expected_frame
        )


def test_detail_x_to_frame_clamps_out_of_bounds_padding() -> None:
    """Clicks outside [0, width) or in hatched start/end padding clamp cleanly."""
    assert detail_x_to_frame(0.0, 1005, 0, 100, 1800) == 0
    assert detail_x_to_frame(1004.0, 1005, 1799, 100, 1800) == 1799
    assert detail_x_to_frame(-50.0, 1005, 500, 100, 1800) == 400
    assert detail_x_to_frame(1050.0, 1005, 500, 100, 1800) == 600
    assert detail_x_to_frame(-50.0, 180, 500, 100, 1800) == 400
    assert detail_x_to_frame(200.0, 180, 500, 100, 1800) == 600


@pytest.mark.parametrize(
    ("x", "width", "window_size", "num_frames"),
    [
        (10.0, 0, 100, 1800),
        (10.0, 500, -1, 1800),
        (10.0, 500, 100, 0),
        (math.nan, 500, 100, 1800),
    ],
)
def test_detail_x_to_frame_returns_none_on_invalid_inputs(
    x: float, width: int, window_size: int, num_frames: int
) -> None:
    """Invalid geometry, negative window size, empty video, or non-finite x returns None."""
    assert detail_x_to_frame(x, width, 100, window_size, num_frames) is None
