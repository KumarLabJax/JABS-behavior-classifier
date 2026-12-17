"""Tests for drawing paths over a frame."""

from __future__ import annotations

import numpy as np
import pytest

from jabs.path_image import draw_paths, identity_colors, path_runs
from jabs.path_image.render import _line_width

_NAN = np.nan
_RED = (0, 0, 255)


def _background(size: int = 100) -> np.ndarray:
    """A uniform gray BGR frame."""
    return np.full((size, size, 3), 128, dtype=np.uint8)


def _is_color(pixel: np.ndarray, color: tuple[int, int, int]) -> bool:
    """Whether a pixel is ``color``, allowing for anti-aliasing blending in some gray."""
    return bool(np.all(np.abs(pixel.astype(int) - np.array(color)) <= 40))


def test_path_runs_splits_at_gaps() -> None:
    """Invalid frames split the path; each run keeps its positions in order."""
    positions = np.array(
        [[0, 0], [1, 1], [_NAN, _NAN], [3, 3], [4, 4], [5, 5], [_NAN, 6], [7, 7], [8, 8]],
        dtype=np.float64,
    )
    runs = path_runs(positions)
    assert [run.tolist() for run in runs] == [
        [[0, 0], [1, 1]],
        [[3, 3], [4, 4], [5, 5]],
        [[7, 7], [8, 8]],
    ]


def test_path_runs_drops_single_frame_runs_and_leading_trailing_gaps() -> None:
    """A run of one frame has no line, and gaps at either end produce no run."""
    positions = np.array(
        [[_NAN, _NAN], [1, 1], [_NAN, _NAN], [3, 3], [4, 4], [_NAN, _NAN]], dtype=np.float64
    )
    assert [run.tolist() for run in path_runs(positions)] == [[[3, 3], [4, 4]]]


@pytest.mark.parametrize(
    "positions",
    [np.empty((0, 2)), np.full((5, 2), _NAN)],
    ids=["empty", "all-invalid"],
)
def test_path_runs_without_valid_frames(positions: np.ndarray) -> None:
    """A path with no valid frames has no runs."""
    assert path_runs(positions) == []


@pytest.mark.parametrize("count", [0, 1, 3, 7, 12])
def test_identity_colors_are_distinct_and_stable(count: int) -> None:
    """Each identity gets its own color, the same on every call."""
    colors = identity_colors(count)
    assert len(colors) == count
    assert len(set(colors)) == count
    assert colors == identity_colors(count)
    assert all(0 <= c <= 255 for color in colors for c in color)


def test_identity_colors_prefix_is_shared() -> None:
    """Identity i has the same color however many identities there are."""
    assert identity_colors(12)[:3] == identity_colors(3)


def test_draw_paths_draws_on_a_copy() -> None:
    """The background is left untouched and the line is drawn in the path's color."""
    background = _background()
    positions = np.array([[10, 50], [90, 50]], dtype=np.float64)
    image = draw_paths(background, [(positions, _RED)])

    assert np.all(background == 128)
    assert image.shape == background.shape
    assert _is_color(image[50, 50], _RED)


def test_draw_paths_does_not_join_across_a_gap() -> None:
    """The line stops at an invalid frame instead of jumping to the next valid one."""
    positions = np.array([[10, 50], [30, 50], [_NAN, _NAN], [70, 50], [90, 50]], dtype=np.float64)
    image = draw_paths(_background(), [(positions, _RED)])

    assert _is_color(image[50, 20], _RED)
    assert _is_color(image[50, 80], _RED)
    # the middle of the gap is untouched
    assert tuple(image[50, 50]) == (128, 128, 128)


def test_draw_paths_draws_later_paths_on_top() -> None:
    """Where paths cross, the one drawn last shows."""
    blue = (255, 0, 0)
    horizontal = np.array([[10, 50], [90, 50]], dtype=np.float64)
    vertical = np.array([[50, 10], [50, 90]], dtype=np.float64)
    image = draw_paths(_background(), [(horizontal, _RED), (vertical, blue)])
    assert _is_color(image[50, 50], blue)


def test_draw_paths_with_no_paths_copies_the_background() -> None:
    """Nothing to draw leaves a plain copy of the frame."""
    background = _background()
    image = draw_paths(background, [])
    assert image is not background
    np.testing.assert_array_equal(image, background)


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(32, 32, 1), (800, 800, 1), (1920, 1080, 2), (4000, 3000, 2)],
    ids=["tiny", "open-field", "1080p", "large"],
)
def test_line_width_grows_sub_linearly(width: int, height: int, expected: int) -> None:
    """Wider frames get wider lines, by the square root of their size."""
    assert _line_width(width, height) == expected
