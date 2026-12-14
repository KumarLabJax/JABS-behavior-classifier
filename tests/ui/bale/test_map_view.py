"""Geometry of BALE's 2D maps (``jabs.ui.bale.map_view``)."""

import numpy as np
import pytest

from jabs.ui.bale.map_view import (
    clamp_zoom_limits,
    finite_point_indices,
    indices_in_box,
    indices_in_polygon,
    lasso_polygon,
    names_in_box,
    names_in_polygon,
    video_selection_note,
    zoom_about,
    zoom_step_anchor,
)

FULL_X = (0.0, 10.0)
FULL_Y = (0.0, 10.0)
COORDS = np.array([[1.0, 1.0], [5.0, 5.0], [9.0, 9.0], [np.nan, 5.0], [5.0, 1.0]])
SQUARE = np.array([[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0]])


def test_clamp_zoom_limits_keeps_a_normal_view() -> None:
    """A view within bounds is unchanged, whichever way its ranges are given."""
    assert clamp_zoom_limits((6.0, 2.0), (3.0, 7.0), FULL_X, FULL_Y) == ((2.0, 6.0), (3.0, 7.0))


def test_clamp_zoom_limits_bounds_the_zoom() -> None:
    """A view is at most 5x and at least 1/1000 of the full map."""
    (x0, x1), (y0, y1) = clamp_zoom_limits((-500.0, 500.0), (5.0, 5.0), FULL_X, FULL_Y)
    assert (x1 - x0) == pytest.approx(50.0)
    assert (y1 - y0) == pytest.approx(0.01)


def test_clamp_zoom_limits_keeps_the_center_near_the_data() -> None:
    """The center stays within one map width of the data."""
    (x0, x1), _ = clamp_zoom_limits((100.0, 102.0), (4.0, 6.0), FULL_X, FULL_Y)
    assert (x0 + x1) / 2 == pytest.approx(20.0)


def test_clamp_zoom_limits_keeps_an_inverted_y_axis() -> None:
    """An inverted y axis stays inverted."""
    _, ylim = clamp_zoom_limits((2.0, 6.0), (3.0, 7.0), FULL_X, (10.0, 0.0))
    assert ylim == (7.0, 3.0)


def test_zoom_about_keeps_the_anchor_in_place() -> None:
    """Zooming scales distances from the anchor."""
    assert zoom_about((0.0, 10.0), (0.0, 10.0), 2.0, 8.0, 0.5) == ((1.0, 6.0), (4.0, 9.0))


@pytest.mark.parametrize(
    ("selected", "expected"),
    [(None, (5.0, 5.0)), ((2.0, 3.0), (2.0, 3.0)), ((12.0, 3.0), (5.0, 5.0))],
    ids=["no-selection", "selection-in-view", "selection-out-of-view"],
)
def test_zoom_step_anchor(
    selected: tuple[float, float] | None, expected: tuple[float, float]
) -> None:
    """Zoom buttons zoom about the selection when it is in view, else the center."""
    assert zoom_step_anchor((0.0, 10.0), (10.0, 0.0), selected) == expected


def test_finite_point_indices() -> None:
    """Points without a finite position are left out."""
    assert finite_point_indices(COORDS, [4, 3, 0]) == [4, 0]


def test_indices_in_box() -> None:
    """A box selects candidates inside it, edges included."""
    assert indices_in_box(COORDS, [0, 1, 2, 4], 1.0, 5.0, 1.0, 5.0) == [0, 1, 4]
    assert indices_in_box(COORDS, [2], 1.0, 5.0, 1.0, 5.0) == []


@pytest.mark.parametrize(
    "poly",
    [None, [[0, 0], [1, 1]], [1, 2, 3]],
    ids=["none", "two-points", "flat"],
)
def test_lasso_polygon_rejects_non_polygons(poly: object) -> None:
    """A lasso needs at least three 2D vertices."""
    assert lasso_polygon(poly) is None


def test_lasso_polygon() -> None:
    """A valid lasso becomes a float array."""
    poly = lasso_polygon([[0, 0], [1, 0], [0, 1]])
    assert poly is not None
    assert poly.dtype == np.float64
    assert poly.shape == (3, 2)


def test_indices_in_polygon() -> None:
    """A lasso selects the candidates inside it."""
    assert indices_in_polygon(COORDS, [0, 1, 2, 4], SQUARE) == [1]


def test_names_in_box_and_polygon() -> None:
    """Videos are selected by name."""
    coords = np.array([[1.0, 1.0], [5.0, 5.0], [9.0, 9.0]])
    names = ["a.mp4", "b.mp4", "c.mp4"]
    assert names_in_box(coords, names, 0.0, 5.0, 0.0, 5.0) == {"a.mp4", "b.mp4"}
    assert names_in_polygon(coords, names, SQUARE) == {"b.mp4"}


@pytest.mark.parametrize(
    ("relaxed", "expected"),
    [
        ("", ""),
        ("preset", " (switched filter to All Videos)"),
        ("todo", " (included Seen videos)"),
        ("both", " (switched to All Videos & included Seen)"),
    ],
)
def test_video_selection_note(relaxed: str, expected: str) -> None:
    """The note says which filters a map selection loosened."""
    assert video_selection_note(relaxed) == expected
