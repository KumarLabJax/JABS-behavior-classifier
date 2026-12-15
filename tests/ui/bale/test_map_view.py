"""Geometry of BALE's 2D maps (``jabs.ui.bale.map_view``)."""

import numpy as np
import pytest

from jabs.bale.models import BoutRecord
from jabs.ui.bale.map_view import (
    bout_hover_tip,
    clamp_zoom_limits,
    empty_map_message,
    finite_point_indices,
    indices_in_box,
    indices_in_polygon,
    lasso_polygon,
    map_title,
    names_in_box,
    names_in_polygon,
    padded_bounds,
    top_cage_groups,
    video_scatter_limits,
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


def test_padded_bounds() -> None:
    """The full view pads the points by 5%, or by 1 when a range is flat; NaN is ignored."""
    coords = np.array([[0.0, 2.0], [10.0, 2.0], [np.nan, 2.0]])
    assert padded_bounds(coords) == ((-0.5, 10.5), (1.0, 3.0))


def test_video_scatter_limits() -> None:
    """The Videos map leaves headroom, with minimum sizes for small values."""
    assert video_scatter_limits(np.array([[0.0, 0.0]])) == ((-0.6, 3.0), (-0.5, 4.0))
    (x0, x1), (y0, y1) = video_scatter_limits(np.array([[100.0, 50.0], [3.0, 1.0]]))
    assert (x0, x1) == pytest.approx((-5.0, 112.0))
    assert (y0, y1) == pytest.approx((-3.0, 57.0))


def test_top_cage_groups() -> None:
    """Up to 8 cages all get colors; beyond that the 7 largest do, ties by name."""
    assert top_cage_groups(["b", "a", "b"]) == ["b", "a"]
    cages = [f"c{i}" for i in range(9) for _ in range(9 - i)] + ["c8x"]
    assert top_cage_groups(cages) == ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]
    eight = [f"c{i}" for i in range(8)]
    assert top_cage_groups(eight) == eight


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"has_eligible": True}, "No bouts match the active filter."),
        ({"mode": "predict", "scope_label": "Grooming"}, "No predicted Grooming bouts to review."),
        ({"cache_notice": "2 tracks have out-of-date features"}, "No bouts loaded for this view."),
        ({}, "No bouts to display for this view."),
        ({"is_spatial": True}, "No mappable arena pose coordinates for this view."),
        (
            {"is_spatial": True, "mode": "predict"},
            "No mappable arena pose coordinates for this view.",
        ),
    ],
    ids=[
        "filtered",
        "no-predictions",
        "skipped-tracks",
        "nothing",
        "cage-map",
        "cage-map-predict",
    ],
)
def test_empty_map_message(kw: dict, expected: str) -> None:
    """The empty map explains why it is empty."""
    args: dict = {
        "is_spatial": False,
        "mode": "audit",
        "has_eligible": False,
        "scope_label": "",
        "cache_notice": None,
    }
    args.update(kw)
    assert empty_map_message(**args).split("\n")[0] == expected


def _title(**kw: object) -> str:
    """Call ``map_title`` with an unfiltered, unzoomed Similarity Map of 10 bouts."""
    args: dict = {
        "is_spatial": False,
        "mode": "audit",
        "n_visible": 10,
        "n_eligible": 10,
        "n_tab_total": 12,
        "has_active_filter": False,
        "zoomed": False,
        "has_backdrop": False,
        "optimal_k": 4,
        "lens_label": "Intrinsic",
    }
    args.update(kw)
    return map_title(**args)


def test_map_title() -> None:
    """Titles name the map, count filtered bouts and mark zoom."""
    assert _title() == "Similarity Map"
    assert _title(n_visible=4, has_active_filter=True, zoomed=True) == (
        "Similarity Map [4/10] [Zoomed]"
    )
    assert _title(n_visible=4) == "Similarity Map"
    assert _title(mode="predict", has_backdrop=True) == "Predictions Map (Predicted + Labeled)"
    assert _title(mode="predict") == "Predictions Map (Predicted only)"
    assert _title(mode="subtypes") == "Movement Groups (4 - Intrinsic)"
    assert _title(is_spatial=True) == "Cage Map (10/12 mapped)"
    assert _title(is_spatial=True, n_visible=4, has_active_filter=True) == "Cage Map (4/10)"


def test_bout_hover_tip() -> None:
    """A tip names the bout, then its arena position and/or issue."""
    rec = BoutRecord(
        bout_id=7,
        source="labeled",
        video="v.mp4",
        identity=0,
        behavior="Grooming",
        class_name="Grooming",
        is_positive=True,
        start_frame=10,
        end_frame=20,
        duration_frames=11,
    )
    kw: dict = {"short_name": "v", "animal_text": "Mouse A"}
    head = "#7 • Grooming (labeled)\nv • Mouse A • 10\u201320\n"
    assert (
        bout_hover_tip(rec, **kw, arena_xy=None, normalized_arena=False, issue_badge="Clean")
        == head + "Clean"
    )
    assert (
        bout_hover_tip(rec, **kw, arena_xy=(0.125, 0.5), normalized_arena=True, issue_badge=None)
        == head + "Arena: (0.12, 0.50)"
    )
    assert (
        bout_hover_tip(
            rec, **kw, arena_xy=(10.4, 20.6), normalized_arena=False, issue_badge="Clean"
        )
        == head + "Arena: (10, 21) px • Clean"
    )
