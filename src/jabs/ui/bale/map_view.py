"""BALE's 2D maps: their bounds, zoom, box and lasso selection, titles and tooltips."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt
from matplotlib.path import Path as MplPath

if TYPE_CHECKING:
    from jabs.bale.models import BoutRecord

logger = logging.getLogger(__name__)

# An axis range as (low, high); a y range runs high to low on an inverted axis.
AxisLimits: TypeAlias = tuple[float, float]

# Tightest and widest zoom, as fractions of the full map's width and height.
MIN_ZOOM_FRACTION = 1e-3
MAX_ZOOM_FRACTION = 5.0


def clamp_zoom_limits(
    xlim: AxisLimits,
    ylim: AxisLimits,
    default_xlim: AxisLimits,
    default_ylim: AxisLimits,
) -> tuple[AxisLimits, AxisLimits]:
    """Return a requested map view, kept within sensible zoom and pan bounds.

    The view is at most 5x and at least 1/1000 of the full map in each direction,
    and its center stays within one full map width or height of the data.

    Args:
        xlim: The requested x range, in either order.
        ylim: The requested y range, in either order.
        default_xlim: The full map's x range.
        default_ylim: The full map's y range; high to low when the axis is inverted.

    Returns:
        The new ``(xlim, ylim)``, with ``ylim`` inverted when ``default_ylim`` is.
    """
    (def_x0, def_x1), (def_y0, def_y1) = default_xlim, default_ylim
    def_w = max(1e-3, abs(def_x1 - def_x0))
    def_h = max(1e-3, abs(def_y1 - def_y0))
    is_inverted_y = def_y0 > def_y1

    x0, x1 = sorted((float(xlim[0]), float(xlim[1])))
    y0, y1 = sorted((float(ylim[0]), float(ylim[1])))
    w = min(max(x1 - x0, MIN_ZOOM_FRACTION * def_w), MAX_ZOOM_FRACTION * def_w)
    h = min(max(y1 - y0, MIN_ZOOM_FRACTION * def_h), MAX_ZOOM_FRACTION * def_h)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    # Keep center within a generous margin around full data bounds so user never gets lost
    cx = min(max(cx, min(def_x0, def_x1) - def_w), max(def_x0, def_x1) + def_w)
    cy = min(max(cy, min(def_y0, def_y1) - def_h), max(def_y0, def_y1) + def_h)

    new_xlim = (cx - 0.5 * w, cx + 0.5 * w)
    new_ylim = (cy + 0.5 * h, cy - 0.5 * h) if is_inverted_y else (cy - 0.5 * h, cy + 0.5 * h)
    return new_xlim, new_ylim


def zoom_about(
    xlim: AxisLimits, ylim: AxisLimits, x_anchor: float, y_anchor: float, scale: float
) -> tuple[AxisLimits, AxisLimits]:
    """Return the view scaled about an anchor point, which stays where it is on screen.

    Args:
        xlim: The current x range.
        ylim: The current y range.
        x_anchor: The anchor's x.
        y_anchor: The anchor's y.
        scale: The size of the new view relative to the current one; below 1 zooms in.

    Returns:
        The new ``(xlim, ylim)``.
    """
    x0, x1 = xlim
    y0, y1 = ylim
    nx0 = x_anchor - (x_anchor - x0) * scale
    nx1 = x_anchor + (x1 - x_anchor) * scale
    ny0 = y_anchor - (y_anchor - y0) * scale
    ny1 = y_anchor + (y1 - y_anchor) * scale
    return (nx0, nx1), (ny0, ny1)


def zoom_step_anchor(
    xlim: AxisLimits, ylim: AxisLimits, selected: tuple[float, float] | None
) -> tuple[float, float]:
    """Return the point a zoom button zooms about: the selection if in view, else the center.

    Args:
        xlim: The current x range.
        ylim: The current y range.
        selected: The selected point, or None.

    Returns:
        The anchor ``(x, y)``.
    """
    x0, x1 = xlim
    y0, y1 = ylim
    xa = 0.5 * (x0 + x1)
    ya = 0.5 * (y0 + y1)
    if selected is not None:
        sx, sy = selected
        if min(x0, x1) <= sx <= max(x0, x1) and min(y0, y1) <= sy <= max(y0, y1):
            xa, ya = sx, sy
    return xa, ya


def finite_point_indices(coords: npt.NDArray[np.floating], candidates: Sequence[int]) -> list[int]:
    """Return the candidates whose map coordinates are all finite.

    Args:
        coords: Map coordinates, shape ``(n, 2)``.
        candidates: Indices into ``coords``.

    Returns:
        The candidates that have a position on the map, in order.
    """
    return [gi for gi in candidates if np.isfinite(coords[gi]).all()]


def indices_in_box(
    coords: npt.NDArray[np.floating],
    candidates: Sequence[int],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> list[int]:
    """Return the candidates inside a box, edges included.

    Args:
        coords: Map coordinates, shape ``(n, 2)``.
        candidates: Indices into ``coords``.
        x0: The box's left edge.
        x1: The box's right edge.
        y0: The box's lower edge.
        y1: The box's upper edge.

    Returns:
        The candidates inside the box, in order.
    """
    return [
        gi
        for gi in candidates
        if x0 <= float(coords[gi, 0]) <= x1 and y0 <= float(coords[gi, 1]) <= y1
    ]


def lasso_polygon(poly_xy: Any) -> npt.NDArray[np.float64] | None:
    """Return a lasso's vertices as an array, or None when they don't form a polygon.

    Args:
        poly_xy: The lasso vertices, or None.

    Returns:
        A float array of shape ``(n, 2)`` with at least 3 vertices, or None.
    """
    if poly_xy is None:
        return None
    poly_arr = np.asarray(poly_xy, dtype=np.float64)
    if poly_arr.ndim != 2 or len(poly_arr) < 3:
        return None
    return poly_arr


def indices_in_polygon(
    coords: npt.NDArray[np.floating],
    candidates: Sequence[int],
    polygon: npt.NDArray[np.float64],
) -> list[int]:
    """Return the candidates inside a lasso polygon.

    Args:
        coords: Map coordinates, shape ``(n, 2)``.
        candidates: Indices into ``coords``, at least one.
        polygon: The lasso's vertices.

    Returns:
        The candidates inside the polygon, in order.
    """
    el_arr = np.asarray(candidates, dtype=np.int32)
    inside = MplPath(polygon).contains_points(coords[el_arr])
    return [int(el_arr[k]) for k in np.flatnonzero(inside)]


def names_in_box(
    coords: npt.NDArray[np.floating],
    names: Sequence[str],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> set[str]:
    """Return the names of the points inside a box, edges included.

    Args:
        coords: Map coordinates, shape ``(n, 2)``, one row per name.
        names: The points' names.
        x0: The box's left edge.
        x1: The box's right edge.
        y0: The box's lower edge.
        y1: The box's upper edge.

    Returns:
        The names inside the box.
    """
    return {
        names[i]
        for i in range(len(names))
        if x0 <= float(coords[i, 0]) <= x1 and y0 <= float(coords[i, 1]) <= y1
    }


def names_in_polygon(
    coords: npt.NDArray[np.floating],
    names: Sequence[str],
    polygon: npt.NDArray[np.float64],
) -> set[str]:
    """Return the names of the points inside a lasso polygon.

    Args:
        coords: Map coordinates, shape ``(n, 2)``, one row per name.
        names: The points' names.
        polygon: The lasso's vertices.

    Returns:
        The names inside the polygon.
    """
    inside = MplPath(polygon).contains_points(coords)
    return {names[i] for i in np.flatnonzero(inside)}


def video_selection_note(relaxed: str) -> str:
    """Return the note on a Videos map selection about filters it loosened.

    Args:
        relaxed: ``"preset"``, ``"todo"``, ``"both"`` or ``""``, as from
            :func:`jabs.ui.bale.video_filters.video_filter_relaxation`.

    Returns:
        The note, with a leading space, or ``""``.
    """
    return {
        "preset": " (switched filter to All Videos)",
        "todo": " (included Seen videos)",
        "both": " (switched to All Videos & included Seen)",
    }.get(relaxed, "")


def padded_bounds(coords: npt.NDArray[np.floating]) -> tuple[AxisLimits, AxisLimits]:
    """Return a map's full view: the points' bounds padded by 5% (or 1 for a flat range).

    Args:
        coords: Map coordinates, shape ``(n, 2)``, at least one; NaN is ignored.

    Returns:
        ``(xlim, ylim)``.
    """
    x_min, x_max = float(np.nanmin(coords[:, 0])), float(np.nanmax(coords[:, 0]))
    y_min, y_max = float(np.nanmin(coords[:, 1])), float(np.nanmax(coords[:, 1]))
    px = 0.05 * (x_max - x_min) if (x_max - x_min) > 1e-6 else 1.0
    py = 0.05 * (y_max - y_min) if (y_max - y_min) > 1e-6 else 1.0
    return (x_min - px, x_max + px), (y_min - py, y_max + py)


def video_scatter_limits(coords: npt.NDArray[np.floating]) -> tuple[AxisLimits, AxisLimits]:
    """Return the Videos map's view of bouts (x) against behavior percentage (y).

    The view starts a little below zero and leaves headroom above the largest values,
    with minimum sizes so a few small videos aren't stretched across the map.

    Args:
        coords: ``(bouts, percent)`` per video, shape ``(n, 2)``.

    Returns:
        ``(xlim, ylim)``.
    """
    max_x = float(np.max(coords[:, 0])) if len(coords) else 1.0
    max_y = float(np.max(coords[:, 1])) if len(coords) else 1.0
    xlim_lo = -max(0.6, 0.05 * max(max_x, 4.0))
    xlim_hi = max(3.0, max_x * 1.12)
    ylim_lo = -max(0.5, 0.06 * max(max_y, 5.0))
    ylim_hi = max(4.0, max_y * 1.14)
    return (xlim_lo, xlim_hi), (ylim_lo, ylim_hi)


def top_cage_groups(cage_labels: Sequence[str]) -> list[str]:
    """Return the cages that get their own color on the map, most bouts first.

    Args:
        cage_labels: The cage of each plotted bout.

    Returns:
        Every cage when there are at most 8, otherwise the 7 with the most bouts;
        the rest are drawn as Other Cages. Ties are broken by name.
    """
    cage_counts: dict[str, int] = {}
    for cg in cage_labels:
        cage_counts[cg] = cage_counts.get(cg, 0) + 1
    ranked_cages = [cg for cg, _ in sorted(cage_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ranked_cages[:7] if len(ranked_cages) > 8 else ranked_cages


def empty_map_message(
    *,
    is_spatial: bool,
    mode: str,
    has_eligible: bool,
    scope_label: str,
    cache_notice: str | None,
) -> str:
    """Return the message a map shows when it has no bouts to draw.

    Args:
        is_spatial: Whether this is the Cage Map.
        mode: The workflow mode.
        has_eligible: Whether the mode has any bouts before filtering.
        scope_label: The behavior shown, e.g. ``"All Classes"``, or ``""``.
        cache_notice: Why tracks were skipped for out-of-date or missing features, or None.

    Returns:
        The filters' fault when there are bouts; otherwise, in Review Predictions,
        that there are no predictions; otherwise the skipped-tracks notice, or that
        there is nothing to show.
    """
    if not is_spatial and mode == "predict" and not has_eligible:
        return (
            f"No predicted {scope_label} bouts to review.\n"
            f"0 unannotated predicted bouts found for {scope_label} in jabs/predictions/*.h5."
        )
    if has_eligible:
        return "No bouts match the active filter."
    if cache_notice:
        return f"No bouts loaded for {scope_label or 'this view'}.\n{cache_notice}."
    if is_spatial:
        return "No mappable arena pose coordinates for this view."
    return "No bouts to display for this view."


def map_title(
    *,
    is_spatial: bool,
    mode: str,
    n_visible: int,
    n_eligible: int,
    n_tab_total: int,
    has_active_filter: bool,
    zoomed: bool,
    has_backdrop: bool,
    optimal_k: int,
    lens_label: str,
) -> str:
    """Return a map's title, with its bout counts and a [Zoomed] tag.

    Args:
        is_spatial: Whether this is the Cage Map.
        mode: The workflow mode: ``"audit"``, ``"predict"`` or ``"subtypes"``.
        n_visible: Bouts drawn.
        n_eligible: Bouts in the mode before filtering (with arena positions, for
            the Cage Map).
        n_tab_total: Bouts in the mode before filtering, mapped or not.
        has_active_filter: Whether any filter, cohort, search or queue sync is on.
        zoomed: Whether the view is zoomed.
        has_backdrop: Whether labeled bouts are drawn behind predictions.
        optimal_k: The number of Sub-Types groups.
        lens_label: The Sub-Types feature lens shown.

    Returns:
        The title.
    """
    zoom_tag = " [Zoomed]" if zoomed else ""
    filtered = has_active_filter and n_visible != n_eligible
    filt_cnt_tag = f" [{n_visible}/{n_eligible}]" if filtered else ""
    if is_spatial:
        if filtered:
            return f"Cage Map ({n_visible}/{n_eligible}){zoom_tag}"
        return f"Cage Map ({n_eligible}/{n_tab_total} mapped){zoom_tag}"
    pred_subtitle = "Predicted + Labeled" if has_backdrop else "Predicted only"
    mode_titles = {
        "audit": f"Similarity Map{filt_cnt_tag}{zoom_tag}",
        "predict": f"Predictions Map ({pred_subtitle}){filt_cnt_tag}{zoom_tag}",
        "subtypes": f"Movement Groups ({optimal_k} - {lens_label}){filt_cnt_tag}{zoom_tag}",
    }
    return mode_titles[mode]


def bout_hover_tip(
    rec: BoutRecord,
    *,
    short_name: str,
    animal_text: str,
    arena_xy: tuple[float, float] | None,
    normalized_arena: bool,
    issue_badge: str | None,
) -> str:
    """Return the tooltip for a bout's point on a map.

    Args:
        rec: The bout.
        short_name: The bout's short video name.
        animal_text: The bout's animal display name.
        arena_xy: The bout's Cage Map position, or None on other maps.
        normalized_arena: Whether Cage Map positions are normalized rather than pixels.
        issue_badge: The bout's issue badge; unused for a normalized Cage Map.

    Returns:
        Three lines: id, class and source; video, animal and frames; then the arena
        position and/or the issue badge.
    """
    head = (
        f"#{rec.bout_id} • {rec.class_name} ({rec.source})\n"
        f"{short_name} • {animal_text} • "
        f"{rec.start_frame}\u2013{rec.end_frame}\n"
    )
    if arena_xy is None:
        return f"{head}{issue_badge}"
    if normalized_arena:
        return f"{head}Arena: ({arena_xy[0]:.2f}, {arena_xy[1]:.2f})"
    return f"{head}Arena: ({arena_xy[0]:.0f}, {arena_xy[1]:.0f}) px • {issue_badge}"
