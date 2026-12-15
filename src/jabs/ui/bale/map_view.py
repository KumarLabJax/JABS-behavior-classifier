"""Geometry of BALE's 2D maps: zoom limits and which points a box or lasso selects."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from matplotlib.path import Path as MplPath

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
