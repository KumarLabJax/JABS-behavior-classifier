"""Path images: where each identity went in a video, drawn over a frame.

As the path it took (:func:`draw_paths`) or as a heat map of where it spent its time
(:func:`draw_heatmap`).
"""

from .heat_legend import add_heat_legend, heat_legend
from .heatmap import draw_heatmap, heat_alpha, heat_scale, occupancy
from .render import BGRColor, draw_paths, identity_colors, path_runs
from .tracked_points import (
    HULL_CENTROID,
    Positions,
    hull_centroids,
    point_choices,
    tracked_positions,
)

__all__ = [
    "HULL_CENTROID",
    "BGRColor",
    "Positions",
    "add_heat_legend",
    "draw_heatmap",
    "draw_paths",
    "heat_alpha",
    "heat_legend",
    "heat_scale",
    "hull_centroids",
    "identity_colors",
    "occupancy",
    "path_runs",
    "point_choices",
    "tracked_positions",
]
