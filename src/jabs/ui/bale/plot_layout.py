"""Layout arithmetic for BALE's plots: legend columns, ethogram height and axis labels."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from jabs.bale import DEFAULT_VIDEO_FPS, frames_to_seconds

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LegendColumns:
    """How wide a legend's columns are, in inches, for fitting them across a figure.

    A column is ``base_in + per_char_in * (longest label length)`` wide, at least
    ``min_col_in``. The legend may use the figure width less ``margin_in``, but at
    least ``min_avail_in``.
    """

    min_col_in: float
    base_in: float
    per_char_in: float
    margin_in: float
    min_avail_in: float


# The legend above the 2D maps.
MAP_LEGEND_COLUMNS = LegendColumns(
    min_col_in=1.15, base_in=0.42, per_char_in=0.062, margin_in=0.35, min_avail_in=2.2
)
# The legend above the Videos-tab ethogram.
TIMELINE_LEGEND_COLUMNS = LegendColumns(
    min_col_in=0.90, base_in=0.40, per_char_in=0.056, margin_in=0.24, min_avail_in=1.4
)


def legend_grid(labels: Sequence[str], fig_w_in: float, columns: LegendColumns) -> tuple[int, int]:
    """Return how many columns and rows a legend needs to fit across a figure.

    Args:
        labels: The legend labels, at least one.
        fig_w_in: The figure width in inches.
        columns: The column sizing.

    Returns:
        ``(columns, rows)``.
    """
    n_items = len(labels)
    max_len = max((len(lbl) for lbl in labels), default=12)
    col_w_in = max(columns.min_col_in, columns.base_in + columns.per_char_in * max_len)
    avail_w_in = max(columns.min_avail_in, float(fig_w_in) - columns.margin_in)
    leg_ncol = max(1, min(n_items, int(avail_w_in // col_w_in)))
    leg_rows = (n_items + leg_ncol - 1) // leg_ncol
    return leg_ncol, leg_rows


def video_ethogram_target_height(n_animals: int, leg_rows: int) -> int:
    """Compute a landscape-proportioned maximum pixel height for the Videos-mode ethogram.

    Args:
        n_animals: Number of animal lanes displayed on the ethogram.
        leg_rows: Number of wrapped legend rows above the tracks.

    Returns:
        Clamped canvas height in logical pixels (`168..320`).
    """
    return max(168, min(320, 68 + max(1, int(n_animals)) * 36 + 17 * max(0, int(leg_rows))))


def video_timeline_xlabel(
    max_f: int, fig_w_in: float, *, fps: float = DEFAULT_VIDEO_FPS
) -> tuple[str, float]:
    """Return the Videos-mode ethogram's x-axis label and font size for a figure width.

    Args:
        max_f: Maximum frame index on the video timeline.
        fig_w_in: Available logical figure width in inches.
        fps: Video frame rate used to convert frame indices into seconds.

    Returns:
        ``(label, font_size)``; narrow figures get a shorter label.
    """
    dur_s = frames_to_seconds(max_f, fps)
    if float(fig_w_in) < 3.4:
        lbl = f"Frame (0\u2013{max_f}, {dur_s:.0f}s \u2022 scrub)"
        fs = 8.5
    else:
        lbl = f"Frame (0\u2013{max_f} = {dur_s:.0f}s \u2022 click to scrub)"
        fs = 8.8
    return lbl, fs
