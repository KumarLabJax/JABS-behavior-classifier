"""Matplotlib editorial styling defaults shared across BALE plots and summary exports."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Cross-platform pre-installed font stack and styling shared across BALE plots and exports.
BALE_MPL_RC: dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Helvetica Neue",
        "Segoe UI",
        "Liberation Sans",
        "Noto Sans",
        "Arial",
        "DejaVu Sans",
    ],
    "font.weight": "regular",
    "axes.titleweight": "medium",
    "axes.labelweight": "regular",
    "axes.edgecolor": "#D6D2C9",
    "axes.linewidth": 0.8,
    "xtick.color": "#787770",
    "ytick.color": "#787770",
    "text.color": "#1C1C19",
    "axes.labelcolor": "#5B5A55",
    "axes.titlecolor": "#1C1C19",
    "grid.color": "#EFECE6",
    "grid.linewidth": 0.6,
}
