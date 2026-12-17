"""Occupancy heat maps: where identities spent their time, drawn over a video frame.

Each frame an identity's traced point is valid adds one to the pixel it is on. The
counts are smoothed with a Gaussian blur, so a region reads as warm when the animal was
anywhere near it rather than only on the exact pixels it crossed, then colored with
inferno, from black through red to pale yellow (the most time), and blended over the
frame. Where no time was spent the overlay fades to clear, so the video still shows
wherever the animal never went: the area outside the arena, the lighting along the
walls, the boli.

The color scale is the square root of the time spent, topped at the 99th percentile
of the visited area rather than at its single most-visited spot. Animals rest: in a
one-hour open-field session the place a mouse sleeps can hold more time than the rest
of the arena put together, so a linear scale up to the peak shows that one spot bright
and everything else, walls included, the same dark. Topping the scale at a percentile
lets the resting spot saturate instead of setting the scale, and the square root
spreads the rest of the visited area over the colors. A log scale overcorrects: after
an hour of exploring, nearly the whole floor holds within a thousandth of the peak's
time, so it all lands near the top of a log scale and the walls barely stand out
from the center.

Inferno is perceptually uniform: equal steps in time spent look like equal steps in
color. A rainbow map such as jet is not; its bright cyan and yellow bands read as
edges, so a smooth fall-off around a corner looks like a set of nested boundaries.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt

from .tracked_points import Positions

logger = logging.getLogger(__name__)

# Blur sigma as a fraction of the frame's larger dimension: 20px at 800x800, about a
# third of a mouse's body length in open-field video.
_BLUR_FRACTION = 0.025

# The top of the color scale, as a percentile of the visited area's time. The 1% of
# the visited area above it, in practice where the animal rested, saturates.
_SCALE_TOP_PERCENTILE = 99.0

# The overlay fades from clear at no time to fully opaque at 1/_OPAQUE_FROM of the
# scale's top. Fading all the way to no time left a hard dark rim around the visited
# area; fading over its faintest hundredth gives a soft edge, at the cost of the
# faintest colors being tinted by the frame beneath.
_OPAQUE_FROM = 100.0

# The scaled value where the overlay becomes fully opaque.
_FADE_END = float(np.sqrt(1.0 / _OPAQUE_FROM))

# The colormap the heat map and its legend share.
HEAT_COLORMAP = cv2.COLORMAP_INFERNO

# Weight of the heat map against the frame it is blended over, where it is not fading
# out. High because inferno's low end is dark: blended any lighter over a bright arena
# floor, the whole low half of the scale washes out to the same pale pink.
_HEAT_OPACITY = 0.8


def occupancy(positions: Sequence[Positions], height: int, width: int) -> npt.NDArray[np.float64]:
    """Count the frames spent on each pixel, over every path given.

    Args:
        positions: ``(F, 2)`` positions per path, NaN where invalid. Invalid frames
            and positions outside the frame are not counted.
        height: Frame height in pixels.
        width: Frame width in pixels.

    Returns:
        ``(height, width)`` frame counts.
    """
    counts = np.zeros((height, width), dtype=np.float64)
    for path in positions:
        valid = path[np.isfinite(path).all(axis=1)]
        cols = np.round(valid[:, 0]).astype(np.int64)
        rows = np.round(valid[:, 1]).astype(np.int64)
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        np.add.at(counts, (rows[inside], cols[inside]), 1)
    return counts


def heat_scale(counts: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Smooth frame counts and map them onto a 0-1 square-root scale.

    The scale's top is the ``_SCALE_TOP_PERCENTILE`` percentile of the smoothed time
    over the visited area, every pixel the blur reaches from a visited one; anything
    above it is 1. Most of the frame is never visited, and counting it would put the
    percentile wherever the visited area's edge happens to fall. A threshold relative
    to the peak would not do either: a long rest raises the peak, the threshold would
    drop the lightly visited floor, and the percentile would move back into the
    resting spot.

    Args:
        counts: ``(H, W)`` frame counts, as :func:`occupancy` returns.

    Returns:
        ``(H, W)`` values in ``[0, 1]``: 1 where the most time was spent (the top
        percentile of the visited area), 0 where none was. All zeros when
        ``counts`` is.
    """
    height, width = counts.shape
    smoothed = cv2.GaussianBlur(counts, (0, 0), max(width, height) * _BLUR_FRACTION)
    peak = smoothed.max()
    if peak <= 0:
        return np.zeros_like(smoothed)
    visited = smoothed[smoothed > 0]
    top = float(np.percentile(visited, _SCALE_TOP_PERCENTILE))
    return np.sqrt(np.clip(smoothed / top, 0.0, 1.0))


def heat_alpha(scaled: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return how opaque the heat colors are, from 0 (clear) to 1, per scaled value.

    Clear at no time, rising linearly on the scale to fully opaque at 1/_OPAQUE_FROM of
    the scale's top, and opaque from there up. Fading only over that faintest time
    keeps the rest at full strength; fading across the whole scale would leave lightly
    visited areas looking as empty as unvisited ones.

    Args:
        scaled: Values from :func:`heat_scale`, in ``[0, 1]``.

    Returns:
        Opacity in ``[0, 1]``, the same shape as ``scaled``. Callers scale it by
        their own overall opacity.
    """
    return np.clip(scaled / _FADE_END, 0.0, 1.0)


def draw_heatmap(
    background: npt.NDArray[np.uint8], positions: Sequence[Positions]
) -> npt.NDArray[np.uint8]:
    """Blend an occupancy heat map of the given paths over a copy of a BGR frame.

    Args:
        background: The ``(H, W, 3)`` BGR frame to draw over. Not modified.
        positions: ``(F, 2)`` positions per path, NaN where invalid. Their time is
            pooled into one heat map.

    Returns:
        A new BGR image: the frame unchanged where no time was spent, dark to bright
        where some to the most was.
    """
    height, width = background.shape[:2]
    scaled = heat_scale(occupancy(positions, height, width))
    heat = cv2.applyColorMap(np.round(scaled * 255).astype(np.uint8), HEAT_COLORMAP)
    alpha = (_HEAT_OPACITY * heat_alpha(scaled))[..., None]
    blended = background * (1.0 - alpha) + heat * alpha
    return np.round(blended).astype(np.uint8)
