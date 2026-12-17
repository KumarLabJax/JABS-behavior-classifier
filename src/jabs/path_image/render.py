"""Draw identities' paths over a video frame.

Drawn with OpenCV rather than the Qt painter :mod:`jabs.overlay_drawing` uses: a path
image is not something the player shows, so there is no on-screen drawing for it to
match, and leaving Qt out keeps the command usable on headless machines that lack the
system graphics libraries Qt needs.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TypeAlias

import cv2
import distinctipy
import numpy as np
import numpy.typing as npt

from .tracked_points import Positions

logger = logging.getLogger(__name__)

BGRColor: TypeAlias = tuple[int, int, int]

# Okabe-Ito colors, colorblind-safe and saturated enough to read on both light
# open-field floors and dark home cages; black and the pale colors are left out.
# Stored as BGR for OpenCV. The first is the one a single-mouse video gets.
_PALETTE: tuple[BGRColor, ...] = (
    (0, 94, 213),  # vermillion
    (233, 180, 86),  # sky blue
    (115, 158, 0),  # bluish green
    (66, 228, 240),  # yellow
    (167, 121, 204),  # reddish purple
    (0, 159, 230),  # orange
    (178, 114, 0),  # blue
)

# Frame size the base line width is calibrated against; see _line_width. One pixel at
# 800x800: a one-hour open-field path drawn any wider fills the arena's edges solid.
_REFERENCE_FRAME = 800
_BASE_LINE_WIDTH = 1

# cv2.polylines takes fixed-point coordinates with this many fractional bits, so the
# line follows the sub-pixel positions instead of snapping to whole pixels.
_SHIFT_BITS = 4


def identity_colors(count: int) -> list[BGRColor]:
    """Return ``count`` distinct BGR colors, one per identity.

    The first colors come from a fixed colorblind-safe palette, so identity ``i`` gets
    the same color in every image; beyond it, more are generated with ``distinctipy``
    from a fixed seed.

    Args:
        count: Number of colors to return.

    Returns:
        ``count`` BGR colors.
    """
    colors = list(_PALETTE[:count])
    extra = count - len(colors)
    if extra > 0:
        exclude = [(r / 255, g / 255, b / 255) for b, g, r in _PALETTE]
        exclude += [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
        for r, g, b in distinctipy.get_colors(extra, exclude_colors=exclude, rng=42):
            colors.append((round(b * 255), round(g * 255), round(r * 255)))
    return colors


def path_runs(positions: Positions) -> list[npt.NDArray[np.float64]]:
    """Split a path into its runs of consecutive valid frames.

    An invalid frame breaks the path, so the line never jumps across a gap. A run of a
    single frame has no line to draw and is left out.

    Args:
        positions: ``(F, 2)`` positions, NaN where invalid.

    Returns:
        The ``(N, 2)`` runs of two or more consecutive valid positions, in order.
    """
    valid = np.isfinite(positions).all(axis=1)
    # boundaries where validity changes; padding with False closes runs at the ends
    edges = np.flatnonzero(np.diff(np.concatenate([[False], valid, [False]]).astype(np.int8)))
    return [
        positions[start:stop]
        for start, stop in zip(edges[::2], edges[1::2], strict=True)
        if stop - start >= 2
    ]


def _line_width(width: int, height: int) -> int:
    """Return the path's line width for a frame of this size.

    Grows with the square root of the frame's larger dimension, as the overlay markers
    do (see :func:`jabs.overlay_drawing.native_overlay_scale` for why sub-linear).
    """
    scale = math.sqrt(max(width, height, 1) / _REFERENCE_FRAME)
    return max(1, round(_BASE_LINE_WIDTH * scale))


def draw_paths(
    background: npt.NDArray[np.uint8],
    paths: Sequence[tuple[Positions, BGRColor]],
) -> npt.NDArray[np.uint8]:
    """Draw paths over a copy of a BGR frame.

    Args:
        background: The ``(H, W, 3)`` BGR frame to draw over. Not modified.
        paths: ``(positions, color)`` per path, drawn in order, so later paths are on
            top where they cross.

    Returns:
        A new BGR image with the paths drawn.
    """
    image = background.copy()
    height, width = image.shape[:2]
    thickness = _line_width(width, height)
    scale = 1 << _SHIFT_BITS
    for positions, color in paths:
        runs = [np.round(run * scale).astype(np.int32) for run in path_runs(positions)]
        if runs:
            cv2.polylines(
                image,
                runs,
                isClosed=False,
                color=color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
                shift=_SHIFT_BITS,
            )
    return image
