"""The color legend for an occupancy heat map, as a strip added below the image.

The legend goes below the frame rather than over it: an open-field arena fills the
frame, and the corners, where a legend usually sits, are where animals spend the most
time.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import numpy.typing as npt

from .heatmap import HEAT_COLORMAP, heat_alpha

logger = logging.getLogger(__name__)

NO_TIME_LABEL = "no time"
MOST_TIME_LABEL = "most time"
CAPTION = "time spent (square-root scale)"

_BACKGROUND = (32, 32, 32)
_TEXT_COLOR = (255, 255, 255)
# Outlines the color bar, whose dark end would otherwise merge into the background.
_BAR_OUTLINE_COLOR = (128, 128, 128)
# The checkerboard the bar's "no time" end fades onto, the usual sign for transparency.
_CHECKER_COLORS = ((96, 96, 96), (160, 160, 160))
_CHECKER_SIZE = 4
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Sizes below are in pixels at this image width and scale linearly with it: the strip
# spans the image, so it is laid out against the width alone.
_REFERENCE_WIDTH = 800
_PADDING = 12
_GAP = 10
_BAR_HEIGHT = 16
_LABEL_SCALE = 0.55
_CAPTION_SCALE = 0.45

# Narrower images get a legend laid out at this width and shrunk to fit, so the labels
# never crowd out the bar.
_MIN_LAYOUT_WIDTH = 400


def heat_legend(width: int) -> npt.NDArray[np.uint8]:
    """Return a legend strip for a heat map image ``width`` pixels wide.

    The strip holds a color bar, in the heat map's colors, between "no time" and
    "most time" labels, with a caption naming the scale (square root). The bar fades
    onto a checkerboard at its "no time" end, as the heat map fades to clear.
    It shows the colors at full strength, not at the map's overall opacity.

    Args:
        width: Width of the heat map image, in pixels.

    Returns:
        A BGR strip ``width`` pixels wide, to stack below the image.
    """
    layout_width = max(width, _MIN_LAYOUT_WIDTH)
    unit = layout_width / _REFERENCE_WIDTH
    padding = round(_PADDING * unit)
    gap = round(_GAP * unit)
    bar_height = round(_BAR_HEIGHT * unit)
    thickness = max(1, round(unit))
    label_scale = _LABEL_SCALE * unit
    caption_scale = _CAPTION_SCALE * unit

    (left_w, label_h), _ = cv2.getTextSize(NO_TIME_LABEL, _FONT, label_scale, thickness)
    (right_w, _), _ = cv2.getTextSize(MOST_TIME_LABEL, _FONT, label_scale, thickness)
    (caption_w, caption_h), caption_base = cv2.getTextSize(
        CAPTION, _FONT, caption_scale, thickness
    )

    row_height = max(bar_height, label_h)
    height = padding + row_height + gap + caption_h + caption_base + padding
    strip = np.full((height, layout_width, 3), _BACKGROUND, dtype=np.uint8)

    bar_x0 = padding + left_w + gap
    bar_x1 = layout_width - padding - right_w - gap
    bar_y0 = padding + (row_height - bar_height) // 2
    values = np.linspace(0.0, 1.0, bar_x1 - bar_x0)
    ramp = np.round(values * 255).astype(np.uint8)
    colors = cv2.applyColorMap(np.tile(ramp, (bar_height, 1)), HEAT_COLORMAP)
    alpha = heat_alpha(values)[None, :, None]
    bar = np.round(colors * alpha + _checkerboard(bar_height, len(values), unit) * (1 - alpha))
    strip[bar_y0 : bar_y0 + bar_height, bar_x0:bar_x1] = bar.astype(np.uint8)
    cv2.rectangle(
        strip,
        (bar_x0 - 1, bar_y0 - 1),
        (bar_x1, bar_y0 + bar_height),
        _BAR_OUTLINE_COLOR,
        thickness=1,
    )

    # putText places text by its baseline; center the labels on the bar
    label_y = padding + (row_height + label_h) // 2
    for text, x in ((NO_TIME_LABEL, padding), (MOST_TIME_LABEL, bar_x1 + gap)):
        cv2.putText(
            strip, text, (x, label_y), _FONT, label_scale, _TEXT_COLOR, thickness, cv2.LINE_AA
        )
    caption_x = (bar_x0 + bar_x1 - caption_w) // 2
    caption_y = padding + row_height + gap + caption_h
    cv2.putText(
        strip,
        CAPTION,
        (caption_x, caption_y),
        _FONT,
        caption_scale,
        _TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )

    if layout_width != width:
        scaled_height = max(1, round(height * width / layout_width))
        strip = cv2.resize(strip, (width, scaled_height), interpolation=cv2.INTER_AREA)
    return strip


def _checkerboard(height: int, width: int, unit: float) -> npt.NDArray[np.uint8]:
    """Return a ``(height, width, 3)`` gray checkerboard with squares scaled by ``unit``."""
    size = max(1, round(_CHECKER_SIZE * unit))
    rows = np.arange(height)[:, None] // size
    cols = np.arange(width)[None, :] // size
    dark, light = (np.array(c, dtype=np.uint8) for c in _CHECKER_COLORS)
    return np.where(((rows + cols) % 2 == 0)[..., None], dark, light)


def add_heat_legend(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Return ``image`` with the heat map legend stacked below it.

    Args:
        image: ``(H, W, 3)`` BGR heat map image. Not modified.

    Returns:
        A new ``(H + legend height, W, 3)`` BGR image.
    """
    return np.vstack([image, heat_legend(image.shape[1])])
