"""Tests for the heat map legend strip."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from jabs.path_image import add_heat_legend, heat_legend
from jabs.path_image.heatmap import HEAT_COLORMAP


@pytest.mark.parametrize("width", [32, 400, 800, 1920], ids=["tiny", "min", "800", "1080p"])
def test_heat_legend_spans_the_width(width: int) -> None:
    """The strip is exactly as wide as the image it goes under."""
    strip = heat_legend(width)
    assert strip.dtype == np.uint8
    assert strip.ndim == 3
    assert strip.shape[1] == width
    assert strip.shape[2] == 3
    assert strip.shape[0] > 0


def test_heat_legend_grows_with_the_image() -> None:
    """A wider image gets a taller legend, so the labels stay legible."""
    assert heat_legend(1920).shape[0] > heat_legend(800).shape[0]


def test_heat_legend_bar_fades_in_then_runs_dark_to_bright() -> None:
    """The bar starts on a checkerboard (clear), then runs inferno dark to bright."""
    strip = heat_legend(800)
    ramp = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None, :], HEAT_COLORMAP)[0]
    colors = {tuple(int(c) for c in px) for px in ramp}
    # the bar's row: the one with the most colormap pixels
    in_map = np.array([[tuple(int(c) for c in px) in colors for px in row] for row in strip])
    row = int(in_map.sum(axis=1).argmax())
    map_cols = np.flatnonzero(in_map[row])
    bar = strip[row, map_cols].astype(int).mean(axis=1)
    assert len(bar) > 300
    assert bar[-1] > 200
    assert np.all(np.diff(bar) >= -3)

    # The fading end lies between the bar's gray outline and the first opaque color.
    # Fading pixels mix purple into the checkerboard and are never neutral gray, so the
    # first neutral 128-gray walking left is the outline.
    start = int(map_cols[0])
    while tuple(int(c) for c in strip[row, start - 1]) != (128, 128, 128):
        start -= 1
    fade = strip[row, start : map_cols[0]].astype(int)
    assert len(fade) > 20
    # fully clear at the very end: the bar's first column, over the bar's own rows, is
    # the checkerboard's two grays, untinted
    bar_rows = np.flatnonzero(in_map.sum(axis=1) > 300)
    first_column = {tuple(int(c) for c in px) for px in strip[bar_rows, start]}
    assert first_column == {(96, 96, 96), (160, 160, 160)}


def test_heat_legend_has_text() -> None:
    """The labels and caption put white pixels on the dark strip."""
    strip = heat_legend(800)
    assert (strip.min(axis=2) > 200).sum() > 100


def test_add_heat_legend_stacks_below_the_image() -> None:
    """The image is kept as is on top, with the legend below; the input is untouched."""
    image = np.full((120, 800, 3), 77, dtype=np.uint8)
    result = add_heat_legend(image)

    assert result.shape == (120 + heat_legend(800).shape[0], 800, 3)
    np.testing.assert_array_equal(result[:120], image)
    np.testing.assert_array_equal(result[120:], heat_legend(800))
    assert np.all(image == 77)
