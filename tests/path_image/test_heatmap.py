"""Tests for occupancy heat maps."""

from __future__ import annotations

import numpy as np
import pytest

from jabs.path_image import draw_heatmap, heat_alpha, heat_scale, occupancy

_NAN = np.nan


def _background(size: int = 100) -> np.ndarray:
    """A uniform gray BGR frame."""
    return np.full((size, size, 3), 128, dtype=np.uint8)


def _brightness(pixel: np.ndarray) -> float:
    """Mean of a BGR pixel's channels, 0-255."""
    return float(np.mean(pixel))


def test_occupancy_counts_frames_per_pixel() -> None:
    """Each valid frame adds one to the pixel its rounded position falls on."""
    positions = np.array([[1.2, 2.4], [0.8, 2.0], [3.0, 0.0]], dtype=np.float64)
    counts = occupancy([positions], height=4, width=5)
    assert counts[2, 1] == 2
    assert counts[0, 3] == 1
    assert counts.sum() == 3


def test_occupancy_skips_invalid_and_out_of_frame_positions() -> None:
    """NaN frames and positions outside the frame are not counted."""
    positions = np.array([[_NAN, _NAN], [_NAN, 1.0], [-1.0, 1.0], [5.0, 1.0], [1.0, 1.0]])
    counts = occupancy([positions], height=4, width=5)
    assert counts.sum() == 1
    assert counts[1, 1] == 1


def test_occupancy_pools_every_path() -> None:
    """Time from every path given goes into the same counts."""
    a = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([[1.0, 1.0], [2.0, 2.0]])
    counts = occupancy([a, b], height=4, width=4)
    assert counts[1, 1] == 3
    assert counts[2, 2] == 1


def test_heat_scale_peaks_at_one_and_falls_off() -> None:
    """The most-visited spot is 1, far-away pixels are near 0, all within [0, 1]."""
    counts = np.zeros((100, 100))
    counts[50, 50] = 10
    scaled = heat_scale(counts)
    assert scaled.max() == pytest.approx(1.0)
    assert scaled[50, 50] == pytest.approx(1.0)
    assert scaled[0, 0] < 0.05
    assert scaled.min() >= 0


def test_heat_scale_is_logarithmic() -> None:
    """A spot with a tenth of the peak's time is well above a tenth on the scale."""
    counts = np.zeros((100, 100))
    counts[25, 25] = 1000
    counts[75, 75] = 100
    scaled = heat_scale(counts)
    assert 0.5 < scaled[75, 75] < 1.0


def test_heat_scale_without_time_is_zero() -> None:
    """No time anywhere scales to all zeros rather than dividing by zero."""
    scaled = heat_scale(np.zeros((10, 10)))
    np.testing.assert_array_equal(scaled, 0)


def test_heat_alpha_fades_to_clear_below_the_scale() -> None:
    """Clear at zero, opaque from 1/100 of the peak (log scale ~0.35) up."""
    floor = np.log1p(10.0) / np.log1p(1000.0)
    alpha = heat_alpha(np.array([0.0, floor / 2, floor, 0.5, 1.0]))
    np.testing.assert_allclose(alpha, [0.0, 0.5, 1.0, 1.0, 1.0])


def test_draw_heatmap_bright_where_time_was_spent() -> None:
    """The visited spot is bright, an unvisited corner the frame unchanged."""
    background = _background()
    positions = np.tile([50.0, 50.0], (30, 1))
    image = draw_heatmap(background, [positions])

    assert np.all(background == 128)
    assert image.shape == background.shape
    assert image.dtype == np.uint8
    assert _brightness(image[50, 50]) > 180
    np.testing.assert_array_equal(image[0, 0], background[0, 0])


def test_draw_heatmap_without_valid_positions_leaves_the_frame() -> None:
    """With no time anywhere the overlay is fully clear."""
    background = _background()
    image = draw_heatmap(background, [np.full((10, 2), _NAN)])
    np.testing.assert_array_equal(image, background)


def test_draw_heatmap_shows_the_frame_where_no_time_was_spent() -> None:
    """Far from any visit the frame's own detail survives, not a flat color."""
    rng = np.random.default_rng(0)
    background = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    image = draw_heatmap(background, [np.tile([20.0, 20.0], (30, 1))])
    np.testing.assert_array_equal(image[150:, 150:], background[150:, 150:])
    assert not np.array_equal(image[20, 20], background[20, 20])
