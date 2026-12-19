"""Tests for jabs.behavior.tables.distances."""

import numpy as np
import pytest

from jabs.behavior.tables import FrameDistances, interval_sums


def test_from_speeds_divides_by_fps_and_zeroes_nan() -> None:
    """Each frame's distance is its speed over the frame rate; NaN adds nothing."""
    distances = FrameDistances.from_speeds(np.array([30.0, np.nan, 300.0]), fps=30)

    np.testing.assert_allclose(distances.distance, [1.0, 0.0, 10.0])
    assert distances.distance_seg is None
    assert distances.num_frames == 3


def test_from_speeds_threshold_keeps_only_fast_frames() -> None:
    """distance_threshold counts only frames faster than the threshold."""
    distances = FrameDistances.from_speeds(np.array([4.0, 5.0, 6.0, np.nan]), fps=2, threshold=5.0)

    np.testing.assert_allclose(distances.distance_threshold, [0.0, 0.0, 3.0, 0.0])


def test_from_speeds_segmentation() -> None:
    """The segmentation speed becomes distance_seg the same way."""
    distances = FrameDistances.from_speeds(
        np.array([1.0, 2.0]), fps=1, segmentation_speed=np.array([np.nan, 4.0])
    )

    np.testing.assert_allclose(distances.distance_seg, [0.0, 4.0])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fps": 0}, "fps must be positive"),
        ({"fps": 30, "segmentation_speed": np.zeros(2)}, "segmentation_speed has shape"),
    ],
    ids=["zero-fps", "segmentation-length"],
)
def test_from_speeds_rejects_bad_input(kwargs: dict, match: str) -> None:
    """A non-positive frame rate or mismatched speeds raise ValueError."""
    with pytest.raises(ValueError, match=match):
        FrameDistances.from_speeds(np.zeros(3), **kwargs)


def test_interval_sums() -> None:
    """Sums cover the half-open intervals."""
    values = np.array([1.0, 2.0, 3.0, 4.0])

    sums = interval_sums(values, np.array([0, 1, 3, 2]), np.array([4, 3, 4, 2]))

    np.testing.assert_allclose(sums, [10.0, 5.0, 4.0, 0.0])
