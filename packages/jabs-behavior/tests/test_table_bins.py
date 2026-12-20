"""Tests for jabs.behavior.tables.bins."""

import numpy as np
import pytest

from jabs.behavior.tables import FrameDistances, bin_starts, summarize_bins


def test_bin_starts_last_bin_shorter() -> None:
    """Bins start at frame 0; the last one ends with the video."""
    np.testing.assert_array_equal(bin_starts(25, 10), [0, 10, 20])
    np.testing.assert_array_equal(bin_starts(0, 10), [])


def test_bin_starts_rejects_non_positive_size() -> None:
    """A bin must be at least one frame long."""
    with pytest.raises(ValueError, match="bin_size must be positive"):
        bin_starts(10, 0)


def test_summarize_bins_times() -> None:
    """Each bin counts the frames of each class."""
    classes = np.array([-1, 0, 0, 1, 1, 1, 0, 0, -1, 1])

    columns = summarize_bins(classes, bin_size=5)

    np.testing.assert_array_equal(columns["time_no_pred"], [1, 1])
    np.testing.assert_array_equal(columns["time_not_behavior"], [2, 2])
    np.testing.assert_array_equal(columns["time_behavior"], [2, 2])
    assert "behavior_dist" not in columns


def test_summarize_bins_split_bout() -> None:
    """A bout crossing a bin boundary counts in each bin by the fraction it holds.

    Frames 0-9, bins of 5. The behavior bouts are frames 1-2 (2 frames) and
    frames 4-7 (4 frames), which the boundary at frame 5 splits 1:3.
    """
    classes = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 0])

    columns = summarize_bins(classes, bin_size=5)

    np.testing.assert_allclose(columns["bout_behavior"], [1.25, 0.75])
    np.testing.assert_array_equal(columns["_stats_sample_count"], [2, 1])
    # weighted mean of whole-bout durations: (1 * 2 + 0.25 * 4) / 1.25
    np.testing.assert_allclose(columns["avg_bout_duration"], [2.4, 4.0])
    # (1 * (2 - 2.4)^2 + 0.25 * (4 - 2.4)^2) / ((2 - 1) * 1.25 / 2)
    np.testing.assert_allclose(columns["bout_duration_var"][0], 1.28)
    np.testing.assert_allclose(columns["bout_duration_std"][0], np.sqrt(1.28))
    assert np.isnan(columns["bout_duration_var"][1])
    np.testing.assert_allclose(columns["latency_to_first_prediction"], [1, 5])
    np.testing.assert_allclose(columns["latency_to_last_prediction"], [5, 8])


def test_summarize_bins_bout_over_three_bins() -> None:
    """A bout spanning three bins splits into fractions that sum to one."""
    classes = np.zeros(12, dtype=int)
    classes[2:10] = 1

    columns = summarize_bins(classes, bin_size=4)

    np.testing.assert_allclose(columns["bout_behavior"], [0.25, 0.5, 0.25])
    np.testing.assert_allclose(columns["avg_bout_duration"], [8.0, 8.0, 8.0])


def test_summarize_bins_no_behavior() -> None:
    """A bin without behavior has NaN statistics and zero counts."""
    columns = summarize_bins(np.zeros(4, dtype=int), bin_size=4)

    assert columns["bout_behavior"][0] == 0
    assert columns["_stats_sample_count"][0] == 0
    for name in ("avg_bout_duration", "latency_to_first_prediction", "latency_to_last_prediction"):
        assert np.isnan(columns[name][0])


def test_summarize_bins_distances() -> None:
    """Distances are summed over the bin's not behavior and behavior frames."""
    classes = np.array([0, 1, 1, -1, 1, 0])
    distances = FrameDistances(
        distance=np.arange(1.0, 7.0),
        distance_threshold=np.array([0.0, 2.0, 0.0, 0.0, 5.0, 0.0]),
        distance_seg=np.full(6, 10.0),
    )

    columns = summarize_bins(classes, bin_size=3, distances=distances)

    np.testing.assert_allclose(columns["not_behavior_dist"], [1.0, 6.0])
    np.testing.assert_allclose(columns["behavior_dist"], [5.0, 5.0])
    np.testing.assert_allclose(columns["behavior_dist_threshold"], [2.0, 5.0])
    np.testing.assert_allclose(columns["behavior_dist_seg"], [20.0, 10.0])


def test_summarize_bins_distances_without_segmentation() -> None:
    """Without segmentation, behavior_dist_seg is NaN."""
    distances = FrameDistances(np.ones(2), np.ones(2), None)

    columns = summarize_bins(np.array([1, 1]), bin_size=2, distances=distances)

    assert np.isnan(columns["behavior_dist_seg"][0])
