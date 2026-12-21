"""Summary table rows for one identity: behavior statistics in fixed-size time bins."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from jabs.behavior.events import BehaviorEvents, ClassLabels

from .bouts import TableColumns, validate_classes
from .distances import FrameDistances

# Distance columns of the summary table, filled when distances are given.
SUMMARY_DISTANCE_COLUMNS: tuple[str, ...] = (
    "not_behavior_dist",
    "behavior_dist",
    "behavior_dist_threshold",
    "behavior_dist_seg",
)

_STAT_COLUMNS: tuple[str, ...] = (
    "time_no_pred",
    "time_not_behavior",
    "time_behavior",
    "bout_behavior",
    "_stats_sample_count",
    "avg_bout_duration",
    "bout_duration_std",
    "bout_duration_var",
    "latency_to_first_prediction",
    "latency_to_last_prediction",
)


def bin_starts(num_frames: int, bin_size: int) -> npt.NDArray[np.int64]:
    """Return the first frame of each bin of a video.

    Bins start at frame 0 and are ``bin_size`` frames long; the last one ends
    with the video and may be shorter.

    Args:
        num_frames: Number of frames in the video.
        bin_size: Frames per bin.

    Returns:
        The first frame of each bin.

    Raises:
        ValueError: If ``bin_size`` is not positive.
    """
    if bin_size <= 0:
        raise ValueError(f"bin_size must be positive, got {bin_size}")
    return np.arange(0, num_frames, bin_size, dtype=np.int64)


def summarize_bins(
    classes: npt.NDArray[np.integer],
    bin_size: int,
    distances: FrameDistances | None = None,
) -> TableColumns:
    """Return the summary table rows of one identity, one row per bin.

    A bout that crosses a bin boundary is split between the bins, and each
    part counts as the fraction of the bout it holds. So ``bout_behavior`` can
    be fractional, and the bout duration statistics weight each part by its
    fraction while using the duration of the whole bout.

    Args:
        classes: Predicted class in each frame: 1 behavior, 0 not behavior,
            -1 no prediction.
        bin_size: Frames per bin.
        distances: Distance traveled in each frame, to add the distance
            columns; None to leave them out.

    Returns:
        One row per bin of :func:`bin_starts`. ``time_no_pred``,
        ``time_not_behavior`` and ``time_behavior`` count the bin's frames of
        each class. ``bout_behavior`` counts its behavior bouts, a split bout
        by the fraction in the bin, and ``_stats_sample_count`` its behavior
        bouts or parts of bouts. ``avg_bout_duration``,
        ``bout_duration_std`` and ``bout_duration_var`` are weighted
        statistics of those bouts' durations in frames: NaN without a bout,
        and the deviation and variance need two.
        ``latency_to_first_prediction`` is the bin's first behavior frame and
        ``latency_to_last_prediction`` the frame after its last, both counted
        from the start of the video and NaN without behavior. With
        ``distances``, ``not_behavior_dist`` is the distance traveled in the
        bin's not behavior frames, and ``behavior_dist``,
        ``behavior_dist_threshold`` and ``behavior_dist_seg`` (NaN without
        segmentation) in its behavior frames.

    Raises:
        ValueError: If ``classes`` is not valid, ``bin_size`` is not positive,
            or ``distances`` covers a different number of frames.
    """
    values = validate_classes(classes)
    num_frames = len(values)
    if distances is not None and distances.num_frames != num_frames:
        raise ValueError(f"distances cover {distances.num_frames} frames, classes {num_frames}")

    first_frames = bin_starts(num_frames, bin_size)
    events = BehaviorEvents.from_vector(values)
    is_behavior = events.states == ClassLabels.BEHAVIOR
    bout_starts = events.starts[is_behavior].astype(np.int64)
    bout_durations = events.durations[is_behavior].astype(np.int64)
    bout_ends = bout_starts + bout_durations

    names = _STAT_COLUMNS + (SUMMARY_DISTANCE_COLUMNS if distances is not None else ())
    rows: dict[str, list[float]] = {name: [] for name in names}
    for bin_start in first_frames:
        bin_end = min(bin_start + bin_size, num_frames)
        bin_classes = values[bin_start:bin_end]
        stats = _bout_stats(bout_starts, bout_ends, bout_durations, bin_start, bin_end)
        stats["time_no_pred"] = np.count_nonzero(bin_classes == ClassLabels.NONE)
        stats["time_not_behavior"] = np.count_nonzero(bin_classes == ClassLabels.NOT_BEHAVIOR)
        stats["time_behavior"] = np.count_nonzero(bin_classes == ClassLabels.BEHAVIOR)
        if distances is not None:
            stats.update(_distance_stats(distances, bin_classes, bin_start, bin_end))
        for name in names:
            rows[name].append(stats[name])

    columns: TableColumns = {}
    for name in names:
        dtype = np.int64 if name.startswith("time_") or name == "_stats_sample_count" else float
        columns[name] = np.asarray(rows[name], dtype=dtype)
    return columns


def _bout_stats(
    bout_starts: npt.NDArray[np.int64],
    bout_ends: npt.NDArray[np.int64],
    bout_durations: npt.NDArray[np.int64],
    bin_start: int,
    bin_end: int,
) -> dict[str, float]:
    """Compute the bout statistics of the behavior bouts overlapping one bin."""
    overlaps = (bout_starts < bin_end) & (bout_ends > bin_start)
    part_starts = np.maximum(bout_starts[overlaps], bin_start)
    part_ends = np.minimum(bout_ends[overlaps], bin_end)
    durations = bout_durations[overlaps].astype(float)
    # the fraction of each bout that falls in this bin
    fractions = (part_ends - part_starts) / durations
    count = len(fractions)
    bout_count = float(fractions.sum())

    stats: dict[str, float] = {
        "bout_behavior": bout_count,
        "_stats_sample_count": count,
        "avg_bout_duration": np.nan,
        "bout_duration_std": np.nan,
        "bout_duration_var": np.nan,
        "latency_to_first_prediction": np.nan,
        "latency_to_last_prediction": np.nan,
    }
    if count == 0:
        return stats

    mean = float(np.average(durations, weights=fractions))
    stats["avg_bout_duration"] = mean
    stats["latency_to_first_prediction"] = float(part_starts.min())
    stats["latency_to_last_prediction"] = float(part_ends.max())
    if count > 1:
        # unbiased weighted variance, with the weights' sum standing in for the count
        denominator = (count - 1) * bout_count / count
        variance = float(np.sum(fractions * np.square(durations - mean)) / denominator)
        stats["bout_duration_var"] = variance
        stats["bout_duration_std"] = float(np.sqrt(variance))
    return stats


def _distance_stats(
    distances: FrameDistances,
    bin_classes: npt.NDArray[np.int64],
    bin_start: int,
    bin_end: int,
) -> dict[str, float]:
    """Sum the distance traveled in one bin's not behavior and behavior frames."""
    behavior = bin_classes == ClassLabels.BEHAVIOR
    not_behavior = bin_classes == ClassLabels.NOT_BEHAVIOR
    distance = distances.distance[bin_start:bin_end]
    threshold = distances.distance_threshold[bin_start:bin_end]
    return {
        "not_behavior_dist": float(distance[not_behavior].sum()),
        "behavior_dist": float(distance[behavior].sum()),
        "behavior_dist_threshold": float(threshold[behavior].sum()),
        "behavior_dist_seg": (
            float(distances.distance_seg[bin_start:bin_end][behavior].sum())
            if distances.distance_seg is not None
            else np.nan
        ),
    }
