"""Bout table rows for one identity: one row per run of a predicted state."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from jabs.behavior.events import BehaviorEvents, ClassLabels

from .distances import FrameDistances, interval_sums

# A table as named columns of equal length, in column order.
TableColumns: TypeAlias = dict[str, npt.NDArray[np.generic]]

# Distance columns of the bout table, filled when distances are given.
BOUT_DISTANCE_COLUMNS: tuple[str, ...] = ("distance", "distance_threshold", "distance_seg")

_VALID_STATES = frozenset(int(label) for label in ClassLabels)


def validate_classes(classes: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
    """Check one identity's binary predicted classes and return them as int64.

    Args:
        classes: Predicted class in each frame: 1 behavior, 0 not behavior,
            -1 no prediction.

    Returns:
        The classes as a one-dimensional int64 array.

    Raises:
        ValueError: If ``classes`` is not one-dimensional or holds a value other
            than -1, 0 or 1.
    """
    values = np.asarray(classes)
    if values.ndim != 1:
        raise ValueError(f"classes must be one-dimensional, got shape {values.shape}")
    unexpected = set(np.unique(values).tolist()) - _VALID_STATES
    if unexpected:
        raise ValueError(
            f"classes must be binary predictions (-1, 0 or 1), found {sorted(unexpected)}"
        )
    return values.astype(np.int64)


def identity_bouts(
    classes: npt.NDArray[np.integer],
    distances: FrameDistances | None = None,
) -> TableColumns:
    """Return the bout table rows of one identity.

    Every run of frames with the same predicted class is one row, so the rows
    cover the whole video: behavior bouts, the gaps between them, and spans
    without a prediction.

    Args:
        classes: Predicted class in each frame: 1 behavior, 0 not behavior,
            -1 no prediction.
        distances: Distance traveled in each frame, to add the distance
            columns; None to leave them out.

    Returns:
        Columns ``start`` and ``duration`` (frames), ``is_behavior`` (the
        class), and with ``distances`` the distance traveled during each row:
        ``distance``, ``distance_threshold`` and ``distance_seg`` (NaN without
        segmentation).

    Raises:
        ValueError: If ``classes`` is not valid, or ``distances`` covers a
            different number of frames.
    """
    values = validate_classes(classes)
    events = BehaviorEvents.from_vector(values)
    starts = events.starts.astype(np.int64)
    durations = events.durations.astype(np.int64)
    columns: TableColumns = {
        "start": starts,
        "duration": durations,
        "is_behavior": events.states.astype(np.int64),
    }
    if distances is None:
        return columns

    if distances.num_frames != len(values):
        raise ValueError(
            f"distances cover {distances.num_frames} frames, classes {len(values)} frames"
        )
    ends = starts + durations
    columns["distance"] = interval_sums(distances.distance, starts, ends)
    columns["distance_threshold"] = interval_sums(distances.distance_threshold, starts, ends)
    columns["distance_seg"] = (
        interval_sums(distances.distance_seg, starts, ends)
        if distances.distance_seg is not None
        else np.full(len(starts), np.nan)
    )
    return columns
