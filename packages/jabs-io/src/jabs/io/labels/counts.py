"""Labeled frame and bout counts per identity, the numbers that decide whether JABS can train.

Each track has two sets of counts. *Unfragmented* counts are over the labels as they were
made. *Fragmented* counts leave out frames where the identity is missing from the pose
file, which splits a bout wherever the identity drops out; these are the frames training
uses. Format 1 files store both block lists, so their counts need no pose file. A format 2
file stores the labels once, so its fragmented counts need the identity mask.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .document import LabelDocument
from .filters import LabelFilter
from .model import Bout, LabelValue
from .names import is_valid_behavior_name

FrameBoutCounts = tuple[tuple[int, int], tuple[int, int]]
"""``((behavior frames, not-behavior frames), (behavior bouts, not-behavior bouts))``."""


@dataclass(frozen=True, slots=True)
class TrackLabelCounts:
    """One identity's labeled frame and bout counts for one behavior.

    Each pair is (behavior, not behavior).

    Attributes:
        fragmented_frames: Frames labeled where the identity exists in the pose.
        fragmented_bouts: Bouts, split where the identity is missing.
        unfragmented_frames: Frames labeled, whether or not the identity exists there.
        unfragmented_bouts: Bouts as they were labeled.
    """

    fragmented_frames: tuple[int, int]
    fragmented_bouts: tuple[int, int]
    unfragmented_frames: tuple[int, int]
    unfragmented_bouts: tuple[int, int]

    def as_dict(self) -> dict[str, tuple[int, int]]:
        """Return the counts with the keys ``Project.load_counts`` has always used."""
        return {
            "fragmented_frame_counts": self.fragmented_frames,
            "fragmented_bout_counts": self.fragmented_bouts,
            "unfragmented_frame_counts": self.unfragmented_frames,
            "unfragmented_bout_counts": self.unfragmented_bouts,
        }

    def to_list(self) -> list[int]:
        """Return the eight counts as a flat list, for a cache."""
        return [
            *self.fragmented_frames,
            *self.fragmented_bouts,
            *self.unfragmented_frames,
            *self.unfragmented_bouts,
        ]

    @classmethod
    def from_list(cls, values: Sequence[int]) -> TrackLabelCounts:
        """Read the eight counts :meth:`to_list` wrote."""
        v = [int(x) for x in values]
        if len(v) != 8:
            raise ValueError("a track's counts are eight integers")
        return cls((v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7]))


def bout_counts(bouts: Sequence[Bout]) -> FrameBoutCounts:
    """Count behavior and not-behavior frames and bouts in some bouts."""
    frames = [0, 0]
    counts = [0, 0]
    for bout in bouts:
        slot = 0 if bout.value is LabelValue.BEHAVIOR else 1
        frames[slot] += bout.length
        counts[slot] += 1
    return (frames[0], frames[1]), (counts[0], counts[1])


def count_document(
    document: LabelDocument,
    behavior: str,
    *,
    identity_masks: Mapping[int, npt.NDArray[np.bool_]] | None = None,
    label_filter: LabelFilter | None = None,
) -> dict[int, TrackLabelCounts]:
    """Count one behavior's labels for each identity of a document.

    Args:
        document: The labels.
        behavior: The behavior.
        identity_masks: Each identity's per-frame mask, for the fragmented counts. An
            identity without one gets fragmented counts of zero: unknown, since its pose
            is not available.
        label_filter: Only labels whose editor the filter accepts.

    Returns:
        The counts, keyed by identity, for every identity with any label for the behavior.
    """
    counts: dict[int, TrackLabelCounts] = {}
    for identity in document.identities(behavior):
        unfragmented = bout_counts(
            list(document.bouts(behavior, identity, label_filter=label_filter))
        )
        mask = None if identity_masks is None else identity_masks.get(identity)
        if mask is None:
            fragmented: FrameBoutCounts = ((0, 0), (0, 0))
        else:
            fragmented = bout_counts(
                list(document.bouts(behavior, identity, label_filter=label_filter, mask=mask))
            )
        if unfragmented == ((0, 0), (0, 0)) and fragmented == ((0, 0), (0, 0)):
            continue
        counts[identity] = TrackLabelCounts(
            fragmented[0], fragmented[1], unfragmented[0], unfragmented[1]
        )
    return counts


def count_v1_document(document: Mapping[str, Any], behavior: str) -> dict[int, TrackLabelCounts]:
    """Count one behavior's labels from a format 1 document's stored block lists.

    No pose file is needed: format 1 stores the fragmented blocks as ``labels`` and the
    unfragmented ones as ``unfragmented_labels``. A file older than ``unfragmented_labels``
    has the same counts for both.

    Args:
        document: The parsed format 1 document.
        behavior: The behavior.

    Returns:
        The counts, keyed by identity. Labels that ``from_v1`` drops, because of their
        identity or behavior name, are not counted: training does not read them either.
    """
    if not is_valid_behavior_name(behavior):
        return {}
    unfragmented_labels = document.get("unfragmented_labels") or {}
    labels = document.get("labels") or {}
    counts: dict[int, TrackLabelCounts] = {}
    for identity in set(unfragmented_labels).union(labels):
        try:
            index = int(identity)
        except (TypeError, ValueError):
            continue
        if index < 0:
            continue
        fragmented = count_v1_blocks(labels.get(identity) or {}, behavior)
        if document.get("unfragmented_labels") is not None:
            unfragmented = count_v1_blocks(unfragmented_labels.get(identity) or {}, behavior)
        else:
            unfragmented = fragmented
        counts[index] = TrackLabelCounts(
            fragmented[0], fragmented[1], unfragmented[0], unfragmented[1]
        )
    return counts


def count_v1_blocks(
    behavior_labels: Mapping[str, Sequence[Mapping[str, Any]]], behavior: str
) -> FrameBoutCounts:
    """Count behavior and not-behavior frames and bouts in format 1 blocks.

    Args:
        behavior_labels: One identity's blocks, keyed by behavior name.
        behavior: The behavior.
    """
    frames = [0, 0]
    counts = [0, 0]
    for block in behavior_labels.get(behavior) or []:
        if not isinstance(block, Mapping):
            continue
        span = int(block["end"]) - int(block["start"]) + 1
        if span <= 0:
            continue
        slot = 0 if block.get("present") else 1
        counts[slot] += 1
        frames[slot] += span
    return (frames[0], frames[1]), (counts[0], counts[1])
