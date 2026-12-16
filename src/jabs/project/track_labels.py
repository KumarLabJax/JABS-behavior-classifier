import enum
from itertools import groupby

import numpy as np
import numpy.typing as npt

from .project_merge import MergeStrategy


class TrackLabels:
    """
    Stores and manages frame-level labels for a single identity and behavior.

    Each frame can be labeled as NONE, BEHAVIOR, or NOT_BEHAVIOR. The class provides methods to set, clear,
    and query labels over frame ranges, as well as utilities for counting labeled bouts and exporting label
    blocks.

    Args:
        num_frames (int): Number of frames to allocate for label storage.
    """

    class Label(enum.IntEnum):
        """label values"""

        NONE = -1
        NOT_BEHAVIOR = 0
        BEHAVIOR = 1

    def __init__(self, num_frames):
        self._labels = np.full(num_frames, self.Label.NONE, dtype=np.byte)

    def label_behavior(self, start, end, mask=None):
        """label range [start, end] as showing behavior"""
        self._set_labels(start, end, self.Label.BEHAVIOR, mask)

    def label_not_behavior(self, start, end, mask=None):
        """label range [start, end] of frames as not showing behavior"""
        self._set_labels(start, end, self.Label.NOT_BEHAVIOR, mask)

    def clear_labels(self, start, end):
        """clear labels for a range of frames [start, end]"""
        self._labels[start : end + 1] = self.Label.NONE

    def _set_labels(self, start, end, label, mask=None):
        """set label value for a range of frames

        Args:
            start: start of range, inclusive
            end: end of range, inclusive
            label: label to apply to frames
            mask: optional mask array, if present only set values where
                the mask array is not zero

        Returns:
            None
        """
        if mask is not None:
            self._labels[start : end + 1][mask != 0] = label
        else:
            self._labels[start : end + 1] = label

    def get_labels(self):
        """Return the full label array for all frames.

        Todo:
         - make this a property
        """
        return self._labels

    def labels_masked_to_identity(
        self, identity_mask: npt.NDArray[np.bool_] | npt.NDArray[np.integer]
    ) -> npt.NDArray[np.int8]:
        """Return the labels with frames the identity is absent from cleared.

        A frame where the identity does not exist cannot carry a usable label,
        so it is forced to :attr:`Label.NONE`. Every consumer of labeled frames
        applies this rule and they must all apply the *same* one: cross-validation
        scores exactly the frames feature collection selected, so if the two
        drift apart the frames being scored silently stop matching.

        The result is a copy, so callers cannot mutate the stored labels through
        it - :meth:`get_labels` hands out the underlying array by reference.

        NOTE: in the future we might want to handle this differently, since we
        can still predict behavior even when the identity is not detected in a
        frame (e.g., occluded) thanks to window features.

        Args:
            identity_mask: Per-frame mask, truthy where the identity exists, as
                returned by ``PoseLike.identity_mask``. Any dtype that
                converts to bool is accepted.

        Returns:
            A new label array of the same length as the stored labels.
        """
        labels = self._labels.copy()
        labels[~np.asarray(identity_mask, dtype=bool)] = self.Label.NONE
        return labels

    def get_frame_label(self, frame_index):
        """get the label for a given frame"""
        return self._labels[frame_index]

    @property
    def bout_count(self):
        """Return a tuple with the number of contiguous bouts for each label class.

        Returns:
            tuple: (number of behavior bouts, number of not behavior bouts)
                - A bout is a contiguous block of frames labeled as BEHAVIOR or NOT_BEHAVIOR.
        """
        blocks = self._array_to_blocks(self._labels)
        bouts_behavior = 0
        bouts_not_behavior = 0

        for b in blocks:
            if b["present"]:
                bouts_behavior += 1
            else:
                bouts_not_behavior += 1
        return bouts_behavior, bouts_not_behavior

    def get_blocks(
        self, mask: npt.NDArray[np.bool_] | npt.NDArray[np.integer] | None = None
    ) -> list[dict]:
        """Return the labeled blocks covering the entire label array.

        Args:
            mask: Optional per-frame identity-presence mask, truthy where the
                identity exists, as returned by ``PoseLike.identity_mask``.
                When given, frames the identity is absent from are cleared first,
                so a block is split wherever the identity is missing from the pose
                file. The clearing is delegated to
                :meth:`labels_masked_to_identity` so this shares the one definition
                of that rule. Omit it to get the blocks the user actually labeled.

        Returns:
            One dict per contiguous labeled block; see :meth:`_array_to_blocks`
            for the fields. The stored labels are never modified.
        """
        labels = self._labels if mask is None else self.labels_masked_to_identity(mask)
        return self._array_to_blocks(labels)

    def get_slice_blocks(self, start, end):
        """get label blocks for a slice of frames

        block start and end frame numbers will be relative to the slice start
        """
        return self._array_to_blocks(self._labels[start : end + 1])

    @classmethod
    def load(cls, num_frames: int, blocks: list[dict]) -> "TrackLabels":
        """Create a TrackLabels object from a list of labeled blocks.

        Args:
            num_frames (int): Total number of frames in the video.
            blocks (list[dict]): List of label blocks, where each block is a dict with
                'start', 'end', and 'present' fields as produced by get_blocks().

        Returns:
            TrackLabels: Initialized TrackLabels object with labels set according to the provided blocks.
        """
        labels = cls(num_frames)
        for block in blocks:
            if block["present"]:
                labels.label_behavior(block["start"], block["end"])
            else:
                labels.label_not_behavior(block["start"], block["end"])
        return labels

    @classmethod
    def _array_to_blocks(cls, array: np.ndarray) -> list[dict]:
        """Convert a label array into a list of labeled blocks for export or serialization.

        Args:
            array (np.ndarray): Numpy array of TrackLabels.Label values for each frame.

        Returns:
            list[dict]: Each dict represents a contiguous block of labeled frames (excluding NONE), with:
                - 'start': Start frame index of the block.
                - 'end': End frame index of the block.
                - 'present': True if the block is labeled as BEHAVIOR, False if labeled as NOT_BEHAVIOR.

            Unlabeled (NONE) frames are omitted from the output.
        """
        block_start = 0
        blocks = []

        for val, group in groupby(array):
            count = len([*group])
            if val != cls.Label.NONE:
                blocks.append(
                    {
                        "start": block_start,
                        "end": block_start + count - 1,
                        # note: val == cls.Label.BEHAVIOR returns a numpy bool, which is not json serializable
                        "present": bool(val == cls.Label.BEHAVIOR),
                    }
                )
            block_start += count
        return blocks

    def merge(self, other: "TrackLabels", strategy: MergeStrategy) -> None:
        """Merge another TrackLabels object into this one.

        A frame this object leaves unlabeled takes ``other``'s label; a frame both
        objects label is resolved by ``strategy``.

        The stored array is updated in place so it keeps its ``np.byte`` dtype.
        Selecting a :class:`Label` member with ``np.where`` instead replaces the
        array with one of the platform integer type, because the enum member is not
        a weakly typed Python scalar to numpy. That silently widened a merged
        project's labels to ``int64`` and broke the ``int8`` return type
        :meth:`labels_masked_to_identity` documents.

        Args:
            other: Another TrackLabels object to merge.
            strategy: Strategy to resolve conflicts between labels.

        Raises:
            ValueError: If the two objects cover a different number of frames.
        """
        if self._labels.size != other._labels.size:
            raise ValueError("Cannot merge TrackLabels with different sizes")

        # copy labels from other where self is not labeled
        unlabeled = self._labels == self.Label.NONE
        self._labels[unlabeled] = other._labels[unlabeled]

        # now deal with locations that have labels in both TrackLabels objects:
        # combine labels based on the merge strategy. Only ``other`` has to be
        # tested, since a frame already holding the winning label in ``self``
        # keeps that label either way.
        if strategy == MergeStrategy.BEHAVIOR_WINS:
            # if either label is BEHAVIOR, set label on self to BEHAVIOR
            self._labels[other._labels == self.Label.BEHAVIOR] = self.Label.BEHAVIOR
        elif strategy == MergeStrategy.NOT_BEHAVIOR_WINS:
            # if either label is NOT_BEHAVIOR, set to NOT_BEHAVIOR
            self._labels[other._labels == self.Label.NOT_BEHAVIOR] = self.Label.NOT_BEHAVIOR
        elif strategy == MergeStrategy.DESTINATION_WINS:
            # self's label wins wherever both objects labeled the frame; the frames
            # only other labeled were already copied in above.
            pass
