"""The labels of one behavior for one identity, as the app uses them."""

import logging
import operator
from collections.abc import Callable
from itertools import groupby

import numpy as np
import numpy.typing as npt

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    UNKNOWN_EDITOR,
    Editor,
    LabelDocument,
    LabelValue,
    TrackKey,
    resolve_editor_name,
)

logger = logging.getLogger(__name__)


def default_editor() -> Editor:
    """Return who labels made in this process are attributed to: the person using it.

    Label files don't record this yet (ADR 0004), so a ``JABS_EDITOR`` that is not a valid
    name must not stop anyone from labeling.
    """
    try:
        return Editor(resolve_editor_name())
    except ValueError as e:
        logger.warning("Attributing labels to %r: %s", UNKNOWN_EDITOR.user, e)
        return Editor(UNKNOWN_EDITOR.user)


class TrackLabels:
    """
    Manages frame-level labels for a single identity and behavior.

    Each frame can be labeled as NONE, BEHAVIOR, or NOT_BEHAVIOR. The class provides methods to set, clear,
    and query labels over frame ranges, as well as utilities for counting labeled bouts and exporting label
    blocks.

    The labels are kept in a :class:`~jabs.io.labels.LabelDocument`, which also records who set each one.
    That is the document of the :class:`VideoLabels` the track belongs to, or one of its own.

    Args:
        num_frames (int): Number of frames in the video.
        document: The document to keep the labels in, or None for one of its own.
        key: The track in that document.
        editor: Returns who edits are attributed to.
    """

    Label = LabelValue

    def __init__(
        self,
        num_frames: int,
        *,
        document: LabelDocument | None = None,
        key: TrackKey | None = None,
        editor: Callable[[], Editor] = default_editor,
    ) -> None:
        if document is None:
            document = LabelDocument.new("track", num_frames)
        if key is None:
            key = TrackKey("behavior", 0)
        self._editor = editor
        self._document = document
        self._track = document._ensure_track(key.behavior, key.identity)

    @property
    def _labels(self) -> npt.NDArray[np.int8]:
        """The label of every frame, as a read-only view that follows later edits."""
        return self._track.values()

    def label_behavior(self, start, end, mask=None):
        """label range [start, end] as showing behavior"""
        self._set_labels(start, end, self.Label.BEHAVIOR, mask)

    def label_not_behavior(self, start, end, mask=None):
        """label range [start, end] of frames as not showing behavior"""
        self._set_labels(start, end, self.Label.NOT_BEHAVIOR, mask)

    def clear_labels(self, start, end):
        """clear labels for a range of frames [start, end]"""
        start, end = self._clip(start, end)
        if start <= end:
            key = self._track.key
            self._document.clear(key.behavior, key.identity, start, end, self._editor())

    def _clip(self, start: int, end: int) -> tuple[int, int]:
        """Limit a range to the frames of the video. It is empty if the end is before the start."""
        return max(operator.index(start), 0), min(operator.index(end), len(self._labels) - 1)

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
        start, end = self._clip(start, end)
        if start > end:
            return
        video_mask = None
        if mask is not None:
            video_mask = np.zeros(len(self._labels), dtype=bool)
            video_mask[start : end + 1] = np.asarray(mask) != 0
        key = self._track.key
        self._document.set_label(
            key.behavior, key.identity, start, end, label, self._editor(), mask=video_mask
        )

    def get_labels(self):
        """Return the full label array for all frames, read-only. It follows later edits.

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
        labels._load_blocks(blocks, UNKNOWN_EDITOR)
        return labels

    def _load_blocks(self, blocks: list[dict], editor: Editor) -> None:
        """Set the labels of stored blocks, which were made by someone else before.

        Args:
            blocks: The blocks, of which a later one wins.
            editor: Who made them.
        """
        index = self._document.editor_table.index(editor)
        for block in blocks:
            label = self.Label.BEHAVIOR if block["present"] else self.Label.NOT_BEHAVIOR
            self._track._write(slice(block["start"], block["end"] + 1), label, index)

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
        objects label is resolved by ``strategy``. Each label keeps who made it.

        Args:
            other: Another TrackLabels object to merge.
            strategy: Strategy to resolve conflicts between labels.

        Raises:
            ValueError: If the two objects cover a different number of frames.
        """
        if self._labels.size != other._labels.size:
            raise ValueError("Cannot merge TrackLabels with different sizes")

        source = other._document.extract_track(
            other._track.key.behavior, other._track.key.identity, to=self._track.key
        )
        self._document.merge_from(source, strategy)
