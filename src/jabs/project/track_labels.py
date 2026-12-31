"""TrackLabels: the labels of one behavior for one identity, as the GUI uses them.

``TrackLabels`` is a thin adapter over one track of a
:class:`~jabs.io.labels.LabelDocument` (ADR 0004). Every edit goes through the document,
attributed to the editor of the :class:`~jabs.project.video_labels.VideoLabels` that owns
the track, so the GUI's label actions record who made them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelFilter,
    LabelValue,
    TrackKey,
    resolve_editor_name,
)

if TYPE_CHECKING:
    from jabs.io.labels import AttributedTrack

    from .video_labels import VideoLabels


def default_editor() -> Editor:
    """Return the editor for labels made in this process by a person: the resolved user."""
    return Editor(resolve_editor_name())


class TrackLabels:
    """Frame-level labels for a single identity and behavior.

    Each frame can be labeled as NONE, BEHAVIOR, or NOT_BEHAVIOR. The class provides methods
    to set, clear, and query labels over frame ranges, as well as utilities for counting
    labeled bouts and exporting label blocks.

    A ``TrackLabels`` made on its own, with only a frame count, keeps its labels in a
    private document and attributes its edits to the current user. One returned by
    :meth:`VideoLabels.get_track_labels` is a view of that video's document.

    Args:
        num_frames: Number of frames, for a ``TrackLabels`` made on its own.
        document: The document holding the track, when it belongs to a video.
        behavior: The track's behavior.
        identity: The track's identity.
        owner: The ``VideoLabels`` whose editor the track's edits are attributed to.
    """

    Label = LabelValue
    """The label values; an alias of :class:`jabs.io.labels.LabelValue`."""

    def __init__(
        self,
        num_frames: int | None = None,
        *,
        document: LabelDocument | None = None,
        behavior: str = "behavior",
        identity: int = 0,
        owner: VideoLabels | None = None,
    ) -> None:
        if document is None:
            if num_frames is None:
                raise ValueError("TrackLabels needs a frame count or a document")
            document = LabelDocument.new("track", num_frames)
        self._document = document
        self._behavior = behavior
        self._identity = identity
        self._owner = owner
        self._own_editor: Editor | None = None
        self._track = document._ensure_track(behavior, identity)

    @property
    def document(self) -> LabelDocument:
        """The document holding this track."""
        return self._document

    @property
    def behavior(self) -> str:
        """The track's behavior."""
        return self._behavior

    @property
    def identity(self) -> int:
        """The track's identity."""
        return self._identity

    @property
    def editor(self) -> Editor:
        """Who this track's edits are attributed to."""
        if self._owner is not None:
            return self._owner.editor
        if self._own_editor is None:
            self._own_editor = default_editor()
        return self._own_editor

    def _current_track(self) -> AttributedTrack:
        """Return the document's track, which a transform such as a merge may have replaced."""
        track = self._document._tracks.get(self._track.key)
        if track is None:
            track = self._document._ensure_track(self._behavior, self._identity)
        self._track = track
        return track

    def label_behavior(self, start: int, end: int, mask: npt.ArrayLike | None = None) -> None:
        """Label frames ``[start, end]`` as showing the behavior."""
        self._set_labels(start, end, LabelValue.BEHAVIOR, mask)

    def label_not_behavior(self, start: int, end: int, mask: npt.ArrayLike | None = None) -> None:
        """Label frames ``[start, end]`` as not showing the behavior."""
        self._set_labels(start, end, LabelValue.NOT_BEHAVIOR, mask)

    def clear_labels(self, start: int, end: int) -> None:
        """Remove the labels of frames ``[start, end]``, recording who removed them."""
        start, end = self._clip(start, end)
        if start > end:
            return
        self._document.clear(self._behavior, self._identity, start, end, self.editor)

    def _clip(self, start: int, end: int) -> tuple[int, int]:
        """Clip a range to the video, as slicing the label array always did."""
        return max(int(start), 0), min(int(end), self._document.num_frames - 1)

    def _set_labels(
        self, start: int, end: int, label: LabelValue, mask: npt.ArrayLike | None = None
    ) -> None:
        """Set a label on a range of frames.

        Args:
            start: First frame, inclusive.
            end: Last frame, inclusive.
            label: Label to set.
            mask: Optional array over ``[start, end]``; only frames where it is non-zero
                are set.
        """
        start, end = self._clip(start, end)
        if start > end:
            return
        full_mask = None
        if mask is not None:
            full_mask = np.zeros(self._document.num_frames, dtype=bool)
            full_mask[start : end + 1] = np.asarray(mask)[: end - start + 1] != 0
        self._document.set_label(
            self._behavior, self._identity, start, end, label, self.editor, mask=full_mask
        )

    def get_labels(self, label_filter: LabelFilter | None = None) -> npt.NDArray[np.int8]:
        """Return the label of every frame.

        Args:
            label_filter: Only labels whose editor the filter accepts; the others read
                NONE. Without one, the result is a read-only view that follows later edits.
        """
        if label_filter is None:
            return self._current_track().values()
        return self._document.labels(self._behavior, self._identity, label_filter=label_filter)

    def labels_masked_to_identity(
        self,
        identity_mask: npt.NDArray[np.bool_] | npt.NDArray[np.integer],
        label_filter: LabelFilter | None = None,
    ) -> npt.NDArray[np.int8]:
        """Return the labels with frames the identity is absent from cleared.

        A frame where the identity does not exist cannot carry a usable label, so it is
        forced to :attr:`Label.NONE`. Every consumer of labeled frames applies this rule
        and they must all apply the *same* one: cross-validation scores exactly the frames
        feature collection selected, so if the two drift apart the frames being scored
        silently stop matching.

        Args:
            identity_mask: Per-frame mask, truthy where the identity exists, as returned by
                ``PoseLike.identity_mask``. Any dtype that converts to bool is accepted.
            label_filter: Only labels whose editor the filter accepts, such as the ones
                training uses; None for every label.

        Returns:
            A new label array of the same length as the stored labels.
        """
        return self._document.labels(
            self._behavior,
            self._identity,
            label_filter=label_filter,
            mask=np.asarray(identity_mask, dtype=bool),
        )

    def get_frame_label(self, frame_index: int) -> int:
        """Return the label of one frame."""
        return int(self._current_track().values()[frame_index])

    @property
    def bout_count(self) -> tuple[int, int]:
        """Return the number of behavior bouts and not-behavior bouts."""
        bouts = list(self._document.bouts(self._behavior, self._identity))
        behavior = sum(1 for b in bouts if b.value is LabelValue.BEHAVIOR)
        return behavior, len(bouts) - behavior

    def get_blocks(
        self, mask: npt.NDArray[np.bool_] | npt.NDArray[np.integer] | None = None
    ) -> list[dict]:
        """Return the labeled blocks of the track.

        Args:
            mask: Optional per-frame identity mask. When given, frames the identity is
                absent from are cleared first, so a block is split wherever the identity
                is missing from the pose file.

        Returns:
            One dict per contiguous labeled block, with ``start``, ``end`` and ``present``.
        """
        full_mask = None if mask is None else np.asarray(mask, dtype=bool)
        return [
            {"start": b.start, "end": b.end, "present": b.value is LabelValue.BEHAVIOR}
            for b in self._document.bouts(self._behavior, self._identity, mask=full_mask)
        ]

    def get_slice_blocks(self, start: int, end: int) -> list[dict]:
        """Return the label blocks of a slice, with frames relative to the slice start."""
        return self._array_to_blocks(self.get_labels()[start : end + 1])

    @classmethod
    def load(cls, num_frames: int, blocks: list[dict]) -> TrackLabels:
        """Create a stand-alone TrackLabels from a list of labeled blocks.

        Args:
            num_frames: Total number of frames in the video.
            blocks: Blocks with ``start``, ``end`` and ``present``, as :meth:`get_blocks`
                returns them.
        """
        labels = cls(num_frames)
        for block in blocks:
            if block["present"]:
                labels.label_behavior(block["start"], block["end"])
            else:
                labels.label_not_behavior(block["start"], block["end"])
        return labels

    @classmethod
    def _array_to_blocks(cls, array: npt.NDArray[np.integer]) -> list[dict]:
        """Convert a label array into labeled blocks; unlabeled frames are left out."""
        array = np.asarray(array)
        if array.size == 0:
            return []
        change = np.flatnonzero(array[1:] != array[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change - 1, [array.size - 1]))
        return [
            {"start": int(s), "end": int(e), "present": bool(array[s] == LabelValue.BEHAVIOR)}
            for s, e in zip(starts, ends, strict=True)
            if array[s] != LabelValue.NONE
        ]

    def merge(self, other: TrackLabels, strategy: MergeStrategy) -> None:
        """Merge another track's labels into this one, keeping each frame's editor.

        A frame this track leaves unlabeled takes ``other``'s label; a frame both label is
        resolved by ``strategy``.

        Args:
            other: The track to merge from.
            strategy: How to resolve frames both label.

        Raises:
            ValueError: If the two tracks cover a different number of frames.
        """
        if self._document.num_frames != other._document.num_frames:
            raise ValueError("Cannot merge TrackLabels with different sizes")
        source = other._document.extract_track(
            other._behavior, other._identity, to=TrackKey(self._behavior, self._identity)
        )
        self._document.merge_from(source, strategy)
