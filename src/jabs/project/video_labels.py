"""VideoLabels: one video's labels and timeline annotations, as the GUI uses them.

``VideoLabels`` is a thin adapter over a :class:`~jabs.io.labels.LabelDocument` (ADR 0004).
Every label edit made through it, or through the :class:`TrackLabels` it hands out, is
attributed to its :attr:`VideoLabels.editor`, which the project sets to the current user.

Timeline annotations are kept in a :class:`TimelineAnnotations` interval tree, which the
GUI edits directly, and are copied into the document when :attr:`VideoLabels.document` is
read: an annotation that did not change keeps its editor, and one that is new or changed
is attributed to the current editor.
"""

from __future__ import annotations

import dataclasses
import logging
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import MergeStrategy
from jabs.core.pose_protocol import PoseLike
from jabs.core.utils import validate_behavior_names
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelValue,
    TimelineAnnotation,
    annotation_to_v1,
    from_v1,
)

from .timeline_annotations import TimelineAnnotations, clean_extras
from .track_labels import TrackLabels, default_editor

logger = logging.getLogger(__name__)

SERIALIZED_VERSION = 1
"""The version of the format 1 document :meth:`VideoLabels.as_dict` writes."""


class VideoLabels:
    """Frame-level behavior labels for each identity in a video, with their editors.

    Each identity can have several behaviors labeled, each (identity, behavior) pair being a
    :class:`TrackLabels`. Each frame is NONE, BEHAVIOR or NOT_BEHAVIOR.

    Args:
        filename: Name of the video file.
        num_frames: Total number of frames in the video.
        document: The labels, or None for a video without any.
        editor: Who edits made through this object are attributed to; by default the
            current user.

    Note:
        Identities are passed as strings in several places, for compatibility with the
        format 1 document.
    """

    def __init__(
        self,
        filename: str,
        num_frames: int,
        *,
        document: LabelDocument | None = None,
        editor: Editor | None = None,
        id_index_to_display: Callable[[int], str] | None = None,
    ) -> None:
        self._document = (
            document if document is not None else LabelDocument.new(filename, num_frames)
        )
        self._editor = editor
        self._tracks: dict[tuple[str, str], TrackLabels] = {}
        self._annotations = self._annotations_from_document(self._document, id_index_to_display)
        # ids the interval tree held when it was built or last synced: only these can have
        # been deleted by an edit, so an annotation the tree could not hold is never deleted
        self._tree_ids = {a.id for a in self._annotations.iter_annotations() if a.id is not None}

    # ---- the document -----------------------------------------------------------------

    @property
    def editor(self) -> Editor:
        """Who edits made through this object are attributed to."""
        if self._editor is None:
            self._editor = default_editor()
        return self._editor

    @editor.setter
    def editor(self, editor: Editor) -> None:
        self._editor = editor

    @property
    def version(self) -> str:
        """The stored version the labels were loaded or last saved at."""
        return self._document.version

    @version.setter
    def version(self, version: str) -> None:
        self._document.version = version

    @property
    def document(self) -> LabelDocument:
        """The labels as a document, with the timeline annotations copied in."""
        self._sync_annotations()
        return self._document

    def replace_document(
        self,
        document: LabelDocument,
        id_index_to_display: Callable[[int], str] | None = None,
    ) -> None:
        """Continue from another document, such as one merged with someone else's labels.

        Args:
            document: The document to continue from, for the same video.
            id_index_to_display: Maps an identity index to its display name, for the
                timeline annotations.
        """
        self._document = document
        self._tracks.clear()
        self._annotations = self._annotations_from_document(document, id_index_to_display)
        self._tree_ids = {a.id for a in self._annotations.iter_annotations() if a.id is not None}

    @classmethod
    def from_document(
        cls,
        document: LabelDocument,
        pose: PoseLike | None = None,
        editor: Editor | None = None,
    ) -> VideoLabels:
        """Wrap a document.

        Args:
            document: The labels.
            pose: The video's pose, used to show annotation identities by display name.
            editor: Who edits are attributed to; by default the current user.
        """
        return cls(
            document.video,
            document.num_frames,
            document=document,
            editor=editor,
            id_index_to_display=pose.identity_index_to_display if pose is not None else None,
        )

    @staticmethod
    def _annotations_from_document(
        document: LabelDocument, id_index_to_display: Callable[[int], str] | None
    ) -> TimelineAnnotations:
        """Build the interval tree from a document's annotations.

        One from a format 1 file that ends past the last frame keeps its own frames, so that
        a format 1 project saves it back as it was. One with a blank id is left out, since the
        tree would give it a new one each time.
        """
        outside = {a.id: a for a in document.outside_annotations}
        entries = [
            annotation_to_v1(outside.pop(a.id, a)) for a in document.annotations() if a.id.strip()
        ]
        entries.extend(annotation_to_v1(a) for a in outside.values())
        if not entries:
            return TimelineAnnotations()
        return TimelineAnnotations.load(entries, id_index_to_display)

    def _sync_annotations(self) -> None:
        """Copy the interval tree's annotations into the document.

        An annotation without an id gets one. One whose content is unchanged keeps its
        editor; a new or changed one is attributed to :attr:`editor`; one no longer in the
        tree is deleted. One that ends past the last frame is copied up to that frame. An
        annotation the tree never held, such as one whose tag the GUI does not accept, is
        left alone.
        """
        document = self._document
        outside = {a.id for a in document.outside_annotations}
        seen: set[str] = set()
        for annotation in list(self._annotations.iter_annotations()):
            if annotation.id is None:
                annotation = self._give_id(annotation)
            seen.add(annotation.id)
            if annotation.start >= document.num_frames:
                if annotation.id not in outside:
                    logger.warning(
                        "Not saving timeline annotation %s of %s: frames %d-%d are past the "
                        "last frame with pose data",
                        annotation.id,
                        document.video,
                        annotation.start,
                        annotation.end,
                    )
                continue
            current = self._fitted(annotation)
            existing = document.annotation(annotation.id)
            if existing is not None and _as_in_tree(existing).same_content(current):
                continue
            document.upsert_annotation(current, self.editor)
        for annotation_id in self._tree_ids - seen:
            document.delete_annotation(annotation_id, self.editor)
        self._tree_ids = seen

    def _fitted(self, annotation: TimelineAnnotations.Annotation) -> TimelineAnnotation:
        """Return an annotation as the document holds it: up to the last frame."""
        fitted = _to_document_annotation(annotation)
        return dataclasses.replace(fitted, end=min(fitted.end, self.num_frames - 1))

    def _give_id(
        self, annotation: TimelineAnnotations.Annotation
    ) -> TimelineAnnotations.Annotation:
        """Give an annotation without an id a new one, in the interval tree too."""
        self._annotations.remove_annotation_by_key(
            start=annotation.start,
            end=annotation.end,
            tag=annotation.tag,
            identity_index=annotation.identity_index,
            legacy_only=True,
        )
        annotation.id = str(uuid.uuid4())
        self._annotations.add_annotation(annotation)
        return annotation

    # ---- reading and editing ----------------------------------------------------------

    def labeled_behaviors(self) -> list[str]:
        """Return the behaviors with any label, sorted."""
        return self._document.behaviors()

    @property
    def filename(self) -> str:
        """The video's filename."""
        return self._document.video

    @property
    def num_frames(self) -> int:
        """The number of frames in the video."""
        return self._document.num_frames

    @property
    def timeline_annotations(self) -> TimelineAnnotations:
        """The video's timeline annotations."""
        return self._annotations

    def add_annotation(self, annotation: TimelineAnnotations.Annotation) -> None:
        """Add a timeline annotation."""
        self._annotations.add_annotation(annotation)

    def annotations_restorer(self) -> Callable[[], None]:
        """Return a function that puts the timeline annotations back as they are now.

        For taking back a change that could not be saved. An attempt to save copies the
        change into the document as this editor's, so changing the annotations back one by
        one would credit them to this editor too.
        """
        document, tree, tree_ids = self._document, self._annotations.copy(), set(self._tree_ids)
        stored = dict(document._annotations)

        def restore() -> None:
            document._annotations = stored
            self._annotations.replace_with(tree)
            self._tree_ids = tree_ids

        return restore

    def get_track_labels(self, identity: str, behavior: str) -> TrackLabels:
        """Return the labels of one behavior for one identity.

        Args:
            identity: The identity index, as a string.
            behavior: The behavior.

        Raises:
            ValueError: If ``identity`` is not a string.
        """
        if not isinstance(identity, str):
            raise ValueError("Identity must be a string")
        key = (identity, behavior)
        track = self._tracks.get(key)
        if track is None or track.document is not self._document:
            track = TrackLabels(
                document=self._document, behavior=behavior, identity=int(identity), owner=self
            )
            self._tracks[key] = track
        return track

    def _keys(self) -> list[tuple[str, str]]:
        """Return the (identity, behavior) pairs of every track, labeled or handed out."""
        keys = {(str(t.key.identity), t.key.behavior) for t in self._document.tracks()}
        keys |= set(self._tracks)
        return sorted(keys, key=lambda k: (int(k[0]), k[1]))

    def iter_identity_behavior_labels(self) -> Iterator[tuple[str, str, TrackLabels]]:
        """Yield ``(identity, behavior, TrackLabels)`` for every track."""
        for identity, behavior in self._keys():
            yield identity, behavior, self.get_track_labels(identity, behavior)

    def iter_behavior_labels(self, identity: str) -> Iterator[tuple[str, TrackLabels]]:
        """Yield ``(behavior, TrackLabels)`` for every track of an identity.

        Args:
            identity: The identity index, as a string.
        """
        for key_identity, behavior in self._keys():
            if key_identity == identity:
                yield behavior, self.get_track_labels(identity, behavior)

    def build_multiclass_label_array(self, identity: str, behavior_names: list[str]) -> np.ndarray:
        """Build a combined class-index array for multi-class label visualization.

        Maps each frame to a class index suitable for direct lookup into the color LUT
        produced by ``build_multiclass_color_lut``:

        - ``0``: unlabeled (no BEHAVIOR annotation on any track for this frame)
        - ``1``: "None" explicit-negative (BEHAVIOR on the ``MULTICLASS_NONE_BEHAVIOR`` track)
        - ``2..N+1``: behavior *i* has a BEHAVIOR annotation (index = position in
          ``behavior_names`` + 2)

        Args:
            identity: String identity index.
            behavior_names: Ordered list of project behavior names. Must not include the
                reserved ``"None"`` behavior.

        Returns:
            Integer array of shape ``(n_frames,)`` with dtype ``np.int16``.

        Raises:
            ValueError: If ``behavior_names`` contains the reserved name or duplicates.
        """
        validate_behavior_names(behavior_names)
        result = np.zeros(self.num_frames, dtype=np.int16)
        identity_index = int(identity)
        none = self._document.labels(MULTICLASS_NONE_BEHAVIOR, identity_index)
        result[none == LabelValue.BEHAVIOR] = 1
        for i, behavior in enumerate(behavior_names):
            values = self._document.labels(behavior, identity_index)
            result[values == LabelValue.BEHAVIOR] = i + 2
        return result

    # ---- format 1 -----------------------------------------------------------------------

    def as_dict(
        self,
        pose: PoseLike | None,
        project_metadata: dict | None = None,
        video_metadata: dict | None = None,
    ) -> dict:
        """Return the labels as a format 1 document, ``jabs/annotations/<video>.json``.

        Attribution and cleared markers are not part of format 1 and are left out. Labels
        that were loaded but can't be used, because of their identity or behavior name, are
        included as they were.

        Args:
            pose: The video's pose. Its identity mask fragments the blocks written to
                ``labels``, and its external identities are included when it has them.
                None when the pose file cannot be opened: ``labels`` then holds the
                unfragmented blocks and ``external_identities`` is omitted.
            project_metadata: Optional project-level metadata to embed.
            video_metadata: Optional video-level metadata to embed.

        Returns:
            The document, with ``version``, ``file``, ``num_frames``, ``labels``,
            ``unfragmented_labels``, ``metadata``, and ``external_identities`` and
            ``annotations`` when there are any. Both label dicts are keyed by identity (as a
            string), then by behavior, and hold blocks with ``start``, ``end`` and
            ``present``.
        """
        label_dict: dict[str, Any] = {
            "version": SERIALIZED_VERSION,
            "file": self.filename,
            "num_frames": self.num_frames,
            "labels": {},
            "unfragmented_labels": {},
            "metadata": {
                "project": project_metadata if project_metadata is not None else {},
                "video": video_metadata if video_metadata is not None else {},
            },
        }
        for identity, behavior in self._keys():
            label_dict["unfragmented_labels"].setdefault(identity, {})
            label_dict["labels"].setdefault(identity, {})
            track = self.get_track_labels(identity, behavior)
            blocks = track.get_blocks()
            if blocks:
                label_dict["unfragmented_labels"][identity][behavior] = blocks
            mask = None if pose is None else pose.identity_mask(int(identity))
            blocks = track.get_blocks(mask=mask)
            if blocks:
                label_dict["labels"][identity][behavior] = blocks
        for section, by_identity in self._document.unconverted_labels.items():
            for identity, by_behavior in by_identity.items():
                label_dict[section].setdefault(identity, {}).update(by_behavior)

        if pose is not None and pose.external_identities is not None:
            label_dict["external_identities"] = {
                str(i): identity for i, identity in enumerate(pose.external_identities)
            }
        if len(self._annotations) > 0:
            label_dict["annotations"] = self._annotations.serialize()
        return label_dict

    @classmethod
    def load(cls, video_label_dict: dict, pose: PoseLike | None = None) -> VideoLabels:
        """Return a VideoLabels made from a format 1 document.

        Args:
            video_label_dict: The format 1 document, as :meth:`as_dict` produces it.
            pose: Optional pose, used only to show annotation identities by display name.
        """
        document, _report = from_v1(video_label_dict)
        return cls.from_document(document, pose)

    # ---- transforms ---------------------------------------------------------------------

    def merge(self, other: VideoLabels, strategy: MergeStrategy) -> None:
        """Merge another video's labels into these, keeping who made each one.

        Labels are merged by the strategy; timeline annotations are merged with the
        destination winning on a matching id or key. Videos with different frame counts
        can merge their timeline annotations, but not their labels.

        Args:
            other: The labels to merge from.
            strategy: How to resolve frames both label.

        Raises:
            ValueError: If ``other`` has labels and covers a different number of frames.
        """
        other_document = other.document
        if self.num_frames == other.num_frames:
            # also without labels, for annotations the interval tree can't hold
            self._document.merge_from(other_document, strategy)
        elif other_document.tracks() or other._tracks:
            raise ValueError("Cannot merge VideoLabels with different sizes")
        self._annotations.merge(other._annotations)
        # copied with who made them: one only in the tree is credited to this editor
        for annotation in self._annotations.iter_annotations():
            if annotation.id is None or self._document.annotation(annotation.id) is not None:
                continue
            source = other_document.annotation(annotation.id)
            if source is not None and annotation.start < self.num_frames:
                self._document._load_annotation(
                    dataclasses.replace(self._fitted(annotation), editor=source.editor)
                )
                # as LabelDocument.merge_from does: this document's Hub user ID wins
                name = source.editor.user
                if name in other_document.editor_ids:
                    user_id = other_document.editor_ids[name]
                    self._document._editor_ids.setdefault(name, user_id)

    def rename_behavior(self, old_name: str, new_name: str) -> None:
        """Rename a behavior on every identity, keeping each frame's editor.

        Labels only under the new name count as already renamed.

        Args:
            old_name: The current name.
            new_name: The new name.

        Raises:
            KeyError: If there are labels under both names.
        """
        self._document.rename_behavior(old_name, new_name)
        self._tracks = {k: v for k, v in self._tracks.items() if k[1] not in (old_name, new_name)}


def _as_in_tree(annotation: TimelineAnnotation) -> TimelineAnnotation:
    """Return a stored annotation as the interval tree holds it.

    The tree leaves out extras named like a field of an annotation, which another tool can
    have written. That alone does not make the annotation a changed one.
    """
    extras = clean_extras(annotation.extras)
    return dataclasses.replace(annotation, extras=extras)


def _to_document_annotation(annotation: TimelineAnnotations.Annotation) -> TimelineAnnotation:
    """Convert an interval tree annotation to a document annotation."""
    assert annotation.id is not None
    return TimelineAnnotation(
        id=annotation.id,
        start=annotation.start,
        end=annotation.end,
        tag=annotation.tag,
        color=annotation.color,
        identity=annotation.identity_index,
        description=annotation.description,
        extras=dict(annotation.extras) if annotation.extras else None,
    )
