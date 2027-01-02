"""One video's labels and timeline annotations, with per-frame attribution.

:class:`LabelDocument` is the label API's central type. Every write names an
:class:`~jabs.io.labels.model.Editor`, and the attribution rules of ADR 0004 are applied
here, once, for the GUI, the CLI, MCP tools and every other client:

- A person's write re-stamps every frame it covers, even where the value is unchanged, so
  writing over an agent's proposal confirms it. The agent's name is kept in ``proposed_by``
  for as long as people's writes keep the value it proposed.
- An agent's write re-stamps only frames whose value changes, and skips frames a person
  labeled unless ``overwrite_human`` is given. Legacy labels count as a person's.
- Removing a label leaves a cleared marker that names who removed it. Cleared frames are
  unlabeled for every purpose except attribution, merging and recovery from history.
- Mechanical transforms (renaming or deleting a behavior, remapping identities, merging
  projects, undo) never re-stamp the runs they move.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import operator
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import MergeStrategy

from .errors import AgentEditError
from .filters import LabelFilter
from .model import (
    ABSENT,
    Bout,
    EditOp,
    Editor,
    EditResult,
    LabelEdit,
    LabelPatch,
    LabelRun,
    LabelValue,
    TimelineAnnotation,
    TrackKey,
    is_migration_record,
    json_value,
    same_annotation,
)
from .names import (
    POSE_HASH_RE,
    is_storable_text,
    is_valid_behavior_name,
    is_valid_editor_name,
    is_valid_user_id,
)
from .track import NEVER_LABELED, AttributedTrack, EditorTable

logger = logging.getLogger(__name__)

_NONE = np.int8(LabelValue.NONE)


@dataclass(frozen=True, slots=True)
class RemapCollision:
    """Frames where two bouts were remapped onto the same track.

    Also where two behaviors were remapped onto one animal in a multi-class project, which
    allows only one of them.

    Attributes:
        behavior: The behavior of the incoming piece.
        identity: The identity both landed on.
        start: The first frame of the incoming piece, inclusive.
        end: The last frame of the incoming piece, inclusive.
        identical_frames: Overlapping frames where both had the same value.
        conflicting_frames: Overlapping frames where their values differed.
        other_behavior: The other behavior, in a multi-class project, if two behaviors landed on
            the same frames. One of the labels was removed there.
    """

    behavior: str
    identity: int
    start: int
    end: int
    identical_frames: int
    conflicting_frames: int
    other_behavior: str | None = None


class LabelDocument:
    """All labels and timeline annotations for one video, with per-frame attribution.

    Args:
        video: The video filename, with its extension.
        num_frames: The number of frames in the video.
        exclusive: True in multi-class projects, where an identity has at most one behavior
            per frame. A project setting, not stored in the file.
        pose: The hash of the pose the labels were made against, or None.
        migrated_from: The header's record of a migration from format 1, or None.
        editor_ids: The header's ``editors`` map: the JABS Hub user ID of each editor name
            that has one. Only a Hub-backed store adds entries.

    Attributes:
        pose: The header's pose hash.
        exclusive: Whether an identity may have at most one behavior per frame.
        version: The stored version this document matches, or ``ABSENT``. Set by the store
            that loaded or last saved the document; not part of its content.
        base: An unchanging copy of that stored version, the base for a three-way merge.
            Set by the store; not part of the document's content.
        unconverted_labels: Label blocks of a format 1 file whose identity or behavior name
            the document cannot hold, by section, identity and behavior. A format 1 project
            saves them back. Renaming or deleting a behavior changes them too. Set by
            ``from_v1``; not part of the document's content.
    """

    def __init__(
        self,
        video: str,
        num_frames: int,
        *,
        exclusive: bool = False,
        pose: str | None = None,
        migrated_from: Mapping[str, Any] | None = None,
        editor_ids: Mapping[str, str] | None = None,
    ) -> None:
        self._check_video(video)
        if not _is_int(num_frames) or num_frames < 0:
            raise ValueError(f"num_frames must be a non-negative integer, not {num_frames!r}")
        self._video = video
        self._num_frames = int(num_frames)
        self.exclusive = exclusive
        self.pose = pose
        self._migrated_from: dict[str, Any] | None = None
        if migrated_from is not None:
            record = json_value(migrated_from, "migrated_from")
            if not is_migration_record(record):
                raise ValueError(
                    'migrated_from must be {"version": 1, "labeler": <string or None>}, '
                    f"not {migrated_from!r}"
                )
            # always in this order, so that equal documents have equal files
            self._migrated_from = {"version": 1, "labeler": record["labeler"]}
        self._editor_ids: dict[str, str] = {}
        for name, user_id in (editor_ids or {}).items():
            self.set_editor_id(name, user_id)
        self._editors = EditorTable()
        self._tracks: dict[TrackKey, AttributedTrack] = {}
        self._annotations: dict[str, TimelineAnnotation] = {}
        self.version: str = ABSENT
        self.base: LabelDocument | None = None
        # format 1 annotations that end past the last frame: the end of each one that is held
        # clipped, and whole ones of which no frame is left
        self._full_ends: dict[str, int] = {}
        self._past_end: dict[str, TimelineAnnotation] = {}
        self.unconverted_labels: dict[str, dict[str, dict[str, Any]]] = {}

    @classmethod
    def new(cls, video: str, num_frames: int, *, exclusive: bool = False) -> LabelDocument:
        """Return an empty document for a video.

        Args:
            video: The video filename.
            num_frames: The number of frames in the video.
            exclusive: Whether the project is multi-class.
        """
        return cls(video, num_frames, exclusive=exclusive)

    # ---- identity -----------------------------------------------------------------

    @property
    def video(self) -> str:
        """The video filename, with its extension."""
        return self._video

    def rename_video(self, video: str) -> None:
        """Give the document another video filename, for a video whose files were renamed.

        Args:
            video: The new video filename, with its extension.

        Raises:
            ValueError: If the name is empty or not a string.
        """
        self._check_video(video)
        self._video = video

    @staticmethod
    def _check_video(video: str) -> None:
        """Check a video filename."""
        if not isinstance(video, str) or not video or not is_storable_text(video):
            raise ValueError(f"video must be a non-empty string, not {video!r}")

    @property
    def pose(self) -> str | None:
        """The hash of the pose the labels were made against, or None.

        Raises:
            ValueError: When set to anything else than such a hash, which would make a file
                that can't be read again.
        """
        return self._pose

    @pose.setter
    def pose(self, pose: str | None) -> None:
        if pose is not None and not (isinstance(pose, str) and POSE_HASH_RE.fullmatch(pose)):
            raise ValueError(f"pose must be 'points-blake2b:' and 64 hex digits, not {pose!r}")
        self._pose = pose

    @property
    def num_frames(self) -> int:
        """The number of frames in the video."""
        return self._num_frames

    @property
    def migrated_from(self) -> dict[str, Any] | None:
        """The header's record of a migration from format 1, or None."""
        return None if self._migrated_from is None else dict(self._migrated_from)

    @property
    def editor_ids(self) -> dict[str, str]:
        """The header's ``editors`` map, as the file holds it.

        Each editor name that a run (cleared ones included) or an annotation names and that
        has a Hub user ID, sorted by name. Entries for names the document no longer uses
        are left out.
        """
        if not self._editor_ids:
            return {}
        used = self._editor_names()
        return {name: self._editor_ids[name] for name in sorted(self._editor_ids) if name in used}

    def set_editor_id(self, name: str, user_id: str) -> None:
        """Record the JABS Hub user ID of an editor name.

        Several names may have one user ID, but a name the document uses has only one.

        Args:
            name: The editor name.
            user_id: The Hub user ID: a lowercase UUID.

        Raises:
            ValueError: If the name or user ID is invalid, or the document uses the name with
                another user ID.
        """
        if not is_valid_editor_name(name):
            raise ValueError(f"invalid editor name: {name!r}")
        if not is_valid_user_id(user_id):
            raise ValueError(f"a Hub user ID must be a lowercase UUID, not {user_id!r}")
        current = self._editor_ids.get(name)
        if current not in (None, user_id) and name in self._editor_names():
            raise ValueError(f"editor {name!r} already has the Hub user ID {current}")
        self._editor_ids[name] = user_id

    def _editor_names(self) -> set[str]:
        """Return the editor names on runs, cleared ones included, and annotations."""
        codes: set[int] = set()
        for track in self._tracks.values():
            _, index = track._arrays()
            codes.update(int(code) for code in np.unique(index) if code != NEVER_LABELED)
        names = {self._editors[code].user for code in codes}
        names.update(annotation.editor.user for annotation in self._annotations.values())
        return names

    @property
    def editor_table(self) -> EditorTable:
        """The document's editors, indexed as the tracks' ``editor_index`` arrays are."""
        return self._editors

    def copy(self) -> LabelDocument:
        """Return a deep copy, including ``version`` and ``base``."""
        other = self._copy_content()
        other.version = self.version
        other.base = self.base
        return other

    def _copy_content(self) -> LabelDocument:
        """Return a deep copy of the content, without ``version`` and ``base``."""
        other = LabelDocument(
            self._video,
            self._num_frames,
            exclusive=self.exclusive,
            pose=self.pose,
            migrated_from=self._migrated_from,
            editor_ids=self._editor_ids,
        )
        other._editors = EditorTable(self._editors)
        other._tracks = {key: track._copy(other._editors) for key, track in self._tracks.items()}
        other._annotations = dict(self._annotations)
        other._full_ends = dict(self._full_ends)
        other._past_end = dict(self._past_end)
        other.unconverted_labels = copy.deepcopy(self.unconverted_labels)
        return other

    def snapshot(self) -> LabelDocument:
        """Return an unchanging copy of the content, for use as a merge base."""
        return self._copy_content()

    def is_empty(self) -> bool:
        """Return whether the document has no label, marker or annotation."""
        return not self._annotations and all(t.is_empty() for t in self._tracks.values())

    def content_equals(self, other: LabelDocument) -> bool:
        """Return whether two documents hold the same content, in the canonical form."""
        # imported here: the codec imports this module
        from .codec import encode_jsonl

        return encode_jsonl(self) == encode_jsonl(other)

    # ---- reading ------------------------------------------------------------------

    def behaviors(self, *, include_cleared: bool = False) -> list[str]:
        """Return the behaviors with labels, sorted.

        Args:
            include_cleared: Whether to include behaviors that have only cleared markers.
        """
        return sorted(
            {
                key.behavior
                for key, track in self._tracks.items()
                if self._shows(track, include_cleared)
            }
        )

    def identities(
        self, behavior: str | None = None, *, include_cleared: bool = False
    ) -> list[int]:
        """Return the identities with labels, sorted.

        Args:
            behavior: Only identities with labels for this behavior, or None for any.
            include_cleared: Whether to include identities that have only cleared markers.
        """
        return sorted(
            {
                key.identity
                for key, track in self._tracks.items()
                if (behavior is None or key.behavior == behavior)
                and self._shows(track, include_cleared)
            }
        )

    @staticmethod
    def _shows(track: AttributedTrack, include_cleared: bool) -> bool:
        """Return whether a track counts as present for listing."""
        return not track.is_empty() if include_cleared else track.has_labels()

    def track(self, behavior: str, identity: int) -> AttributedTrack | None:
        """Return a track, or None if the document holds no frame of it."""
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is None or track.is_empty():
            return None
        return track

    def tracks(self) -> list[AttributedTrack]:
        """Return the tracks that hold a label or a marker, sorted by behavior and identity."""
        return [
            self._tracks[key]
            for key in sorted(self._tracks, key=lambda k: (k.behavior, k.identity))
            if not self._tracks[key].is_empty()
        ]

    def runs(
        self,
        behavior: str | None = None,
        identity: int | None = None,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
        include_cleared: bool = False,
    ) -> Iterator[LabelRun]:
        """Yield runs in canonical order: by behavior, identity and start frame.

        Args:
            behavior: Only this behavior, or None for every behavior.
            identity: Only this identity, or None for every identity.
            label_filter: Only runs whose editor the filter accepts.
            mask: A per-frame identity mask, the length of the video; frames where it is
                False are left out, as in format 1's masked ``labels``.
            include_cleared: Whether to include cleared runs.
        """
        accepted = self._accepted(label_filter)
        for track in self._select(behavior, identity):
            values, index = self._filtered(track, accepted, mask)
            yield from track._iter_runs(values, index, include_cleared)

    def labels(
        self,
        behavior: str,
        identity: int,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
    ) -> npt.NDArray[np.int8]:
        """Return a track's dense per-frame values.

        Frames the filter rejects or the mask excludes read NONE, as do cleared frames.

        Args:
            behavior: The behavior.
            identity: The identity.
            label_filter: Only labels whose editor the filter accepts.
            mask: A per-frame identity mask, the length of the video.

        Returns:
            A new int8 array the length of the video.
        """
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is None:
            values = np.full(self._num_frames, _NONE, dtype=np.int8)
            if mask is not None:
                self._check_mask(mask)
            return values
        values, _ = self._filtered(track, self._accepted(label_filter), mask)
        return values.copy()

    def bouts(
        self,
        behavior: str | None = None,
        identity: int | None = None,
        *,
        label_filter: LabelFilter | None = None,
        mask: npt.NDArray[np.bool_] | None = None,
    ) -> Iterator[Bout]:
        """Yield bouts: neighboring runs with the same value joined, after filter and mask.

        Bouts are what format 1 blocks were, so counts and durations match them.

        Args:
            behavior: Only this behavior, or None for every behavior.
            identity: Only this identity, or None for every identity.
            label_filter: Only labels whose editor the filter accepts.
            mask: A per-frame identity mask, the length of the video.
        """
        accepted = self._accepted(label_filter)
        for track in self._select(behavior, identity):
            values, index = self._filtered(track, accepted, mask)
            yield from track.bouts(values, index)

    def blame(self, behavior: str, identity: int, frame: int) -> LabelRun | None:
        """Return the run holding a frame, including a cleared run.

        A cleared run has the value NONE, so callers can tell who set a label from who
        removed one.

        Args:
            behavior: The behavior.
            identity: The identity.
            frame: The frame.

        Returns:
            The run, or None if the frame was never labeled.

        Raises:
            IndexError: If the frame is outside the video.
        """
        if not 0 <= frame < self._num_frames:
            raise IndexError(f"frame {frame} is outside the video")
        track = self._tracks.get(TrackKey(behavior, identity))
        return None if track is None else track.blame(frame)

    def editors(self) -> dict[Editor, int]:
        """Return the number of labeled frames per editor, across all tracks.

        Cleared frames are not labels and are not counted.
        """
        counts = np.zeros(len(self._editors), dtype=np.int64)
        for track in self._tracks.values():
            values, index = track._arrays()
            labeled = index[values != _NONE]
            if labeled.size:
                counts += np.bincount(labeled, minlength=len(self._editors))
        return {self._editors[i]: int(n) for i, n in enumerate(counts) if n}

    def validate(self) -> list[str]:
        """Return the problems a line merge can leave, in plain English.

        In an exclusive document, frames that are BEHAVIOR on more than one track of one
        identity are reported.
        """
        problems: list[str] = []
        if not self.exclusive:
            return problems
        for identity in sorted({key.identity for key in self._tracks}):
            tracks = [t for k, t in self._tracks.items() if k.identity == identity]
            if len(tracks) < 2:
                continue
            count = np.zeros(self._num_frames, dtype=np.int16)
            for track in tracks:
                count += track._arrays()[0] == LabelValue.BEHAVIOR
            starts, ends = _true_spans(count > 1)
            for start, end in zip(starts, ends, strict=True):
                behaviors = sorted(
                    t.key.behavior
                    for t in tracks
                    if np.any(t._arrays()[0][start : end + 1] == LabelValue.BEHAVIOR)
                )
                problems.append(
                    f"identity {identity} frames {start}-{end} are labeled as more than one "
                    f"behavior: {', '.join(behaviors)}"
                )
        return problems

    # ---- editing ------------------------------------------------------------------

    def set_label(
        self,
        behavior: str,
        identity: int,
        start: int,
        end: int,
        value: LabelValue,
        editor: Editor,
        *,
        mask: npt.NDArray[np.bool_] | None = None,
        overwrite_human: bool = False,
    ) -> EditResult:
        """Label a span of frames.

        A person's write re-stamps every frame; an agent's only frames whose value changes.
        An agent skips frames labeled by a person unless ``overwrite_human`` is set.

        In an exclusive document, a BEHAVIOR write first removes the labels and markers on
        the identity's other tracks over the frames it writes, and leaves no markers there.

        Args:
            behavior: The behavior.
            identity: The identity.
            start: The first frame, inclusive.
            end: The last frame, inclusive.
            value: BEHAVIOR or NOT_BEHAVIOR.
            editor: Who is writing.
            mask: Only frames where this per-frame array, the length of the video, is True.
            overwrite_human: Let an agent overwrite a person's labels.

        Returns:
            Frames changed, and frames skipped because a person labeled them.

        Raises:
            ValueError: For an invalid range, value or editor, or NOT_BEHAVIOR in an
                exclusive document.
        """
        value = self._check_set_value(value)
        self._check_writer(editor)
        start, end = self._check_span(behavior, identity, start, end)
        selected = np.ones(end - start + 1, dtype=bool)
        if mask is not None:
            selected = self._check_mask(mask)[start : end + 1].copy()
        return self._set(behavior, identity, start, end, selected, value, editor, overwrite_human)

    def clear(
        self,
        behavior: str,
        identity: int,
        start: int,
        end: int,
        editor: Editor,
        *,
        overwrite_human: bool = False,
    ) -> EditResult:
        """Remove labels, and mark those frames as cleared by the editor.

        Frames that are unlabeled or already cleared do not change.

        Args:
            behavior: The behavior.
            identity: The identity.
            start: The first frame, inclusive.
            end: The last frame, inclusive.
            editor: Who is clearing.
            overwrite_human: Let an agent remove a person's labels.

        Raises:
            ValueError: For an invalid range or editor.
        """
        self._check_writer(editor)
        start, end = self._check_span(behavior, identity, start, end)
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is None:
            return EditResult()
        values, index = track._arrays()
        sl = slice(start, end + 1)
        targets = values[sl] != _NONE
        skipped = 0
        if editor.is_agent and not overwrite_human:
            human = self._human_frames(identity, sl, behavior) & targets
            skipped = int(np.count_nonzero(human))
            targets &= ~human
        return self._clear_frames(track, start, targets, editor) + EditResult(
            frames_skipped=skipped
        )

    def drop_unshared_clears(self, reference: LabelDocument | None) -> int:
        """Drop markers on frames with neither a label nor a marker in a reference.

        Painting a label by mistake and erasing it then leaves nothing behind.

        In an exclusive document, a label or marker of any behavior counts, for the same
        identity. Labeling B removes A without a marker, so if B is then cleared, B's marker
        is the only record of who removed the reference's label of A.

        Args:
            reference: The last committed or synced version of this video's labels, or None
                if the video is not in it, which drops every marker.

        Returns:
            The number of markers dropped.
        """
        dropped = 0
        reference_tracks = {} if reference is None else reference._tracks
        for key, track in self._tracks.items():
            values, index = track._arrays()
            markers = (values == _NONE) & (index != NEVER_LABELED)
            if not markers.any():
                continue
            for ref_key, ref_track in reference_tracks.items():
                if ref_key == key or (self.exclusive and ref_key.identity == key.identity):
                    _, ref_index = ref_track._arrays()
                    n = min(self._num_frames, len(ref_index))
                    markers[:n] &= ref_index[:n] == NEVER_LABELED
            count = int(np.count_nonzero(markers))
            if count:
                index[markers] = NEVER_LABELED
                track._touch()
                dropped += count
        return dropped

    def confirm(self, behavior: str, identity: int, start: int, end: int, editor: Editor) -> int:
        """Re-stamp existing labels as a person's, without changing them.

        An agent's proposal becomes the person's label, with the agent named in
        ``proposed_by``. Cleared frames are left alone.

        Args:
            behavior: The behavior.
            identity: The identity.
            start: The first frame, inclusive.
            end: The last frame, inclusive.
            editor: The person confirming.

        Returns:
            The number of frames whose attribution changed.

        Raises:
            ValueError: If the editor is an agent, or for an invalid range.
        """
        self._check_writer(editor)
        if editor.is_agent:
            raise ValueError("an agent cannot confirm labels")
        start, end = self._check_span(behavior, identity, start, end)
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is None:
            return 0
        values, index = track._arrays()
        sl = slice(start, end + 1)
        labeled = values[sl] != _NONE
        new_index = self._restamp(index[sl], labeled, labeled, editor)
        changed = int(np.count_nonzero(new_index != index[sl]))
        if changed:
            index[sl] = new_index
            track._touch()
        return changed

    def capture(
        self,
        identity: int,
        spans: Sequence[tuple[int, int]],
        *,
        behaviors: Collection[str] | None = None,
    ) -> LabelPatch:
        """Copy the values and editors of one identity's labels over some spans, for undo.

        Args:
            identity: The identity.
            spans: Inclusive ``(start, end)`` frame spans.
            behaviors: Only these behaviors, as an edit of one behavior in a binary project
                needs: restoring the patch then neither changes the others nor is refused
                because someone labeled them since. None for every behavior, as an edit in
                an exclusive document needs, since it can remove any other label.

        Raises:
            ValueError: If a span is invalid.
        """
        spans = tuple((int(s), int(e)) for s, e in spans)
        for start, end in spans:
            self._check_range(identity, start, end)
        editors = EditorTable()
        tracks: dict[str, tuple[tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]], ...]] = {}
        scope = None if behaviors is None else frozenset(behaviors)
        for key, track in self._tracks.items():
            if key.identity != identity or (scope is not None and key.behavior not in scope):
                continue
            values, index = track._arrays()
            if not any(np.any(index[s : e + 1] != NEVER_LABELED) for s, e in spans):
                continue
            per_span = []
            for start, end in spans:
                codes = index[start : end + 1]
                local = np.full(codes.shape, NEVER_LABELED, dtype=np.int16)
                for code in np.unique(codes[codes != NEVER_LABELED]):
                    local[codes == code] = editors.index(self._editors[int(code)])
                per_span.append((values[start : end + 1].copy(), local))
            tracks[key.behavior] = tuple(per_span)
        return LabelPatch(identity, spans, tuple(editors), tracks, scope)

    def restore(self, patch: LabelPatch, *, expected: LabelPatch | None = None) -> bool:
        """Put a captured patch back exactly, with its original editors and cleared runs.

        A patch captured for some behaviors leaves the others alone.

        Args:
            patch: What to put back.
            expected: What the frames should hold now, such as a capture taken right after
                the edit being undone. If they hold anything else, in values or editors,
                nothing changes. A track added since counts as a difference.

        Returns:
            True if the patch was restored, False if the frames no longer held ``expected``.

        Raises:
            ValueError: If ``expected`` covers another identity, or other spans or behaviors.
        """
        if expected is not None:
            if (expected.identity, expected.spans, expected.scope) != (
                patch.identity,
                patch.spans,
                patch.scope,
            ):
                raise ValueError(
                    "expected must cover the same identity, spans and behaviors as the patch"
                )
            if not self._holds(expected):
                return False
        behaviors = set(patch.behaviors) | {
            key.behavior
            for key in self._tracks
            if key.identity == patch.identity and patch.covers(key.behavior)
        }
        for behavior in sorted(behaviors):
            track = self._tracks.get(TrackKey(behavior, patch.identity))
            if track is None and behavior not in patch.behaviors:
                continue
            if track is None:
                track = self._new_track(behavior, patch.identity)
            values, index = track._arrays()
            for i, (start, end) in enumerate(patch.spans):
                patch_values, patch_codes = self._patch_arrays(patch, behavior, i)
                values[start : end + 1] = patch_values
                index[start : end + 1] = patch_codes
            track._touch()
        return True

    def apply(
        self, edits: Sequence[LabelEdit], editor: Editor, *, overwrite_human: bool = False
    ) -> EditResult:
        """Apply a batch of edits: validate every edit first, then apply all of them.

        Args:
            edits: The edits, applied in order.
            editor: Who is writing.
            overwrite_human: Let an agent overwrite a person's labels.

        Returns:
            The combined result.

        Raises:
            ValueError: If any edit is invalid. Then none is applied.
        """
        self._check_writer(editor)
        for i, edit in enumerate(edits):
            try:
                self._check_edit(edit, editor)
            except ValueError as e:
                raise ValueError(f"edit {i + 1}: {e}") from None
        result = EditResult()
        for edit in edits:
            if edit.op is EditOp.SET:
                assert edit.value is not None
                result += self.set_label(
                    edit.behavior,
                    edit.identity,
                    edit.start,
                    edit.end,
                    edit.value,
                    editor,
                    overwrite_human=overwrite_human,
                )
            elif edit.op is EditOp.CLEAR:
                result += self.clear(
                    edit.behavior,
                    edit.identity,
                    edit.start,
                    edit.end,
                    editor,
                    overwrite_human=overwrite_human,
                )
            else:
                changed = self.confirm(edit.behavior, edit.identity, edit.start, edit.end, editor)
                result += EditResult(frames_changed=changed)
        return result

    def remove_where(
        self,
        label_filter: LabelFilter,
        editor: Editor,
        *,
        behavior: str | None = None,
        overwrite_human: bool = False,
    ) -> EditResult:
        """Clear every labeled frame whose editor a filter selects, such as one agent's proposals.

        Unless a behavior is given, the timeline annotations the filter selects are deleted
        too.

        Args:
            label_filter: Which labels to remove.
            editor: Who is removing them, named on the markers.
            behavior: Only this behavior's labels, and no annotations.
            overwrite_human: Let an agent remove a person's labels and annotations.

        Raises:
            ValueError: For a filter that selects everything, or an invalid editor.
        """
        if label_filter.accepts_everything:
            raise ValueError("refusing to remove every label: the filter selects everything")
        self._check_writer(editor)
        selected_table = self._editors.mask(label_filter.accepts)
        human_table = self._editors.mask(lambda e: not e.is_agent)
        protect = editor.is_agent and not overwrite_human
        result = EditResult()
        for key in sorted(self._tracks, key=lambda k: (k.behavior, k.identity)):
            if behavior is not None and key.behavior != behavior:
                continue
            track = self._tracks[key]
            values, index = track._arrays()
            targets = (values != _NONE) & selected_table[index]
            if not targets.any():
                continue
            if protect:
                human = targets & human_table[index]
                result += EditResult(frames_skipped=int(np.count_nonzero(human)))
                targets &= ~human
            result += self._clear_frames(track, 0, targets, editor)
        if behavior is None:
            deleted = 0
            for held in (self._annotations, self._past_end):
                for annotation_id, annotation in list(held.items()):
                    if not label_filter.accepts(annotation.editor):
                        continue
                    if protect and not annotation.editor.is_agent:
                        continue
                    del held[annotation_id]
                    deleted += 1
            result += EditResult(annotations_deleted=deleted)
        return result

    def reassign(self, old_user: str, new_user: str) -> int:
        """Rename a person on every run and annotation.

        Each keeps its agent, ``proposed_by`` and legacy values, so this cannot turn an
        agent's label into a person's. The old name's Hub user ID, if it has one, moves to
        the new name.

        Args:
            old_user: The editor name to replace.
            new_user: The editor name to put in its place.

        Returns:
            The number of frames, labels and markers, whose editor changed.

        Raises:
            ValueError: If ``new_user`` is not a valid editor name, or the two names have
                different Hub user IDs. Nothing is changed then.
        """
        if old_user == new_user:
            return 0
        Editor(new_user)  # validates the name
        # not the ones left from names no longer used, which can be other people's by now
        editor_ids = self.editor_ids
        if new_user not in editor_ids:
            self._editor_ids.pop(new_user, None)
        user_id = editor_ids.get(old_user)
        if user_id is not None:
            if editor_ids.get(new_user, user_id) != user_id:
                raise ValueError(
                    f"{old_user!r} and {new_user!r} have different Hub user IDs, so they are "
                    "different people"
                )
            self._editor_ids[new_user] = user_id
            del self._editor_ids[old_user]
        mapping: dict[int, int] = {}
        for i, old in enumerate(list(self._editors)):
            if old.user == old_user:
                mapping[i] = self._editors.index(dataclasses.replace(old, user=new_user))
        changed = 0
        if mapping:
            # the last element maps NEVER_LABELED (-1) to itself
            table = np.arange(len(self._editors) + 1, dtype=np.int16)
            table[-1] = NEVER_LABELED
            for old_code, new_code in mapping.items():
                table[old_code] = new_code
            for track in self._tracks.values():
                _, index = track._arrays()
                new_index = table[index]
                n = int(np.count_nonzero(new_index != index))
                if n:
                    index[:] = new_index
                    track._touch()
                    changed += n
        for held in (self._annotations, self._past_end):
            for annotation_id, annotation in list(held.items()):
                if annotation.editor.user == old_user:
                    held[annotation_id] = dataclasses.replace(
                        annotation, editor=dataclasses.replace(annotation.editor, user=new_user)
                    )
        return changed

    # ---- mechanical transforms: attribution preserved -----------------------------

    def rename_behavior(self, old: str, new: str) -> None:
        """Rename a behavior on every identity, keeping every frame's editor.

        A document with labels only under the new name counts as already renamed.

        Args:
            old: The current name.
            new: The new name.

        Raises:
            KeyError: If the document has labels or markers under both names.
            ValueError: If the new name is empty or holds control characters.
        """
        if old == new:
            return
        if not is_valid_behavior_name(new):
            raise ValueError(f"invalid behavior name: {new!r}")
        named = {k.behavior for k, t in self._tracks.items() if not t.is_empty()}
        unconverted = [
            by_behavior
            for by_identity in self.unconverted_labels.values()
            for by_behavior in by_identity.values()
        ]
        named.update(*unconverted)
        if old not in named:
            self._tracks = {k: t for k, t in self._tracks.items() if k.behavior != old}
            return
        if new in named:
            raise KeyError(f"{self._video} has labels for both {old!r} and {new!r}")
        for by_behavior in unconverted:
            if old in by_behavior:
                by_behavior[new] = by_behavior.pop(old)
        tracks: dict[TrackKey, AttributedTrack] = {}
        for key, track in self._tracks.items():
            if key.behavior == new:
                continue
            if key.behavior == old:
                new_key = TrackKey(new, key.identity)
                tracks[new_key] = track._copy(self._editors, new_key)
            else:
                tracks[key] = track
        self._tracks = tracks

    def delete_behavior(self, behavior: str) -> LabelDocument:
        """Remove a behavior's tracks, and its ``unconverted_labels``.

        Args:
            behavior: The behavior.

        Returns:
            A document holding only what was removed, for archiving with the editors.
        """
        removed = LabelDocument(
            self._video,
            self._num_frames,
            exclusive=self.exclusive,
            pose=self.pose,
            editor_ids=self._editor_ids,
        )
        removed._editors = EditorTable(self._editors)
        kept: dict[TrackKey, AttributedTrack] = {}
        for key, track in self._tracks.items():
            if key.behavior == behavior:
                if not track.is_empty():
                    removed._tracks[key] = track._copy(removed._editors)
            else:
                kept[key] = track
        self._tracks = kept
        for section, by_identity in self.unconverted_labels.items():
            for identity, by_behavior in by_identity.items():
                if behavior in by_behavior:
                    removed_section = removed.unconverted_labels.setdefault(section, {})
                    removed_section[identity] = {behavior: by_behavior.pop(behavior)}
        return removed

    def extract_track(
        self, behavior: str, identity: int, *, to: TrackKey | None = None
    ) -> LabelDocument:
        """Return a document holding only one track, with its editors.

        Args:
            behavior: The track's behavior.
            identity: The track's identity.
            to: Put the track under this key in the new document, or None to keep its own.
        """
        extracted = LabelDocument(
            self._video,
            self._num_frames,
            exclusive=self.exclusive,
            pose=self.pose,
            editor_ids=self._editor_ids,
        )
        extracted._editors = EditorTable(self._editors)
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is not None and not track.is_empty():
            key = to or track.key
            extracted._tracks[key] = track._copy(extracted._editors, key)
        return extracted

    def remap_identities(
        self,
        remap_bout: Callable[[Bout], Sequence[tuple[int, int, int]]],
        remap_annotation: Callable[[TimelineAnnotation], Sequence[TimelineAnnotation]],
    ) -> list[RemapCollision]:
        """Move labels to new identities, for a pose update, keeping every frame's editor.

        Each bout becomes ``(start, end, new identity)`` pieces, so it can split where its
        best-matching identity changes. The pieces are applied to the runs inside the
        bout, which keep their editors, so who labeled a frame never affects which animal
        it goes to. Cleared spans are passed as bouts with the value NONE and matched the
        same way. A frame the callback leaves out is dropped.

        Where two pieces land on the same track and frames: a person's label is kept over
        an agent's, a label over a marker, and otherwise the later piece wins. In an
        exclusive document the same rule decides between two behaviors on one frame, the
        losing label is removed without a marker, and each frame keeps one marker, as after
        a merge.

        Each annotation becomes zero or more annotations, which keep its editor. When one
        is split into several, each part gets a new, unique id.

        An annotation of a format 1 file that ends past the last frame is passed with the
        frames the video has, and what it becomes keeps its end if it still reaches the last
        frame. One of which the video has no frame is dropped if it names an identity, since
        there is nothing to match that with, and kept otherwise. ``unconverted_labels`` are not
        remapped: their identities are not in the pose.

        If anything is raised, by a callback too, the document is unchanged.

        Args:
            remap_bout: Maps a bout to the pieces it becomes.
            remap_annotation: Maps an annotation to the annotations it becomes.

        Returns:
            Every collision between pieces, for the caller to report.

        Raises:
            ValueError: If a piece lies outside its bout or the video.
        """
        before = self._tracks, self._annotations, self._full_ends, self._past_end
        try:
            return self._remap_identities(remap_bout, remap_annotation)
        except BaseException:
            self._tracks, self._annotations, self._full_ends, self._past_end = before
            raise

    def _remap_identities(
        self,
        remap_bout: Callable[[Bout], Sequence[tuple[int, int, int]]],
        remap_annotation: Callable[[TimelineAnnotation], Sequence[TimelineAnnotation]],
    ) -> list[RemapCollision]:
        """Carry out :meth:`remap_identities`, replacing the tracks as it goes."""
        source_tracks = sorted(
            self._tracks.values(), key=lambda t: (t.key.behavior, t.key.identity)
        )
        self._tracks = {}
        human_table = self._editors.mask(lambda e: not e.is_agent)
        written: dict[TrackKey, npt.NDArray[np.bool_]] = {}
        collisions: list[RemapCollision] = []
        for source in source_tracks:
            src_values, src_index = source._arrays()
            for bout in source.bouts(include_cleared=True):
                for first, last, identity in remap_bout(bout):
                    # NumPy's small integers overflow where one is added to them
                    start, end = operator.index(first), operator.index(last)
                    if not bout.start <= start <= end <= bout.end:
                        raise ValueError(
                            f"remapped piece {start}-{end} lies outside bout {bout.start}-{bout.end}"
                        )
                    if not _is_int(identity) or identity < 0:
                        raise ValueError(f"invalid identity for a remapped piece: {identity!r}")
                    collisions += self._place_piece(
                        source.key.behavior,
                        int(identity),
                        start,
                        end,
                        src_values[start : end + 1],
                        src_index[start : end + 1],
                        human_table,
                        written,
                    )

        if self.exclusive:
            self._keep_one_marker()

        annotations: dict[str, TimelineAnnotation] = {}
        full_ends: dict[str, int] = {}
        for annotation in sorted(self._annotations.values(), key=_annotation_sort_key):
            parts = list(remap_annotation(annotation))
            for part in parts:
                part_id = part.id
                if len(parts) > 1 or part_id in annotations:
                    part_id = str(uuid.uuid4())
                part = dataclasses.replace(part, id=part_id, editor=annotation.editor)
                self._check_annotation(part)
                annotations[part_id] = part
                if annotation.id in self._full_ends and part.end == self._num_frames - 1:
                    full_ends[part_id] = self._full_ends[annotation.id]
        self._annotations = annotations
        self._full_ends = full_ends
        past_end: dict[str, TimelineAnnotation] = {}
        for annotation in self._past_end.values():
            if annotation.identity is None:
                past_end[annotation.id] = annotation
            else:
                logger.warning(
                    "%s: dropped annotation %r of identity %d, frames %d-%d: the video has none "
                    "of them, so the identity can't be matched",
                    self._video,
                    annotation.tag,
                    annotation.identity,
                    annotation.start,
                    annotation.end,
                )
        self._past_end = past_end
        return collisions

    def _place_piece(
        self,
        behavior: str,
        identity: int,
        start: int,
        end: int,
        values: npt.NDArray[np.int8],
        index: npt.NDArray[np.int16],
        human_table: npt.NDArray[np.bool_],
        written: dict[TrackKey, npt.NDArray[np.bool_]],
    ) -> list[RemapCollision]:
        """Copy one remapped piece onto its new track, resolving overlaps with earlier pieces."""
        key = TrackKey(behavior, identity)
        track = self._tracks.get(key) or self._new_track(behavior, identity)
        dst_values, dst_index = track._arrays()
        was_written = written.setdefault(key, np.zeros(self._num_frames, dtype=bool))
        sl = slice(start, end + 1)
        old_values = dst_values[sl]
        old_index = dst_index[sl]
        overlap = was_written[sl]
        take = np.ones(end - start + 1, dtype=bool)
        collisions: list[RemapCollision] = []
        if overlap.any():
            incoming_label = values != _NONE
            existing_label = old_values != _NONE
            incoming_human = human_table[index]
            existing_human = human_table[old_index]
            both_labels = overlap & incoming_label & existing_label
            # a label beats a marker
            take &= ~(overlap & existing_label & ~incoming_label)
            # a person's label or marker beats an agent's
            same_kind = overlap & (incoming_label == existing_label)
            take &= ~(same_kind & existing_human & ~incoming_human)
            if both_labels.any():
                identical = int(np.count_nonzero(both_labels & (old_values == values)))
                conflicting = int(np.count_nonzero(both_labels & (old_values != values)))
                collisions.append(
                    RemapCollision(behavior, identity, start, end, identical, conflicting)
                )
        if self.exclusive:
            incoming = take & (values == LabelValue.BEHAVIOR)
            for other_key, other in self._tracks.items():
                if other_key.identity != identity or other_key == key:
                    continue
                clash = incoming & (other._arrays()[0][sl] == LabelValue.BEHAVIOR)
                if frames := int(np.count_nonzero(clash)):
                    collisions.append(
                        RemapCollision(
                            behavior, identity, start, end, 0, frames, other_key.behavior
                        )
                    )
            take &= self._clear_rival_behaviors(
                key, start, end, values, index, take, human_table, written
            )
        dst_values[sl] = np.where(take, values, old_values)
        dst_index[sl] = np.where(take, index, old_index)
        was_written[sl] |= take
        track._touch()
        return collisions

    def _clear_rival_behaviors(
        self,
        key: TrackKey,
        start: int,
        end: int,
        values: npt.NDArray[np.int8],
        index: npt.NDArray[np.int16],
        take: npt.NDArray[np.bool_],
        human_table: npt.NDArray[np.bool_],
        written: dict[TrackKey, npt.NDArray[np.bool_]],
    ) -> npt.NDArray[np.bool_]:
        """Resolve a remapped BEHAVIOR piece against other behaviors of its identity.

        Returns:
            Which frames of the piece may still be written.
        """
        allowed = np.ones(end - start + 1, dtype=bool)
        incoming = take & (values == LabelValue.BEHAVIOR)
        if not incoming.any():
            return allowed
        sl = slice(start, end + 1)
        for other_key, other in self._tracks.items():
            if other_key.identity != key.identity or other_key == key:
                continue
            other_values, other_index = other._arrays()
            rival = incoming & (other_values[sl] == LabelValue.BEHAVIOR)
            if not rival.any():
                continue
            keep_other = rival & human_table[other_index[sl]] & ~human_table[index]
            allowed &= ~keep_other
            remove = rival & ~keep_other
            if remove.any():
                frames = np.flatnonzero(remove) + start
                other_values[frames] = _NONE
                other_index[frames] = NEVER_LABELED
                other._touch()
                written[other_key][frames] = False
        return allowed

    def _keep_one_marker(self) -> None:
        """Keep at most one marker per identity and frame, and none where a track is BEHAVIOR."""
        rank = self._editors.rank()
        for identity in sorted({key.identity for key in self._tracks}):
            tracks = sorted(
                (t for k, t in self._tracks.items() if k.identity == identity),
                key=lambda t: t.key.behavior,
            )
            if len(tracks) < 2:
                continue
            values = np.stack([t._arrays()[0] for t in tracks])
            index = np.stack([t._arrays()[1] for t in tracks])
            markers = (values == _NONE) & (index != NEVER_LABELED)
            if not markers.any():
                continue
            behavior = (values == LabelValue.BEHAVIOR).any(axis=0)
            count = len(tracks)
            score = rank[index] * count + np.arange(count)[:, None]
            score = np.where(markers, score, np.iinfo(np.int64).max)
            winner = np.argmin(score, axis=0)
            for i, track in enumerate(tracks):
                drop = markers[i] & (behavior | (winner != i))
                if drop.any():
                    track._arrays()[1][drop] = NEVER_LABELED
                    track._touch()

    def merge_from(self, other: LabelDocument, strategy: MergeStrategy) -> None:
        """Merge another document's labels into this one, for a project merge.

        A frame this document leaves unlabeled takes ``other``'s label and editor; a frame
        both label is resolved by the strategy. Where both have the same label, a person's
        counts over an agent's proposal, so that the label stays confirmed. Cleared runs in ``other`` are not copied:
        to a strategy they are unlabeled frames. In an exclusive document, a BEHAVIOR label
        from ``other`` is not copied where another behavior of the identity is BEHAVIOR,
        since no strategy prefers one behavior over another. NOT_BEHAVIOR labels, left from
        before the project was multi-class, clash with no other behavior. An annotation
        both hold, by :func:`~jabs.io.labels.model.same_annotation`, stays as it is here. Hub user IDs are merged by editor name; this
        document's wins.

        Args:
            other: The document to merge from, for the same video.
            strategy: How to resolve frames both documents labeled.

        Raises:
            ValueError: If the documents have different frame counts.
        """
        if other._num_frames != self._num_frames:
            raise ValueError(
                f"cannot merge labels for {other._num_frames} frames into {self._num_frames}"
            )
        strategy = MergeStrategy(strategy)
        # not the ones left from names no longer used, which can be other people's by now
        editor_ids = self.editor_ids
        for key in sorted(other._tracks, key=lambda k: (k.behavior, k.identity)):
            source = other._tracks[key]
            src_values, src_index = source._arrays()
            incoming = src_values != _NONE
            if not incoming.any():
                continue
            track = self._tracks.get(key) or self._new_track(key.behavior, key.identity)
            values, index = track._arrays()
            take = incoming & (values == _NONE)
            both = incoming & (values != _NONE)
            if strategy is MergeStrategy.BEHAVIOR_WINS:
                take |= (
                    both & (src_values == LabelValue.BEHAVIOR) & (values != LabelValue.BEHAVIOR)
                )
            elif strategy is MergeStrategy.NOT_BEHAVIOR_WINS:
                take |= (
                    both
                    & (src_values == LabelValue.NOT_BEHAVIOR)
                    & (values != LabelValue.NOT_BEHAVIOR)
                )
            by_agent = np.array([e.is_agent for e in self._editors], dtype=bool)
            other_by_agent = np.array([e.is_agent for e in other._editors], dtype=bool)
            same = np.flatnonzero(both & (src_values == values))
            take[same] |= by_agent[index[same]] & ~other_by_agent[src_index[same]]
            if self.exclusive:
                for rival_key, rival in self._tracks.items():
                    if rival_key.identity == key.identity and rival_key != key:
                        take &= ~(
                            (src_values == LabelValue.BEHAVIOR)
                            & (rival._arrays()[0] == LabelValue.BEHAVIOR)
                        )
            if not take.any():
                continue
            mapped = self._map_editors(other._editors, src_index)
            values[take] = src_values[take]
            index[take] = mapped[take]
            track._touch()
            if self.exclusive:
                for rival_key, rival in self._tracks.items():
                    if rival_key.identity == key.identity and rival_key != key:
                        rival_values, rival_index = rival._arrays()
                        # only markers: a NOT_BEHAVIOR label stays beside the copied one
                        markers = take & (rival_values == _NONE) & (rival_index != NEVER_LABELED)
                        if markers.any():
                            rival_index[markers] = NEVER_LABELED
                            rival._touch()
        mine = self._whole_annotations()
        for annotation in other._whole_annotations():
            if not any(same_annotation(annotation, own) for own in mine):
                self._load_annotation(annotation, whole=True)
        self._editor_ids = {**other.editor_ids, **editor_ids}

    # ---- timeline annotations -----------------------------------------------------

    def annotations(self, *, label_filter: LabelFilter | None = None) -> list[TimelineAnnotation]:
        """Return the timeline annotations in canonical order: by start, end and id.

        Args:
            label_filter: Only annotations whose editor the filter accepts.
        """
        return [
            _own_copy(a)
            for a in sorted(self._annotations.values(), key=_annotation_sort_key)
            if label_filter is None or label_filter.accepts(a.editor)
        ]

    def annotation(self, annotation_id: str) -> TimelineAnnotation | None:
        """Return an annotation by id, or None."""
        found = self._annotations.get(annotation_id)
        return None if found is None else _own_copy(found)

    @property
    def outside_annotations(self) -> list[TimelineAnnotation]:
        """Timeline annotations of a format 1 file that end past the last frame, in full.

        A format 1 project saves them back with these frames. :meth:`annotations` has them only
        up to the last frame, and without those of which no frame is left. Both are one
        annotation, so an edit of it, by id, changes both. One that is changed to end before
        the last frame is no longer outside. They are not part of the document's content.
        """
        last = self._num_frames - 1
        return [a for a in self._whole_annotations() if a.end > last]

    def _whole_annotations(self) -> list[TimelineAnnotation]:
        """Return every annotation with all its frames, also those past the last frame."""
        last = self._num_frames - 1
        whole = [
            dataclasses.replace(a, end=self._full_ends[a.id])
            if a.end == last and a.id in self._full_ends
            else _own_copy(a)
            for a in self._annotations.values()
        ]
        whole.extend(_own_copy(a) for a in self._past_end.values())
        return sorted(whole, key=_annotation_sort_key)

    def upsert_annotation(self, annotation: TimelineAnnotation, editor: Editor) -> None:
        """Add an annotation, or replace the one with its id, attributed to the editor.

        A person saving an agent's annotation unchanged confirms it.

        Args:
            annotation: The annotation. Its own ``editor`` is ignored.
            editor: Who is writing.

        Raises:
            AgentEditError: If an agent changes an annotation a person made.
            ValueError: If the annotation does not fit the video, or the editor is invalid.
        """
        self._check_writer(editor)
        existing = self._annotations.get(annotation.id) or self._past_end.get(annotation.id)
        if existing is not None and editor.is_agent and not existing.editor.is_agent:
            raise AgentEditError(
                f"an agent cannot change annotation {annotation.id}, which a person made"
            )
        stamp = editor
        if existing is not None and not editor.is_agent and existing.same_content(annotation):
            proposer = existing.editor.agent or existing.editor.proposed_by
            if proposer is not None:
                stamp = Editor(editor.user, proposed_by=proposer)
        annotation = dataclasses.replace(annotation, editor=stamp)
        self._check_annotation(annotation)
        self._annotations[annotation.id] = annotation
        self._past_end.pop(annotation.id, None)

    def delete_annotation(self, annotation_id: str, editor: Editor) -> bool:
        """Delete an annotation. Deleting one leaves no marker.

        Args:
            annotation_id: The annotation's id.
            editor: Who is deleting it.

        Returns:
            True if it was deleted, False if there was none.

        Raises:
            AgentEditError: If an agent deletes an annotation a person made.
        """
        self._check_writer(editor)
        held = self._annotations if annotation_id in self._annotations else self._past_end
        existing = held.get(annotation_id)
        if existing is None:
            return False
        if editor.is_agent and not existing.editor.is_agent:
            raise AgentEditError(
                f"an agent cannot delete annotation {annotation_id}, which a person made"
            )
        del held[annotation_id]
        return True

    def confirm_annotation(self, annotation_id: str, editor: Editor) -> None:
        """Re-stamp an annotation as a person's, naming the agent that proposed it, if any.

        Raises:
            KeyError: If there is no such annotation.
            ValueError: If the editor is an agent.
        """
        self._check_writer(editor)
        if editor.is_agent:
            raise ValueError("an agent cannot confirm annotations")
        existing = self._annotations[annotation_id]
        proposer = existing.editor.agent or existing.editor.proposed_by
        self._annotations[annotation_id] = dataclasses.replace(
            existing, editor=Editor(editor.user, proposed_by=proposer)
        )

    # ---- serialization ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return the Hub document form: a JSON object holding the same records."""
        # imported here: the codec imports this module
        from .codec import document_to_dict

        return document_to_dict(self)

    @classmethod
    def from_dict(cls, document: Mapping[str, Any], *, exclusive: bool = False) -> LabelDocument:
        """Read the Hub document form.

        Raises:
            LabelFormatError: If the document is invalid.
        """
        # imported here: the codec imports this module
        from .codec import document_from_dict

        return document_from_dict(document, exclusive=exclusive)

    def __repr__(self) -> str:
        """Return a short description for debugging."""
        return (
            f"LabelDocument({self._video!r}, {self._num_frames}, tracks={len(self.tracks())}, "
            f"annotations={len(self._annotations)}, version={self.version!r})"
        )

    # ---- loading, for the codecs --------------------------------------------------

    def _load_run(
        self, behavior: str, identity: int, start: int, end: int, value: LabelValue, editor: Editor
    ) -> None:
        """Put a run in place without any edit rules. The caller checks for overlaps."""
        track = self._tracks.get(TrackKey(behavior, identity)) or self._new_track(
            behavior, identity
        )
        track._write(slice(start, end + 1), value, self._editors.index(editor))

    def _load_annotation(self, annotation: TimelineAnnotation, *, whole: bool = False) -> None:
        """Put an annotation in place without any edit rules.

        Args:
            annotation: The annotation.
            whole: Accept one of a format 1 file that ends past the last frame.
        """
        if whole and annotation.start >= self._num_frames:
            self._past_end[annotation.id] = annotation
            return
        if whole and annotation.end >= self._num_frames:
            self._full_ends[annotation.id] = annotation.end
            annotation = dataclasses.replace(annotation, end=self._num_frames - 1)
        self._check_annotation(annotation)
        self._annotations[annotation.id] = annotation

    def _frames_taken(self, behavior: str, identity: int, start: int, end: int) -> bool:
        """Return whether any frame of a span already holds a run."""
        track = self._tracks.get(TrackKey(behavior, identity))
        if track is None:
            return False
        return bool(np.any(track._arrays()[1][start : end + 1] != NEVER_LABELED))

    # ---- internals ----------------------------------------------------------------

    def _new_track(self, behavior: str, identity: int) -> AttributedTrack:
        """Create an empty track."""
        key = TrackKey(behavior, identity)
        track = AttributedTrack(key, self._num_frames, self._editors)
        self._tracks[key] = track
        return track

    def _ensure_track(self, behavior: str, identity: int) -> AttributedTrack:
        """Return a track, creating an empty one if needed. For adapters over the document."""
        self._check_behavior(behavior)
        self._check_identity(identity)
        return self._tracks.get(TrackKey(behavior, identity)) or self._new_track(
            behavior, identity
        )

    def _select(self, behavior: str | None, identity: int | None) -> list[AttributedTrack]:
        """Return the matching tracks in canonical order."""
        return [
            self._tracks[key]
            for key in sorted(self._tracks, key=lambda k: (k.behavior, k.identity))
            if (behavior is None or key.behavior == behavior)
            and (identity is None or key.identity == identity)
        ]

    def _accepted(self, label_filter: LabelFilter | None) -> npt.NDArray[np.bool_] | None:
        """Return the filter evaluated over the editor table, or None for no filter."""
        if label_filter is None or label_filter.accepts_everything:
            return None
        return self._editors.mask(label_filter.accepts)

    def _filtered(
        self,
        track: AttributedTrack,
        accepted: npt.NDArray[np.bool_] | None,
        mask: npt.NDArray[np.bool_] | None,
    ) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]]:
        """Return a track's arrays with rejected and masked-out frames unlabeled."""
        values, index = track._arrays()
        if accepted is None and mask is None:
            return values, index
        keep = np.ones(self._num_frames, dtype=bool) if accepted is None else accepted[index]
        if accepted is not None:
            keep |= index == NEVER_LABELED
        if mask is not None:
            keep &= self._check_mask(mask)
        return (
            np.where(keep, values, _NONE).astype(np.int8, copy=False),
            np.where(keep, index, NEVER_LABELED).astype(np.int16, copy=False),
        )

    def _check_mask(self, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Return a mask as a bool array, checking its length."""
        mask = np.asarray(mask).astype(bool, copy=False)
        if mask.shape != (self._num_frames,):
            raise ValueError(
                f"mask has shape {mask.shape}; expected ({self._num_frames},), one per frame"
            )
        return mask

    def _human_frames(self, identity: int, sl: slice, behavior: str) -> npt.NDArray[np.bool_]:
        """Return which frames of a slice a person labeled for the behavior.

        In an exclusive document, a person's label on any behavior of the identity counts.
        """
        human_table = self._editors.mask(lambda e: not e.is_agent)
        length = sl.stop - sl.start
        result = np.zeros(length, dtype=bool)
        for key, track in self._tracks.items():
            if key.identity != identity or (not self.exclusive and key.behavior != behavior):
                continue
            values, index = track._arrays()
            result |= (values[sl] != _NONE) & human_table[index[sl]]
        return result

    def _set(
        self,
        behavior: str,
        identity: int,
        start: int,
        end: int,
        selected: npt.NDArray[np.bool_],
        value: LabelValue,
        editor: Editor,
        overwrite_human: bool,
    ) -> EditResult:
        """Label the selected frames of a span, following the attribution rules."""
        sl = slice(start, end + 1)
        track = self._tracks.get(TrackKey(behavior, identity)) or self._new_track(
            behavior, identity
        )
        values, index = track._arrays()
        old_values = values[sl].copy()
        old_index = index[sl].copy()
        skipped = 0
        if editor.is_agent and not overwrite_human:
            human = selected & self._human_frames(identity, sl, behavior)
            # frames where the person's label already agrees are not really skipped
            skipped = int(np.count_nonzero(human & (old_values != value)))
            selected = selected & ~human
        write = selected & (old_values != value) if editor.is_agent else selected
        if editor.is_agent:
            new_index = np.where(write, np.int16(self._editors.index(editor)), old_index)
        else:
            new_index = self._restamp(old_index, write, write & (old_values == value), editor)
        new_values = np.where(write, np.int8(value), old_values)
        changed = (new_values != old_values) | (new_index != old_index)
        if changed.any():
            values[sl] = new_values
            index[sl] = new_index
            track._touch()
        if self.exclusive and value is LabelValue.BEHAVIOR and write.any():
            changed |= self._clear_other_tracks(
                behavior, identity, start, write, markers_only=False
            )
        return EditResult(int(np.count_nonzero(changed)), skipped)

    def _restamp(
        self,
        old_index: npt.NDArray[np.int16],
        write: npt.NDArray[np.bool_],
        kept: npt.NDArray[np.bool_],
        editor: Editor,
    ) -> npt.NDArray[np.int16]:
        """Return editor indices with a person's stamp on the written frames.

        Frames in ``kept`` keep their value, so an agent's proposal there becomes the
        person's label with the agent in ``proposed_by``, and a confirmed proposal keeps it.
        """
        new_index = old_index.copy()
        new_index[write] = self._editors.index(Editor(editor.user))
        if kept.any():
            for code in np.unique(old_index[kept]):
                if code == NEVER_LABELED:
                    continue
                old = self._editors[int(code)]
                proposer = old.agent or old.proposed_by
                if proposer is not None:
                    new_index[kept & (old_index == code)] = self._editors.index(
                        Editor(editor.user, proposed_by=proposer)
                    )
        return new_index

    def _clear_frames(
        self, track: AttributedTrack, offset: int, targets: npt.NDArray[np.bool_], editor: Editor
    ) -> EditResult:
        """Replace the labels on the target frames with markers naming the editor."""
        if not targets.any():
            return EditResult()
        values, index = track._arrays()
        frames = np.flatnonzero(targets) + offset
        values[frames] = _NONE
        index[frames] = self._editors.index(editor.writer)
        track._touch()
        changed = len(frames)
        if self.exclusive:
            full = np.zeros(self._num_frames, dtype=bool)
            full[frames] = True
            self._clear_other_tracks(
                track.key.behavior, track.key.identity, 0, full, markers_only=True
            )
        return EditResult(frames_changed=changed)

    def _clear_other_tracks(
        self,
        behavior: str,
        identity: int,
        start: int,
        frames: npt.NDArray[np.bool_],
        *,
        markers_only: bool,
    ) -> npt.NDArray[np.bool_]:
        """Remove other behaviors' labels and markers of an identity, leaving no markers.

        Args:
            behavior: The behavior being written, whose track is left alone.
            identity: The identity.
            start: The frame ``frames[0]`` stands for.
            frames: Which frames to clear.
            markers_only: Remove only markers, not labels.

        Returns:
            Which of the frames changed on any other track.
        """
        changed = np.zeros(len(frames), dtype=bool)
        sl = slice(start, start + len(frames))
        for key, track in self._tracks.items():
            if key.identity != identity or key.behavior == behavior:
                continue
            values, index = track._arrays()
            present = index[sl] != NEVER_LABELED
            if markers_only:
                present &= values[sl] == _NONE
            hit = frames & present
            if hit.any():
                where = np.flatnonzero(hit) + start
                values[where] = _NONE
                index[where] = NEVER_LABELED
                track._touch()
                changed |= hit
        return changed

    def _holds(self, patch: LabelPatch) -> bool:
        """Return whether the frames a patch covers hold exactly what it holds."""
        behaviors = set(patch.behaviors) | {
            key.behavior
            for key, track in self._tracks.items()
            if key.identity == patch.identity
            and patch.covers(key.behavior)
            and any(np.any(track._arrays()[1][s : e + 1] != NEVER_LABELED) for s, e in patch.spans)
        }
        for behavior in behaviors:
            track = self._tracks.get(TrackKey(behavior, patch.identity))
            for i, (start, end) in enumerate(patch.spans):
                patch_values, patch_codes = self._patch_arrays(patch, behavior, i, add=False)
                if track is None:
                    values = np.full(end - start + 1, _NONE, dtype=np.int8)
                    index = np.full(end - start + 1, NEVER_LABELED, dtype=np.int16)
                else:
                    values, index = (a[start : end + 1] for a in track._arrays())
                if not (
                    np.array_equal(values, patch_values) and np.array_equal(index, patch_codes)
                ):
                    return False
        return True

    def _patch_arrays(
        self, patch: LabelPatch, behavior: str, span_index: int, *, add: bool = True
    ) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]]:
        """Return a patch's values and editor indices for one span, in this document's table.

        Args:
            patch: The patch.
            behavior: The behavior.
            span_index: The span.
            add: Add editors this document lacks. Without it, such frames get index -2,
                which matches nothing.
        """
        start, end = patch.spans[span_index]
        track = patch._tracks.get(behavior)
        if track is None:
            length = end - start + 1
            return (
                np.full(length, _NONE, dtype=np.int8),
                np.full(length, NEVER_LABELED, dtype=np.int16),
            )
        values, codes = track[span_index]
        mapped = np.full(codes.shape, NEVER_LABELED, dtype=np.int16)
        for code in np.unique(codes[codes != NEVER_LABELED]):
            editor = patch._editors[int(code)]
            found = self._editors.index(editor) if add else self._editors.find(editor)
            mapped[codes == code] = -2 if found is None else found
        return values.copy(), mapped

    def _map_editors(
        self, editors: EditorTable, index: npt.NDArray[np.int16]
    ) -> npt.NDArray[np.int16]:
        """Translate another table's editor indices into this document's table."""
        table = np.full(len(editors) + 1, NEVER_LABELED, dtype=np.int16)
        for i, editor in enumerate(editors):
            table[i] = self._editors.index(editor)
        return table[index]

    def _check_writer(self, editor: Editor) -> None:
        """Check that an editor can write: label-only fields are the document's to set."""
        if not isinstance(editor, Editor):
            raise TypeError(f"editor must be an Editor, not {type(editor).__name__}")
        if editor.proposed_by is not None or editor.legacy:
            raise ValueError(
                "write as Editor(user) or Editor(user, agent=...); proposed_by and legacy "
                "are set by the document"
            )

    def _check_behavior(self, behavior: str) -> None:
        """Check a behavior name."""
        if not is_valid_behavior_name(behavior):
            raise ValueError(f"invalid behavior name: {behavior!r}")

    def _check_identity(self, identity: int) -> None:
        """Check an identity index."""
        if not _is_int(identity) or identity < 0:
            raise ValueError(f"invalid identity: {identity!r}")

    def _check_range(self, identity: int, start: int, end: int) -> tuple[int, int]:
        """Check an identity and an inclusive frame range.

        Returns:
            The range as plain ints: NumPy's small ones overflow where one is added to them.
        """
        self._check_identity(identity)
        if not (_is_int(start) and _is_int(end)) or not 0 <= start <= end < self._num_frames:
            raise ValueError(
                f"frames {start}-{end} are not a valid range in a video of "
                f"{self._num_frames} frames"
            )
        return int(start), int(end)

    def _check_span(self, behavior: str, identity: int, start: int, end: int) -> tuple[int, int]:
        """Check a behavior, identity and frame range, and return the range as plain ints."""
        self._check_behavior(behavior)
        return self._check_range(identity, start, end)

    def _check_set_value(self, value: LabelValue) -> LabelValue:
        """Check a value for a SET."""
        try:
            value = LabelValue(value)
        except ValueError:
            raise ValueError(f"invalid label value: {value!r}") from None
        if value is LabelValue.NONE:
            raise ValueError("NONE is not a label; use clear() to remove labels")
        if self.exclusive and value is LabelValue.NOT_BEHAVIOR:
            raise ValueError(
                "not-behavior is not allowed in a multi-class project: label the "
                f"{MULTICLASS_NONE_BEHAVIOR!r} behavior instead"
            )
        return value

    def _check_edit(self, edit: LabelEdit, editor: Editor) -> None:
        """Check one edit of a batch without applying it."""
        if not isinstance(edit, LabelEdit):
            raise ValueError(f"not a LabelEdit: {edit!r}")
        self._check_span(edit.behavior, edit.identity, edit.start, edit.end)
        if edit.op is EditOp.SET:
            if edit.value is None:
                raise ValueError("a set edit needs a value")
            self._check_set_value(edit.value)
        elif edit.value is not None:
            raise ValueError(f"a {edit.op.value} edit takes no value")
        if edit.op is EditOp.CONFIRM and editor.is_agent:
            raise ValueError("an agent cannot confirm labels")

    def _check_annotation(self, annotation: TimelineAnnotation) -> None:
        """Check that an annotation fits the video."""
        if annotation.end >= self._num_frames:
            raise ValueError(
                f"annotation {annotation.id} frames {annotation.start}-{annotation.end} are "
                f"outside a video of {self._num_frames} frames"
            )


def _own_copy(annotation: TimelineAnnotation) -> TimelineAnnotation:
    """Return an annotation whose ``extras``, the one part that can be changed, are its own."""
    return annotation if annotation.extras is None else dataclasses.replace(annotation)


def _annotation_sort_key(annotation: TimelineAnnotation) -> tuple[int, int, str]:
    """Return the canonical sort key of an annotation."""
    return (annotation.start, annotation.end, annotation.id)


def _true_spans(flags: npt.NDArray[np.bool_]) -> tuple[list[int], list[int]]:
    """Return the inclusive start and end of every run of True values."""
    if not flags.any():
        return [], []
    padded = np.concatenate(([False], flags, [False])).astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1) - 1
    return starts.tolist(), ends.tolist()


def _is_int(value: object) -> bool:
    """Return True for an int that is not a bool."""
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)
