"""Frame-level three-way merge of label documents.

The merge works frame by frame over (value, editor) pairs, so it resolves what a line-based
git merge cannot: edits to neighboring bouts of one track, and runs added at the boundary
between two behaviors' blocks of lines. The local store's compare-and-swap, the git merge
driver and Hub conflict handling all use it.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .document import LabelDocument, _true_spans
from .model import LabelRun, LabelValue, TimelineAnnotation, TrackKey
from .track import NEVER_LABELED, EditorTable

logger = logging.getLogger(__name__)

_NONE = np.int8(LabelValue.NONE)


@dataclass(frozen=True, slots=True)
class MergeConflict:
    """Frames that both sides changed differently, and how the merge resolved them.

    For a conflict within one track, ``ours`` and ``theirs`` are each side's run over
    the frames (None where that side has never labeled them), and ``track`` holds what
    the merge chose. For a clash between two behaviors of one identity in a multi-class
    project, ``track`` and ``ours`` are the label that was kept, and ``other_track`` and
    ``theirs`` the label that was removed.

    Attributes:
        track: The track.
        start: The first frame, inclusive.
        end: The last frame, inclusive.
        ours: Our side's run over the frames, or None.
        theirs: Their side's run over the frames, or None.
        other_track: For a clash between behaviors, the track whose label was removed.
    """

    track: TrackKey
    start: int
    end: int
    ours: LabelRun | None
    theirs: LabelRun | None
    other_track: TrackKey | None = None

    def describe(self) -> str:
        """Describe the conflict in one line."""
        where = (
            f"{self.track.behavior!r} identity {self.track.identity} frames "
            f"{self.start}-{self.end}"
        )
        if self.other_track is not None:
            return f"{where}: also labeled {self.other_track.behavior!r}; kept {self.track.behavior!r}"
        return f"{where}: ours {_describe_run(self.ours)}, theirs {_describe_run(self.theirs)}"


@dataclass(frozen=True, slots=True)
class AnnotationMergeConflict:
    """A timeline annotation both sides changed, or one changed and the other deleted.

    Attributes:
        annotation_id: The annotation's id.
        base: The annotation in the base, or None.
        ours: Our side's annotation, or None if we deleted it.
        theirs: Their side's annotation, or None if they deleted it.
    """

    annotation_id: str
    base: TimelineAnnotation | None
    ours: TimelineAnnotation | None
    theirs: TimelineAnnotation | None

    def describe(self) -> str:
        """Describe the conflict in one line."""
        if self.ours is None:
            return f"annotation {self.annotation_id}: deleted on our side, changed on theirs; kept"
        if self.theirs is None:
            return f"annotation {self.annotation_id}: deleted on their side, changed on ours; kept"
        return f"annotation {self.annotation_id}: changed on both sides; kept ours"


@dataclass(frozen=True, slots=True)
class PoseMergeConflict:
    """The two sides may number the animals differently, so nothing was merged.

    Attributes:
        ours: Our side's pose hash, or None if its header has none.
        theirs: Their side's pose hash, or None.
        ours_frames: Our side's frame count.
        theirs_frames: Their side's frame count.
    """

    ours: str | None
    theirs: str | None
    ours_frames: int
    theirs_frames: int

    def describe(self) -> str:
        """Describe the conflict in one line."""
        if self.ours_frames != self.theirs_frames:
            return (
                f"the two sides have different frame counts ({self.ours_frames} and "
                f"{self.theirs_frames}); nothing was merged"
            )
        return (
            f"the two sides were labeled against different poses ({self.ours or 'none'} and "
            f"{self.theirs or 'none'}); nothing was merged"
        )


@dataclass(frozen=True, slots=True)
class EditorMergeConflict:
    """The two sides give one editor name different JABS Hub user IDs.

    The merged document keeps ours.

    Attributes:
        name: The editor name.
        ours: Our side's user ID for the name.
        theirs: Their side's user ID for the name.
    """

    name: str
    ours: str
    theirs: str

    def describe(self) -> str:
        """Describe the conflict in one line."""
        return (
            f"editor {self.name!r} has the Hub user ID {self.ours} on our side and "
            f"{self.theirs} on theirs; kept ours"
        )


Conflict = MergeConflict | AnnotationMergeConflict | PoseMergeConflict | EditorMergeConflict
"""Any conflict a merge can report."""


@dataclass(frozen=True, slots=True)
class MergeResult:
    """The merged document, and every conflict the merge resolved.

    Attributes:
        document: The merged document, with conflicts resolved as :func:`merge3` describes.
        conflicts: The conflicts.
    """

    document: LabelDocument
    conflicts: list[Conflict]

    @property
    def pose_conflict(self) -> PoseMergeConflict | None:
        """The pose conflict that stopped the merge, if there was one."""
        return next((c for c in self.conflicts if isinstance(c, PoseMergeConflict)), None)


def merge3(
    base: LabelDocument | None,
    ours: LabelDocument,
    theirs: LabelDocument,
    *,
    assume_same_pose: bool = False,
) -> MergeResult:
    """Merge two documents that started from a common base.

    Labels are merged per frame over (value, editor) pairs: if ours equals base, take
    theirs; if theirs equals base, take ours; if ours equals theirs, take it; otherwise
    record a conflict. If a person set or cleared the frame on one side and an agent on the
    other, the person's is kept, and otherwise ours. Legacy labels count as a person's. A
    cleared frame is a value of its own here, distinct from one never labeled, so clearing
    against changing is a conflict, as is clearing against a label when base is None. Both
    sides clearing a frame is not a conflict: a person's marker is kept over an agent's,
    and otherwise the one whose (user, agent) sorts first.

    If either side is exclusive, an agent that labels a frame as one behavior also removes
    the identity's other labels there, so a person's label or marker on another track is kept
    over that removal. A frame that then is BEHAVIOR on two tracks of one identity is a
    conflict between the tracks. A person's label is kept over an agent's,
    then ours over theirs, then the behavior that sorts first. The other label is removed
    without a marker. Then each frame keeps at most one marker per identity: none where any
    track is BEHAVIOR, and otherwise a person's over an agent's, then the one whose (user,
    agent, behavior) sorts first.

    Annotations are merged by id: added on one side, kept; deleted on one side and
    unchanged on the other, deleted; changed on one side, that change; changed differently
    on both sides, a conflict resolved to ours; changed on one side and deleted on the
    other, a conflict that keeps the changed annotation.

    The header's ``editors`` maps are joined, then cut down to the names the merged
    document uses. A name the two sides give different Hub user IDs is an
    :class:`EditorMergeConflict`, resolved to ours.

    If one side is the same as base, the other is the result, whatever their poses.
    Otherwise, if the sides name different poses, only one names a pose, or their frame
    counts differ, nothing is merged: the result is ours, with one
    :class:`PoseMergeConflict`, and the caller decides which side to keep. Two documents
    without a pose hash are merged. If both sides moved to a pose other than base's, they are
    merged as if base were None. The result is exclusive if either side is. Its pose hash is
    ours, or theirs if ours has none, also when assume_same_pose merges two different hashes.

    Args:
        base: The common base, or None for an empty document, so two first saves of a
            video merge as two sets of additions.
        ours: Our side, which wins conflicts that nothing else decides.
        theirs: Their side.
        assume_same_pose: Merge in spite of different pose hashes, for a user who has
            confirmed the pose. Different frame counts are still refused.

    Returns:
        The merged document and the conflicts.

    Raises:
        ValueError: If ours and theirs are labels of different videos.
    """
    if ours.video != theirs.video:
        raise ValueError(f"cannot merge labels of {theirs.video} into labels of {ours.video}")
    ours_unchanged = ours.is_empty() if base is None else ours.content_equals(base)
    theirs_unchanged = theirs.is_empty() if base is None else theirs.content_equals(base)
    exclusive = ours.exclusive or theirs.exclusive
    if ours_unchanged:
        return MergeResult(_with_mode(theirs, exclusive), [])
    if theirs_unchanged:
        return MergeResult(_with_mode(ours, exclusive), [])
    if ours.num_frames != theirs.num_frames or (not assume_same_pose and ours.pose != theirs.pose):
        conflict = PoseMergeConflict(ours.pose, theirs.pose, ours.num_frames, theirs.num_frames)
        logger.info("Not merging labels for %s: %s", ours.video, conflict.describe())
        return MergeResult(_with_mode(ours, exclusive), [conflict])
    if base is not None and _has_another_pose(base, ours, theirs):
        base = None

    result = LabelDocument(
        ours.video,
        ours.num_frames,
        exclusive=exclusive,
        pose=ours.pose if ours.pose is not None else theirs.pose,
        migrated_from=ours.migrated_from
        if ours.migrated_from is not None
        else theirs.migrated_from,
    )
    conflicts: list[Conflict] = []
    _merge_tracks(base, ours, theirs, result, conflicts)
    if exclusive:
        _resolve_behavior_clashes(ours, result, conflicts)
        _keep_one_marker(result)
    conflicts.extend(_merge_annotations(base, ours, theirs, result))
    conflicts.extend(_merge_editor_ids(ours, theirs, result))
    result.outside_annotations = list(ours.outside_annotations)
    result.unconverted_labels = copy.deepcopy(ours.unconverted_labels)
    return MergeResult(result, conflicts)


def _has_another_pose(base: LabelDocument, ours: LabelDocument, theirs: LabelDocument) -> bool:
    """Return whether both sides moved to a pose the base was not made with.

    Identity 0 may be a different animal in the base then, so its frames say nothing about
    what either side changed.
    """
    if base.num_frames != ours.num_frames:
        return True
    poses = {ours.pose, theirs.pose} - {None}
    return base.pose is not None and bool(poses) and base.pose not in poses


def _merge_editor_ids(
    ours: LabelDocument, theirs: LabelDocument, result: LabelDocument
) -> list[EditorMergeConflict]:
    """Join the two sides' Hub user IDs into ``result``, keeping ours where they disagree.

    Only names the merged document uses are reported, since the others are not written.
    """
    ours_ids = ours.editor_ids
    theirs_ids = theirs.editor_ids
    for name, user_id in ours_ids.items():
        result.set_editor_id(name, user_id)
    for name, user_id in theirs_ids.items():
        if name not in ours_ids:
            result.set_editor_id(name, user_id)
    used = result.editor_ids
    return [
        EditorMergeConflict(name, ours_ids[name], user_id)
        for name, user_id in sorted(theirs_ids.items())
        if name in used and name in ours_ids and ours_ids[name] != user_id
    ]


def _with_mode(document: LabelDocument, exclusive: bool) -> LabelDocument:
    """Return a copy of a document's content with the merged exclusive setting."""
    merged = document.snapshot()
    merged.exclusive = exclusive
    return merged


def _editor_map(source: EditorTable, target: EditorTable) -> npt.NDArray[np.int16]:
    """Map one table's indices into another's; the last element maps NEVER_LABELED."""
    table = np.full(len(source) + 1, NEVER_LABELED, dtype=np.int16)
    for i, editor in enumerate(source):
        table[i] = target.index(editor)
    return table


def _arrays(
    document: LabelDocument | None, key: TrackKey, mapping: npt.NDArray[np.int16] | None, n: int
) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]]:
    """Return a track's values and editor indices in the result's table, empty if absent."""
    track = None if document is None else document._tracks.get(key)
    if track is None or mapping is None:
        return np.full(n, _NONE, dtype=np.int8), np.full(n, NEVER_LABELED, dtype=np.int16)
    values, index = track._arrays()
    return values, mapping[index]


def _merge_tracks(
    base: LabelDocument | None,
    ours: LabelDocument,
    theirs: LabelDocument,
    result: LabelDocument,
    conflicts: list[Conflict],
) -> None:
    """Merge every track frame by frame into ``result``."""
    table = result.editor_table
    base_map = None if base is None else _editor_map(base.editor_table, table)
    ours_map = _editor_map(ours.editor_table, table)
    theirs_map = _editor_map(theirs.editor_table, table)
    n = result.num_frames
    keys: set[TrackKey] = set(ours._tracks) | set(theirs._tracks)
    if base is not None:
        keys |= set(base._tracks)
    moved_by_agent = _agent_behavior_frames(ours) if result.exclusive else {}
    for key in sorted(keys, key=lambda k: (k.behavior, k.identity)):
        bv, bi = _arrays(base, key, base_map, n)
        ov, oi = _arrays(ours, key, ours_map, n)
        tv, ti = _arrays(theirs, key, theirs_map, n)
        ours_is_base = (ov == bv) & (oi == bi)
        theirs_is_base = (tv == bv) & (ti == bi)
        same = (ov == tv) & (oi == ti)
        take_theirs = ours_is_base.copy()
        conflict = ~ours_is_base & ~theirs_is_base & ~same
        if conflict.any():
            agent = table.mask(lambda e: e.is_agent)
            person = table.mask(lambda e: not e.is_agent)
            both_cleared = conflict & (ov == _NONE) & (oi >= 0) & (tv == _NONE) & (ti >= 0)
            if both_cleared.any():
                rank = _editor_rank(table)
                take_theirs |= both_cleared & (rank[ti] < rank[oi])
            genuine = conflict & ~both_cleared
            ours_by_agent = agent[oi]
            if key.identity in moved_by_agent:
                # our agent removed the label by labeling another behavior, which leaves no marker
                ours_by_agent |= (oi == NEVER_LABELED) & moved_by_agent[key.identity]
            take_theirs |= genuine & person[ti] & ours_by_agent
            if genuine.any():
                conflicts.extend(_conflicts(key, genuine, ov, oi, tv, ti, table))
        values = np.where(take_theirs, tv, ov).astype(np.int8)
        index = np.where(take_theirs, ti, oi).astype(np.int16)
        if np.any(index != NEVER_LABELED):
            track = result._new_track(key.behavior, key.identity)
            track._write(slice(None), values, index)


def _agent_behavior_frames(document: LabelDocument) -> dict[int, npt.NDArray[np.bool_]]:
    """Return, for each identity, the frames an agent labeled as any behavior."""
    agent = document.editor_table.mask(lambda e: e.is_agent)
    frames: dict[int, npt.NDArray[np.bool_]] = {}
    for key, track in document._tracks.items():
        values, index = track._arrays()
        labeled = (values == LabelValue.BEHAVIOR) & agent[index]
        if key.identity in frames:
            labeled |= frames[key.identity]
        frames[key.identity] = labeled
    return frames


def _editor_rank(table: EditorTable) -> npt.NDArray[np.int64]:
    """Rank a table's editors: people before agents, then by (user, agent)."""
    order = sorted(range(len(table)), key=lambda i: (table[i].is_agent, table[i].sort_key()))
    rank = np.full(len(table) + 1, len(table) + 1, dtype=np.int64)
    for position, i in enumerate(order):
        rank[i] = position
    return rank


def _conflicts(
    key: TrackKey,
    frames: npt.NDArray[np.bool_],
    ov: npt.NDArray[np.int8],
    oi: npt.NDArray[np.int16],
    tv: npt.NDArray[np.int8],
    ti: npt.NDArray[np.int16],
    table: EditorTable,
) -> list[MergeConflict]:
    """Group conflicting frames into spans where both sides hold one state each."""
    found: list[MergeConflict] = []
    starts, ends = _true_spans(frames)
    for span_start, span_end in zip(starts, ends, strict=True):
        sl = slice(span_start, span_end + 1)
        change = np.zeros(span_end - span_start, dtype=bool)
        for array in (ov, oi, tv, ti):
            part = array[sl]
            change |= part[1:] != part[:-1]
        bounds = np.concatenate(([0], np.flatnonzero(change) + 1, [span_end - span_start + 1]))
        for lo, hi in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            start, end = span_start + lo, span_start + hi - 1
            found.append(
                MergeConflict(
                    key,
                    start,
                    end,
                    _run(key, start, end, int(ov[start]), int(oi[start]), table),
                    _run(key, start, end, int(tv[start]), int(ti[start]), table),
                )
            )
    return found


def _run(
    key: TrackKey, start: int, end: int, value: int, index: int, table: EditorTable
) -> LabelRun | None:
    """Return one side's state over a span as a run, or None if never labeled."""
    if index == NEVER_LABELED:
        return None
    return LabelRun(key.behavior, key.identity, start, end, LabelValue(value), table[index])


def _describe_run(run: LabelRun | None) -> str:
    """Describe a run's value and editor in a few words."""
    if run is None:
        return "unlabeled"
    value = {
        LabelValue.BEHAVIOR: "behavior",
        LabelValue.NOT_BEHAVIOR: "not behavior",
        LabelValue.NONE: "cleared",
    }[run.value]
    return f"{value} by {run.editor.describe()}"


def _resolve_behavior_clashes(
    ours: LabelDocument,
    result: LabelDocument,
    conflicts: list[Conflict],
) -> None:
    """Keep one behavior per identity and frame, recording each clash as a conflict."""
    table = result.editor_table
    agent = table.mask(lambda e: e.is_agent)
    ours_map = _editor_map(ours.editor_table, table)
    for identity in sorted({key.identity for key in result._tracks}):
        keys = sorted(
            (k for k in result._tracks if k.identity == identity), key=lambda k: k.behavior
        )
        if len(keys) < 2:
            continue
        values = np.stack([result._tracks[k]._arrays()[0] for k in keys])
        index = np.stack([result._tracks[k]._arrays()[1] for k in keys])
        behavior = values == LabelValue.BEHAVIOR
        clash = behavior.sum(axis=0) > 1
        if not clash.any():
            continue
        count = len(keys)
        ours_arrays = [_arrays(ours, k, ours_map, result.num_frames) for k in keys]
        from_ours = np.stack(
            [
                (values[i] == ours_values) & (index[i] == ours_index)
                for i, (ours_values, ours_index) in enumerate(ours_arrays)
            ]
        )
        score = (
            agent[index].astype(np.int64) * (2 * count)
            + (~from_ours).astype(np.int64) * count
            + np.arange(count)[:, None]
        )
        score = np.where(behavior, score, np.iinfo(np.int64).max)
        winner = np.argmin(score, axis=0)
        for i, key in enumerate(keys):
            lost = clash & behavior[i] & (winner != i)
            if not lost.any():
                continue
            starts, ends = _true_spans(lost)
            for start, end in zip(starts, ends, strict=True):
                span = np.arange(start, end + 1)
                # one kept track, and one editor on each side
                for lo, hi in _constant_spans(
                    winner[span], index[winner[span], span], index[i, span]
                ):
                    s, e = start + lo, start + hi
                    kept = keys[int(winner[s])]
                    conflicts.append(
                        MergeConflict(
                            kept,
                            s,
                            e,
                            _run(kept, s, e, LabelValue.BEHAVIOR, int(index[winner[s], s]), table),
                            _run(key, s, e, LabelValue.BEHAVIOR, int(index[i, s]), table),
                            other_track=key,
                        )
                    )
            track = result._tracks[key]
            track_values, track_index = track._arrays()
            track_values[lost] = _NONE
            track_index[lost] = NEVER_LABELED
            track._touch()


def _constant_spans(*arrays: npt.NDArray[np.integer]) -> list[tuple[int, int]]:
    """Return inclusive (start, end) offsets of the spans where every array is constant."""
    n = len(arrays[0])
    if n == 0:
        return []
    changes = [array[1:] != array[:-1] for array in arrays]
    change = np.flatnonzero(np.logical_or.reduce(changes)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change - 1, [n - 1]))
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _keep_one_marker(result: LabelDocument) -> None:
    """Keep at most one marker per identity and frame, and none where a track is BEHAVIOR."""
    table = result.editor_table
    rank = _editor_rank(table)
    for identity in sorted({key.identity for key in result._tracks}):
        keys = sorted(
            (k for k in result._tracks if k.identity == identity), key=lambda k: k.behavior
        )
        if len(keys) < 2:
            continue
        values = np.stack([result._tracks[k]._arrays()[0] for k in keys])
        index = np.stack([result._tracks[k]._arrays()[1] for k in keys])
        markers = (values == _NONE) & (index != NEVER_LABELED)
        if not markers.any():
            continue
        behavior = (values == LabelValue.BEHAVIOR).any(axis=0)
        count = len(keys)
        score = rank[index] * count + np.arange(count)[:, None]
        score = np.where(markers, score, np.iinfo(np.int64).max)
        winner = np.argmin(score, axis=0)
        for i, key in enumerate(keys):
            drop = markers[i] & (behavior | (winner != i))
            if drop.any():
                track = result._tracks[key]
                track._arrays()[1][drop] = NEVER_LABELED
                track._touch()


def _merge_annotations(
    base: LabelDocument | None, ours: LabelDocument, theirs: LabelDocument, result: LabelDocument
) -> list[AnnotationMergeConflict]:
    """Merge timeline annotations by id into ``result``."""
    conflicts: list[AnnotationMergeConflict] = []
    base_annotations = {} if base is None else base._annotations
    ids = set(ours._annotations) | set(theirs._annotations) | set(base_annotations)
    for annotation_id in sorted(ids):
        b = base_annotations.get(annotation_id)
        o = ours._annotations.get(annotation_id)
        t = theirs._annotations.get(annotation_id)
        if o == t:
            chosen = o
        elif o == b:
            chosen = t
        elif t == b:
            chosen = o
        else:
            conflicts.append(AnnotationMergeConflict(annotation_id, b, o, t))
            chosen = o if o is not None else t
        if chosen is not None:
            result._load_annotation(chosen)
    return conflicts


__all__ = [
    "AnnotationMergeConflict",
    "MergeConflict",
    "MergeResult",
    "PoseMergeConflict",
    "merge3",
]
