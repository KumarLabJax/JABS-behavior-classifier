"""BALE's per-session review state for bouts: its updates, and the in-memory undo snapshots of it.

The review state is five sets of bout ids (reviewed, examined only, pinned to the Needs
Review queue, deleted and unlabeled) plus a note per bout. Reviewed bouts are also
recorded in the project's :class:`~jabs.bale.examined_store.ExaminedBoutStore`, which
seeds the review state when an analysis run finishes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .bout_ops import relabel_record
from .relabel_guard import split_gap_frames

if TYPE_CHECKING:
    from .examined_store import ExaminedBoutStore
    from .models import BoutRecord, ConfusionAndOutlierResult
    from .relabel_guard import BatchEditAction, EditAction

logger = logging.getLogger(__name__)

# Most steps kept in the in-memory undo history, matching the label undo stack's depth.
UNDO_HISTORY_DEPTH = 200


@dataclass(frozen=True)
class ReviewState:
    """The per-session review state for bouts, as references to the caller's own collections.

    The functions in this module change these collections in place.

    Attributes:
        reviewed_ids: Bouts reviewed this session, or recorded as examined.
        examined_only_ids: Bouts only marked examined, with no label decision.
        pinned_ids: Reviewed bouts kept in the Needs Review queue until it is refreshed.
        deleted_ids: Bouts whose label was removed.
        unlabeled_ids: Bouts cleared to No Label.
        notes: The note shown for each bout id.
    """

    reviewed_ids: set[int]
    examined_only_ids: set[int]
    pinned_ids: set[int]
    deleted_ids: set[int]
    unlabeled_ids: set[int]
    notes: dict[int, str]


def ensure_origin_snapshot(rec: BoutRecord) -> None:
    """Fill a bout's empty origin fields from its current identity, so clearing restores it.

    Args:
        rec: The bout, changed in place.
    """
    if rec.origin_source is None:
        rec.origin_source = rec.source
    if not rec.origin_class_name:
        rec.origin_class_name = rec.class_name
    if not rec.origin_behavior:
        rec.origin_behavior = rec.behavior
    if rec.origin_is_positive is None:
        rec.origin_is_positive = rec.is_positive


def rebuild_review_state(
    records: list[BoutRecord],
    store: ExaminedBoutStore,
    state: ReviewState,
) -> None:
    """Reset the review state to what the examined store records for ``records``.

    Every bout with a stored entry is reviewed and gets the stored note. An entry
    with action ``examined`` also marks the bout examined only; ``no_label`` on a
    predicted bout marks it unlabeled. Each bout's origin fields are filled first.

    Args:
        records: The report's bouts.
        store: The loaded examined store.
        state: The review state, cleared and refilled in place.
    """
    state.reviewed_ids.clear()
    state.examined_only_ids.clear()
    state.pinned_ids.clear()
    state.deleted_ids.clear()
    state.unlabeled_ids.clear()
    state.notes.clear()
    for r in records:
        ensure_origin_snapshot(r)
        persisted = store.find_match(r)
        if persisted is not None:
            state.reviewed_ids.add(r.bout_id)
            act_kind = str(persisted.get("action") or "examined")
            note_txt = str(persisted.get("note") or "✓ Examined")
            state.notes[r.bout_id] = note_txt
            if act_kind == "examined":
                state.examined_only_ids.add(r.bout_id)
            elif act_kind == "no_label" and r.source == "predicted":
                state.unlabeled_ids.add(r.bout_id)


def snapshot_bout_review(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    state: ReviewState,
    *,
    examined_entry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return what undo needs to put one bout back as it is now.

    Args:
        rec: The bout.
        b_idx: The bout's index into the report's records and diagnostics.
        diag: The report's diagnostics, for the suggested trim and split.
        state: The review state.
        examined_entry: The bout's examined store entry, or None.

    Returns:
        A dict with ``b_idx``, ``rec_before`` (a copy of the bout), ``was_reviewed``,
        ``was_examined_only``, ``was_pinned``, ``was_deleted``, ``was_unlabeled``,
        ``prev_note``, ``prev_examined_entry``, ``prev_trim`` and ``prev_split``.
    """
    return {
        "b_idx": b_idx,
        "rec_before": replace(rec),
        "was_reviewed": rec.bout_id in state.reviewed_ids,
        "was_examined_only": rec.bout_id in state.examined_only_ids,
        "was_pinned": rec.bout_id in state.pinned_ids,
        "was_deleted": rec.bout_id in state.deleted_ids,
        "was_unlabeled": rec.bout_id in state.unlabeled_ids,
        "prev_note": state.notes.get(rec.bout_id),
        "prev_examined_entry": examined_entry,
        "prev_trim": diag.suggested_trim_bounds[b_idx],
        "prev_split": diag.suggested_split_frame[b_idx],
    }


def restore_bout_review(
    snap: dict[str, Any],
    records: list[BoutRecord],
    diag: ConfusionAndOutlierResult,
    state: ReviewState,
    store: ExaminedBoutStore,
) -> BoutRecord:
    """Put one bout back as :func:`snapshot_bout_review` recorded it.

    Restores the bout, its suggested trim and split, its review state and note, and
    its examined store entry. The store is changed in memory only; the caller saves it.

    Args:
        snap: The snapshot.
        records: The report's bouts, changed in place.
        diag: The report's diagnostics, changed in place.
        state: The review state, changed in place.
        store: The examined store, changed in memory.

    Returns:
        The restored bout.
    """
    b_idx = int(snap["b_idx"])
    rec_before: BoutRecord = snap["rec_before"]
    records[b_idx] = rec_before
    diag.suggested_trim_bounds[b_idx] = snap.get("prev_trim")
    diag.suggested_split_frame[b_idx] = snap.get("prev_split")

    if snap["was_reviewed"]:
        state.reviewed_ids.add(rec_before.bout_id)
    else:
        state.reviewed_ids.discard(rec_before.bout_id)
    if snap.get("was_examined_only", False):
        state.examined_only_ids.add(rec_before.bout_id)
    else:
        state.examined_only_ids.discard(rec_before.bout_id)
    if snap.get("was_pinned", False):
        state.pinned_ids.add(rec_before.bout_id)
    else:
        state.pinned_ids.discard(rec_before.bout_id)
    if snap["was_deleted"]:
        state.deleted_ids.add(rec_before.bout_id)
    else:
        state.deleted_ids.discard(rec_before.bout_id)
    if snap.get("was_unlabeled", False):
        state.unlabeled_ids.add(rec_before.bout_id)
    else:
        state.unlabeled_ids.discard(rec_before.bout_id)
    if snap["prev_note"] is not None:
        state.notes[rec_before.bout_id] = snap["prev_note"]
    else:
        state.notes.pop(rec_before.bout_id, None)

    store.unmark(rec_before, persist=False)
    prev_ex_ent = snap.get("prev_examined_entry")
    if isinstance(prev_ex_ent, dict):
        store.restore_entry(prev_ex_ent, persist=False)
    return rec_before


def push_undo_entry(history: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    """Append an undo step, dropping the oldest beyond :data:`UNDO_HISTORY_DEPTH`.

    Args:
        history: The undo history, oldest first, changed in place.
        entry: The undo step.
    """
    history.append(entry)
    if len(history) > UNDO_HISTORY_DEPTH:
        del history[:-UNDO_HISTORY_DEPTH]


def mark_bout_kept(rec: BoutRecord, state: ReviewState) -> str:
    """Record that a bout's label was kept as it is.

    Args:
        rec: The bout.
        state: The review state, changed in place.

    Returns:
        The note saved for the bout.
    """
    state.unlabeled_ids.discard(rec.bout_id)
    state.examined_only_ids.discard(rec.bout_id)
    state.reviewed_ids.add(rec.bout_id)
    state.pinned_ids.add(rec.bout_id)
    note = f"✓ Kept {rec.class_name}"
    state.notes[rec.bout_id] = note
    return note


def mark_bout_unlabeled(rec: BoutRecord, state: ReviewState) -> str:
    """Record that a bout was deliberately left with no label.

    Args:
        rec: The bout.
        state: The review state, changed in place.

    Returns:
        The note saved for the bout.
    """
    state.unlabeled_ids.add(rec.bout_id)
    state.examined_only_ids.discard(rec.bout_id)
    state.reviewed_ids.add(rec.bout_id)
    state.pinned_ids.add(rec.bout_id)
    note = "○ No label (left unlabeled)"
    state.notes[rec.bout_id] = note
    return note


def mark_paired_predictions(
    records: list[BoutRecord],
    paired_bout: BoutRecord,
    state: ReviewState,
) -> tuple[list[int], list[int], list[int]]:
    """Mark the unreviewed predictions overlapping an auto-paired label as reviewed.

    Args:
        records: The report's bouts.
        paired_bout: The opposite-class label written to keep dual-class CV valid.
        state: The review state, changed in place.

    Returns:
        The bout ids marked reviewed, the subset of them that were newly pinned,
        and their indices into ``records``.
    """
    paired_overlap_ids: list[int] = []
    paired_pinned_ids: list[int] = []
    changed_b_indices: list[int] = []
    pb = paired_bout
    for cand_idx, cand in enumerate(records):
        if (
            cand.source == "predicted"
            and cand.bout_id not in state.reviewed_ids
            and cand.video == pb.video
            and cand.identity == pb.identity
            and cand.start_frame <= pb.end_frame
            and cand.end_frame >= pb.start_frame
        ):
            paired_overlap_ids.append(cand.bout_id)
            changed_b_indices.append(cand_idx)
            if cand.bout_id not in state.pinned_ids:
                state.pinned_ids.add(cand.bout_id)
                paired_pinned_ids.append(cand.bout_id)
            state.reviewed_ids.add(cand.bout_id)
            state.notes[cand.bout_id] = f"✓ Auto-paired as {pb.class_name} (Dual-Class CV)"
    return paired_overlap_ids, paired_pinned_ids, changed_b_indices


def apply_edit_to_review(
    rec: BoutRecord,
    state: ReviewState,
    *,
    action: EditAction,
    keep_row_on_delete: bool,
    old_start: int,
    old_end: int,
    trim_bounds: tuple[int, int] | None,
    split_frame: int | None,
    target_is_positive: bool | None,
    target_behavior: str,
    source_is_predicted: bool,
    is_multiclass: bool,
    default_behavior: str,
    paired_bout: BoutRecord | None,
) -> str:
    """Update a bout and its review state in memory after a guarded edit was saved.

    Args:
        rec: The edited bout, changed in place.
        state: The review state, changed in place.
        action: The saved edit.
        keep_row_on_delete: For ``delete``, whether the bout came from a prediction
            and stays listed, cleared to No Label, rather than being removed.
        old_start: The bout's first frame before the edit.
        old_end: The bout's last frame before the edit.
        trim_bounds: The new frames, for ``trim``.
        split_frame: The frame the bout was split at, for ``split``.
        target_is_positive: The edit's target polarity, or None to keep the bout's.
        target_behavior: The behavior written.
        source_is_predicted: Whether the bout was a prediction before the edit.
        is_multiclass: Whether the project is multi-class.
        default_behavior: The behavior to fall back on when relabeling.
        paired_bout: The opposite-class label written alongside, or None.

    Returns:
        The note saved for the bout.
    """
    if action == "delete":
        if keep_row_on_delete:
            rec.source = "predicted"
            rec.behavior = str(getattr(rec, "origin_behavior", rec.behavior))
            rec.class_name = str(getattr(rec, "origin_class_name", rec.class_name))
            rec.is_positive = bool(getattr(rec, "origin_is_positive", True))
            state.unlabeled_ids.add(rec.bout_id)
            state.reviewed_ids.add(rec.bout_id)
            state.pinned_ids.add(rec.bout_id)
            note = f"○ Cleared to No Label ({old_start}\u2013{old_end})"
        else:
            state.deleted_ids.add(rec.bout_id)
            state.unlabeled_ids.discard(rec.bout_id)
            note = f"Removed label ({old_start}\u2013{old_end})"
    elif action == "trim" and trim_bounds is not None:
        rec.start_frame, rec.end_frame = int(trim_bounds[0]), int(trim_bounds[1])
        rec.duration_frames = rec.end_frame - rec.start_frame + 1
        state.unlabeled_ids.discard(rec.bout_id)
        state.reviewed_ids.add(rec.bout_id)
        note = f"✓ Trimmed to {rec.start_frame}\u2013{rec.end_frame}"
    elif action == "split" and split_frame is not None:
        # Same gap as the saved labels (apply_bout_edit), so the note shows what was written
        gap_s, gap_e = split_gap_frames(old_start, old_end, int(split_frame))
        if source_is_predicted:
            new_pos = True if target_is_positive is None else bool(target_is_positive)
            relabel_record(
                rec,
                target_behavior=target_behavior,
                is_positive=new_pos,
                is_multiclass=is_multiclass,
                default_behavior=default_behavior,
            )
        rec.end_frame = max(old_start, gap_s - 1)
        rec.duration_frames = rec.end_frame - rec.start_frame + 1
        state.unlabeled_ids.discard(rec.bout_id)
        state.reviewed_ids.add(rec.bout_id)
        note = f"✓ Split into {old_start}\u2013{rec.end_frame} & {gap_e + 1}\u2013{old_end}"
    else:
        new_pos = bool(target_is_positive) if target_is_positive is not None else rec.is_positive
        new_cls = relabel_record(
            rec,
            target_behavior=target_behavior,
            is_positive=new_pos,
            is_multiclass=is_multiclass,
            default_behavior=default_behavior,
        )
        state.unlabeled_ids.discard(rec.bout_id)
        state.reviewed_ids.add(rec.bout_id)
        note = f"✓ Saved as {new_cls}"
        if paired_bout is not None:
            pb = paired_bout
            note += f" (+ paired {pb.class_name} {pb.start_frame}\u2013{pb.end_frame})"

    state.examined_only_ids.discard(rec.bout_id)
    if action != "delete" or keep_row_on_delete:
        state.pinned_ids.add(rec.bout_id)

    state.notes[rec.bout_id] = note
    return note


def apply_batch_edit_to_review(
    rec: BoutRecord,
    state: ReviewState,
    store: ExaminedBoutStore,
    *,
    action: BatchEditAction,
    target_behavior: str,
    is_multiclass: bool,
    default_behavior: str,
) -> None:
    """Update one bout and its review state in memory after a batch label edit was saved.

    Clearing a former prediction restores it, left unlabeled; clearing a manual label
    deletes it; any other action relabels the bout. The store is changed in memory
    only; the caller saves it once for the whole batch.

    Args:
        rec: The bout, changed in place.
        state: The review state, changed in place.
        store: The examined store, changed in memory.
        action: The batch action.
        target_behavior: The behavior written.
        is_multiclass: Whether the project is multi-class.
        default_behavior: The behavior to fall back on when relabeling.
    """
    if action == "clear_label":
        if rec.origin_source == "predicted":
            rec.source = "predicted"
            rec.behavior = rec.origin_behavior
            rec.class_name = rec.origin_class_name
            rec.is_positive = rec.origin_is_positive
            state.unlabeled_ids.add(rec.bout_id)
            state.examined_only_ids.discard(rec.bout_id)
            state.reviewed_ids.add(rec.bout_id)
            state.pinned_ids.add(rec.bout_id)
            note = "○ Batch cleared label"
            state.notes[rec.bout_id] = note
            store.mark(rec, action="no_label", note=note, persist=False)
        else:
            state.deleted_ids.add(rec.bout_id)
            state.unlabeled_ids.discard(rec.bout_id)
            state.examined_only_ids.discard(rec.bout_id)
            state.notes[rec.bout_id] = "Batch removed label"
            store.unmark(rec, persist=False)
    else:
        new_cls = relabel_record(
            rec,
            target_behavior=target_behavior,
            is_positive=(action == "set_behavior"),
            is_multiclass=is_multiclass,
            default_behavior=default_behavior,
        )
        state.unlabeled_ids.discard(rec.bout_id)
        state.examined_only_ids.discard(rec.bout_id)
        state.reviewed_ids.add(rec.bout_id)
        state.pinned_ids.add(rec.bout_id)
        note = f"✓ Batch marked {new_cls}"
        state.notes[rec.bout_id] = note
        store.mark(rec, action="batch", note=note, persist=False)
