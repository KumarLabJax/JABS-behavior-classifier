"""BALE's per-session review state for bouts, and the in-memory undo snapshots of it.

The review state is five sets of bout ids (reviewed, examined only, pinned to the Needs
Review queue, deleted and unlabeled) plus a note per bout. Reviewed bouts are also
recorded in the project's :class:`~jabs.bale.examined_store.ExaminedBoutStore`, which
seeds the review state when an analysis run finishes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .examined_store import ExaminedBoutStore
    from .models import BoutRecord, ConfusionAndOutlierResult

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
