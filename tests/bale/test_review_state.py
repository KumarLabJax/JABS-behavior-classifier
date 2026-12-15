"""BALE's per-session review state and undo snapshots (``jabs.bale.review_state``)."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from jabs.bale.models import BoutRecord
from jabs.bale.review_state import (
    UNDO_HISTORY_DEPTH,
    ReviewState,
    apply_batch_edit_to_review,
    apply_edit_to_review,
    ensure_origin_snapshot,
    mark_bout_kept,
    mark_bout_unlabeled,
    mark_paired_predictions,
    push_undo_entry,
    rebuild_review_state,
    restore_bout_review,
    snapshot_bout_review,
)


def _bout(
    bout_id: int = 0,
    source: str = "labeled",
    class_name: str = "Grooming",
    *,
    identity: int = 0,
    start_frame: int = 0,
    end_frame: int = 9,
) -> BoutRecord:
    """Build one bout."""
    return BoutRecord(
        bout_id=bout_id,
        source=source,
        video="v.mp4",
        identity=identity,
        behavior="Grooming",
        class_name=class_name,
        is_positive=True,
        start_frame=start_frame,
        end_frame=end_frame,
        duration_frames=end_frame - start_frame + 1,
    )


def _state(**kw: Any) -> ReviewState:
    """Build a review state, empty unless given."""
    args: dict[str, Any] = {
        "reviewed_ids": set(),
        "examined_only_ids": set(),
        "pinned_ids": set(),
        "deleted_ids": set(),
        "unlabeled_ids": set(),
        "notes": {},
    }
    args.update(kw)
    return ReviewState(**args)


def _diag(n: int = 1) -> SimpleNamespace:
    """Build diagnostics with a suggested trim and split for ``n`` bouts."""
    return SimpleNamespace(
        suggested_trim_bounds=[(2, 7)] * n,
        suggested_split_frame=[5] * n,
    )


def test_ensure_origin_snapshot_fills_only_empty_fields() -> None:
    """Empty origin fields take the bout's current identity; set ones are kept."""
    rec = _bout(class_name="Grooming")
    rec.origin_source = None
    rec.origin_class_name = ""
    rec.origin_behavior = "Rearing"
    rec.origin_is_positive = None
    rec.is_positive = False
    ensure_origin_snapshot(rec)
    assert (rec.origin_source, rec.origin_class_name, rec.origin_behavior) == (
        "labeled",
        "Grooming",
        "Rearing",
    )
    assert rec.origin_is_positive is False


def test_rebuild_review_state_from_examined_store() -> None:
    """Stored entries make bouts reviewed, with their note and action."""
    recs = [
        _bout(0),
        _bout(1),
        _bout(2, source="predicted"),
        _bout(3, source="labeled"),
        _bout(4),
    ]
    entries = {
        0: {"action": "examined", "note": "✓ Examined (viewed in JABS)"},
        1: {"action": "confirmed", "note": "✓ Kept Grooming"},
        2: {"action": "no_label", "note": "○ No label"},
        3: {"action": "no_label", "note": ""},
        4: None,
    }
    store = mock.Mock()
    store.find_match.side_effect = lambda r: entries[r.bout_id]
    state = _state(
        reviewed_ids={9},
        examined_only_ids={9},
        pinned_ids={9},
        deleted_ids={9},
        unlabeled_ids={9},
        notes={9: "stale"},
    )
    rebuild_review_state(recs, store, state)
    assert state == _state(
        reviewed_ids={0, 1, 2, 3},
        examined_only_ids={0},
        unlabeled_ids={2},
        notes={
            0: "✓ Examined (viewed in JABS)",
            1: "✓ Kept Grooming",
            2: "○ No label",
            3: "✓ Examined",
        },
    )


def test_rebuild_review_state_missing_action_means_examined() -> None:
    """An entry with no action counts as examined only."""
    store = mock.Mock()
    store.find_match.return_value = {}
    state = _state()
    rebuild_review_state([_bout(0)], store, state)
    assert state.examined_only_ids == {0}
    assert state.notes == {0: "✓ Examined"}


def test_rebuild_review_state_fills_origin_before_matching() -> None:
    """Origin fields are filled before the store is asked, since matching reads them."""
    rec = _bout(0)
    rec.origin_class_name = ""
    store = mock.Mock()
    store.find_match.side_effect = lambda r: {"origin": r.origin_class_name}
    rebuild_review_state([rec], store, _state())
    assert store.find_match.call_count == 1
    assert rec.origin_class_name == "Grooming"


def test_snapshot_bout_review() -> None:
    """A snapshot copies the bout and records its review state and suggestions."""
    rec = _bout(3)
    state = _state(reviewed_ids={3}, pinned_ids={3}, notes={3: "✓ Kept"})
    entry = {"key": "k", "action": "confirmed"}
    snap = snapshot_bout_review(rec, 0, _diag(), state, examined_entry=entry)
    assert list(snap) == [
        "b_idx",
        "rec_before",
        "was_reviewed",
        "was_examined_only",
        "was_pinned",
        "was_deleted",
        "was_unlabeled",
        "prev_note",
        "prev_examined_entry",
        "prev_trim",
        "prev_split",
    ]
    assert snap["rec_before"] is not rec
    assert snap["rec_before"].bout_id == 3
    assert (snap["was_reviewed"], snap["was_examined_only"], snap["was_pinned"]) == (
        True,
        False,
        True,
    )
    assert (snap["was_deleted"], snap["was_unlabeled"]) == (False, False)
    assert (snap["prev_note"], snap["prev_examined_entry"]) == ("✓ Kept", entry)
    assert (snap["prev_trim"], snap["prev_split"]) == ((2, 7), 5)


@pytest.mark.parametrize("had_entry", [True, False], ids=["stored-entry", "no-entry"])
def test_restore_bout_review_undoes_a_change(had_entry: bool) -> None:
    """Restoring a snapshot puts back the bout, suggestions, state, note and store entry."""
    rec = _bout(3)
    records = [rec]
    diag = _diag()
    state = _state(reviewed_ids={3}, unlabeled_ids={3}, notes={3: "old"})
    entry = {"key": "k", "action": "no_label"} if had_entry else None
    snap = snapshot_bout_review(rec, 0, diag, state, examined_entry=entry)

    records[0] = _bout(3, class_name="Rearing")
    diag.suggested_trim_bounds[0] = None
    diag.suggested_split_frame[0] = None
    state.reviewed_ids.discard(3)
    state.unlabeled_ids.discard(3)
    state.deleted_ids.add(3)
    state.examined_only_ids.add(3)
    state.pinned_ids.add(3)
    state.notes[3] = "new"

    store = mock.Mock()
    restored = restore_bout_review(snap, records, diag, state, store)

    assert restored is snap["rec_before"]
    assert records[0] is restored
    assert restored.class_name == "Grooming"
    assert (diag.suggested_trim_bounds[0], diag.suggested_split_frame[0]) == ((2, 7), 5)
    assert state == _state(reviewed_ids={3}, unlabeled_ids={3}, notes={3: "old"})
    store.unmark.assert_called_once_with(restored, persist=False)
    if had_entry:
        store.restore_entry.assert_called_once_with(entry, persist=False)
    else:
        store.restore_entry.assert_not_called()
    store.save.assert_not_called()


def test_restore_bout_review_removes_a_note_that_did_not_exist() -> None:
    """A bout with no note before the change has its note removed."""
    rec = _bout(3)
    state = _state()
    snap = snapshot_bout_review(rec, 0, _diag(), state, examined_entry=None)
    state.notes[3] = "new"
    restore_bout_review(snap, [rec], _diag(), state, mock.Mock())
    assert state.notes == {}


def test_restore_bout_review_accepts_older_snapshots() -> None:
    """Missing optional keys restore as not examined only, not pinned and not unlabeled."""
    snap = {
        "b_idx": 0,
        "rec_before": _bout(3),
        "was_reviewed": False,
        "was_deleted": False,
        "prev_note": None,
    }
    state = _state(examined_only_ids={3}, pinned_ids={3}, unlabeled_ids={3})
    diag = _diag()
    restore_bout_review(snap, [_bout(3)], diag, state, mock.Mock())
    assert state == _state()
    assert (diag.suggested_trim_bounds[0], diag.suggested_split_frame[0]) == (None, None)


@pytest.mark.parametrize(
    ("start_len", "expected_len"),
    [
        (0, 1),
        (UNDO_HISTORY_DEPTH - 1, UNDO_HISTORY_DEPTH),
        (UNDO_HISTORY_DEPTH, UNDO_HISTORY_DEPTH),
    ],
    ids=["empty", "fills-up", "drops-oldest"],
)
def test_push_undo_entry(start_len: int, expected_len: int) -> None:
    """The undo history keeps the newest steps, up to its depth."""
    history: list[dict[str, Any]] = [{"n": i} for i in range(start_len)]
    push_undo_entry(history, {"n": "new"})
    assert len(history) == expected_len
    assert history[-1] == {"n": "new"}
    if start_len == UNDO_HISTORY_DEPTH:
        assert history[0] == {"n": 1}


def test_mark_bout_kept() -> None:
    """Keeping a label reviews and pins the bout and clears unlabeled and examined only."""
    state = _state(unlabeled_ids={3}, examined_only_ids={3})
    note = mark_bout_kept(_bout(3, class_name="Not-Grooming"), state)
    assert note == "✓ Kept Not-Grooming"
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, notes={3: note})


def test_mark_bout_unlabeled() -> None:
    """Leaving a bout unlabeled reviews, pins and marks it unlabeled."""
    state = _state(examined_only_ids={3})
    note = mark_bout_unlabeled(_bout(3, source="predicted"), state)
    assert note == "○ No label (left unlabeled)"
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, unlabeled_ids={3}, notes={3: note})


def test_mark_paired_predictions() -> None:
    """Unreviewed predictions on the paired label's track that overlap it are marked reviewed."""
    paired = _bout(99, class_name="Not-Grooming", start_frame=10, end_frame=20)
    records = [
        _bout(0, source="predicted", start_frame=0, end_frame=10),  # touches the start
        _bout(1, source="predicted", start_frame=20, end_frame=30),  # touches the end
        _bout(2, source="predicted", start_frame=21, end_frame=30),  # after
        _bout(3, source="labeled", start_frame=12, end_frame=15),  # a label
        _bout(4, source="predicted", start_frame=12, end_frame=15, identity=1),  # other animal
        _bout(5, source="predicted", start_frame=12, end_frame=15),  # already reviewed
        _bout(6, source="predicted", start_frame=12, end_frame=15),  # already pinned
    ]
    state = _state(reviewed_ids={5}, pinned_ids={6})
    overlap, newly_pinned, indices = mark_paired_predictions(records, paired, state)
    assert (overlap, newly_pinned, indices) == ([0, 1, 6], [0, 1], [0, 1, 6])
    assert state.reviewed_ids == {0, 1, 5, 6}
    assert state.pinned_ids == {0, 1, 6}
    assert state.notes == dict.fromkeys((0, 1, 6), "✓ Auto-paired as Not-Grooming (Dual-Class CV)")


def _apply(rec: BoutRecord, state: ReviewState, **kw: Any) -> str:
    """Call ``apply_edit_to_review`` for a binary "Grooming" edit of frames 10-30."""
    args: dict[str, Any] = {
        "action": "flip",
        "keep_row_on_delete": False,
        "old_start": 10,
        "old_end": 30,
        "trim_bounds": None,
        "split_frame": None,
        "target_is_positive": None,
        "target_behavior": "Grooming",
        "source_is_predicted": False,
        "is_multiclass": False,
        "default_behavior": "Grooming",
        "paired_bout": None,
    }
    args.update(kw)
    return apply_edit_to_review(rec, state, **args)


def test_apply_edit_delete_removes_the_label() -> None:
    """Deleting a label marks the bout deleted; it is not pinned."""
    state = _state(unlabeled_ids={3}, examined_only_ids={3})
    note = _apply(_bout(3, start_frame=10, end_frame=30), state, action="delete")
    assert note == "Removed label (10\u201330)"
    assert state == _state(deleted_ids={3}, notes={3: note})


def test_apply_edit_delete_keeps_a_relabeled_prediction() -> None:
    """Deleting the label of a former prediction restores it, cleared to No Label."""
    rec = _bout(3, start_frame=10, end_frame=30)
    rec.origin_behavior = "Rearing"
    rec.origin_class_name = "Rearing"
    rec.origin_is_positive = False
    state = _state()
    note = _apply(rec, state, action="delete", keep_row_on_delete=True)
    assert note == "○ Cleared to No Label (10\u201330)"
    assert (rec.source, rec.behavior, rec.class_name, rec.is_positive) == (
        "predicted",
        "Rearing",
        "Rearing",
        False,
    )
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, unlabeled_ids={3}, notes={3: note})


def test_apply_edit_trim() -> None:
    """Trimming sets the bout's new frames."""
    rec = _bout(3, start_frame=10, end_frame=30)
    state = _state(unlabeled_ids={3})
    note = _apply(rec, state, action="trim", trim_bounds=(12, 25))
    assert note == "✓ Trimmed to 12\u201325"
    assert (rec.start_frame, rec.end_frame, rec.duration_frames) == (12, 25, 14)
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, notes={3: note})


@pytest.mark.parametrize("from_prediction", [False, True], ids=["label", "prediction"])
def test_apply_edit_split(from_prediction: bool) -> None:
    """Splitting keeps the first part; a split prediction also becomes a positive label."""
    rec = _bout(
        3, source="predicted" if from_prediction else "labeled", start_frame=10, end_frame=30
    )
    rec.is_positive = False
    state = _state()
    note = _apply(rec, state, action="split", split_frame=20, source_is_predicted=from_prediction)
    assert note == "✓ Split into 10\u201318 & 22\u201330"
    assert (rec.end_frame, rec.duration_frames) == (18, 9)
    assert (rec.source, rec.is_positive) == ("labeled", from_prediction)
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, notes={3: note})


def test_apply_edit_relabel() -> None:
    """Any other edit relabels the bout and names the paired label in the note."""
    rec = _bout(3, start_frame=10, end_frame=30)
    paired = _bout(99, class_name="Not-Grooming", start_frame=40, end_frame=50)
    state = _state(unlabeled_ids={3}, examined_only_ids={3})
    note = _apply(rec, state, target_is_positive=False, paired_bout=paired)
    assert note == "✓ Saved as Not-Grooming (+ paired Not-Grooming 40\u201350)"
    assert (rec.class_name, rec.is_positive) == ("Not-Grooming", False)
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, notes={3: note})


def test_apply_edit_relabel_keeps_polarity_without_a_target() -> None:
    """With no target polarity, a relabel keeps the bout's polarity."""
    rec = _bout(3)
    assert _apply(rec, _state(), action="promote_prediction") == "✓ Saved as Grooming"
    assert rec.is_positive is True


@pytest.mark.parametrize(
    ("split_frame", "note", "end_frame"),
    [
        (20, "✓ Split into 10\u201318 & 22\u201330", 18),
        (11, "✓ Split into 10\u201310 & 13\u201330", 10),
        (10, "✓ Split into 10\u201310 & 12\u201330", 10),
        (30, "✓ Split into 10\u201328 & 30\u201330", 28),
    ],
    ids=["middle", "next-to-start", "at-start", "at-end"],
)
def test_apply_edit_split_matches_the_saved_labels(
    split_frame: int, note: str, end_frame: int
) -> None:
    """The split note and the first part's frames match what the label write saves."""
    rec = _bout(3, start_frame=10, end_frame=30)
    assert _apply(rec, _state(), action="split", split_frame=split_frame) == note
    assert rec.end_frame == end_frame


def _batch(rec: BoutRecord, state: ReviewState, action: str) -> mock.Mock:
    """Call ``apply_batch_edit_to_review`` for a binary Grooming batch; return the store."""
    store = mock.Mock()
    apply_batch_edit_to_review(
        rec,
        state,
        store,
        action=action,
        target_behavior="Grooming",
        is_multiclass=False,
        default_behavior="Grooming",
    )
    return store


def test_batch_clear_restores_a_former_prediction() -> None:
    """Clearing a former prediction restores it and leaves it unlabeled."""
    rec = _bout(3)
    rec.origin_source = "predicted"
    rec.origin_class_name = "Rearing"
    rec.origin_behavior = "Rearing"
    state = _state(examined_only_ids={3})
    store = _batch(rec, state, "clear_label")
    assert (rec.source, rec.class_name) == ("predicted", "Rearing")
    assert state == _state(
        reviewed_ids={3}, pinned_ids={3}, unlabeled_ids={3}, notes={3: "○ Batch cleared label"}
    )
    store.mark.assert_called_once_with(
        rec, action="no_label", note="○ Batch cleared label", persist=False
    )


def test_batch_clear_deletes_a_manual_label() -> None:
    """Clearing a manual label deletes it and removes its store entry."""
    rec = _bout(3)
    state = _state(unlabeled_ids={3}, examined_only_ids={3}, reviewed_ids={3})
    store = _batch(rec, state, "clear_label")
    assert state == _state(reviewed_ids={3}, deleted_ids={3}, notes={3: "Batch removed label"})
    store.unmark.assert_called_once_with(rec, persist=False)
    store.save.assert_not_called()


@pytest.mark.parametrize(
    ("action", "class_name"),
    [("set_behavior", "Grooming"), ("set_not_behavior", "Not-Grooming")],
)
def test_batch_relabel(action: str, class_name: str) -> None:
    """Other batch actions relabel the bout and mark it reviewed."""
    rec = _bout(3, source="predicted")
    state = _state(unlabeled_ids={3})
    store = _batch(rec, state, action)
    assert (rec.source, rec.class_name) == ("labeled", class_name)
    note = f"✓ Batch marked {class_name}"
    assert state == _state(reviewed_ids={3}, pinned_ids={3}, notes={3: note})
    store.mark.assert_called_once_with(rec, action="batch", note=note, persist=False)
