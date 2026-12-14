"""BALE's per-session review state and undo snapshots (``jabs.bale.review_state``)."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from jabs.bale.models import BoutRecord
from jabs.bale.review_state import (
    UNDO_HISTORY_DEPTH,
    ReviewState,
    ensure_origin_snapshot,
    push_undo_entry,
    rebuild_review_state,
    restore_bout_review,
    snapshot_bout_review,
)


def _bout(bout_id: int = 0, source: str = "labeled", class_name: str = "Grooming") -> BoutRecord:
    """Build one bout."""
    return BoutRecord(
        bout_id=bout_id,
        source=source,
        video="v.mp4",
        identity=0,
        behavior="Grooming",
        class_name=class_name,
        is_positive=True,
        start_frame=0,
        end_frame=9,
        duration_frames=10,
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
