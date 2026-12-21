"""Keeping BALE's bouts in step with main-window label edits (``jabs.bale.live_label_sync``)."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest

from jabs.bale.live_label_sync import (
    ALL_BEHAVIORS_EDIT_MARKER,
    CLEARED_IN_JABS_NOTE,
    LiveLabel,
    annotation_signature,
    apply_external_edit_to_selected,
    apply_live_label,
    external_edit_matches_bout,
    infer_live_label,
)
from jabs.bale.models import BoutRecord
from jabs.bale.review_state import ReviewState
from jabs.project import TrackLabels

POS = int(TrackLabels.Label.BEHAVIOR.value)
NEG = int(TrackLabels.Label.NOT_BEHAVIOR.value)
UNLABELED = int(TrackLabels.Label.NONE.value)


def _bout(source: str = "labeled", **kw: Any) -> BoutRecord:
    """Build one Grooming bout on frames 10-19 of animal 0."""
    args: dict[str, Any] = {
        "bout_id": 3,
        "source": source,
        "video": "dir/v.mp4",
        "identity": 0,
        "behavior": "Grooming",
        "class_name": "Grooming",
        "is_positive": True,
        "start_frame": 10,
        "end_frame": 19,
        "duration_frames": 10,
    }
    args.update(kw)
    return BoutRecord(**args)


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


class _Live:
    """Live labels: one array per (identity, behavior), unlabeled unless set."""

    def __init__(self, n_frames: int = 100) -> None:
        self.arrays: dict[tuple[str, str], np.ndarray] = {}
        self.n_frames = n_frames

    def set(self, behavior: str, start: int, end: int, value: int, identity: str = "0") -> None:
        arr = self.arrays.setdefault(
            (identity, behavior), np.full(self.n_frames, UNLABELED, dtype=np.int8)
        )
        arr[start : end + 1] = value

    def get_track_labels(self, identity: str, behavior: str) -> SimpleNamespace:
        arr = self.arrays.get(
            (identity, behavior), np.full(self.n_frames, UNLABELED, dtype=np.int8)
        )
        return SimpleNamespace(get_labels=lambda: arr)


def _infer(rec: BoutRecord, live: _Live, *, is_multiclass: bool = False, n_frames: int = 100):
    """Call ``infer_live_label`` for a Grooming / Rearing project."""
    return infer_live_label(
        rec,
        live,
        is_multiclass=is_multiclass,
        mc_behaviors=["None", "Grooming", "Rearing"] if is_multiclass else [],
        report_behavior="Grooming",
        n_frames_live=n_frames,
    )


def test_annotation_signature() -> None:
    """Annotations are compared sorted; a plain list compares by length."""
    anns = SimpleNamespace(
        serialize=lambda: [
            {"start": 5, "end": 6, "tag": "b"},
            {"start": 1, "end": 2, "tag": "a", "color": "#fff"},
        ]
    )
    assert annotation_signature(SimpleNamespace(timeline_annotations=anns)) == (
        (1, 2, "a", None, None, "#fff"),
        (5, 6, "b", None, None, None),
    )
    assert annotation_signature(SimpleNamespace(timeline_annotations=[1, 2, 3])) == (3,)
    assert annotation_signature(SimpleNamespace()) is None


def test_infer_binary_label() -> None:
    """A binary bout is positive when behavior frames are at least as many as not-behavior."""
    live = _Live()
    assert _infer(_bout(), live) == LiveLabel(False, "Grooming", "Grooming", False)
    live.set("Grooming", 10, 14, POS)
    live.set("Grooming", 15, 19, NEG)
    assert _infer(_bout(), live) == LiveLabel(True, "Grooming", "Grooming", True)
    live.set("Grooming", 14, 14, NEG)
    assert _infer(_bout(), live) == LiveLabel(True, "Grooming", "Not-Grooming", False)


def test_infer_binary_label_uses_report_behavior_for_none() -> None:
    """A bout with behavior None reads the report's behavior track."""
    live = _Live()
    live.set("Grooming", 12, 12, POS)
    rec = _bout(behavior="None", class_name="None")
    assert _infer(rec, live).class_name == "Grooming"


def test_infer_multiclass_label() -> None:
    """A multi-class bout takes the behavior on most of its frames; None is negative."""
    live = _Live()
    live.set("Grooming", 10, 12, POS)
    live.set("Rearing", 13, 19, POS)
    assert _infer(_bout(), live, is_multiclass=True) == LiveLabel(True, "Rearing", "Rearing", True)
    live.set("None", 10, 19, POS)
    assert _infer(_bout(), live, is_multiclass=True) == LiveLabel(True, "None", "None", False)


def test_infer_clips_to_the_video() -> None:
    """Frames past the video's end are ignored; a bout entirely past it is skipped."""
    live = _Live()
    live.set("Grooming", 10, 14, POS)
    assert _infer(_bout(end_frame=200), live).labeled is True
    assert _infer(_bout(start_frame=150, end_frame=160), live) is None
    assert _infer(_bout(start_frame=150, end_frame=160), live, n_frames=0).labeled is False


def test_apply_live_label_relabels() -> None:
    """A changed live label replaces the bout's, reviewed, pinned and noted."""
    rec = _bout(source="predicted")
    state = _state(deleted_ids={3}, unlabeled_ids={3}, examined_only_ids={3})
    store = mock.Mock()
    assert apply_live_label(rec, LiveLabel(True, "Grooming", "Not-Grooming", False), state, store)
    assert (rec.source, rec.class_name, rec.is_positive) == ("labeled", "Not-Grooming", False)
    assert state == _state(
        reviewed_ids={3}, pinned_ids={3}, notes={3: "✓ Labeled Not-Grooming in JABS"}
    )
    store.mark.assert_called_once_with(
        rec, action="gui_edit", note="✓ Labeled Not-Grooming in JABS", persist=False
    )


def test_apply_live_label_unchanged() -> None:
    """A live label matching the bout changes nothing."""
    state = _state()
    store = mock.Mock()
    assert not apply_live_label(
        _bout(), LiveLabel(True, "Grooming", "Grooming", True), state, store
    )
    assert state == _state()
    store.mark.assert_not_called()


def test_apply_live_label_restores_a_cleared_prediction() -> None:
    """A former prediction whose label was cleared goes back to its prediction."""
    rec = _bout()
    rec.origin_source = "predicted"
    rec.origin_class_name = "Rearing"
    rec.origin_behavior = "Rearing"
    state = _state(reviewed_ids={3}, notes={3: "n"})
    store = mock.Mock()
    assert apply_live_label(rec, LiveLabel(False, "x", "x", False), state, store)
    assert (rec.source, rec.class_name) == ("predicted", "Rearing")
    assert state == _state()
    store.unmark.assert_called_once_with(rec, persist=False)


def test_apply_live_label_clears_a_manual_label() -> None:
    """A manual label cleared in the main window becomes No Label."""
    rec = _bout()
    state = _state()
    store = mock.Mock()
    assert apply_live_label(rec, LiveLabel(False, "x", "x", False), state, store)
    assert (rec.class_name, rec.is_positive) == ("No Label", False)
    assert state == _state(
        reviewed_ids={3}, pinned_ids={3}, unlabeled_ids={3}, notes={3: CLEARED_IN_JABS_NOTE}
    )
    assert not apply_live_label(rec, LiveLabel(False, "x", "x", False), state, store)


@pytest.mark.parametrize(
    ("now_labeled", "reviewed", "auto_advance", "changed", "marked"),
    [
        (True, False, False, True, "confirmed"),
        (True, True, True, True, None),
        (True, True, False, False, None),
        (False, False, True, True, "no_label"),
        (False, True, True, True, None),
        (False, False, False, False, None),
        (None, False, True, False, None),
    ],
    ids=[
        "confirm",
        "reviewed-advance",
        "reviewed-stay",
        "clear-advance",
        "reviewed-clear-advance",
        "clear-no-advance",
        "unknown",
    ],
)
def test_apply_external_edit_to_selected(
    now_labeled: bool | None, reviewed: bool, auto_advance: bool, changed: bool, marked: str | None
) -> None:
    """An edit on the selected bout confirms or clears it, unless already reviewed."""
    state = _state(reviewed_ids={3} if reviewed else set())
    store = mock.Mock()
    result = apply_external_edit_to_selected(
        _bout(), now_labeled=now_labeled, auto_advance=auto_advance, state=state, store=store
    )
    assert result is changed
    if marked is None:
        store.mark.assert_not_called()
    else:
        assert store.mark.call_args.kwargs["action"] == marked
        assert 3 in state.reviewed_ids and 3 in state.pinned_ids


def _matches(
    rec: BoutRecord | None = None, edited: Any = (0, "Grooming", 15, 30), **kw: Any
) -> bool:
    """Call ``external_edit_matches_bout`` for a new binary Grooming edit on ``v.mp4``."""
    args: dict[str, Any] = {
        "loaded_name": "v.mp4",
        "edit_seq": 5,
        "consumed_seq": 4,
        "consumed_range": None,
        "is_multiclass": False,
        "behavior_names": ["Grooming", "Rearing"],
        "report_behavior": "Grooming",
    }
    args.update(kw)
    return external_edit_matches_bout(rec if rec is not None else _bout(), edited, **args)


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, True),
        ({"loaded_name": "other.mp4"}, False),
        ({"edited": None}, False),
        ({"consumed_seq": 5}, False),
        ({"edit_seq": None, "consumed_range": (0, "Grooming", 15, 30)}, False),
        ({"edit_seq": None}, True),
        ({"edited": (1, "Grooming", 15, 30)}, False),
        ({"edited": (0, "Rearing", 15, 30)}, False),
        ({"edited": (0, "Grooming", 20, 30)}, False),
        ({"edited": (0, "Grooming", 19, 30)}, True),
    ],
    ids=[
        "match",
        "other-video",
        "no-edit",
        "consumed",
        "consumed-range",
        "new-range",
        "other-animal",
        "other-behavior",
        "after-bout",
        "touching",
    ],
)
def test_external_edit_matches_bout(kw: dict[str, Any], expected: bool) -> None:
    """Only a new edit on the bout's video, animal, behavior and frames matches."""
    assert _matches(**kw) is expected


def test_behavior_named_like_the_marker_is_not_an_all_behaviors_edit() -> None:
    """A real behavior named ``*`` matches only its own bouts, not every behavior's."""
    assert ALL_BEHAVIORS_EDIT_MARKER != "*"
    assert (
        _matches(
            edited=(0, "*", 15, 30),
            is_multiclass=True,
            behavior_names=["Grooming", "*"],
        )
        is False
    )


def test_external_edit_matches_multiclass_behavior() -> None:
    """In a multi-class project the edit must be a valid behavior matching the bout's."""
    assert _matches(is_multiclass=True) is True
    assert _matches(edited=(0, "Bogus", 15, 30), is_multiclass=True) is False
    assert _matches(edited=(0, "Rearing", 15, 30), is_multiclass=True) is False
    rec = _bout(behavior="", origin_behavior="", class_name="None")
    rec.origin_behavior = ""
    assert (
        _matches(rec, edited=(0, "Rearing", 15, 30), is_multiclass=True, report_behavior="")
        is True
    )
    # ALL_BEHAVIORS_EDIT_MARKER matches any multi-class bout (competing behavior or None)
    # on overlapping frames, but does not bypass binary behavior matching or frame overlap.
    run_rec = _bout(behavior="Rearing", origin_behavior="Rearing", class_name="Rearing")
    assert (
        _matches(
            run_rec,
            edited=(0, ALL_BEHAVIORS_EDIT_MARKER, 5, 25),
            is_multiclass=True,
            report_behavior="Grooming",
        )
        is True
    )
    assert (
        _matches(
            rec,
            edited=(0, ALL_BEHAVIORS_EDIT_MARKER, 5, 25),
            is_multiclass=True,
            report_behavior="Grooming",
        )
        is True
    )
    assert (
        _matches(
            run_rec,
            edited=(0, ALL_BEHAVIORS_EDIT_MARKER, 30, 40),
            is_multiclass=True,
            report_behavior="Grooming",
        )
        is False
    )
    assert (
        _matches(
            run_rec,
            edited=(0, ALL_BEHAVIORS_EDIT_MARKER, 5, 25),
            is_multiclass=False,
            report_behavior="Grooming",
        )
        is False
    )
