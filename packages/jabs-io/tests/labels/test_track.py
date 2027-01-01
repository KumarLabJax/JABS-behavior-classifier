"""Tests for one track in memory: dense values, editor indices, runs, bouts and blame."""

from __future__ import annotations

import numpy as np
import pytest

from jabs.io.labels import (
    AttributedTrack,
    Editor,
    EditorTable,
    LabelDocument,
    LabelRun,
    LabelValue,
    TrackKey,
)
from jabs.io.labels import track as track_module
from jabs.io.labels.track import NEVER_LABELED, run_bounds

ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor("alice", agent="claude-code/claude-opus-5-5")


def _track() -> tuple[LabelDocument, AttributedTrack]:
    """Return a document and its grooming track for identity 0.

    Frames 10-20 behavior by alice, 21-30 behavior by an agent, 31-40 not behavior by bob,
    41-50 cleared by bob.
    """
    document = LabelDocument.new("v.mp4", 100)
    document.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    document.set_label("grooming", 0, 21, 30, LabelValue.BEHAVIOR, AGENT)
    document.set_label("grooming", 0, 31, 50, LabelValue.NOT_BEHAVIOR, BOB)
    document.clear("grooming", 0, 41, 50, BOB)
    track = document.track("grooming", 0)
    assert track is not None
    return document, track


# ---- EditorTable ------------------------------------------------------------------


def test_editor_table_indices_are_stable() -> None:
    """Indices are assigned in order of first use and never change."""
    table = EditorTable()

    assert table.index(ALICE) == 0
    assert table.index(BOB) == 1
    assert table.index(ALICE) == 0
    assert len(table) == 2
    assert list(table) == [ALICE, BOB]
    assert table[1] == BOB
    assert table.find(AGENT) is None
    assert table.find(BOB) == 1


def test_editor_table_mask_reads_false_for_never_labeled() -> None:
    """The mask has a trailing False, so indexing with -1 reads False."""
    table = EditorTable([ALICE, AGENT])

    mask = table.mask(lambda e: True)

    assert mask.tolist() == [True, True, False]
    assert not mask[NEVER_LABELED]


# ---- run_bounds -------------------------------------------------------------------


def test_run_bounds_over_several_arrays() -> None:
    """Spans break wherever any array changes."""
    a = np.array([1, 1, 1, 2, 2, 2])
    b = np.array([0, 0, 5, 5, 5, 5])

    starts, ends = run_bounds(a, b)

    assert starts.tolist() == [0, 2, 3]
    assert ends.tolist() == [1, 2, 5]


def test_run_bounds_empty() -> None:
    """An empty array has no spans."""
    starts, ends = run_bounds(np.zeros(0, dtype=np.int8))

    assert starts.size == 0
    assert ends.size == 0


# ---- AttributedTrack --------------------------------------------------------------


def test_new_track_is_never_labeled() -> None:
    """A new track has no label and no marker."""
    track = AttributedTrack(TrackKey("g", 0), 10, EditorTable())

    assert track.key == TrackKey("g", 0)
    assert track.num_frames == 10
    assert track.is_empty()
    assert not track.has_labels()
    assert (track.values() == LabelValue.NONE).all()
    assert (track.editor_index() == NEVER_LABELED).all()
    assert track.values().dtype == np.int8
    assert track.editor_index().dtype == np.int16


def test_views_are_read_only() -> None:
    """A track cannot be changed without an editor, through its views."""
    _, track = _track()

    with pytest.raises(ValueError):
        track.values()[0] = 1
    with pytest.raises(ValueError):
        track.editor_index()[0] = 0


def test_runs_skip_cleared_by_default() -> None:
    """runs() returns labels; cleared runs only on request."""
    _, track = _track()

    assert track.runs() == [
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 21, 30, LabelValue.BEHAVIOR, AGENT),
        LabelRun("grooming", 0, 31, 40, LabelValue.NOT_BEHAVIOR, BOB),
    ]
    assert track.runs(include_cleared=True)[-1] == LabelRun(
        "grooming", 0, 41, 50, LabelValue.NONE, BOB
    )


def test_cleared_track_has_no_labels_but_is_not_empty() -> None:
    """Markers make a track non-empty without giving it labels."""
    document = LabelDocument.new("v.mp4", 10)
    document.set_label("g", 0, 0, 3, LabelValue.BEHAVIOR, ALICE)
    document.clear("g", 0, 0, 3, ALICE)
    track = document.track("g", 0)

    assert track is not None
    assert not track.has_labels()
    assert not track.is_empty()


def test_blame_returns_the_whole_run() -> None:
    """blame() returns the run holding a frame, including a cleared run."""
    _, track = _track()

    assert track.blame(15) == LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    assert track.blame(45) == LabelRun("grooming", 0, 41, 50, LabelValue.NONE, BOB)
    assert track.blame(5) is None


def test_blame_outside_the_video_raises() -> None:
    """A frame outside the video is an error, not None."""
    _, track = _track()

    with pytest.raises(IndexError):
        track.blame(100)
    with pytest.raises(IndexError):
        track.blame(-1)


def test_blame_range_returns_whole_runs() -> None:
    """Runs that extend past the range are returned whole."""
    _, track = _track()

    runs = track.blame_range(15, 35)

    assert [(r.start, r.end, r.editor) for r in runs] == [
        (10, 20, ALICE),
        (21, 30, AGENT),
        (31, 40, BOB),
    ]


def test_blame_range_includes_cleared_and_skips_never_labeled() -> None:
    """Cleared runs are blamed; frames never labeled are not."""
    _, track = _track()

    runs = track.blame_range(45, 60)

    assert runs == [LabelRun("grooming", 0, 41, 50, LabelValue.NONE, BOB)]


def test_blame_range_invalid_raises() -> None:
    """A reversed or out-of-range span raises IndexError."""
    _, track = _track()

    with pytest.raises(IndexError):
        track.blame_range(20, 10)
    with pytest.raises(IndexError):
        track.blame_range(90, 100)


def test_bouts_join_runs_with_different_editors() -> None:
    """A bout is a span of one value whatever its editors, like a v1 block."""
    _, track = _track()

    bouts = track.bouts()

    assert [(b.start, b.end, b.value) for b in bouts] == [
        (10, 30, LabelValue.BEHAVIOR),
        (31, 40, LabelValue.NOT_BEHAVIOR),
    ]
    assert bouts[0].editors == frozenset({ALICE, AGENT})
    assert bouts[0].mixed
    assert not bouts[1].mixed


def test_bouts_with_cleared_spans() -> None:
    """Cleared spans are bouts of NONE only on request, and stay apart from labels."""
    _, track = _track()

    bouts = track.bouts(include_cleared=True)

    assert [(b.start, b.end, b.value) for b in bouts][-1] == (41, 50, LabelValue.NONE)


def test_cleared_span_next_to_never_labeled_is_one_bout() -> None:
    """A cleared span and a never-labeled span both read NONE but are told apart."""
    document = LabelDocument.new("v.mp4", 20)
    document.set_label("g", 0, 5, 9, LabelValue.BEHAVIOR, ALICE)
    document.clear("g", 0, 5, 9, ALICE)
    track = document.track("g", 0)
    assert track is not None

    bouts = track.bouts(include_cleared=True)

    assert [(b.start, b.end) for b in bouts] == [(5, 9)]


def test_blame_at_both_ends_of_the_video() -> None:
    """The first and the last frame can be labeled; the ones past them do not exist."""
    document = LabelDocument.new("v.mp4", 10)
    document.set_label("g", 0, 0, 1, LabelValue.BEHAVIOR, ALICE)
    document.set_label("g", 0, 8, 9, LabelValue.BEHAVIOR, BOB)
    track = document.track("g", 0)
    assert track is not None
    first, last = track.blame(0), track.blame(9)
    assert first is not None
    assert last is not None
    assert (first.start, first.end, first.editor) == (0, 1, ALICE)
    assert (last.start, last.end, last.editor) == (8, 9, BOB)
    for frame in (-1, 10):
        with pytest.raises(IndexError):
            track.blame(frame)
    assert [(r.start, r.end) for r in track.blame_range(0, 9)] == [(0, 1), (8, 9)]


def test_a_bout_names_everyone_with_a_frame_in_it_and_nobody_else() -> None:
    """Down to one frame at either end."""
    document = LabelDocument.new("v.mp4", 10)
    document.set_label("g", 0, 2, 5, LabelValue.BEHAVIOR, ALICE)
    document.set_label("g", 0, 5, 5, LabelValue.BEHAVIOR, BOB)
    document.set_label("g", 0, 6, 6, LabelValue.NOT_BEHAVIOR, AGENT)
    [bout, other] = document.bouts()
    assert bout.editors == {ALICE, BOB}
    assert other.editors == {AGENT}


def test_a_document_can_name_as_many_editors_as_the_index_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One more is refused: its index would be another editor's."""
    monkeypatch.setattr(track_module, "_MAX_EDITORS", 2)
    table = EditorTable([ALICE, BOB])
    with pytest.raises(OverflowError):
        table.index(AGENT)
    assert list(table) == [ALICE, BOB]
