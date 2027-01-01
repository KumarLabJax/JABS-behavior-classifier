"""Tests for LabelDocument: reading, editing and the attribution rules of ADR 0004."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import numpy as np
import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    ABSENT,
    AgentEditError,
    AgentPolicy,
    AnnotationStoreError,
    Bout,
    EditOp,
    Editor,
    EditResult,
    LabelDocument,
    LabelEdit,
    LabelFilter,
    LabelRun,
    LabelValue,
    RemapCollision,
    TimelineAnnotation,
    TrackKey,
    decode_jsonl,
    encode_jsonl,
    from_v1,
)

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR
NONE = LabelValue.NONE

CLAUDE = "claude-code/claude-opus-5-5"
MCP = "jabs-mcp/claude-opus-5-5"

ALICE = Editor("alice")
BOB = Editor("bob")
CAROL = Editor("carol")
CLAUDE_FOR_ALICE = Editor.agent_for(agent=CLAUDE, user="alice")
MCP_FOR_ALICE = Editor.agent_for(agent=MCP, user="alice")
CLAUDE_FOR_BOB = Editor.agent_for(agent=CLAUDE, user="bob")


def _doc(num_frames: int = 100, *, exclusive: bool = False) -> LabelDocument:
    """Return an empty document."""
    return LabelDocument.new("video1.mp4", num_frames, exclusive=exclusive)


def _runs(
    document: LabelDocument, behavior: str = "g", identity: int = 0
) -> list[tuple[int, int, LabelValue, Editor]]:
    """Return one track's runs, cleared ones included, as plain tuples."""
    return [
        (r.start, r.end, r.value, r.editor)
        for r in document.runs(behavior, identity, include_cleared=True)
    ]


def _annotation(annotation_id: str = "a1", start: int = 0, end: int = 5, **kwargs: object):
    """Return a timeline annotation."""
    return TimelineAnnotation(
        annotation_id, start, end, kwargs.pop("tag", "odd"), "#FF0000", **kwargs
    )  # type: ignore[arg-type]


# ---- construction -----------------------------------------------------------------


def test_new_document() -> None:
    """A new document is empty, unversioned and has no base."""
    document = LabelDocument.new("video1.mp4", 100, exclusive=True)

    assert document.video == "video1.mp4"
    assert document.num_frames == 100
    assert document.exclusive
    assert document.pose is None
    assert document.migrated_from is None
    assert document.version == ABSENT
    assert document.base is None
    assert document.is_empty()
    assert document.behaviors() == []
    assert document.tracks() == []


@pytest.mark.parametrize(
    ("video", "num_frames"),
    [("", 10), (None, 10), ("v.mp4", -1), ("v.mp4", 1.5), ("v.mp4", True)],
    ids=["empty-video", "no-video", "negative-frames", "float-frames", "bool-frames"],
)
def test_invalid_document_raises(video: object, num_frames: object) -> None:
    """A document needs a video name and a frame count."""
    with pytest.raises(ValueError):
        LabelDocument(video, num_frames)  # type: ignore[arg-type]


def test_copy_keeps_version_and_base_but_snapshot_does_not() -> None:
    """copy() is the document as loaded; snapshot() is only its content."""
    document = _doc()
    document.set_label("g", 0, 1, 2, B, ALICE)
    document.version = "abc"
    document.base = _doc()

    copy = document.copy()
    snapshot = document.snapshot()

    assert copy.version == "abc"
    assert copy.base is document.base
    assert snapshot.version == ABSENT
    assert snapshot.base is None
    assert copy.content_equals(document)
    assert snapshot.content_equals(document)


def test_copy_is_independent() -> None:
    """Editing a copy leaves the original alone."""
    document = _doc()
    document.set_label("g", 0, 1, 2, B, ALICE)
    before = encode_jsonl(document)

    copy = document.copy()
    copy.set_label("g", 0, 1, 5, NB, BOB)
    copy.upsert_annotation(_annotation(), BOB)

    assert encode_jsonl(document) == before


# ---- set_label: people --------------------------------------------------------------


def test_set_label_records_the_editor() -> None:
    """Every write names its editor, frame by frame."""
    document = _doc()

    result = document.set_label("g", 0, 10, 20, B, ALICE)

    assert result == EditResult(frames_changed=11, frames_skipped=0)
    assert _runs(document) == [(10, 20, B, ALICE)]
    assert document.blame("g", 0, 15) == LabelRun("g", 0, 10, 20, B, ALICE)


def test_person_write_restamps_unchanged_values() -> None:
    """A person's write re-stamps every frame, even where the value is unchanged."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    result = document.set_label("g", 0, 15, 25, B, BOB)

    assert result.frames_changed == 11
    assert _runs(document) == [(10, 14, B, ALICE), (15, 25, B, BOB)]


def test_rewriting_ones_own_label_changes_nothing() -> None:
    """Writing the same value as the same person is not a change."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    assert document.set_label("g", 0, 10, 20, B, ALICE).frames_changed == 0


def test_adjacent_runs_by_one_editor_coalesce() -> None:
    """Runs are maximal: neighboring frames with the same value and editor are one run."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 0, 21, 30, B, ALICE)

    assert _runs(document) == [(10, 30, B, ALICE)]


def test_set_label_with_mask_writes_only_masked_frames() -> None:
    """mask is a full-length array; frames where it is False are left alone."""
    document = _doc(20)
    document.set_label("g", 0, 0, 19, NB, BOB)
    mask = np.zeros(20, dtype=bool)
    mask[5:8] = True
    mask[15:] = True  # outside the span below, so ignored

    result = document.set_label("g", 0, 0, 9, B, ALICE, mask=mask)

    assert result.frames_changed == 3
    assert _runs(document) == [(0, 4, NB, BOB), (5, 7, B, ALICE), (8, 19, NB, BOB)]


def test_set_label_mask_must_cover_the_video() -> None:
    """A mask of the wrong length is refused."""
    document = _doc(20)

    with pytest.raises(ValueError, match="mask"):
        document.set_label("g", 0, 0, 9, B, ALICE, mask=np.ones(10, dtype=bool))


@pytest.mark.parametrize(
    ("behavior", "identity", "start", "end", "value"),
    [
        ("g", 0, 10, 5, B),
        ("g", 0, -1, 5, B),
        ("g", 0, 0, 100, B),
        ("g", -1, 0, 5, B),
        ("g", True, 0, 5, B),
        ("g", 0, 0.0, 5, B),
        ("", 0, 0, 5, B),
        ("g", 0, 0, 5, NONE),
        ("g", 0, 0, 5, 7),
    ],
    ids=[
        "reversed",
        "negative-start",
        "past-the-end",
        "negative-identity",
        "bool-identity",
        "float-start",
        "empty-behavior",
        "none-value",
        "unknown-value",
    ],
)
def test_set_label_rejects_invalid_input(
    behavior: str, identity: int, start: int, end: int, value: LabelValue
) -> None:
    """Invalid spans, identities, behaviors and values raise ValueError and change nothing."""
    document = _doc()

    with pytest.raises(ValueError):
        document.set_label(behavior, identity, start, end, value, ALICE)
    assert document.is_empty()


@pytest.mark.parametrize(
    "editor",
    [Editor("alice", proposed_by=CLAUDE), Editor("alice", legacy=True)],
    ids=["proposed-by", "legacy"],
)
def test_writers_cannot_claim_label_only_fields(editor: Editor) -> None:
    """proposed_by and legacy are the document's to set, never a writer's."""
    with pytest.raises(ValueError):
        _doc().set_label("g", 0, 0, 5, B, editor)


def test_editor_must_be_an_editor() -> None:
    """A bare user name is not an editor."""
    with pytest.raises(TypeError):
        _doc().set_label("g", 0, 0, 5, B, "alice")  # type: ignore[arg-type]


# ---- set_label: agents --------------------------------------------------------------


def test_agent_write_restamps_only_changed_values() -> None:
    """An agent's write re-stamps only frames whose value it changes."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    result = document.set_label("g", 0, 5, 25, B, MCP_FOR_ALICE)

    assert result == EditResult(frames_changed=10, frames_skipped=0)
    assert _runs(document) == [
        (5, 9, B, MCP_FOR_ALICE),
        (10, 20, B, CLAUDE_FOR_ALICE),
        (21, 25, B, MCP_FOR_ALICE),
    ]


def test_agent_skips_a_persons_labels() -> None:
    """By default an agent leaves a person's frames alone and reports them."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    result = document.set_label("g", 0, 0, 30, NB, CLAUDE_FOR_ALICE)

    assert result == EditResult(frames_changed=20, frames_skipped=11)
    assert _runs(document) == [
        (0, 9, NB, CLAUDE_FOR_ALICE),
        (10, 20, B, ALICE),
        (21, 30, NB, CLAUDE_FOR_ALICE),
    ]


def test_agent_agreeing_with_a_person_is_not_skipped() -> None:
    """frames_skipped counts only person-labeled frames whose value would have changed."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    result = document.set_label("g", 0, 15, 25, B, CLAUDE_FOR_ALICE)

    assert result == EditResult(frames_changed=5, frames_skipped=0)
    assert _runs(document) == [(10, 20, B, ALICE), (21, 25, B, CLAUDE_FOR_ALICE)]


def test_agent_skip_counts_only_masked_frames() -> None:
    """With a mask, frames outside it are neither written nor skipped."""
    document = _doc(20)
    document.set_label("g", 0, 0, 19, B, ALICE)
    mask = np.zeros(20, dtype=bool)
    mask[:4] = True

    result = document.set_label("g", 0, 0, 19, NB, CLAUDE_FOR_ALICE, mask=mask)

    assert result == EditResult(frames_changed=0, frames_skipped=4)


def test_overwrite_human_lets_an_agent_change_a_persons_labels() -> None:
    """overwrite_human lets the agent write, but re-stamps only changed values."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 0, 21, 30, NB, ALICE)

    result = document.set_label("g", 0, 10, 30, B, CLAUDE_FOR_ALICE, overwrite_human=True)

    assert result == EditResult(frames_changed=10, frames_skipped=0)
    assert _runs(document) == [(10, 20, B, ALICE), (21, 30, B, CLAUDE_FOR_ALICE)]


def test_agent_skips_legacy_labels() -> None:
    """Legacy labels count as a person's, because they may be."""
    document, _ = from_v1(
        {
            "file": "video1.mp4",
            "num_frames": 100,
            "labeler": "gbeane",
            "unfragmented_labels": {"0": {"g": [{"start": 10, "end": 20, "present": True}]}},
        }
    )

    result = document.set_label("g", 0, 0, 30, NB, CLAUDE_FOR_ALICE)

    assert result.frames_skipped == 11
    assert document.labels("g", 0)[10:21].tolist() == [B] * 11


def test_agent_skips_confirmed_proposals() -> None:
    """A confirmed proposal is a person's label, so agents leave it alone."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, CLAUDE_FOR_ALICE)
    document.confirm("g", 0, 10, 20, ALICE)

    result = document.set_label("g", 0, 10, 20, NB, MCP_FOR_ALICE)

    assert result == EditResult(frames_changed=0, frames_skipped=11)


def test_agent_may_label_cleared_frames() -> None:
    """Cleared frames are not labels, so an agent may label them."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 10, 20, ALICE)

    result = document.set_label("g", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    assert result == EditResult(frames_changed=11, frames_skipped=0)
    assert _runs(document) == [(10, 20, B, CLAUDE_FOR_ALICE)]


def test_agent_does_not_skip_other_behaviors_in_a_non_exclusive_document() -> None:
    """Without the multi-class rule, a person's label on another behavior is no obstacle."""
    document = _doc()
    document.set_label("rearing", 0, 10, 20, B, ALICE)

    result = document.set_label("grooming", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    assert result == EditResult(frames_changed=11, frames_skipped=0)
    assert _runs(document, "rearing") == [(10, 20, B, ALICE)]


def test_agent_does_not_skip_other_identities() -> None:
    """A person's label on another identity is no obstacle."""
    document = _doc(100, exclusive=True)
    document.set_label("g", 1, 10, 20, B, ALICE)

    assert document.set_label("g", 0, 10, 20, B, CLAUDE_FOR_ALICE).frames_skipped == 0


# ---- exclusive (multi-class) documents ---------------------------------------------


def test_not_behavior_is_refused_in_an_exclusive_document() -> None:
    """'Not walking' does not say which class the frames are; label 'None' instead."""
    document = _doc(exclusive=True)

    with pytest.raises(ValueError, match="None"):
        document.set_label("walking", 0, 0, 5, NB, ALICE)
    document.set_label("None", 0, 0, 5, B, ALICE)

    assert _runs(document, "None") == [(0, 5, B, ALICE)]


def test_exclusive_behavior_write_removes_other_labels_without_markers() -> None:
    """Replacing one class with another leaves no marker on the replaced track."""
    document = _doc(exclusive=True)
    document.set_label("rearing", 0, 10, 20, B, BOB)

    document.set_label("grooming", 0, 15, 25, B, ALICE)

    assert _runs(document, "rearing") == [(10, 14, B, BOB)]
    assert _runs(document, "grooming") == [(15, 25, B, ALICE)]


def test_exclusive_write_drops_markers_on_other_tracks() -> None:
    """There is at most one marker per identity and frame, and none under a label."""
    document = _doc(exclusive=True)
    document.set_label("rearing", 0, 10, 20, B, BOB)
    document.clear("rearing", 0, 10, 20, BOB)

    document.set_label("grooming", 0, 10, 20, B, ALICE)

    assert _runs(document, "rearing") == []
    assert _runs(document, "grooming") == [(10, 20, B, ALICE)]


def test_exclusive_clear_drops_markers_on_other_tracks() -> None:
    """Clearing one track drops the identity's other markers over the same frames."""
    # a line merge can leave a marker on one class under another class's label
    document = decode_jsonl(
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"grooming","identity":0,"start":50,"end":70,"cleared":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":50,"end":60,"present":true,"editor":"bob"}\n',
        exclusive=True,
    )

    document.clear("rearing", 0, 50, 60, CAROL)

    assert _runs(document, "rearing") == [(50, 60, NONE, CAROL)]
    assert _runs(document, "grooming") == [(61, 70, NONE, ALICE)]


def test_non_exclusive_clear_keeps_markers_on_other_tracks() -> None:
    """Without the multi-class rule, each track keeps its own markers."""
    document = decode_jsonl(
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"grooming","identity":0,"start":50,"end":70,"cleared":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":50,"end":60,"present":true,"editor":"bob"}\n'
    )

    document.clear("rearing", 0, 50, 60, CAROL)

    assert _runs(document, "grooming") == [(50, 70, NONE, ALICE)]


def test_exclusive_agent_skips_a_persons_label_on_any_behavior() -> None:
    """In a multi-class project a person's label of the identity with any behavior is kept."""
    document = _doc(exclusive=True)
    document.set_label("rearing", 0, 10, 20, B, ALICE)

    result = document.set_label("grooming", 0, 0, 30, B, CLAUDE_FOR_ALICE)

    assert result.frames_skipped == 11
    assert _runs(document, "rearing") == [(10, 20, B, ALICE)]
    assert _runs(document, "grooming") == [
        (0, 9, B, CLAUDE_FOR_ALICE),
        (21, 30, B, CLAUDE_FOR_ALICE),
    ]
    assert document.validate() == []


def test_exclusive_agent_skips_a_persons_background_label() -> None:
    """A person's 'None' (background) label also stops an agent."""
    document = _doc(exclusive=True)
    document.set_label("None", 0, 10, 20, B, ALICE)

    result = document.set_label("grooming", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    assert result == EditResult(frames_changed=0, frames_skipped=11)


def test_exclusive_agent_replaces_another_agents_label() -> None:
    """An agent may replace an agent's label on another behavior."""
    document = _doc(exclusive=True)
    document.set_label("rearing", 0, 10, 20, B, MCP_FOR_ALICE)

    result = document.set_label("grooming", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    assert result.frames_skipped == 0
    assert _runs(document, "rearing") == []
    assert _runs(document, "grooming") == [(10, 20, B, CLAUDE_FOR_ALICE)]


def test_exclusive_overwrite_human_replaces_a_persons_other_behavior() -> None:
    """With overwrite_human, an agent's class replaces a person's other class."""
    document = _doc(exclusive=True)
    document.set_label("rearing", 0, 10, 20, B, ALICE)

    document.set_label("grooming", 0, 10, 20, B, CLAUDE_FOR_ALICE, overwrite_human=True)

    assert _runs(document, "rearing") == []
    assert _runs(document, "grooming") == [(10, 20, B, CLAUDE_FOR_ALICE)]


def test_not_behavior_runs_from_before_multi_class_stay_valid() -> None:
    """Old NOT_BEHAVIOR runs are kept and read in an exclusive document."""
    text = (
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"walking","identity":0,"start":0,"end":9,"present":false,"editor":"alice"}\n'
    )

    document = decode_jsonl(text, exclusive=True)

    assert _runs(document, "walking") == [(0, 9, NB, ALICE)]
    assert document.validate() == []


def test_validate_reports_frames_with_two_behaviors() -> None:
    """A line merge can leave two classes on one frame; validate() reports it."""
    text = (
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"grooming","identity":0,"start":10,"end":20,"present":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":15,"end":30,"present":true,"editor":"bob"}\n'
        '{"behavior":"rearing","identity":1,"start":15,"end":30,"present":true,"editor":"bob"}\n'
    )

    problems = decode_jsonl(text, exclusive=True).validate()

    assert len(problems) == 1
    assert "identity 0" in problems[0]
    assert "15-20" in problems[0]
    assert "grooming" in problems[0]
    assert "rearing" in problems[0]
    assert decode_jsonl(text, exclusive=False).validate() == []


# ---- clear and cleared runs ---------------------------------------------------------


def test_clear_leaves_a_marker_naming_who_cleared() -> None:
    """Removing a label records who removed it."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    result = document.clear("g", 0, 15, 30, BOB)

    assert result == EditResult(frames_changed=6, frames_skipped=0)
    assert _runs(document) == [(10, 14, B, ALICE), (15, 20, NONE, BOB)]
    assert document.blame("g", 0, 17) == LabelRun("g", 0, 15, 20, NONE, BOB)
    assert document.blame("g", 0, 25) is None


def test_cleared_frames_are_never_labels() -> None:
    """Cleared frames are unlabeled for labels, runs, bouts, counts and listings."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 10, 20, BOB)

    assert (document.labels("g", 0) == NONE).all()
    assert list(document.runs()) == []
    assert list(document.bouts()) == []
    assert document.editors() == {}
    assert document.behaviors() == []
    assert document.identities() == []
    assert document.behaviors(include_cleared=True) == ["g"]
    assert document.identities(include_cleared=True) == [0]
    assert document.track("g", 0) is not None
    assert not document.is_empty()


def test_clearing_unlabeled_frames_changes_nothing() -> None:
    """Only removing a label creates a marker."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    assert document.clear("g", 0, 30, 40, BOB) == EditResult()
    assert document.clear("h", 0, 30, 40, BOB) == EditResult()
    assert _runs(document) == [(10, 20, B, ALICE)]
    assert _runs(document, "h") == []


def test_clearing_cleared_frames_keeps_the_first_marker() -> None:
    """The marker keeps naming whoever removed the label."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 10, 20, BOB)

    assert document.clear("g", 0, 10, 20, CAROL) == EditResult()
    assert _runs(document) == [(10, 20, NONE, BOB)]


def test_a_new_label_replaces_a_marker() -> None:
    """The new label names its editor, so no marker is left under it."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 10, 20, BOB)

    document.set_label("g", 0, 12, 18, NB, CAROL)

    assert _runs(document) == [(10, 11, NONE, BOB), (12, 18, NB, CAROL), (19, 20, NONE, BOB)]


def test_replacing_a_label_leaves_no_marker() -> None:
    """Replacing one value with another on a track is not a clear."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    document.set_label("g", 0, 10, 20, NB, BOB)

    assert _runs(document) == [(10, 20, NB, BOB)]


def test_agent_clear_skips_a_persons_labels() -> None:
    """An agent's clear leaves a person's labels and reports them."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 0, 21, 30, B, CLAUDE_FOR_ALICE)

    result = document.clear("g", 0, 0, 99, MCP_FOR_ALICE)

    assert result == EditResult(frames_changed=10, frames_skipped=11)
    assert _runs(document) == [(10, 20, B, ALICE), (21, 30, NONE, MCP_FOR_ALICE)]


def test_agent_clear_with_overwrite_human() -> None:
    """overwrite_human lets an agent remove a person's labels; its marker names the agent."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    result = document.clear("g", 0, 10, 20, CLAUDE_FOR_ALICE, overwrite_human=True)

    assert result == EditResult(frames_changed=11, frames_skipped=0)
    assert _runs(document) == [(10, 20, NONE, CLAUDE_FOR_ALICE)]


def test_drop_unshared_clears_with_no_reference_drops_every_marker() -> None:
    """With no committed version, every marker goes and every label stays."""
    document = _doc()
    document.set_label("g", 0, 10, 30, B, ALICE)
    document.clear("g", 0, 10, 20, BOB)

    assert document.drop_unshared_clears(None) == 11
    assert _runs(document) == [(21, 30, B, ALICE)]


def test_drop_unshared_clears_keeps_markers_the_reference_explains() -> None:
    """A marker stays where the reference has a label or a marker on those frames."""
    reference = _doc()
    reference.set_label("g", 0, 10, 20, B, ALICE)
    reference.set_label("g", 0, 40, 50, B, ALICE)
    reference.clear("g", 0, 40, 50, ALICE)
    document = reference.copy()
    # painted by mistake after the reference, then erased
    document.set_label("g", 0, 60, 70, B, BOB)
    document.set_label("h", 0, 60, 70, B, BOB)
    document.clear("g", 0, 0, 99, BOB)
    document.clear("h", 0, 0, 99, BOB)

    dropped = document.drop_unshared_clears(reference)

    assert dropped == 22
    assert _runs(document) == [(10, 20, NONE, BOB), (40, 50, NONE, ALICE)]
    assert _runs(document, "h") == []


def test_painting_and_erasing_by_mistake_leaves_nothing() -> None:
    """After drop_unshared_clears, a label painted and erased since the reference is gone."""
    reference = _doc()
    reference.set_label("g", 0, 10, 20, B, ALICE)
    document = reference.copy()
    document.set_label("g", 0, 50, 60, B, BOB)
    document.clear("g", 0, 50, 60, BOB)

    document.drop_unshared_clears(reference)

    assert encode_jsonl(document) == encode_jsonl(reference)


# ---- confirm and proposed_by --------------------------------------------------------


def test_adr_example_agent_proposes_person_confirms() -> None:
    """The ADR's example: the file diff, blame, and one bout before and after."""
    document = LabelDocument.new("video1.mp4", 108150)
    gbeane = Editor("gbeane")
    agent = Editor.agent_for(agent=CLAUDE, user="gbeane")
    document.set_label("grooming", 0, 3828, 4045, NB, gbeane)
    document.set_label("grooming", 0, 4048, 4600, B, gbeane)
    document.set_label("grooming", 0, 4601, 5048, B, agent)
    before = encode_jsonl(document).splitlines()[1:]
    bouts_before = list(document.bouts("grooming", 0))

    changed = document.confirm("grooming", 0, 4601, 5048, gbeane)

    after = encode_jsonl(document).splitlines()[1:]
    bouts_after = list(document.bouts("grooming", 0))
    assert changed == 448
    assert before == [
        '{"behavior":"grooming","identity":0,"start":3828,"end":4045,"present":false,"editor":"gbeane"}',
        '{"behavior":"grooming","identity":0,"start":4048,"end":4600,"present":true,"editor":"gbeane"}',
        '{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,"editor":"gbeane","agent":"claude-code/claude-opus-5-5"}',
    ]
    assert after[:2] == before[:2]
    assert after[2] == (
        '{"behavior":"grooming","identity":0,"start":4601,"end":5048,"present":true,'
        '"editor":"gbeane","proposed_by":"claude-code/claude-opus-5-5"}'
    )
    assert [(b.start, b.end) for b in bouts_before] == [(3828, 4045), (4048, 5048)]
    assert [(b.start, b.end) for b in bouts_after] == [(3828, 4045), (4048, 5048)]
    assert bouts_before[1].mixed
    assert not bouts_after[1].mixed


def test_confirm_refuses_an_agent() -> None:
    """An agent cannot confirm labels."""
    document = _doc()
    document.set_label("g", 0, 0, 5, B, CLAUDE_FOR_ALICE)

    with pytest.raises(ValueError, match="agent"):
        document.confirm("g", 0, 0, 5, MCP_FOR_ALICE)


def test_confirm_leaves_cleared_frames_alone() -> None:
    """Confirming re-stamps labels, never markers."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.clear("g", 0, 5, 9, CLAUDE_FOR_ALICE)

    changed = document.confirm("g", 0, 0, 20, BOB)

    assert changed == 5
    assert _runs(document) == [
        (0, 4, B, Editor("bob", proposed_by=CLAUDE)),
        (5, 9, NONE, CLAUDE_FOR_ALICE),
    ]


def test_confirm_a_persons_own_label_changes_nothing() -> None:
    """Confirming your own label has nothing to re-stamp."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    assert document.confirm("g", 0, 0, 9, ALICE) == 0
    assert document.confirm("missing", 0, 0, 9, ALICE) == 0


def test_confirm_another_persons_label_restamps_without_proposed_by() -> None:
    """Confirming a person's label makes it the confirmer's, with nobody proposing."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    assert document.confirm("g", 0, 0, 9, BOB) == 10
    assert _runs(document) == [(0, 9, B, BOB)]


def test_confirm_legacy_labels_makes_them_a_persons() -> None:
    """A confirmed legacy label is no longer legacy."""
    document, _ = from_v1(
        {
            "file": "video1.mp4",
            "num_frames": 100,
            "unfragmented_labels": {"0": {"g": [{"start": 0, "end": 9, "present": True}]}},
        }
    )

    document.confirm("g", 0, 0, 9, ALICE)

    assert _runs(document) == [(0, 9, B, ALICE)]


def test_person_write_keeping_a_proposal_confirms_it() -> None:
    """Any value-preserving write by a person confirms an agent's proposal."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)

    document.set_label("g", 0, 0, 9, B, ALICE)

    assert _runs(document) == [(0, 9, B, Editor("alice", proposed_by=CLAUDE))]


def test_person_changing_a_proposal_drops_proposed_by() -> None:
    """A write that changes the value makes the label the person's own."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)

    document.set_label("g", 0, 0, 4, NB, ALICE)

    assert _runs(document) == [(0, 4, NB, ALICE), (5, 9, B, CLAUDE_FOR_ALICE)]


def test_proposed_by_survives_value_preserving_writes_by_people() -> None:
    """proposed_by stays for as long as people's writes keep the value."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.confirm("g", 0, 0, 9, ALICE)

    document.set_label("g", 0, 0, 9, B, BOB)

    assert _runs(document) == [(0, 9, B, Editor("bob", proposed_by=CLAUDE))]
    document.set_label("g", 0, 0, 4, NB, BOB)
    assert _runs(document) == [(0, 4, NB, BOB), (5, 9, B, Editor("bob", proposed_by=CLAUDE))]


def test_confirmed_proposal_stays_a_separate_run() -> None:
    """A confirmed run does not join the person's own runs beside it."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)
    document.set_label("g", 0, 10, 19, B, CLAUDE_FOR_ALICE)
    document.confirm("g", 0, 10, 19, ALICE)

    assert _runs(document) == [(0, 9, B, ALICE), (10, 19, B, Editor("alice", proposed_by=CLAUDE))]
    assert [(b.start, b.end, b.mixed) for b in document.bouts()] == [(0, 19, False)]


def test_clearing_a_confirmed_proposal_names_the_plain_person() -> None:
    """A marker never carries proposed_by."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.confirm("g", 0, 0, 9, ALICE)

    document.clear("g", 0, 0, 9, BOB)

    assert _runs(document) == [(0, 9, NONE, BOB)]


# ---- reading with filters and masks -------------------------------------------------


def _mixed_document() -> LabelDocument:
    """Return a document with a bout made by a person and an agent, and a not-behavior run."""
    document = _doc(40)
    document.set_label("g", 0, 0, 9, B, ALICE)
    document.set_label("g", 0, 10, 19, B, CLAUDE_FOR_BOB)
    document.set_label("g", 0, 20, 29, NB, BOB)
    document.set_label("g", 0, 30, 35, B, ALICE)
    document.clear("g", 0, 30, 35, ALICE)
    return document


def test_editors_counts_labeled_frames() -> None:
    """editors() counts labels, not markers, per editor."""
    assert _mixed_document().editors() == {ALICE: 10, CLAUDE_FOR_BOB: 10, BOB: 10}


def test_labels_with_a_filter() -> None:
    """Frames the filter rejects read NONE."""
    values = _mixed_document().labels("g", 0, label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE))

    assert values.dtype == np.int8
    assert values.tolist() == [B] * 10 + [NONE] * 10 + [NB] * 10 + [NONE] * 10


def test_labels_with_a_mask() -> None:
    """Frames the identity mask excludes read NONE, as format 1's masked labels did."""
    mask = np.ones(40, dtype=bool)
    mask[5:15] = False

    values = _mixed_document().labels("g", 0, mask=mask)

    assert values.tolist() == [B] * 5 + [NONE] * 10 + [B] * 5 + [NB] * 10 + [NONE] * 10


def test_labels_of_a_missing_track() -> None:
    """A track with no labels reads NONE everywhere."""
    assert (_mixed_document().labels("other", 3) == NONE).all()


def test_labels_returns_a_copy() -> None:
    """Changing the returned array does not change the document."""
    document = _mixed_document()
    values = document.labels("g", 0)
    values[:] = NB

    assert document.labels("g", 0)[0] == B


def test_runs_with_a_filter_and_mask() -> None:
    """runs() applies the filter, then the mask."""
    document = _mixed_document()
    mask = np.ones(40, dtype=bool)
    mask[3] = False

    runs = list(document.runs(label_filter=LabelFilter(users=frozenset({"alice"})), mask=mask))

    assert [(r.start, r.end) for r in runs] == [(0, 2), (4, 9)]


def test_bouts_follow_the_filter() -> None:
    """Bouts are joined after the filter, so excluding an agent shortens a mixed bout."""
    document = _mixed_document()

    all_bouts = [(b.start, b.end, b.value) for b in document.bouts()]
    people = [
        (b.start, b.end, b.value)
        for b in document.bouts(label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE))
    ]

    assert all_bouts == [(0, 19, B), (20, 29, NB)]
    assert people == [(0, 9, B), (20, 29, NB)]


def test_bouts_follow_the_mask() -> None:
    """A mask splits bouts, as format 1's masked blocks were split."""
    mask = np.ones(40, dtype=bool)
    mask[5] = False

    bouts = [(b.start, b.end) for b in _mixed_document().bouts("g", 0, mask=mask)]

    assert bouts == [(0, 4), (6, 19), (20, 29)]


def test_runs_selection_and_order() -> None:
    """runs() yields canonical order, by behavior, identity (as an integer) and start."""
    document = _doc()
    for behavior, identity in [("b", 10), ("a", 2), ("b", 2), ("B", 0), ("a", 10)]:
        document.set_label(behavior, identity, 0, 0, B, ALICE)

    keys = [(r.behavior, r.identity) for r in document.runs()]

    assert keys == [("B", 0), ("a", 2), ("a", 10), ("b", 2), ("b", 10)]
    assert [r.identity for r in document.runs("a")] == [2, 10]
    assert [r.behavior for r in document.runs(identity=2)] == ["a", "b"]
    assert document.behaviors() == ["B", "a", "b"]
    assert document.identities() == [0, 2, 10]
    assert document.identities("b") == [2, 10]


def test_blame_outside_the_video_raises() -> None:
    """A frame outside the video is an error."""
    with pytest.raises(IndexError):
        _doc().blame("g", 0, 100)
    assert _doc().blame("g", 0, 0) is None


# ---- capture and restore ------------------------------------------------------------


def _undo_scenario() -> tuple[LabelDocument, object, object]:
    """Return a document, a capture before an edit, and one after it.

    Before: grooming 10-20 by alice and a marker 30-35 by bob; rearing 40-45 by bob.
    The edit: an agent labels 0-50 grooming and clears rearing.
    """
    document = _doc()
    document.set_label("grooming", 0, 10, 20, B, ALICE)
    document.set_label("grooming", 0, 30, 35, B, BOB)
    document.clear("grooming", 0, 30, 35, BOB)
    document.set_label("rearing", 0, 40, 45, B, CLAUDE_FOR_BOB)
    document.set_label("grooming", 1, 0, 50, B, BOB)
    spans = [(0, 25), (26, 50)]
    before = document.capture(0, spans)
    document.set_label("grooming", 0, 0, 50, NB, CLAUDE_FOR_ALICE)
    document.clear("rearing", 0, 0, 50, CLAUDE_FOR_ALICE)
    document.set_label("walking", 0, 0, 3, B, CLAUDE_FOR_ALICE)
    after = document.capture(0, spans)
    return document, before, after


def test_restore_puts_back_values_editors_and_markers() -> None:
    """Undo restores the original attribution, not the undoer's."""
    document = _doc()
    document.set_label("grooming", 0, 10, 20, B, ALICE)
    document.set_label("grooming", 0, 30, 35, B, BOB)
    document.clear("grooming", 0, 30, 35, BOB)
    document.set_label("rearing", 0, 40, 45, B, CLAUDE_FOR_BOB)
    document.set_label("grooming", 1, 0, 50, B, BOB)
    original = encode_jsonl(document)
    patch = document.capture(0, [(0, 25), (26, 50)])
    document.set_label("grooming", 0, 0, 50, NB, CLAUDE_FOR_ALICE)
    document.clear("rearing", 0, 0, 50, CLAUDE_FOR_ALICE)
    document.set_label("walking", 0, 0, 3, B, CLAUDE_FOR_ALICE)

    assert document.restore(patch) is True

    assert encode_jsonl(document) == original


def test_restore_with_matching_expected() -> None:
    """With expected matching the frames, the patch is restored."""
    document, before, after = _undo_scenario()

    assert document.restore(before, expected=after) is True  # type: ignore[arg-type]
    assert _runs(document, "grooming") == [(10, 20, B, ALICE), (30, 35, NONE, BOB)]
    assert _runs(document, "walking") == []


def test_restore_refuses_when_someone_changed_the_frames() -> None:
    """An undo never removes someone else's later work."""
    document, before, after = _undo_scenario()
    document.set_label("grooming", 0, 45, 46, B, CAROL)
    changed = encode_jsonl(document)

    assert document.restore(before, expected=after) is False  # type: ignore[arg-type]
    assert encode_jsonl(document) == changed


def test_restore_refuses_when_only_attribution_changed() -> None:
    """A confirmation, which changes no value, still counts as a change."""
    document, before, after = _undo_scenario()
    document.confirm("grooming", 0, 0, 50, CAROL)

    assert document.restore(before, expected=after) is False  # type: ignore[arg-type]


def test_restore_refuses_when_a_track_was_added() -> None:
    """A behavior labeled in the spans since the capture counts as a difference."""
    document, before, after = _undo_scenario()
    document.set_label("sniffing", 0, 5, 6, B, CAROL)

    assert document.restore(before, expected=after) is False  # type: ignore[arg-type]


def test_restore_ignores_changes_outside_the_spans() -> None:
    """Edits to other identities or frames do not block an undo."""
    document, before, after = _undo_scenario()
    document.set_label("grooming", 0, 60, 70, B, CAROL)
    document.set_label("grooming", 2, 0, 50, B, CAROL)

    assert document.restore(before, expected=after) is True  # type: ignore[arg-type]
    assert _runs(document, "grooming")[-1] == (60, 70, B, CAROL)


def test_restore_into_a_reloaded_document() -> None:
    """A patch holds editors, not table indices, so it fits the video loaded again."""
    document, before, after = _undo_scenario()
    reloaded = decode_jsonl(encode_jsonl(document))

    assert reloaded.restore(before, expected=after) is True  # type: ignore[arg-type]
    assert _runs(reloaded, "grooming") == [(10, 20, B, ALICE), (30, 35, NONE, BOB)]
    assert _runs(reloaded, "rearing") == [(40, 45, B, CLAUDE_FOR_BOB)]


def test_restore_expected_must_cover_the_same_frames() -> None:
    """expected must be a capture of the same identity and spans."""
    document, before, _ = _undo_scenario()

    with pytest.raises(ValueError):
        document.restore(before, expected=document.capture(0, [(0, 25)]))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        document.restore(before, expected=document.capture(1, [(0, 25), (26, 50)]))  # type: ignore[arg-type]


def test_a_patch_of_some_behaviors_leaves_the_others_alone() -> None:
    """Labels made on another behavior since neither block the restore nor change."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    before = document.capture(0, [(10, 20)], behaviors=["g"])
    document.set_label("g", 0, 10, 20, NB, BOB)
    after = document.capture(0, [(10, 20)], behaviors=["g"])
    document.set_label("rear", 0, 12, 18, B, CLAUDE_FOR_BOB)

    assert document.restore(before, expected=after)

    assert _runs(document) == [(10, 20, B, ALICE)]
    assert _runs(document, "rear") == [(12, 18, B, CLAUDE_FOR_BOB)]
    with pytest.raises(ValueError, match="behaviors"):
        document.restore(before, expected=document.capture(0, [(10, 20)]))


@pytest.mark.parametrize("generated", ["neither", "source", "destination"])
def test_merge_from_matches_annotations_that_had_no_id(generated: str) -> None:
    """An id made for one changes with its description, so its frames and tag decide."""
    made, own = str(uuid.uuid5(uuid.NAMESPACE_URL, "x")), str(uuid.uuid4())
    destination, source = _doc(), _doc()
    destination.upsert_annotation(
        _annotation(made if generated == "destination" else own, tag="Shake"), ALICE
    )
    source_id = made if generated == "source" else str(uuid.uuid4())
    source.upsert_annotation(_annotation(source_id, tag="shake"), BOB)

    destination.merge_from(source, MergeStrategy.DESTINATION_WINS)

    editors = [a.editor for a in destination.annotations()]
    assert sorted(e.user for e in editors) == (
        ["alice", "bob"] if generated == "neither" else ["alice"]
    )


def test_capture_rejects_bad_spans() -> None:
    """Spans must lie inside the video."""
    with pytest.raises(ValueError):
        _doc().capture(0, [(90, 100)])
    with pytest.raises(ValueError):
        _doc().capture(-1, [(0, 1)])


def test_patch_state() -> None:
    """A patch exposes what it holds per behavior and span."""
    document = _doc()
    document.set_label("g", 0, 2, 3, B, ALICE)
    patch = document.capture(0, [(0, 4)])

    values, editors = patch.state("g", 0)
    other_values, other_editors = patch.state("missing", 0)

    assert patch.identity == 0
    assert patch.spans == ((0, 4),)
    assert patch.behaviors == frozenset({"g"})
    assert values.tolist() == [NONE, NONE, B, B, NONE]
    assert editors == [None, None, ALICE, ALICE, None]
    assert (other_values == NONE).all()
    assert other_editors == [None] * 5


# ---- apply ---------------------------------------------------------------------------


def test_apply_runs_every_edit_in_order() -> None:
    """A batch is applied edit by edit, and the results add up."""
    document = _doc()
    edits = [
        LabelEdit(EditOp.SET, "g", 0, 0, 9, B),
        LabelEdit(EditOp.SET, "g", 0, 5, 14, NB),
        LabelEdit(EditOp.CLEAR, "g", 0, 12, 14),
        LabelEdit(EditOp.SET, "h", 1, 0, 0, B),
    ]

    result = document.apply(edits, ALICE)

    assert result == EditResult(frames_changed=10 + 10 + 3 + 1)
    assert _runs(document) == [(0, 4, B, ALICE), (5, 11, NB, ALICE), (12, 14, NONE, ALICE)]
    assert _runs(document, "h", 1) == [(0, 0, B, ALICE)]


def test_apply_confirm_edit() -> None:
    """CONFIRM in a batch re-stamps an agent's proposal for a person."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)

    result = document.apply([LabelEdit(EditOp.CONFIRM, "g", 0, 0, 9)], ALICE)

    assert result.frames_changed == 10
    assert _runs(document) == [(0, 9, B, Editor("alice", proposed_by=CLAUDE))]


def test_apply_for_an_agent_reports_skips() -> None:
    """An agent's batch skips a person's frames and says how many."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    result = document.apply(
        [LabelEdit(EditOp.SET, "g", 0, 0, 19, NB), LabelEdit(EditOp.CLEAR, "g", 0, 0, 4)],
        CLAUDE_FOR_ALICE,
    )

    assert result == EditResult(frames_changed=10, frames_skipped=15)


@pytest.mark.parametrize(
    ("bad_edit", "editor", "exclusive"),
    [
        (LabelEdit(EditOp.SET, "g", 0, 0, 5), ALICE, False),
        (LabelEdit(EditOp.SET, "g", 0, 0, 5, NONE), ALICE, False),
        (LabelEdit(EditOp.CLEAR, "g", 0, 0, 5, B), ALICE, False),
        (LabelEdit(EditOp.CONFIRM, "g", 0, 0, 5, B), ALICE, False),
        (LabelEdit(EditOp.SET, "g", 0, 50, 200, B), ALICE, False),
        (LabelEdit(EditOp.SET, "g", -1, 0, 5, B), ALICE, False),
        (LabelEdit(EditOp.SET, "", 0, 0, 5, B), ALICE, False),
        (LabelEdit(EditOp.CONFIRM, "g", 0, 0, 5), CLAUDE_FOR_ALICE, False),
        (LabelEdit(EditOp.SET, "g", 0, 0, 5, NB), ALICE, True),
        ("not an edit", ALICE, False),
    ],
    ids=[
        "set-without-value",
        "set-none",
        "clear-with-value",
        "confirm-with-value",
        "out-of-range",
        "negative-identity",
        "empty-behavior",
        "agent-confirm",
        "exclusive-not-behavior",
        "not-an-edit",
    ],
)
def test_apply_is_all_or_nothing(bad_edit: object, editor: Editor, exclusive: bool) -> None:
    """Every edit is checked first; one invalid edit means none is applied."""
    document = _doc(exclusive=exclusive)
    document.set_label("g", 0, 60, 70, B, ALICE)
    before = encode_jsonl(document)
    edits = [
        LabelEdit(EditOp.SET, "g", 0, 0, 9, B),
        LabelEdit(EditOp.CLEAR, "g", 0, 60, 65),
        bad_edit,
        LabelEdit(EditOp.SET, "h", 0, 0, 9, B),
    ]

    with pytest.raises(ValueError, match="edit 3"):
        document.apply(edits, editor)  # type: ignore[arg-type]

    assert encode_jsonl(document) == before


def test_apply_rejects_a_writer_with_label_only_fields() -> None:
    """A batch is refused, untouched, for an editor that claims proposed_by."""
    document = _doc()

    with pytest.raises(ValueError):
        document.apply([LabelEdit(EditOp.SET, "g", 0, 0, 9, B)], Editor("a", proposed_by=CLAUDE))
    assert document.is_empty()


# ---- remove_where --------------------------------------------------------------------


def test_remove_one_agents_proposals() -> None:
    """remove_where clears an agent's labels, names the remover, and deletes its annotations."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)
    document.set_label("g", 0, 10, 19, B, CLAUDE_FOR_ALICE)
    document.set_label("h", 1, 0, 4, NB, CLAUDE_FOR_BOB)
    document.set_label("g", 0, 20, 29, B, MCP_FOR_ALICE)
    document.upsert_annotation(_annotation("by-claude"), CLAUDE_FOR_ALICE)
    document.upsert_annotation(_annotation("by-alice"), ALICE)

    result = document.remove_where(LabelFilter(only_agents=frozenset({CLAUDE})), BOB)

    assert result == EditResult(frames_changed=15, frames_skipped=0, annotations_deleted=1)
    assert _runs(document) == [(0, 9, B, ALICE), (10, 19, NONE, BOB), (20, 29, B, MCP_FOR_ALICE)]
    assert _runs(document, "h", 1) == [(0, 4, NONE, BOB)]
    assert [a.id for a in document.annotations()] == ["by-alice"]


def test_remove_where_for_one_behavior_keeps_annotations() -> None:
    """With a behavior, only that behavior's labels go, and no annotation."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.set_label("h", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.upsert_annotation(_annotation(), CLAUDE_FOR_ALICE)

    result = document.remove_where(LabelFilter(agents=AgentPolicy.ONLY), ALICE, behavior="g")

    assert result == EditResult(frames_changed=10)
    assert _runs(document, "h") == [(0, 9, B, CLAUDE_FOR_ALICE)]
    assert len(document.annotations()) == 1


def test_remove_where_refuses_a_filter_that_selects_everything() -> None:
    """Removing every label by accident is refused."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    with pytest.raises(ValueError, match="everything"):
        document.remove_where(LabelFilter(), ALICE)
    with pytest.raises(ValueError):
        document.remove_where(LabelFilter(exclude_users=frozenset()), ALICE)
    assert _runs(document) == [(0, 9, B, ALICE)]


@pytest.mark.parametrize(
    "label_filter",
    [
        LabelFilter(exclude=LabelFilter(users=frozenset())),
        LabelFilter(exclude=LabelFilter(only_agents=frozenset())),
    ],
    ids=["exclude-nobody", "exclude-no-agent"],
)
def test_remove_where_refuses_filters_that_accept_everything_in_another_form(
    label_filter: LabelFilter,
) -> None:
    """A filter that accepts every label is refused even when it is not LabelFilter() itself."""
    assert all(
        label_filter.accepts(e) for e in (ALICE, BOB, CLAUDE_FOR_ALICE, Editor("x", legacy=True))
    )
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    with pytest.raises(ValueError):
        document.remove_where(label_filter, ALICE)
    assert _runs(document) == [(0, 9, B, ALICE)]


def test_agent_remove_where_skips_people() -> None:
    """An agent removing a person's labels and annotations skips them by default."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, BOB)
    document.set_label("g", 0, 10, 14, B, CLAUDE_FOR_BOB)
    document.upsert_annotation(_annotation("by-bob"), BOB)
    document.upsert_annotation(_annotation("by-agent"), CLAUDE_FOR_BOB)

    result = document.remove_where(LabelFilter(users=frozenset({"bob"})), MCP_FOR_ALICE)

    assert result == EditResult(frames_changed=5, frames_skipped=10, annotations_deleted=1)
    assert _runs(document) == [(0, 9, B, BOB), (10, 14, NONE, MCP_FOR_ALICE)]
    assert [a.id for a in document.annotations()] == ["by-bob"]


def test_agent_remove_where_with_overwrite_human() -> None:
    """overwrite_human lets an agent remove a person's labels and annotations."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, BOB)
    document.upsert_annotation(_annotation("by-bob"), BOB)

    result = document.remove_where(
        LabelFilter(users=frozenset({"bob"})), MCP_FOR_ALICE, overwrite_human=True
    )

    assert result == EditResult(frames_changed=10, annotations_deleted=1)
    assert document.annotations() == []


def test_remove_where_by_agent_leaves_confirmed_proposals() -> None:
    """only_agents never selects people's labels, so confirmed proposals survive."""
    document = _doc()
    document.set_label("g", 0, 0, 19, B, CLAUDE_FOR_ALICE)
    document.confirm("g", 0, 0, 9, ALICE)

    result = document.remove_where(LabelFilter(only_agents=frozenset({CLAUDE})), ALICE)

    assert result.frames_changed == 10
    assert _runs(document) == [
        (0, 9, B, Editor("alice", proposed_by=CLAUDE)),
        (10, 19, NONE, ALICE),
    ]


def test_remove_where_by_exclusion() -> None:
    """A filter that keeps one person's labels removes everyone else's."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)
    document.set_label("g", 0, 10, 19, B, BOB)

    document.remove_where(LabelFilter(exclude_users=frozenset({"alice"})), ALICE)

    assert _runs(document) == [(0, 9, B, ALICE), (10, 19, NONE, ALICE)]


# ---- reassign -----------------------------------------------------------------------


def test_reassign_renames_a_person_everywhere() -> None:
    """reassign renames runs, markers and annotations, keeping agent and proposed_by."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, Editor("glen.beane"))
    document.set_label("g", 0, 10, 19, B, Editor.agent_for(agent=CLAUDE, user="glen.beane"))
    document.set_label("g", 0, 20, 29, B, Editor.agent_for(agent=MCP, user="glen.beane"))
    document.confirm("g", 0, 20, 29, Editor("glen.beane"))
    document.set_label("g", 0, 30, 39, B, ALICE)
    document.clear("g", 0, 35, 39, Editor("glen.beane"))
    document.upsert_annotation(_annotation(), Editor("glen.beane"))

    changed = document.reassign("glen.beane", "gbeane")

    assert changed == 35
    assert _runs(document) == [
        (0, 9, B, Editor("gbeane")),
        (10, 19, B, Editor.agent_for(agent=CLAUDE, user="gbeane")),
        (20, 29, B, Editor("gbeane", proposed_by=MCP)),
        (30, 34, B, ALICE),
        (35, 39, NONE, Editor("gbeane")),
    ]
    assert document.annotations()[0].editor == Editor("gbeane")


def test_reassign_keeps_legacy() -> None:
    """A reassigned legacy label stays legacy."""
    document, _ = from_v1(
        {
            "file": "video1.mp4",
            "num_frames": 100,
            "labeler": "glen.beane",
            "unfragmented_labels": {"0": {"g": [{"start": 0, "end": 9, "present": True}]}},
        }
    )

    document.reassign("glen.beane", "gbeane")

    assert _runs(document) == [(0, 9, B, Editor("gbeane", legacy=True))]


def test_reassign_into_an_existing_name_coalesces() -> None:
    """Two tokens for one person become one, and their runs join."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, Editor("glen.beane"))
    document.set_label("g", 0, 10, 19, B, Editor("gbeane"))

    document.reassign("glen.beane", "gbeane")

    assert _runs(document) == [(0, 19, B, Editor("gbeane"))]
    assert len(encode_jsonl(document).splitlines()) == 2


def test_reassign_to_the_same_name_or_missing_name() -> None:
    """Nothing changes for an identical or absent name."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    assert document.reassign("alice", "alice") == 0
    assert document.reassign("nobody", "somebody") == 0
    assert _runs(document) == [(0, 9, B, ALICE)]


def test_reassign_refuses_an_invalid_name() -> None:
    """The new name must be a valid editor name."""
    document = _doc()
    document.set_label("g", 0, 0, 9, B, ALICE)

    with pytest.raises(ValueError):
        document.reassign("alice", " alice")


# ---- rename and delete --------------------------------------------------------------


def test_rename_behavior_keeps_attribution() -> None:
    """A mechanical rename never re-stamps runs or markers."""
    document = _doc()
    document.set_label("groom", 0, 0, 9, B, ALICE)
    document.set_label("groom", 1, 0, 9, B, CLAUDE_FOR_BOB)
    document.clear("groom", 1, 5, 9, BOB)
    document.set_label("rear", 0, 20, 29, B, ALICE)

    document.rename_behavior("groom", "grooming")

    assert document.behaviors() == ["grooming", "rear"]
    assert _runs(document, "grooming", 0) == [(0, 9, B, ALICE)]
    assert _runs(document, "grooming", 1) == [(0, 4, B, CLAUDE_FOR_BOB), (5, 9, NONE, BOB)]
    assert 'groom"' not in encode_jsonl(document)


def test_rename_behavior_again_is_a_no_op() -> None:
    """A document with labels only under the new name counts as already renamed."""
    document = _doc()
    document.set_label("groom", 0, 0, 9, B, ALICE)
    document.rename_behavior("groom", "grooming")
    renamed = encode_jsonl(document)

    document.rename_behavior("groom", "grooming")
    document.rename_behavior("missing", "anything")

    assert encode_jsonl(document) == renamed


def test_rename_behavior_refuses_when_both_names_have_labels() -> None:
    """Only a document with labels or markers under both names is refused."""
    document = _doc()
    document.set_label("groom", 0, 0, 9, B, ALICE)
    document.set_label("grooming", 1, 0, 9, B, ALICE)
    document.clear("grooming", 1, 0, 9, ALICE)

    with pytest.raises(KeyError):
        document.rename_behavior("groom", "grooming")


def test_rename_behavior_to_same_name_or_invalid() -> None:
    """Renaming to itself does nothing; an empty name is refused."""
    document = _doc()
    document.set_label("groom", 0, 0, 9, B, ALICE)

    document.rename_behavior("groom", "groom")
    assert document.behaviors() == ["groom"]
    with pytest.raises(ValueError):
        document.rename_behavior("groom", "")


def test_delete_behavior_returns_the_removed_tracks() -> None:
    """delete_behavior keeps the removed labels and markers with their editors for archiving."""
    document = _doc()
    document.pose = "points-blake2b:" + "0" * 64
    document.set_label("groom", 0, 0, 9, B, CLAUDE_FOR_ALICE)
    document.set_label("groom", 0, 10, 19, B, ALICE)
    document.clear("groom", 0, 10, 14, BOB)
    document.set_label("rear", 0, 20, 29, B, ALICE)

    removed = document.delete_behavior("groom")

    assert document.behaviors() == ["rear"]
    assert removed.behaviors() == ["groom"]
    assert removed.pose == document.pose
    assert _runs(removed, "groom") == [
        (0, 9, B, CLAUDE_FOR_ALICE),
        (10, 14, NONE, BOB),
        (15, 19, B, ALICE),
    ]
    assert LabelDocument.from_dict(removed.to_dict()).content_equals(removed)


def test_delete_missing_behavior_returns_an_empty_document() -> None:
    """Deleting a behavior with no labels removes nothing."""
    document = _doc()
    document.set_label("rear", 0, 20, 29, B, ALICE)

    removed = document.delete_behavior("groom")

    assert removed.is_empty()
    assert document.behaviors() == ["rear"]


# ---- remap_identities ----------------------------------------------------------------


def _identity_map(mapping: dict[int, int]):
    """Return a bout remap that moves each bout whole to a new identity."""

    def remap(bout: Bout) -> list[tuple[int, int, int]]:
        if bout.identity not in mapping:
            return []
        return [(bout.start, bout.end, mapping[bout.identity])]

    return remap


def _keep_annotations(annotation: TimelineAnnotation) -> list[TimelineAnnotation]:
    """Return an annotation unchanged."""
    return [annotation]


def test_remap_keeps_editors_and_splits_bouts() -> None:
    """Each bout becomes pieces; the runs inside keep their editors."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 0, 21, 30, B, CLAUDE_FOR_ALICE)
    seen: list[Bout] = []

    def remap(bout: Bout) -> list[tuple[int, int, int]]:
        seen.append(bout)
        return [(10, 15, 1), (16, 30, 2)]

    collisions = document.remap_identities(remap, _keep_annotations)

    assert collisions == []
    assert [(b.start, b.end, b.editors) for b in seen] == [
        (10, 30, frozenset({ALICE, CLAUDE_FOR_ALICE}))
    ]
    assert _runs(document, "g", 0) == []
    assert _runs(document, "g", 1) == [(10, 15, B, ALICE)]
    assert _runs(document, "g", 2) == [(16, 20, B, ALICE), (21, 30, B, CLAUDE_FOR_ALICE)]


def test_remap_passes_cleared_spans_as_none_bouts() -> None:
    """Cleared spans are matched like bouts, with the value NONE, and move with them."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 15, 20, BOB)
    seen: list[tuple[int, int, LabelValue]] = []

    def remap(bout: Bout) -> list[tuple[int, int, int]]:
        seen.append((bout.start, bout.end, bout.value))
        return [(bout.start, bout.end, 3)]

    document.remap_identities(remap, _keep_annotations)

    assert seen == [(10, 14, B), (15, 20, NONE)]
    assert _runs(document, "g", 3) == [(10, 14, B, ALICE), (15, 20, NONE, BOB)]


def test_remap_drops_frames_left_out() -> None:
    """A frame the callback leaves out is dropped."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 5, 10, 20, B, ALICE)

    document.remap_identities(_identity_map({0: 1}), _keep_annotations)

    assert document.identities() == [1]


def test_remap_rejects_pieces_outside_the_bout() -> None:
    """A piece outside its bout is an error."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)

    with pytest.raises(ValueError):
        document.remap_identities(lambda b: [(5, 20, 1)], _keep_annotations)


@pytest.mark.parametrize("person_first", [True, False], ids=["person-first", "agent-first"])
def test_remap_collision_person_beats_agent(person_first: bool) -> None:
    """Where two pieces land on one track, a person's label is kept over an agent's."""
    document = _doc()
    person_identity, agent_identity = (0, 1) if person_first else (1, 0)
    document.set_label("g", person_identity, 15, 25, NB, ALICE)
    document.set_label("g", agent_identity, 10, 20, B, CLAUDE_FOR_ALICE)

    collisions = document.remap_identities(_identity_map({0: 2, 1: 2}), _keep_annotations)

    labels = document.labels("g", 2)
    assert labels[15:21].tolist() == [NB] * 6
    assert document.blame("g", 2, 18).editor == ALICE  # type: ignore[union-attr]
    assert len(collisions) == 1
    collision = collisions[0]
    assert isinstance(collision, RemapCollision)
    assert (collision.behavior, collision.identity) == ("g", 2)
    assert collision.conflicting_frames == 6
    assert collision.identical_frames == 0


@pytest.mark.parametrize("label_first", [True, False], ids=["label-first", "marker-first"])
def test_remap_collision_label_beats_marker(label_first: bool) -> None:
    """Where a label and a marker land on the same frames, the label is kept."""
    document = _doc()
    label_identity, marker_identity = (0, 1) if label_first else (1, 0)
    document.set_label("g", label_identity, 15, 25, B, CLAUDE_FOR_ALICE)
    document.set_label("g", marker_identity, 10, 20, B, ALICE)
    document.clear("g", marker_identity, 10, 20, ALICE)

    collisions = document.remap_identities(_identity_map({0: 2, 1: 2}), _keep_annotations)

    assert _runs(document, "g", 2) == [(10, 14, NONE, ALICE), (15, 25, B, CLAUDE_FOR_ALICE)]
    assert collisions == []


def test_remap_collision_otherwise_the_later_piece_wins() -> None:
    """Between two people's labels, the piece placed later wins, and both counts are kept."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 1, 15, 25, B, BOB)
    document.set_label("g", 1, 18, 20, NB, BOB)

    collisions = document.remap_identities(_identity_map({0: 2, 1: 2}), _keep_annotations)

    assert _runs(document, "g", 2) == [
        (10, 14, B, ALICE),
        (15, 17, B, BOB),
        (18, 20, NB, BOB),
        (21, 25, B, BOB),
    ]
    total_identical = sum(c.identical_frames for c in collisions)
    total_conflicting = sum(c.conflicting_frames for c in collisions)
    assert (total_identical, total_conflicting) == (3, 3)


def test_remap_exclusive_clash_removes_the_losing_label_without_a_marker() -> None:
    """In an exclusive document a person's class beats an agent's on the merged identity."""
    document = _doc(exclusive=True)
    document.set_label("grooming", 0, 10, 20, B, ALICE)
    document.set_label("rearing", 1, 10, 20, B, CLAUDE_FOR_ALICE)

    document.remap_identities(_identity_map({0: 2, 1: 2}), _keep_annotations)

    assert _runs(document, "grooming", 2) == [(10, 20, B, ALICE)]
    assert _runs(document, "rearing", 2) == []
    assert document.validate() == []


def test_remap_annotations() -> None:
    """Annotations keep their editor; a split gives each part a new unique id."""
    document = _doc()
    document.upsert_annotation(_annotation("keep", 0, 9, identity=0), ALICE)
    document.upsert_annotation(_annotation("split", 10, 19, identity=0), CLAUDE_FOR_ALICE)
    document.upsert_annotation(_annotation("drop", 20, 29, identity=5), BOB)

    def remap(annotation: TimelineAnnotation) -> list[TimelineAnnotation]:
        if annotation.id == "drop":
            return []
        if annotation.id == "split":
            return [
                TimelineAnnotation("split", 10, 14, "odd", "#F00", identity=1, editor=BOB),
                TimelineAnnotation("split", 15, 19, "odd", "#F00", identity=2, editor=BOB),
            ]
        return [TimelineAnnotation(annotation.id, 0, 9, "odd", "#F00", identity=3)]

    document.remap_identities(_identity_map({}), remap)

    annotations = document.annotations()
    by_identity = {a.identity: a for a in annotations}
    assert sorted(by_identity) == [1, 2, 3]
    assert by_identity[3].id == "keep"
    assert by_identity[3].editor == ALICE
    split_ids = {by_identity[1].id, by_identity[2].id}
    assert len(split_ids) == 2
    assert "split" not in split_ids
    for part_id in split_ids:
        assert uuid.UUID(part_id).version == 4
    assert by_identity[1].editor == CLAUDE_FOR_ALICE
    assert by_identity[2].editor == CLAUDE_FOR_ALICE


# ---- merge_from ------------------------------------------------------------------------


def _merge_pair() -> tuple[LabelDocument, LabelDocument]:
    """Return a destination and a source that overlap on frames 10-14."""
    destination = _doc()
    destination.set_label("g", 0, 0, 14, B, ALICE)
    source = _doc()
    source.set_label("g", 0, 10, 19, NB, CLAUDE_FOR_BOB)
    source.set_label("g", 0, 30, 39, B, BOB)
    source.clear("g", 0, 35, 39, BOB)
    return destination, source


@pytest.mark.parametrize(
    ("strategy", "overlap"),
    [
        (MergeStrategy.BEHAVIOR_WINS, (B, ALICE)),
        (MergeStrategy.NOT_BEHAVIOR_WINS, (NB, CLAUDE_FOR_BOB)),
        (MergeStrategy.DESTINATION_WINS, (B, ALICE)),
    ],
    ids=["behavior-wins", "not-behavior-wins", "destination-wins"],
)
def test_merge_from_strategies(
    strategy: MergeStrategy, overlap: tuple[LabelValue, Editor]
) -> None:
    """Frames only the source labels are copied with their editors; overlaps follow the strategy."""
    destination, source = _merge_pair()

    destination.merge_from(source, strategy)

    value, editor = overlap
    assert document_frame(destination, 12) == (value, editor)
    assert document_frame(destination, 5) == (B, ALICE)
    assert document_frame(destination, 17) == (NB, CLAUDE_FOR_BOB)
    assert document_frame(destination, 32) == (B, BOB)
    # cleared runs in the source are not copied
    assert destination.blame("g", 0, 37) is None


def document_frame(document: LabelDocument, frame: int) -> tuple[LabelValue, Editor] | None:
    """Return the value and editor of grooming identity 0 at a frame."""
    run = document.blame("g", 0, frame)
    return None if run is None else (run.value, run.editor)


def test_merge_from_takes_annotations_by_id() -> None:
    """Annotations merge by id, and the destination's wins."""
    destination, source = _merge_pair()
    destination.upsert_annotation(_annotation("shared", tag="mine"), ALICE)
    source.upsert_annotation(_annotation("shared", tag="theirs"), BOB)
    source.upsert_annotation(_annotation("new", tag="new"), BOB)

    destination.merge_from(source, MergeStrategy.DESTINATION_WINS)

    tags = {a.id: (a.tag, a.editor) for a in destination.annotations()}
    assert tags == {"shared": ("mine", ALICE), "new": ("new", BOB)}


def test_merge_from_exclusive_never_replaces_another_class() -> None:
    """A source label that clashes with another behavior of the identity is not copied."""
    destination = _doc(exclusive=True)
    destination.set_label("rearing", 0, 10, 19, B, ALICE)
    source = _doc(exclusive=True)
    source.set_label("grooming", 0, 15, 25, B, BOB)

    destination.merge_from(source, MergeStrategy.BEHAVIOR_WINS)

    assert _runs(destination, "rearing") == [(10, 19, B, ALICE)]
    assert _runs(destination, "grooming") == [(20, 25, B, BOB)]
    assert destination.validate() == []


@pytest.mark.parametrize("strategy", list(MergeStrategy))
def test_merge_from_exclusive_keeps_not_behavior_beside_another_class(
    strategy: MergeStrategy,
) -> None:
    """NOT_BEHAVIOR labels from before a project was multi-class block no other behavior."""
    destination = _doc()
    destination.set_label("grooming", 0, 0, 49, NB, ALICE)
    destination.set_label("rearing", 0, 60, 69, B, ALICE)
    source = _doc()
    source.set_label("rearing", 0, 10, 19, B, BOB)
    source.set_label("grooming", 0, 60, 79, NB, BOB)
    destination.exclusive = source.exclusive = True

    destination.merge_from(source, strategy)

    assert _runs(destination, "grooming") == [(0, 49, NB, ALICE), (60, 79, NB, BOB)]
    assert _runs(destination, "rearing") == [(10, 19, B, BOB), (60, 69, B, ALICE)]
    assert destination.validate() == []


def test_merge_from_rejects_different_frame_counts() -> None:
    """Documents for different frame counts cannot be merged."""
    with pytest.raises(ValueError):
        _doc(100).merge_from(_doc(50), MergeStrategy.BEHAVIOR_WINS)


# ---- timeline annotations -------------------------------------------------------------


def test_upsert_stamps_the_writer() -> None:
    """The annotation's own editor is ignored; the writer is recorded."""
    document = _doc()

    document.upsert_annotation(_annotation(editor=BOB), ALICE)

    assert document.annotation("a1").editor == ALICE  # type: ignore[union-attr]
    assert document.annotation("missing") is None


def test_agent_cannot_change_a_persons_annotation() -> None:
    """AgentEditError is a store error, not a disk failure."""
    document = _doc()
    document.upsert_annotation(_annotation(), ALICE)

    with pytest.raises(AgentEditError) as excinfo:
        document.upsert_annotation(_annotation(tag="changed"), CLAUDE_FOR_ALICE)

    assert isinstance(excinfo.value, AnnotationStoreError)
    assert isinstance(excinfo.value, RuntimeError)
    assert not isinstance(excinfo.value, OSError)
    assert document.annotation("a1").tag == "odd"  # type: ignore[union-attr]


def test_agent_cannot_change_a_legacy_annotation() -> None:
    """A legacy annotation counts as a person's."""
    document, _ = from_v1(
        {
            "file": "video1.mp4",
            "num_frames": 100,
            "annotations": [{"start": 0, "end": 5, "tag": "odd", "color": "#F00", "id": "a1"}],
        }
    )

    with pytest.raises(AgentEditError):
        document.upsert_annotation(_annotation(tag="changed"), CLAUDE_FOR_ALICE)
    with pytest.raises(AgentEditError):
        document.delete_annotation("a1", CLAUDE_FOR_ALICE)


def test_agent_can_change_an_agents_annotation() -> None:
    """An agent may revise an agent's annotation."""
    document = _doc()
    document.upsert_annotation(_annotation(), CLAUDE_FOR_ALICE)

    document.upsert_annotation(_annotation(tag="changed"), MCP_FOR_ALICE)

    assert document.annotation("a1").editor == MCP_FOR_ALICE  # type: ignore[union-attr]


def test_person_saving_an_agents_annotation_unchanged_confirms_it() -> None:
    """A value-preserving write by a person confirms an annotation, keeping its proposer."""
    document = _doc()
    document.upsert_annotation(_annotation(), CLAUDE_FOR_ALICE)

    document.upsert_annotation(_annotation(), BOB)

    assert document.annotation("a1").editor == Editor("bob", proposed_by=CLAUDE)  # type: ignore[union-attr]


def test_person_changing_an_agents_annotation_owns_it() -> None:
    """Changing an annotation makes it the person's own."""
    document = _doc()
    document.upsert_annotation(_annotation(), CLAUDE_FOR_ALICE)

    document.upsert_annotation(_annotation(tag="changed"), BOB)

    assert document.annotation("a1").editor == BOB  # type: ignore[union-attr]


def test_confirm_annotation() -> None:
    """confirm_annotation is for people only, and names the proposer."""
    document = _doc()
    document.upsert_annotation(_annotation(), CLAUDE_FOR_ALICE)

    with pytest.raises(ValueError):
        document.confirm_annotation("a1", MCP_FOR_ALICE)
    document.confirm_annotation("a1", ALICE)

    assert document.annotation("a1").editor == Editor("alice", proposed_by=CLAUDE)  # type: ignore[union-attr]
    with pytest.raises(KeyError):
        document.confirm_annotation("missing", ALICE)


def test_delete_annotation_leaves_no_marker() -> None:
    """Deleting an annotation removes it entirely."""
    document = _doc()
    document.upsert_annotation(_annotation(), ALICE)

    assert document.delete_annotation("a1", BOB) is True
    assert document.delete_annotation("a1", BOB) is False
    assert document.is_empty()
    assert len(encode_jsonl(document).splitlines()) == 1


def test_agent_cannot_delete_a_persons_annotation() -> None:
    """An agent deleting a person's annotation raises AgentEditError."""
    document = _doc()
    document.upsert_annotation(_annotation(), ALICE)

    with pytest.raises(AgentEditError):
        document.delete_annotation("a1", CLAUDE_FOR_ALICE)
    assert document.annotation("a1") is not None


def test_annotation_must_fit_the_video() -> None:
    """An annotation past the last frame is refused."""
    with pytest.raises(ValueError):
        _doc(10).upsert_annotation(_annotation(end=10), ALICE)


def test_annotations_order_and_filter() -> None:
    """Annotations come in canonical order and can be filtered by editor."""
    document = _doc()
    document.upsert_annotation(_annotation("b", 5, 9), ALICE)
    document.upsert_annotation(_annotation("a", 5, 9), CLAUDE_FOR_ALICE)
    document.upsert_annotation(_annotation("c", 0, 20), BOB)
    document.upsert_annotation(_annotation("d", 0, 3), BOB)

    assert [a.id for a in document.annotations()] == ["d", "c", "a", "b"]
    excluded = document.annotations(label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE))
    assert [a.id for a in excluded] == ["d", "c", "b"]


# ---- Hub user IDs (the header's editors map) ------------------------------------------

ALICE_ID = "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11"
BOB_ID = "a1b2c3d4-e5f6-4789-abcd-ef0123456789"


def test_editor_ids_list_only_names_the_document_uses() -> None:
    """Entries for names with no run or annotation are left out of the header's map."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_editor_id("bob", BOB_ID)
    assert document.editor_ids == {}

    document.set_label("g", 0, 10, 20, B, ALICE)

    assert document.editor_ids == {"alice": ALICE_ID}


def test_editor_ids_include_cleared_runs_and_annotations() -> None:
    """A name on a cleared run or an annotation still appears in the file, so it keeps its ID."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_editor_id("bob", BOB_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.clear("g", 0, 10, 20, BOB)
    assert document.editor_ids == {"bob": BOB_ID}

    document.upsert_annotation(_annotation(), ALICE)

    assert document.editor_ids == {"alice": ALICE_ID, "bob": BOB_ID}


def test_an_agent_acting_for_a_person_uses_the_persons_id() -> None:
    """The map is keyed by editor name, which an agent's label names as its user."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 10, 20, B, CLAUDE_FOR_ALICE)

    assert document.editor_ids == {"alice": ALICE_ID}


def test_editor_ids_are_sorted_by_name() -> None:
    """The map is written sorted by code point, whatever order the IDs were set in."""
    document = _doc()
    for name, user_id in (("bob", BOB_ID), ("Zed", ALICE_ID), ("alice", ALICE_ID)):
        document.set_editor_id(name, user_id)
        document.set_label("g", 0, 0, 0, B, Editor(name))
        document.set_label(name, 0, 0, 0, B, Editor(name))

    assert list(document.editor_ids) == ["Zed", "alice", "bob"]


def test_several_names_may_share_a_user_id() -> None:
    """One person may have labeled under two names."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_editor_id("alice.smith", ALICE_ID)
    document.set_label("g", 0, 0, 5, B, ALICE)
    document.set_label("g", 0, 6, 9, B, Editor("alice.smith"))

    assert document.editor_ids == {"alice": ALICE_ID, "alice.smith": ALICE_ID}


def test_a_name_has_only_one_user_id() -> None:
    """Setting the same ID again is allowed, another one is refused."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_editor_id("alice", ALICE_ID)
    document.set_editor_id("alice", ALICE_ID)

    with pytest.raises(ValueError, match="already has the Hub user ID"):
        document.set_editor_id("alice", BOB_ID)


@pytest.mark.parametrize(
    ("name", "user_id"),
    [("alice", ALICE_ID.upper()), ("alice", "alice"), (" alice", ALICE_ID), ("", ALICE_ID)],
    ids=["uppercase-id", "name-as-id", "padded-name", "empty-name"],
)
def test_set_editor_id_refuses_invalid_values(name: str, user_id: str) -> None:
    """Names follow the editor name rules, and IDs are lowercase UUIDs."""
    with pytest.raises(ValueError, match="invalid editor name|lowercase UUID"):
        _doc().set_editor_id(name, user_id)


def test_constructor_validates_editor_ids() -> None:
    """A map passed to the constructor is checked like one built with set_editor_id."""
    with pytest.raises(ValueError, match="lowercase UUID"):
        LabelDocument("video1.mp4", 10, editor_ids={"alice": "not-a-uuid"})


def test_copies_keep_editor_ids() -> None:
    """A copy, a snapshot and the documents split off a document keep the IDs."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("h", 0, 30, 40, B, ALICE)

    assert document.copy().editor_ids == {"alice": ALICE_ID}
    assert document.snapshot().editor_ids == {"alice": ALICE_ID}
    assert document.extract_track("g", 0).editor_ids == {"alice": ALICE_ID}
    assert document.delete_behavior("h").editor_ids == {"alice": ALICE_ID}


def test_reassign_moves_the_user_id_to_the_new_name() -> None:
    """Renaming a person keeps their Hub user ID with their labels."""
    document = _doc()
    document.set_editor_id("asmith", ALICE_ID)
    document.set_label("g", 0, 10, 20, B, Editor("asmith"))

    document.reassign("asmith", "alice")

    assert document.editor_ids == {"alice": ALICE_ID}


def test_reassign_onto_a_name_with_the_same_user_id() -> None:
    """Joining two names of one person is allowed."""
    document = _doc()
    document.set_editor_id("asmith", ALICE_ID)
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 10, 20, B, Editor("asmith"))
    document.set_label("g", 0, 30, 40, B, ALICE)

    assert document.reassign("asmith", "alice") == 11
    assert document.editor_ids == {"alice": ALICE_ID}


def test_reassign_refuses_two_people_and_changes_nothing() -> None:
    """Names with different Hub user IDs belong to different people."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_editor_id("bob", BOB_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_label("g", 0, 30, 40, B, BOB)
    before = encode_jsonl(document)

    with pytest.raises(ValueError, match="different Hub user IDs"):
        document.reassign("alice", "bob")

    assert encode_jsonl(document) == before


def test_the_user_id_of_a_name_no_longer_used_blocks_nothing() -> None:
    """It is not saved, so the same edits have to work before and after opening the file again."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, BOB)
    document.set_editor_id("bob", BOB_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)
    document.set_editor_id("alice", ALICE_ID)
    assert document.editor_ids == {"alice": ALICE_ID}

    renamed = document.copy()
    assert renamed.reassign("alice", "bob") == 11
    assert renamed.editor_ids == {"bob": ALICE_ID}

    document.set_editor_id("bob", ALICE_ID)
    document.set_label("g", 0, 30, 40, B, BOB)
    assert document.editor_ids == {"alice": ALICE_ID, "bob": ALICE_ID}


def test_a_renamed_person_does_not_get_the_user_id_of_someone_gone() -> None:
    """The labels of a person without an ID go to a name that someone else had before."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, BOB)
    document.set_editor_id("bob", BOB_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)

    document.reassign("alice", "bob")

    assert document.editor_ids == {}


def test_a_name_no_longer_used_gives_no_one_its_user_id() -> None:
    """There is nothing of theirs to rename."""
    document = _doc()
    document.set_label("g", 0, 10, 20, B, BOB)
    document.set_editor_id("bob", BOB_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)

    assert document.reassign("bob", "alice") == 0

    assert document.editor_ids == {}


def test_merge_from_adds_the_other_documents_user_ids() -> None:
    """A project merge keeps the IDs of the labels it copies; this document's win."""
    document = _doc()
    document.set_editor_id("alice", ALICE_ID)
    document.set_label("g", 0, 10, 20, B, ALICE)
    other = _doc()
    other.set_editor_id("alice", BOB_ID)
    other.set_editor_id("bob", BOB_ID)
    other.set_label("g", 0, 30, 40, B, BOB)

    document.merge_from(other, MergeStrategy.BEHAVIOR_WINS)

    assert document.editor_ids == {"alice": ALICE_ID, "bob": BOB_ID}


@pytest.mark.parametrize("name", ["\x00*", "a\nb", ""], ids=["edit-marker", "newline", "empty"])
def test_behavior_names_with_control_characters_are_refused(name: str) -> None:
    """Labels cannot be set under, or renamed to, a name a file could not hold."""
    document = _doc()
    with pytest.raises(ValueError, match="invalid behavior name"):
        document.set_label(name, 0, 0, 5, B, ALICE)
    document.set_label("g", 0, 0, 5, B, ALICE)
    with pytest.raises(ValueError, match="invalid behavior name"):
        document.rename_behavior("g", name)
    assert document.behaviors() == ["g"]


# ---- what a caller gets wrong ------------------------------------------------------------


@pytest.mark.parametrize("editor", [Editor("ann", legacy=True), Editor("ann", proposed_by=CLAUDE)])
@pytest.mark.parametrize(
    "write",
    [
        lambda d, e: d.set_label("g", 0, 0, 1, B, e),
        lambda d, e: d.clear("missing", 0, 0, 1, e),
        lambda d, e: d.confirm("missing", 0, 0, 1, e),
        lambda d, e: d.apply([], e),
        lambda d, e: d.remove_where(LabelFilter(users=frozenset({"nobody"})), e),
        lambda d, e: d.upsert_annotation(_annotation(), e),
        lambda d, e: d.delete_annotation("missing", e),
        lambda d, e: d.confirm_annotation("missing", e),
    ],
    ids=["set", "clear", "confirm", "apply", "remove", "upsert", "delete", "confirm-annotation"],
)
def test_nobody_can_write_as_a_legacy_or_confirmed_label(write: Callable, editor: Editor) -> None:
    """Those say how a label came to be, so only the document sets them."""
    with pytest.raises(ValueError, match="write as Editor"):
        write(_doc(), editor)


@pytest.mark.parametrize("span", [(-1, 5), (5, 100), (6, 5)])
def test_frames_are_checked_even_if_there_is_nothing_to_change(span: tuple[int, int]) -> None:
    """A wrong range is a mistake of the caller's, whatever the track holds."""
    with pytest.raises(ValueError, match="not a valid range"):
        _doc().clear("missing", 0, *span, ALICE)
    with pytest.raises(ValueError, match="not a valid range"):
        _doc().confirm("missing", 0, *span, ALICE)


def test_a_mask_is_checked_even_if_there_are_no_labels() -> None:
    """A mask made for another video would leave out the wrong frames."""
    with pytest.raises(ValueError, match="mask has shape"):
        _doc().labels("missing", 0, mask=np.ones(99, dtype=bool))


def test_a_video_can_have_no_frames() -> None:
    """A video that could not be read has none, and still has a document."""
    document = LabelDocument("v.mp4", 0)
    assert decode_jsonl(encode_jsonl(document)).num_frames == 0


def test_rename_video() -> None:
    """The labels go to the new name; a name that is not one is refused."""
    document = _doc()
    document.rename_video("other.mp4")
    assert document.video == "other.mp4"
    with pytest.raises(ValueError):
        document.rename_video("")
    assert document.video == "other.mp4"


def test_a_track_without_labels_or_markers_is_not_there() -> None:
    """Dropping the last marker leaves nothing to show."""
    document = _doc()
    document.set_label("g", 0, 1, 2, B, ALICE)
    document.clear("g", 0, 1, 2, ALICE)
    assert document.track("g", 0) is not None
    document.drop_unshared_clears(None)
    assert document.track("g", 0) is None


def test_validate_names_only_the_behaviors_that_clash() -> None:
    """Others of the animal next to those frames, or on another animal, are fine."""
    document = _doc()
    document.set_label("a", 0, 10, 20, B, ALICE)
    document.set_label("b", 0, 15, 20, B, ALICE)
    document.set_label("before", 0, 14, 14, B, ALICE)
    document.set_label("before", 0, 14, 14, NB, ALICE)
    document.set_label("after", 0, 21, 30, B, ALICE)
    document.set_label("a", 1, 10, 20, B, ALICE)
    document.set_label("after", 1, 20, 20, B, ALICE)
    document.exclusive = True

    several, one = document.validate()

    assert "identity 0 frames 15-20" in several
    assert several.endswith("behavior: a, b")
    assert "identity 1 frames 20-20" in one
    assert one.endswith("behavior: a, after")


def test_an_edit_that_only_removes_another_behaviors_label_counts_as_a_change() -> None:
    """A caller that saves only if something changed must save this."""
    document = _doc()
    document.set_label("b", 0, 1, 2, NB, BOB)
    document.exclusive = True
    document.set_label("a", 0, 1, 1, B, ALICE)
    document.exclusive = False
    document.set_label("b", 0, 1, 1, NB, BOB)
    document.exclusive = True

    assert document.set_label("a", 0, 1, 1, B, ALICE) == EditResult(frames_changed=1)
    assert _runs(document, "b") == [(2, 2, NB, BOB)]


@pytest.mark.parametrize("span", [(10, 20), (8, 22), (15, 15)])
def test_undo_is_refused_if_someone_labeled_another_behavior_since(span: tuple[int, int]) -> None:
    """Whether they labeled all of the frames or one of them: it would remove their label."""
    document = _doc(exclusive=True)
    before = document.capture(0, [(10, 20)])
    document.set_label("a", 0, 10, 20, B, ALICE)
    after = document.capture(0, [(10, 20)])
    document.clear("a", 0, 10, 20, ALICE)
    document.drop_unshared_clears(None)
    for expected in (before, after):
        document.set_label("b", 0, *span, B, BOB)
        assert document.restore(before, expected=expected) is False
    assert _runs(document, "b") == [(*span, B, BOB)]


# ---- renaming a person ---------------------------------------------------------------------


def test_reassign_leaves_other_peoples_annotations_alone() -> None:
    """Only the named person's annotations change hands, agents acting for them included."""
    document = _doc()
    for annotation_id, editor in (("a", ALICE), ("b", BOB), ("c", CLAUDE_FOR_BOB)):
        document.upsert_annotation(_annotation(annotation_id), editor)

    document.reassign("bob", "carol")

    assert {a.id: a.editor for a in document.annotations()} == {
        "a": ALICE,
        "b": CAROL,
        "c": Editor("carol", agent=CLAUDE),
    }


def test_reassign_to_the_same_name_keeps_the_account() -> None:
    """Moving the Hub user ID to the name it is already under would delete it."""
    document = _doc()
    document.set_label("g", 0, 1, 2, B, ALICE)
    document.set_editor_id("alice", "11111111-1111-4111-8111-111111111111")
    assert document.reassign("alice", "alice") == 0
    assert list(document.editor_ids) == ["alice"]


def test_reassign_checks_the_name_even_if_nothing_changes() -> None:
    """A wrong name is refused in every video, not only in those the person labeled."""
    with pytest.raises(ValueError, match="editor name"):
        _doc().reassign("nobody", "")


# ---- moving labels between documents and identities -------------------------------------------


def test_extract_track_keeps_its_own_key_or_takes_the_given_one() -> None:
    """A copied track holds the same runs under either."""
    document = _doc()
    document.set_label("g", 3, 1, 5, B, ALICE)
    document.set_label("h", 3, 1, 5, B, BOB)
    same = document.extract_track("g", 3)
    moved = document.extract_track("g", 3, to=TrackKey("k", 0))

    assert [(t.key, t.has_labels()) for t in same.tracks()] == [(TrackKey("g", 3), True)]
    assert [t.key for t in moved.tracks()] == [TrackKey("k", 0)]
    assert _runs(moved, "k", 0) == _runs(document, "g", 3) == [(1, 5, B, ALICE)]
    assert '"behavior":"k","identity":0' in encode_jsonl(moved)
    assert document.extract_track("missing", 3).is_empty()


def test_remap_refuses_an_annotation_outside_the_video() -> None:
    """It would make a file that cannot be read again. The document stays as it was."""
    document = _doc()
    document.set_label("g", 0, 1, 5, B, ALICE)
    document.upsert_annotation(_annotation(), ALICE)
    before = encode_jsonl(document)
    with pytest.raises(ValueError, match="outside a video"):
        document.remap_identities(_identity_map({0: 1}), lambda a: [_annotation("x", 0, 100)])
    assert encode_jsonl(document) == before


def test_remap_leaves_one_marker_where_two_animals_become_one() -> None:
    """A multi-class frame has one marker, and none beside a label, as after a merge."""
    document = _doc(exclusive=True)
    for identity, behavior in enumerate(("a", "b", "c")):
        document.set_label(behavior, identity, 0, 9, B, ALICE)
    document.clear("b", 1, 5, 9, BOB)
    document.clear("c", 2, 0, 9, BOB)

    document.remap_identities(_identity_map({1: 0, 2: 0}), _keep_annotations)

    assert _runs(document, "b") == [(0, 4, B, ALICE), (5, 9, NONE, BOB)]
    assert _runs(document, "c") == []


# ---- defaults ------------------------------------------------------------------------------


def test_a_document_is_multi_class_only_if_the_caller_says_so() -> None:
    """The file does not hold it, so a wrong default would remove labels on the next edit."""
    document = _doc()
    assert LabelDocument("v.mp4", 1).exclusive is False
    assert LabelDocument.from_dict(document.to_dict()).exclusive is False
    assert LabelDocument.from_dict(document.to_dict(), exclusive=True).exclusive is True


@pytest.mark.parametrize(
    ("integer", "start", "end"),
    [(np.int8, 100, 127), (np.uint8, 200, 255), (np.int16, 32700, 32767)],
)
def test_frames_can_be_the_largest_number_of_their_type(
    integer: type[np.integer], start: int, end: int
) -> None:
    """One more than it, as the end of a slice, is not a number of that type."""
    agent = CLAUDE_FOR_ALICE

    def edited(start: int, end: int, identity: int) -> list[object]:
        document = _doc(num_frames=40_000)
        results: list[object] = [
            document.set_label("g", identity, start, end, B, agent),
            document.confirm("g", identity, start, end, ALICE),
            document.clear("g", identity, start, end, BOB),
            document.blame("g", identity, end),
        ]
        document.set_label("g", identity, 0, 39_999, B, ALICE)
        document.remap_identities(
            lambda bout: [(start, end, identity)], lambda annotation: [annotation]
        )
        return [*results, *document.runs(), encode_jsonl(document)]

    assert edited(integer(start), integer(end), integer(1)) == edited(start, end, 1)


# ---- the record of a migration ---------------------------------------------------------------


def test_the_order_of_the_migration_records_keys_says_nothing() -> None:
    """A store that reorders them would otherwise make every migrated document a changed one."""
    document, reordered = (
        LabelDocument("video1.mp4", 100, migrated_from=record)
        for record in (
            {"version": 1, "labeler": "carol"},
            {"labeler": "carol", "version": 1},
        )
    )

    assert reordered.content_equals(document)
    assert encode_jsonl(reordered) == encode_jsonl(document)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"foo": 1},
        {"version": 1},
        {"version": 2, "labeler": None},
        {"version": True, "labeler": None},
        {"version": 1, "labeler": 5},
        {"version": 1, "labeler": "carol", "date": "today"},
    ],
)
def test_a_migration_record_no_file_can_hold_is_refused(record: dict[str, object]) -> None:
    """Saved, it would make a file that can't be read again."""
    with pytest.raises(ValueError, match="migrated_from"):
        LabelDocument("video1.mp4", 100, migrated_from=record)
