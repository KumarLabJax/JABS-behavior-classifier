"""Tests for the frame-level three-way merge."""

from __future__ import annotations

import pytest

from jabs.io.labels import (
    AnnotationMergeConflict,
    Editor,
    EditorMergeConflict,
    LabelDocument,
    LabelValue,
    MergeConflict,
    PoseMergeConflict,
    TimelineAnnotation,
    TrackKey,
    decode_jsonl,
    encode_jsonl,
    merge3,
)

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR
NONE = LabelValue.NONE

CLAUDE = "claude-code/claude-opus-5-5"
ALICE = Editor("alice")
BOB = Editor("bob")
CAROL = Editor("carol")
AGENT = Editor.agent_for(agent=CLAUDE, user="alice")
AGENT_FOR_BOB = Editor.agent_for(agent=CLAUDE, user="bob")

POSE_A = "points-blake2b:" + "a" * 64
POSE_B = "points-blake2b:" + "b" * 64


def _doc(
    *, pose: str | None = None, num_frames: int = 100, exclusive: bool = False
) -> LabelDocument:
    """Return an empty document."""
    document = LabelDocument.new("video1.mp4", num_frames, exclusive=exclusive)
    document.pose = pose
    return document


def _runs(document: LabelDocument, behavior: str = "g", identity: int = 0) -> list[tuple]:
    """Return one track's runs, cleared ones included."""
    return [
        (r.start, r.end, r.value, r.editor)
        for r in document.runs(behavior, identity, include_cleared=True)
    ]


def _base_with_alice() -> LabelDocument:
    """Return a base where alice labeled grooming 10-20 for identity 0."""
    base = _doc()
    base.set_label("g", 0, 10, 20, B, ALICE)
    return base


def _merge_both_ways(
    base: LabelDocument | None, a: LabelDocument, b: LabelDocument
) -> tuple[str, str]:
    """Return the merged text with a as ours, and with b as ours."""
    return encode_jsonl(merge3(base, a, b).document), encode_jsonl(merge3(base, b, a).document)


# ---- clean merges ---------------------------------------------------------------------


def test_disjoint_edits_merge_cleanly() -> None:
    """Edits to different frames, tracks and identities all survive."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 30, 40, NB, BOB)
    ours.set_label("h", 1, 0, 5, B, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 50, 60, B, CAROL)
    theirs.clear("g", 0, 10, 12, CAROL)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert _runs(result.document) == [
        (10, 12, NONE, CAROL),
        (13, 20, B, ALICE),
        (30, 40, NB, BOB),
        (50, 60, B, CAROL),
    ]
    assert _runs(result.document, "h", 1) == [(0, 5, B, BOB)]


def test_neighboring_bouts_merge_cleanly() -> None:
    """Adjacent bouts of one track, which a line merge cannot resolve, merge per frame."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 21, 25, B, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 5, 9, B, CAROL)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert _runs(result.document) == [(5, 9, B, CAROL), (10, 20, B, ALICE), (21, 25, B, BOB)]


def test_first_runs_of_two_new_behaviors_merge_cleanly() -> None:
    """Two first behaviors in a header-only file are adjacent lines but merge per frame."""
    base = _doc()
    ours = base.copy()
    ours.set_label("grooming", 0, 0, 9, B, ALICE)
    theirs = base.copy()
    theirs.set_label("rearing", 0, 0, 9, B, BOB)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.behaviors() == ["grooming", "rearing"]


def test_same_change_on_both_sides_is_not_a_conflict() -> None:
    """If ours equals theirs on a frame, it is taken."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 30, 40, B, BOB)
    ours.set_label("g", 0, 90, 95, B, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 30, 40, B, BOB)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert _runs(result.document)[1:] == [(30, 40, B, BOB), (90, 95, B, BOB)]


def test_one_side_unchanged_returns_the_other() -> None:
    """If one side is the base, the other side is the result."""
    base = _base_with_alice()
    theirs = base.copy()
    theirs.set_label("g", 0, 30, 40, B, BOB)

    result = merge3(base, base.copy(), theirs)
    reverse = merge3(base, theirs, base.copy())

    assert result.conflicts == reverse.conflicts == []
    assert result.document.content_equals(theirs)
    assert reverse.document.content_equals(theirs)


def test_merge_does_not_change_its_inputs() -> None:
    """merge3 returns a new document and leaves the three inputs alone."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 30, 40, B, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 50, 60, B, CAROL)
    texts = [encode_jsonl(d) for d in (base, ours, theirs)]

    result = merge3(base, ours, theirs)
    result.document.set_label("g", 0, 0, 99, NB, CAROL)

    assert [encode_jsonl(d) for d in (base, ours, theirs)] == texts


# ---- people and agents ------------------------------------------------------------------


@pytest.mark.parametrize("agent_is_ours", [True, False], ids=["agent-ours", "agent-theirs"])
def test_person_beats_agent_on_either_side(agent_is_ours: bool) -> None:
    """Where a person and an agent changed a frame differently, the person's label is kept."""
    base = _base_with_alice()
    agent_side = base.copy()
    agent_side.set_label("g", 0, 10, 30, NB, AGENT, overwrite_human=True)
    person_side = base.copy()
    person_side.set_label("g", 0, 15, 30, B, BOB)
    ours, theirs = (agent_side, person_side) if agent_is_ours else (person_side, agent_side)

    result = merge3(base, ours, theirs)

    assert _runs(result.document) == [(10, 14, NB, AGENT), (15, 30, B, BOB)]
    conflicts = [c for c in result.conflicts if isinstance(c, MergeConflict)]
    # one span: each side holds one state over all of it
    assert [(c.start, c.end) for c in conflicts] == [(15, 30)]
    first = conflicts[0]
    person_run, agent_run = (
        (first.theirs, first.ours) if agent_is_ours else (first.ours, first.theirs)
    )
    assert person_run is not None and person_run.editor == BOB
    assert agent_run is not None and agent_run.editor == AGENT
    assert first.track == TrackKey("g", 0)
    assert first.other_track is None


def test_legacy_counts_as_a_person_in_a_merge() -> None:
    """A legacy label wins against an agent's change."""
    base = _doc()
    ours = decode_jsonl(
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"g","identity":0,"start":0,"end":9,"present":true,"editor":"alice","legacy":true}\n'
    )
    theirs = base.copy()
    theirs.set_label("g", 0, 0, 9, NB, AGENT)

    result = merge3(base, theirs, ours)

    assert _runs(result.document) == [(0, 9, B, Editor("alice", legacy=True))]


def test_two_people_disagreeing_keeps_ours() -> None:
    """Between two people, ours wins and the conflict is reported."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 10, 20, NB, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 10, 20, B, CAROL)

    result = merge3(base, ours, theirs)

    assert _runs(result.document) == [(10, 20, NB, BOB)]
    (conflict,) = result.conflicts
    assert isinstance(conflict, MergeConflict)
    assert (conflict.start, conflict.end) == (10, 20)
    assert conflict.ours is not None and conflict.ours.editor == BOB
    assert conflict.theirs is not None and conflict.theirs.editor == CAROL
    assert "ours" in conflict.describe()


def test_two_agents_disagreeing_keeps_ours() -> None:
    """Between two agents, ours wins."""
    base = _doc()
    ours = base.copy()
    ours.set_label("g", 0, 0, 9, B, AGENT)
    theirs = base.copy()
    theirs.set_label("g", 0, 0, 9, NB, AGENT_FOR_BOB)

    result = merge3(base, ours, theirs)

    assert _runs(result.document) == [(0, 9, B, AGENT)]
    assert len(result.conflicts) == 1


def test_attribution_only_change_is_a_change() -> None:
    """A confirmation against a value change conflicts: values and editors are compared."""
    base = _doc()
    base.set_label("g", 0, 0, 9, B, AGENT)
    ours = base.copy()
    ours.confirm("g", 0, 0, 9, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 0, 9, NB, AGENT_FOR_BOB)

    result = merge3(base, ours, theirs)

    assert _runs(result.document) == [(0, 9, B, Editor("bob", proposed_by=CLAUDE))]
    assert len(result.conflicts) == 1


# ---- cleared frames ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "kept"),
    [(BOB, CAROL, BOB), (AGENT, BOB, BOB), (AGENT, AGENT_FOR_BOB, AGENT)],
    ids=["two-people", "agent-and-person", "two-agents"],
)
def test_both_cleared_gives_the_same_result_in_either_direction(
    first: Editor, second: Editor, kept: Editor
) -> None:
    """Both sides clearing is not a conflict, and the result does not depend on the side."""
    base = _base_with_alice()
    one = base.copy()
    one.clear("g", 0, 10, 20, first, overwrite_human=True)
    two = base.copy()
    two.clear("g", 0, 10, 20, second, overwrite_human=True)

    forward = merge3(base, one, two)
    backward = merge3(base, two, one)

    assert forward.conflicts == backward.conflicts == []
    assert _runs(forward.document) == [(10, 20, NONE, kept)]
    assert encode_jsonl(forward.document) == encode_jsonl(backward.document)


def test_both_cleared_with_other_edits_is_symmetric() -> None:
    """Symmetry holds when each side also changed other frames."""
    base = _base_with_alice()
    one = base.copy()
    one.clear("g", 0, 10, 20, CAROL)
    one.set_label("g", 0, 40, 45, B, CAROL)
    two = base.copy()
    two.clear("g", 0, 10, 20, BOB)
    two.set_label("g", 0, 60, 65, NB, BOB)

    forward, backward = _merge_both_ways(base, one, two)

    assert forward == backward


@pytest.mark.parametrize("clear_is_ours", [True, False], ids=["clear-ours", "clear-theirs"])
def test_clear_against_change_is_a_conflict(clear_is_ours: bool) -> None:
    """A cleared frame is a value of its own, so clearing against changing conflicts."""
    base = _base_with_alice()
    clearing = base.copy()
    clearing.clear("g", 0, 10, 20, BOB)
    changing = base.copy()
    changing.set_label("g", 0, 10, 20, NB, CAROL)
    ours, theirs = (clearing, changing) if clear_is_ours else (changing, clearing)

    result = merge3(base, ours, theirs)

    assert len(result.conflicts) == 1
    expected = (10, 20, NONE, BOB) if clear_is_ours else (10, 20, NB, CAROL)
    assert _runs(result.document) == [expected]


@pytest.mark.parametrize("agent_is_ours", [True, False], ids=["agent-ours", "agent-theirs"])
def test_person_clear_beats_agent_change(agent_is_ours: bool) -> None:
    """A person's clear is kept over an agent's change, on either side."""
    base = _doc()
    base.set_label("g", 0, 0, 9, B, AGENT)
    person = base.copy()
    person.clear("g", 0, 0, 9, BOB)
    agent = base.copy()
    agent.set_label("g", 0, 0, 9, NB, AGENT_FOR_BOB)
    ours, theirs = (agent, person) if agent_is_ours else (person, agent)

    result = merge3(base, ours, theirs)

    assert _runs(result.document) == [(0, 9, NONE, BOB)]
    assert len(result.conflicts) == 1


def test_removed_label_does_not_come_back() -> None:
    """A marker keeps a deletion from being undone by the other side's unchanged label."""
    base = _base_with_alice()
    ours = base.copy()
    ours.clear("g", 0, 10, 20, BOB)
    theirs = base.copy()
    theirs.set_label("g", 0, 50, 60, B, CAROL)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.labels("g", 0)[10:21].tolist() == [NONE] * 11


# ---- no base -------------------------------------------------------------------------------


def test_base_none_merges_two_first_saves_as_additions() -> None:
    """With no base, two first saves of a video merge as two sets of additions."""
    ours = _doc()
    ours.set_label("g", 0, 0, 9, B, ALICE)
    ours.set_label("g", 0, 20, 29, B, ALICE)
    theirs = _doc()
    theirs.set_label("g", 0, 40, 49, NB, BOB)
    theirs.set_label("g", 0, 20, 29, B, ALICE)

    result = merge3(None, ours, theirs)

    assert result.conflicts == []
    assert _runs(result.document) == [(0, 9, B, ALICE), (20, 29, B, ALICE), (40, 49, NB, BOB)]


def test_base_none_clear_against_label_is_a_conflict() -> None:
    """Without a base, a marker against a label is a conflict."""
    ours = _doc()
    ours.set_label("g", 0, 0, 9, B, ALICE)
    ours.clear("g", 0, 0, 9, ALICE)
    theirs = _doc()
    theirs.set_label("g", 0, 0, 9, B, BOB)

    result = merge3(None, ours, theirs)

    assert len(result.conflicts) == 1
    assert _runs(result.document) == [(0, 9, NONE, ALICE)]


def test_base_none_with_an_empty_side_returns_the_other() -> None:
    """An empty side is unchanged from an empty base."""
    theirs = _doc(pose=POSE_B)
    theirs.set_label("g", 0, 0, 9, B, BOB)

    result = merge3(None, _doc(pose=POSE_A), theirs)

    assert result.conflicts == []
    assert result.document.content_equals(theirs)


# ---- poses ---------------------------------------------------------------------------------


def _diverged(ours_pose: str | None, theirs_pose: str | None, *, theirs_frames: int = 100):
    """Return a base and two sides that both changed, with the given poses."""
    base = _doc(pose=ours_pose)
    base.set_label("g", 0, 0, 9, B, ALICE)
    ours = base.copy()
    ours.set_label("g", 0, 20, 29, B, BOB)
    theirs = LabelDocument.new("video1.mp4", theirs_frames)
    theirs.pose = theirs_pose
    theirs.set_label("g", 0, 0, 9, B, ALICE)
    theirs.set_label("g", 0, 40, 49, B, CAROL)
    return base, ours, theirs


@pytest.mark.parametrize(
    ("ours_pose", "theirs_pose"),
    [(POSE_A, POSE_B), (POSE_A, None), (None, POSE_B)],
    ids=["different", "only-ours", "only-theirs"],
)
def test_different_or_missing_poses_are_not_merged(
    ours_pose: str | None, theirs_pose: str | None
) -> None:
    """Identity 0 may be a different animal in each, so nothing is merged."""
    base, ours, theirs = _diverged(ours_pose, theirs_pose)

    result = merge3(base, ours, theirs)

    assert len(result.conflicts) == 1
    conflict = result.conflicts[0]
    assert isinstance(conflict, PoseMergeConflict)
    assert result.pose_conflict is conflict
    assert (conflict.ours, conflict.theirs) == (ours_pose, theirs_pose)
    assert (conflict.ours_frames, conflict.theirs_frames) == (100, 100)
    assert result.document.content_equals(ours)
    assert result.document is not ours


def test_two_documents_without_a_pose_are_merged() -> None:
    """Without hashes on either side there is nothing to compare."""
    base, ours, theirs = _diverged(None, None)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.pose_conflict is None
    assert [r.start for r in result.document.runs()] == [0, 20, 40]


def test_assume_same_pose_merges_in_spite_of_hashes() -> None:
    """A user who confirmed the pose can merge different hashes."""
    base, ours, theirs = _diverged(POSE_A, POSE_B)

    result = merge3(base, ours, theirs, assume_same_pose=True)

    assert result.conflicts == []
    assert [r.start for r in result.document.runs()] == [0, 20, 40]
    assert result.document.pose == POSE_A


def test_different_frame_counts_are_never_merged() -> None:
    """assume_same_pose does not allow different frame counts."""
    base, ours, theirs = _diverged(POSE_A, POSE_A, theirs_frames=200)

    result = merge3(base, ours, theirs, assume_same_pose=True)

    (conflict,) = result.conflicts
    assert isinstance(conflict, PoseMergeConflict)
    assert (conflict.ours_frames, conflict.theirs_frames) == (100, 200)
    assert "frame counts" in conflict.describe()
    assert result.document.content_equals(ours)


def test_one_side_unchanged_wins_whatever_the_poses() -> None:
    """If one side is the base, the other is the result even with another pose."""
    base = _doc(pose=POSE_A)
    base.set_label("g", 0, 0, 9, B, ALICE)
    remapped = _doc(pose=POSE_B)
    remapped.set_label("g", 1, 0, 9, B, ALICE)

    result = merge3(base, base.copy(), remapped)

    assert result.conflicts == []
    assert result.document.content_equals(remapped)


@pytest.mark.parametrize("assume_same_pose", [False, True])
def test_a_base_made_with_another_pose_is_not_compared_with(assume_same_pose: bool) -> None:
    """Both sides moved to a new pose, where identity 0 can be another animal than in the base."""
    base = _doc(pose=POSE_A)
    base.set_label("g", 0, 10, 20, B, ALICE)
    ours, theirs = _doc(pose=POSE_B), _doc(pose=POSE_B)
    for side in (ours, theirs):
        side.set_label("g", 1, 10, 20, B, ALICE)
    # equal to the base by chance, so the other side seems to have deleted it
    ours.set_label("g", 0, 10, 20, B, ALICE)
    theirs.set_label("g", 2, 50, 60, B, BOB)

    for result in (
        merge3(base, ours, theirs, assume_same_pose=assume_same_pose),
        merge3(base, theirs, ours, assume_same_pose=assume_same_pose),
    ):
        assert result.conflicts == []
        assert _runs(result.document, identity=0) == [(10, 20, B, ALICE)]
        assert _runs(result.document, identity=1) == [(10, 20, B, ALICE)]
        assert _runs(result.document, identity=2) == [(50, 60, B, BOB)]


@pytest.mark.parametrize("poses", [(None, POSE_A, POSE_A), (POSE_A, POSE_A, POSE_B)])
def test_a_base_with_no_pose_or_one_sides_pose_is_compared_with(
    poses: tuple[str | None, str, str],
) -> None:
    """Such as labels just migrated, or a pose the user confirmed is the same: deletions count."""
    base, ours, theirs = (_doc(pose=pose) for pose in poses)
    for document in (base, theirs):
        document.set_label("g", 0, 10, 20, B, ALICE)
    ours.set_label("g", 1, 0, 5, B, BOB)
    theirs.set_label("g", 2, 0, 5, B, BOB)

    result = merge3(base, ours, theirs, assume_same_pose=True)

    assert _runs(result.document, identity=0) == []


def test_merged_document_keeps_a_pose_from_either_side() -> None:
    """When only one side has a hash and the user assumes the pose, it is kept."""
    base, ours, theirs = _diverged(None, POSE_B)

    result = merge3(base, ours, theirs, assume_same_pose=True)

    assert result.document.pose == POSE_B


# ---- exclusive documents -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours_editor", "theirs_editor", "kept", "removed"),
    [
        (ALICE, BOB, "grooming", "rearing"),
        (AGENT, BOB, "rearing", "grooming"),
        (BOB, AGENT, "grooming", "rearing"),
    ],
    ids=["two-people-ours-wins", "person-theirs-beats-agent", "person-ours-beats-agent"],
)
def test_exclusive_clash_between_behaviors(
    ours_editor: Editor, theirs_editor: Editor, kept: str, removed: str
) -> None:
    """Two classes on one frame are one conflict; the loser is removed without a marker."""
    base = _doc(exclusive=True)
    ours = base.copy()
    ours.set_label("grooming", 0, 10, 20, B, ours_editor)
    theirs = base.copy()
    theirs.set_label("rearing", 0, 10, 20, B, theirs_editor)

    result = merge3(base, ours, theirs)

    assert result.document.exclusive
    assert result.document.validate() == []
    assert result.document.labels(kept, 0)[10:21].tolist() == [B] * 11
    assert _runs(result.document, removed) == []
    (conflict,) = result.conflicts
    assert isinstance(conflict, MergeConflict)
    assert conflict.track == TrackKey(kept, 0)
    assert conflict.other_track == TrackKey(removed, 0)
    assert (conflict.start, conflict.end) == (10, 20)
    assert conflict.ours is not None and conflict.ours.behavior == kept
    assert conflict.theirs is not None and conflict.theirs.behavior == removed
    assert "kept" in conflict.describe()


def test_exclusive_clash_names_everyone_whose_label_was_kept_or_removed() -> None:
    """The removed label leaves no marker, so only the conflict says whose it was."""
    base = _doc(exclusive=True)
    ours, theirs = base.copy(), base.copy()
    ours.set_label("grooming", 0, 0, 14, B, ALICE)
    ours.set_label("grooming", 0, 15, 29, B, BOB)
    theirs.set_label("rearing", 0, 0, 9, B, BOB)
    theirs.set_label("rearing", 0, 10, 29, B, CAROL)

    conflicts = merge3(base, ours, theirs).conflicts

    assert [(c.start, c.end, c.ours.editor, c.theirs.editor) for c in conflicts] == [
        (0, 9, ALICE, BOB),
        (10, 14, ALICE, CAROL),
        (15, 29, BOB, CAROL),
    ]


def test_exclusive_clash_already_on_one_side_keeps_the_first_behavior() -> None:
    """If one side already had both classes, the behavior that sorts first is kept."""
    both = (
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"grooming","identity":0,"start":10,"end":20,"present":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":10,"end":20,"present":true,"editor":"alice"}\n'
    )
    base = decode_jsonl(both, exclusive=True)
    ours = base.copy()
    ours.set_label("walking", 1, 0, 5, B, ALICE)
    theirs = base.copy()
    theirs.set_label("walking", 2, 0, 5, B, BOB)

    result = merge3(base, ours, theirs)

    assert _runs(result.document, "grooming") == [(10, 20, B, ALICE)]
    assert _runs(result.document, "rearing") == []
    assert len(result.conflicts) == 1


@pytest.mark.parametrize("agent_is_ours", [True, False], ids=["agent-ours", "person-ours"])
def test_exclusive_agents_move_does_not_remove_a_persons_label(agent_is_ours: bool) -> None:
    """An agent relabels frames as another behavior while a person confirms the first one."""
    base = _doc(exclusive=True)
    base.set_label("g", 0, 0, 9, B, AGENT)
    moved = base.copy()
    moved.set_label("rear", 0, 0, 9, B, AGENT)
    confirmed = base.copy()
    confirmed.confirm("g", 0, 0, 9, BOB)
    ours, theirs = (moved, confirmed) if agent_is_ours else (confirmed, moved)

    result = merge3(base, ours, theirs)

    assert _runs(result.document, "g") == [(0, 9, B, Editor("bob", proposed_by=CLAUDE))]
    assert _runs(result.document, "rear") == []
    assert result.conflicts
    assert result.document.validate() == []


def test_exclusive_persons_move_is_kept_as_ours() -> None:
    """Two people disagree about the behavior: ours wins, as for any other label."""
    base = _doc(exclusive=True)
    base.set_label("g", 0, 0, 9, B, AGENT)
    ours = base.copy()
    ours.set_label("rear", 0, 0, 9, B, ALICE)
    theirs = base.copy()
    theirs.confirm("g", 0, 0, 9, BOB)

    result = merge3(base, ours, theirs)

    assert _runs(result.document, "rear") == [(0, 9, B, ALICE)]
    assert _runs(result.document, "g") == []


def test_exclusive_if_either_side_is() -> None:
    """The multi-class rule applies if either side is exclusive."""
    base = _doc()
    ours = base.copy()
    ours.set_label("grooming", 0, 10, 20, B, ALICE)
    theirs = _doc(exclusive=True)
    theirs.set_label("rearing", 0, 10, 20, B, BOB)

    result = merge3(base, ours, theirs)

    assert result.document.exclusive
    assert result.document.validate() == []


@pytest.mark.parametrize(
    ("grooming_clearer", "rearing_clearer", "kept"),
    [
        (CAROL, BOB, ("rearing", BOB)),
        (ALICE, BOB, ("grooming", ALICE)),
        (AGENT, BOB, ("rearing", BOB)),
        (BOB, AGENT_FOR_BOB, ("grooming", BOB)),
    ],
    ids=[
        "first-name-wins",
        "first-name-wins-other-track",
        "person-beats-agent",
        "person-beats-agent-other-track",
    ],
)
def test_exclusive_one_marker_per_frame(
    grooming_clearer: Editor, rearing_clearer: Editor, kept: tuple[str, Editor]
) -> None:
    """Each frame keeps one marker per identity: a person's, then the first (user, agent)."""
    # a line merge left two classes on frames 0-9; each side cleared one of them
    base = decode_jsonl(
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"grooming","identity":0,"start":0,"end":9,"present":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":0,"end":9,"present":true,"editor":"bob"}\n',
        exclusive=True,
    )
    ours = base.copy()
    ours.clear("grooming", 0, 0, 9, grooming_clearer, overwrite_human=True)
    theirs = base.copy()
    theirs.clear("rearing", 0, 0, 9, rearing_clearer, overwrite_human=True)

    forward = merge3(base, ours, theirs)
    backward = merge3(base, theirs, ours)

    assert forward.conflicts == backward.conflicts == []
    for result in (forward, backward):
        markers = [
            (r.start, r.end, r.behavior, r.editor)
            for r in result.document.runs(include_cleared=True)
        ]
        assert markers == [(0, 9, kept[0], kept[1])]
    assert encode_jsonl(forward.document) == encode_jsonl(backward.document)


def test_exclusive_no_marker_under_a_label() -> None:
    """A marker on one class is dropped where another class has a label after the merge."""
    base = _doc(exclusive=True)
    base.set_label("grooming", 0, 0, 9, B, ALICE)
    ours = base.copy()
    ours.clear("grooming", 0, 0, 9, BOB)
    theirs = base.copy()
    theirs.set_label("rearing", 0, 0, 9, B, CAROL)
    theirs.set_label("rearing", 0, 50, 55, B, CAROL)

    result = merge3(base, ours, theirs)

    assert _runs(result.document, "grooming") == []
    assert _runs(result.document, "rearing") == [(0, 9, B, CAROL), (50, 55, B, CAROL)]


def test_exclusive_marker_survives_beside_an_old_not_behavior_run() -> None:
    """Only BEHAVIOR on another track removes a marker in a merge, per the ADR."""
    base = decode_jsonl(
        '{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\n'
        '{"behavior":"rearing","identity":0,"start":0,"end":9,"cleared":true,"editor":"bob"}\n'
        '{"behavior":"walking","identity":0,"start":0,"end":9,"present":false,"editor":"alice"}\n',
        exclusive=True,
    )
    ours = base.copy()
    ours.set_label("grooming", 1, 50, 55, B, ALICE)
    theirs = base.copy()
    theirs.set_label("grooming", 2, 50, 55, B, CAROL)

    result = merge3(base, ours, theirs)

    assert _runs(result.document, "rearing") == [(0, 9, NONE, BOB)]


# ---- annotations ---------------------------------------------------------------------------


def _ann(annotation_id: str, tag: str = "odd", editor: Editor = ALICE) -> TimelineAnnotation:
    """Return an annotation stamped with an editor."""
    return TimelineAnnotation(annotation_id, 0, 5, tag, "#F00", editor=editor)


def _with_annotations(*annotations: TimelineAnnotation) -> LabelDocument:
    """Return a document holding the given annotations as they are."""
    document = _doc()
    for annotation in annotations:
        document._load_annotation(annotation)
    return document


def test_annotation_merge_rules() -> None:
    """Annotations merge by id: additions, deletions and one-sided changes all apply."""
    base = _with_annotations(
        _ann("deleted-ours"),
        _ann("deleted-theirs"),
        _ann("changed-ours"),
        _ann("changed-theirs"),
        _ann("same-change"),
        _ann("untouched"),
    )
    ours = _with_annotations(
        _ann("deleted-theirs"),
        _ann("changed-ours", tag="new"),
        _ann("changed-theirs"),
        _ann("same-change", tag="both", editor=BOB),
        _ann("untouched"),
        _ann("added-ours"),
    )
    theirs = _with_annotations(
        _ann("deleted-ours"),
        _ann("changed-ours"),
        _ann("changed-theirs", tag="new", editor=BOB),
        _ann("same-change", tag="both", editor=BOB),
        _ann("untouched"),
        _ann("added-theirs"),
    )

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    merged = {a.id: (a.tag, a.editor) for a in result.document.annotations()}
    assert merged == {
        "changed-ours": ("new", ALICE),
        "changed-theirs": ("new", BOB),
        "same-change": ("both", BOB),
        "untouched": ("odd", ALICE),
        "added-ours": ("odd", ALICE),
        "added-theirs": ("odd", ALICE),
    }


def test_annotation_changed_differently_keeps_ours() -> None:
    """Changed differently on both sides: a conflict resolved to ours."""
    base = _with_annotations(_ann("a"))
    ours = _with_annotations(_ann("a", tag="ours"))
    theirs = _with_annotations(_ann("a", tag="theirs"))

    result = merge3(base, ours, theirs)

    (conflict,) = result.conflicts
    assert isinstance(conflict, AnnotationMergeConflict)
    assert conflict.annotation_id == "a"
    assert conflict.base == _ann("a")
    assert conflict.ours == _ann("a", tag="ours")
    assert conflict.theirs == _ann("a", tag="theirs")
    assert result.document.annotation("a") == _ann("a", tag="ours")
    assert "kept ours" in conflict.describe()


@pytest.mark.parametrize("deleted_ours", [True, False], ids=["deleted-ours", "deleted-theirs"])
def test_annotation_changed_and_deleted_keeps_the_change(deleted_ours: bool) -> None:
    """Changed on one side and deleted on the other: a conflict that keeps the change."""
    base = _with_annotations(_ann("a"))
    changed = _with_annotations(_ann("a", tag="changed"))
    deleted = _with_annotations()
    ours, theirs = (deleted, changed) if deleted_ours else (changed, deleted)

    result = merge3(base, ours, theirs)

    (conflict,) = result.conflicts
    assert isinstance(conflict, AnnotationMergeConflict)
    assert (conflict.ours is None) is deleted_ours
    assert (conflict.theirs is None) is not deleted_ours
    assert result.document.annotation("a") == _ann("a", tag="changed")
    assert "deleted" in conflict.describe()


def test_annotation_attribution_only_change_is_a_change() -> None:
    """A confirmation on one side is a change, and wins against an untouched side."""
    base = _with_annotations(_ann("a", editor=AGENT))
    ours = _with_annotations(_ann("a", editor=Editor("bob", proposed_by=CLAUDE)))
    ours.set_label("g", 0, 0, 0, B, BOB)
    theirs = _with_annotations(_ann("a", editor=AGENT))
    theirs.set_label("g", 0, 9, 9, B, CAROL)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.annotation("a").editor == Editor("bob", proposed_by=CLAUDE)  # type: ignore[union-attr]


def test_annotations_added_on_both_sides_with_one_id_conflict() -> None:
    """With no base, the same id added differently on both sides is a conflict kept as ours."""
    ours = _with_annotations(_ann("a", tag="ours"))
    theirs = _with_annotations(_ann("a", tag="theirs"))

    result = merge3(None, ours, theirs)

    assert len(result.conflicts) == 1
    assert result.document.annotation("a").tag == "ours"  # type: ignore[union-attr]


# ---- Hub user IDs (the header's editors map) ------------------------------------------

ALICE_ID = "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11"
BOB_ID = "a1b2c3d4-e5f6-4789-abcd-ef0123456789"


def _with_ids(document: LabelDocument, **ids: str) -> LabelDocument:
    """Return the document after giving editor names Hub user IDs."""
    for name, user_id in ids.items():
        document.set_editor_id(name, user_id)
    return document


def test_editor_ids_of_both_sides_are_joined() -> None:
    """Each side's labels keep their editor's user ID in the merged file."""
    base = _base_with_alice()
    ours = _with_ids(base.copy(), alice=ALICE_ID)
    ours.set_label("g", 0, 30, 40, B, ALICE)
    theirs = _with_ids(base.copy(), bob=BOB_ID)
    theirs.set_label("g", 0, 60, 70, B, BOB)

    for result in (merge3(base, ours, theirs), merge3(base, theirs, ours)):
        assert result.conflicts == []
        assert result.document.editor_ids == {"alice": ALICE_ID, "bob": BOB_ID}
    texts = _merge_both_ways(base, ours, theirs)
    assert texts[0] == texts[1]


def test_editor_ids_agreeing_on_both_sides_are_not_a_conflict() -> None:
    """Both sides recording the same user ID for a name is no conflict."""
    base = _base_with_alice()
    ours = _with_ids(base.copy(), alice=ALICE_ID)
    ours.set_label("g", 0, 30, 40, B, ALICE)
    theirs = _with_ids(base.copy(), alice=ALICE_ID)
    theirs.set_label("g", 0, 60, 70, B, ALICE)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.editor_ids == {"alice": ALICE_ID}


def test_a_name_with_two_user_ids_is_a_conflict_resolved_to_ours() -> None:
    """Two accounts under one name can't both be right; ours is kept and the clash reported."""
    base = _base_with_alice()
    ours = _with_ids(base.copy(), alice=ALICE_ID)
    ours.set_label("g", 0, 30, 40, B, ALICE)
    theirs = _with_ids(base.copy(), alice=BOB_ID)
    theirs.set_label("g", 0, 60, 70, B, ALICE)

    result = merge3(base, ours, theirs)

    assert result.conflicts == [EditorMergeConflict("alice", ALICE_ID, BOB_ID)]
    assert result.document.editor_ids == {"alice": ALICE_ID}
    assert "kept ours" in result.conflicts[0].describe()
    assert [r.start for r in result.document.runs("g", 0)] == [10, 30, 60]


def test_a_user_id_clash_for_a_name_the_merge_drops_is_not_reported() -> None:
    """A name both sides use but no merged label does is not written, so its clash is moot."""
    base = _doc()
    base.set_label("g", 0, 10, 20, B, BOB)
    base.set_label("g", 0, 50, 60, B, BOB)
    ours = _with_ids(base.copy(), bob=BOB_ID, alice=ALICE_ID)
    ours.set_label("g", 0, 50, 60, B, ALICE)
    theirs = _with_ids(base.copy(), bob=ALICE_ID, carol=BOB_ID)
    theirs.set_label("g", 0, 10, 20, B, CAROL)
    assert "bob" in ours.editor_ids and "bob" in theirs.editor_ids

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.editor_ids == {"alice": ALICE_ID, "carol": BOB_ID}


def test_editor_ids_come_through_when_one_side_is_unchanged() -> None:
    """When only one side changed, the result is that side, map included."""
    base = _base_with_alice()
    theirs = _with_ids(base.copy(), alice=ALICE_ID)
    theirs.set_label("g", 0, 30, 40, B, ALICE)

    result = merge3(base, base.copy(), theirs)

    assert result.document.editor_ids == {"alice": ALICE_ID}


def test_an_added_user_id_alone_is_a_change() -> None:
    """Hub recording a user ID for labels already there changes the file, and merges."""
    base = _base_with_alice()
    ours = base.copy()
    ours.set_label("g", 0, 30, 40, B, BOB)
    theirs = _with_ids(base.copy(), alice=ALICE_ID)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.editor_ids == {"alice": ALICE_ID}
    assert [r.start for r in result.document.runs("g", 0)] == [10, 30]


def test_sides_for_different_videos_are_not_merged() -> None:
    """Labels of one video never merge into another's."""
    ours = _doc()
    ours.set_label("g", 0, 10, 20, B, ALICE)
    theirs = LabelDocument.new("video2.mp4", 100)
    theirs.set_label("g", 0, 30, 40, B, BOB)

    with pytest.raises(ValueError, match="cannot merge labels of video2.mp4"):
        merge3(None, ours, theirs)


# ---- what each side brings -------------------------------------------------------------------


@pytest.mark.parametrize("mine", [True, False])
def test_the_record_of_the_migration_is_kept_from_either_side(mine: bool) -> None:
    """It names the labeler of the format 1 file, which nothing else does."""
    record = {"version": 1, "labeler": "carol"}
    migrated = LabelDocument("video1.mp4", 100, migrated_from=record)
    migrated.set_label("g", 0, 1, 2, B, ALICE)
    other = _doc()
    other.set_label("g", 0, 5, 6, B, BOB)
    ours, theirs = (migrated, other) if mine else (other, migrated)
    assert merge3(None, ours, theirs).document.migrated_from == record


def test_both_sides_moved_to_a_pose_with_another_number_of_frames() -> None:
    """Nothing in them can be compared with the base, also if no side names its pose."""
    base = _base_with_alice()
    ours, theirs = _doc(num_frames=90), _doc(num_frames=90)
    ours.set_label("g", 0, 1, 2, B, ALICE)
    theirs.set_label("g", 0, 80, 89, B, BOB)
    result = merge3(base, ours, theirs)
    assert result.conflicts == []
    assert _runs(result.document) == [(1, 2, B, ALICE), (80, 89, B, BOB)]


@pytest.mark.parametrize("mine", [True, False])
def test_the_result_is_multi_class_if_either_side_is(mine: bool) -> None:
    """Also if only one side changed anything."""
    base = _base_with_alice()
    changed, unchanged = base.copy(), base.copy()
    changed.set_label("g", 0, 30, 40, B, BOB)
    unchanged.exclusive = True
    ours, theirs = (changed, unchanged) if mine else (unchanged, changed)
    assert merge3(base, ours, theirs).document.exclusive


def test_a_behavior_we_deleted_stays_deleted_in_a_binary_project() -> None:
    """An agent's label of another behavior does not mean that the agent removed it."""
    base = _base_with_alice()
    ours, theirs = base.copy(), base.copy()
    ours.delete_behavior("g")
    ours.set_label("h", 0, 10, 20, B, AGENT)
    theirs.set_label("g", 0, 10, 20, NB, BOB)
    result = merge3(base, ours, theirs)
    assert _runs(result.document) == []
    assert _runs(result.document, "h") == [(10, 20, B, AGENT)]
    [conflict] = result.conflicts
    assert conflict.describe() == (
        "'g' identity 0 frames 10-20: ours unlabeled, theirs not behavior by bob"
    )


def test_a_conflict_says_what_each_side_did() -> None:
    """The dialog and the command line print this line."""
    base = _base_with_alice()
    ours, theirs = base.copy(), base.copy()
    ours.set_label("g", 0, 10, 20, B, AGENT_FOR_BOB, overwrite_human=True)
    ours.set_label("g", 0, 10, 20, NB, AGENT_FOR_BOB, overwrite_human=True)
    theirs.clear("g", 0, 10, 20, BOB)
    [conflict] = merge3(base, ours, theirs).conflicts
    assert conflict.describe() == (
        f"'g' identity 0 frames 10-20: ours not behavior by bob via {CLAUDE}, "
        "theirs cleared by bob"
    )


def test_two_people_label_one_frame_as_two_behaviors() -> None:
    """Ours is kept, also where both sides' labels of it have the same value."""
    base = _doc(exclusive=True)
    base.set_label("b", 0, 0, 9, B, CAROL)
    ours, theirs = base.copy(), base.copy()
    ours.set_label("b", 0, 0, 9, B, ALICE)
    theirs.set_label("a", 0, 0, 9, B, BOB)
    result = merge3(base, ours, theirs)
    assert _runs(result.document, "b") == [(0, 9, B, ALICE)]
    assert _runs(result.document, "a") == []


def test_a_person_is_kept_over_an_agent_that_labeled_several_behaviors() -> None:
    """Each of them removed part of the label that the person has changed since."""
    base = _doc(exclusive=True)
    base.set_label("g", 0, 0, 29, B, ALICE)
    ours, theirs = base.copy(), base.copy()
    for behavior, start in (("h", 0), ("k", 10), ("z", 20)):
        ours.set_label(behavior, 0, start, start + 4, B, AGENT, overwrite_human=True)
    theirs.set_label("g", 0, 0, 29, B, BOB)
    result = merge3(base, ours, theirs).document
    assert _runs(result) == [(0, 29, B, BOB)]
    assert result.behaviors(include_cleared=True) == ["g"]


def test_one_persons_two_markers_leave_the_one_that_sorts_first() -> None:
    """Whoever merges, so that both clones end up with the same file."""
    base = _doc(exclusive=True)
    ours, theirs = base.copy(), base.copy()
    for side, behavior in ((ours, "b"), (theirs, "a")):
        side.set_label(behavior, 0, 0, 9, B, ALICE)
        side.clear(behavior, 0, 0, 9, BOB)
    one, other = _merge_both_ways(base, ours, theirs)
    assert one == other
    assert _runs(decode_jsonl(one), "a") == [(0, 9, NONE, BOB)]
    assert _runs(decode_jsonl(one), "b") == []
