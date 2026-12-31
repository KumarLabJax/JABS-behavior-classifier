"""Guarded BALE label edits (``jabs.bale.relabel_guard``)."""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from jabs.bale.relabel_guard import (
    BaleUndoStack,
    BatchBoutEditItem,
    UndoConflictError,
    apply_batch_bout_edits,
    apply_bout_edit,
    split_gap_frames,
)
from jabs.core.pose_protocol import PoseLike
from jabs.io.labels import Editor, LabelDocument, LabelRun, LabelValue
from jabs.project import Project, VideoLabels

POSE_SOURCE = (
    Path(__file__).parents[2]
    / "packages"
    / "jabs-io"
    / "tests"
    / "data"
    / "legacy-pose"
    / "v8-with-centers.h5"
)
ALICE = Editor("alice")
BOB = Editor("bob")
BOBS_AGENT = Editor("bob", agent="claude-code/claude-opus-5-5")


@pytest.mark.parametrize(
    ("split_frame", "expected"),
    [(20, (19, 21)), (11, (11, 12)), (10, (11, 11)), (29, (28, 29)), (30, (29, 29))],
    ids=["middle", "next-to-start", "at-start", "next-to-end", "at-end"],
)
def test_split_gap_frames(split_frame: int, expected: tuple[int, int]) -> None:
    """The gap is the split frame and its neighbors, off the bout's first and last frames."""
    assert split_gap_frames(10, 30, split_frame) == expected


def _video_labels(project: Project) -> tuple[VideoLabels, PoseLike]:
    """Load the labels of a.avi, or start empty ones."""
    pose = project.load_pose_est(project.video_manager.video_path("a.avi"))
    labels = project.video_manager.load_video_labels("a.avi", pose)
    return labels or VideoLabels("a.avi", pose.num_frames, editor=project.editor), pose


def _new_project(project_dir: Path, label_format: int) -> Project:
    """Create a project alice opened, with one video and no labels."""
    (project_dir / "a.avi").touch()
    shutil.copyfile(POSE_SOURCE, project_dir / "a_pose_est_v8.h5")
    project = Project(
        project_dir, enable_session_tracker=False, editor=ALICE, new_label_format=label_format
    )
    project.settings_manager.save_behavior("groom", {})
    return project


@pytest.fixture
def project(tmp_path: Path) -> Project:
    """A format 2 project alice opened, with labels that bob and bob's agent made."""
    project = _new_project(tmp_path, label_format=2)
    labels, pose = _video_labels(project)
    labels.document.set_label("groom", 0, 10, 20, LabelValue.BEHAVIOR, BOBS_AGENT)
    labels.document.set_label("groom", 0, 40, 50, LabelValue.NOT_BEHAVIOR, BOB)
    labels.document.clear("groom", 0, 48, 50, BOB)
    project.save_annotations(labels, pose)
    return project


def _runs(project: Project) -> list[LabelRun]:
    """Read the stored runs of a.avi, cleared ones included."""
    return list(project.load_label_document("a.avi").runs(include_cleared=True))


def _delete_both(project: Project, undo_stack: BaleUndoStack) -> None:
    """Delete bob's and the agent's bouts one at a time."""
    for start, end in ((10, 20), (40, 50)):
        apply_bout_edit(
            project,
            "groom",
            video="a.avi",
            identity=0,
            action="delete",
            start_frame=start,
            end_frame=end,
            undo_stack=undo_stack,
        )


def _relabel_both(project: Project, undo_stack: BaleUndoStack) -> None:
    """Relabel bob's and the agent's bouts in one batch."""
    items = [BatchBoutEditItem("a.avi", 0, "groom", s, e) for s, e in ((10, 20), (40, 50))]
    apply_batch_bout_edits(
        project, "groom", items, batch_action="set_behavior", undo_stack=undo_stack
    )


def _flip_first(project: Project, undo_stack: BaleUndoStack) -> None:
    """Relabel the bout on frames 10-20 as not the behavior."""
    apply_bout_edit(
        project,
        "groom",
        video="a.avi",
        identity=0,
        action="flip",
        start_frame=10,
        end_frame=20,
        undo_stack=undo_stack,
    )


@pytest.mark.parametrize("edit", [_delete_both, _relabel_both], ids=["single", "batch"])
def test_undo_and_redo_keep_who_made_each_label(
    project: Project, edit: Callable[[Project, BaleUndoStack], None]
) -> None:
    """Undo puts labels back as their editors', and redo the edit as whoever made it."""
    before = _runs(project)
    assert {run.editor for run in before} == {BOB, BOBS_AGENT}
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    edited = _runs(project)
    assert ALICE in {run.editor for run in edited}

    while undo_stack.can_undo:
        undo_stack.undo(project)
    assert _runs(project) == before
    # the agent's proposal is still unconfirmed, so training still leaves it out
    trained_on = project.load_label_document("a.avi").runs(
        label_filter=project.training_label_filter
    )
    assert {run.editor for run in trained_on} == {BOB}

    project.editor = BOB
    while undo_stack.can_redo:
        undo_stack.redo(project)
    assert _runs(project) == edited


def _label_a_new_behavior(document: LabelDocument) -> None:
    """Label a behavior that did not exist when the edit was made."""
    document.set_label("rear", 0, 12, 18, LabelValue.BEHAVIOR, BOB)


def _confirm(document: LabelDocument) -> None:
    """Confirm the edited labels as bob's, which changes no value."""
    document.confirm("groom", 0, 10, 20, BOB)


@pytest.mark.parametrize("edit", [_relabel_both, _flip_first], ids=["batch", "single"])
@pytest.mark.parametrize(
    "later_change", [_label_a_new_behavior, _confirm], ids=["new-behavior", "confirmed"]
)
def test_undo_never_replaces_later_work(
    project: Project,
    edit: Callable[[Project, BaleUndoStack], None],
    later_change: Callable[[LabelDocument], None],
) -> None:
    """Labels someone changed on the same frames after the edit block the undo."""
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    labels, pose = _video_labels(project)
    later_change(labels.document)
    project.save_annotations(labels, pose)
    changed = _runs(project)

    with pytest.raises(UndoConflictError, match="changed in another window"):
        undo_stack.undo(project)

    assert _runs(project) == changed


def test_undo_in_a_format_1_project_compares_only_values(tmp_path: Path) -> None:
    """Format 1 stores one labeler per file, which must not look like someone else's change."""
    project = _new_project(tmp_path, label_format=1)
    labels, pose = _video_labels(project)
    labels.get_track_labels("0", "groom").label_behavior(10, 20)
    project.save_annotations(labels, pose)
    before = _runs(project)
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    _flip_first(project, undo_stack)
    edited = _runs(project)

    undo_stack.undo(project)
    assert _runs(project) == before
    undo_stack.redo(project)
    assert _runs(project) == edited


@pytest.mark.parametrize("edit", [_flip_first, _relabel_both], ids=["single", "batch"])
def test_an_edit_of_an_unlabeled_video_is_the_labelers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[Project, BaleUndoStack], None],
) -> None:
    """The name JABS shows labels it, not the one the computer's environment names."""
    monkeypatch.setenv("JABS_EDITOR", "labstation")
    project = _new_project(tmp_path, label_format=2)

    edit(project, BaleUndoStack())

    assert {run.editor for run in _runs(project)} == {ALICE}
