"""Guarded BALE label edits (``jabs.bale.relabel_guard``)."""

import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from jabs.bale.bout_extractor import collect_labeled_bout_records
from jabs.bale.models import BoutFeatureMatrix, BoutRecord
from jabs.bale.outlier_and_confusion import compute_confusion_and_outliers
from jabs.bale.prediction_extractor import _load_annotated_frame_masks
from jabs.bale.relabel_guard import (
    BaleUndoStack,
    BatchBoutEditItem,
    UndoConflictError,
    apply_batch_bout_edits,
    apply_bout_edit,
    split_gap_frames,
)
from jabs.continuum.cohort import collect_bookmarked_bout_records
from jabs.core.enums import ClassifierMode
from jabs.core.pose_protocol import PoseLike
from jabs.io.annotations import LabelStoreBusy, LocalAnnotationStore, edit_labels
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelFilter,
    LabelRun,
    LabelValue,
    TimelineAnnotation,
)
from jabs.project import Project, VideoLabels
from jabs.project.project import SavedLabels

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
    """Create a project alice opened, with two videos and no labels."""
    for stem in ("a", "b"):
        (project_dir / f"{stem}.avi").touch()
        shutil.copyfile(POSE_SOURCE, project_dir / f"{stem}_pose_est_v8.h5")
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


def _confirm(document: LabelDocument) -> None:
    """Confirm the edited labels as bob's, which changes no value."""
    document.confirm("groom", 0, 10, 20, BOB)


def _bob_saves(project: Project, change: Callable[[LabelDocument], object]) -> None:
    """Change the stored labels of a.avi as another program would."""
    edit_labels(
        LocalAnnotationStore(project.project_paths.labels_dir, label_format=2), "a.avi", change
    )


BOTH_EDITS = pytest.mark.parametrize("edit", [_relabel_both, _flip_first], ids=["batch", "single"])


@BOTH_EDITS
def test_undo_never_replaces_later_work(
    project: Project, edit: Callable[[Project, BaleUndoStack], None]
) -> None:
    """Edited labels that someone has confirmed since block the undo."""
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    _bob_saves(project, _confirm)
    changed = _runs(project)

    with pytest.raises(UndoConflictError, match="changed in another window"):
        undo_stack.undo(project)

    assert _runs(project) == changed


@BOTH_EDITS
def test_labels_of_another_behavior_neither_block_an_undo_nor_change(
    project: Project, edit: Callable[[Project, BaleUndoStack], None]
) -> None:
    """In a binary project, an agent can propose another behavior on the same frames."""
    before = _runs(project)
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    edited = _runs(project)
    _bob_saves(project, lambda d: d.set_label("rear", 0, 12, 18, LabelValue.BEHAVIOR, BOBS_AGENT))

    undo_stack.undo(project)
    runs = _runs(project)
    assert [run for run in runs if run.behavior == "groom"] == before
    [proposal] = [run for run in runs if run.behavior == "rear"]
    assert (proposal.start, proposal.end, proposal.editor) == (12, 18, BOBS_AGENT)

    undo_stack.redo(project)
    assert [run for run in _runs(project) if run.behavior == "groom"] == edited


def test_labels_of_another_class_block_an_undo_in_a_multiclass_project(project: Project) -> None:
    """There an edit can remove any other class, so its undo would too."""
    project.settings_manager.save_behavior("rear", {})
    project.settings_manager.save_project_file(
        {"settings": {"classifier_mode": ClassifierMode.MULTICLASS}}
    )
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    _delete_both(project, undo_stack)
    _bob_saves(project, lambda d: d.set_label("rear", 0, 42, 45, LabelValue.BEHAVIOR, BOB))

    with pytest.raises(UndoConflictError):
        undo_stack.undo(project)


@BOTH_EDITS
def test_undo_of_an_edit_merged_with_someone_elses_puts_theirs_back(
    project: Project,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[Project, BaleUndoStack], None],
) -> None:
    """Bob saves while alice's edit is being made, so her save merges the two."""
    save = Project.save_annotations
    stored: list[list[LabelRun]] = []

    def bob_is_first(self: Project, *args: object, **kwargs: object) -> SavedLabels:
        if not stored:
            _bob_saves(
                self, lambda d: d.set_label("groom", 0, 15, 25, LabelValue.NOT_BEHAVIOR, BOB)
            )
            stored.append(_runs(self))
        return save(self, *args, **kwargs)

    monkeypatch.setattr(Project, "save_annotations", bob_is_first)
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    merged = _runs(project)
    assert merged != stored[0]

    undo_stack.undo(project)
    assert _runs(project) == stored[0]
    undo_stack.redo(project)
    assert _runs(project) == merged


@BOTH_EDITS
def test_undo_is_refused_if_someone_saves_while_it_runs(
    project: Project,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[Project, BaleUndoStack], None],
) -> None:
    """Merging the two, as other saves do, would keep this side's labels over bob's."""
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    edit(project, undo_stack)
    save = LocalAnnotationStore.save_labels
    stored: list[list[LabelRun]] = []

    def bob_is_first(self: LocalAnnotationStore, *args: object, **kwargs: object) -> str:
        if not stored:
            stored.append([])
            _bob_saves(
                project, lambda d: d.set_label("groom", 0, 15, 25, LabelValue.NOT_BEHAVIOR, BOB)
            )
            stored[0] = _runs(project)
        return save(self, *args, **kwargs)

    monkeypatch.setattr(LocalAnnotationStore, "save_labels", bob_is_first)

    with pytest.raises(UndoConflictError):
        undo_stack.undo(project)

    assert _runs(project) == stored[0]
    assert not project.project_paths.label_conflicts_dir.exists()


def test_undo_reports_a_busy_lock_as_such_and_can_be_tried_again(project: Project) -> None:
    """Nobody changed the labels, so the undo history is still good."""
    before = _runs(project)
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    _flip_first(project, undo_stack)
    lock = LocalAnnotationStore(project.project_paths.labels_dir, label_format=2).lock_path(
        "a.avi"
    )
    lock.write_text(json.dumps({"token": "t", "host": "elsewhere", "pid": 1}))

    with pytest.raises(LabelStoreBusy):
        undo_stack.undo(project)

    lock.unlink()
    undo_stack.undo(project)
    assert _runs(project) == before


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


def test_bale_shows_ai_labels_but_does_not_learn_from_them(project: Project) -> None:
    """An agent's unconfirmed proposal is listed, and left out of BALE's own models."""
    bouts = {
        b.start_frame: b.trains_models for b in collect_labeled_bout_records(project, "groom")
    }
    learned_from = collect_labeled_bout_records(
        project, "groom", label_filter=project.training_label_filter
    )
    assert bouts == {10: False, 40: True}
    assert [b.start_frame for b in learned_from] == [40]

    project.training_label_filter = LabelFilter()
    assert all(b.trains_models for b in collect_labeled_bout_records(project, "groom"))


@pytest.mark.parametrize(("agent_frames", "learned"), [(3, True), (30, False)])
def test_bale_learns_from_a_bout_that_is_mostly_a_persons(
    project: Project, agent_frames: int, learned: bool
) -> None:
    """An agent that extends a person's bout a little must not take it from the models."""
    end = 60 + agent_frames
    _bob_saves(project, lambda d: d.set_label("groom", 1, 50, 60, LabelValue.BEHAVIOR, BOB))
    _bob_saves(
        project, lambda d: d.set_label("groom", 1, 61, end, LabelValue.BEHAVIOR, BOBS_AGENT)
    )

    [bout] = [b for b in collect_labeled_bout_records(project, "groom") if b.identity == 1]

    assert (bout.start_frame, bout.end_frame) == (50, end)
    assert bout.is_reference == learned


def test_a_batch_undo_stopped_part_way_keeps_the_rest(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Someone changes the second video after both were checked and the first was undone."""
    items = []
    for video in ("a.avi", "b.avi"):
        items.append(BatchBoutEditItem(video, 0, "groom", 10, 20))
    undo_stack = BaleUndoStack(verify_expected_spans=True)
    apply_batch_bout_edits(
        project, "groom", items, batch_action="set_not_behavior", undo_stack=undo_stack
    )
    edit = project.edit_label_document

    def second_is_refused(video: str, *args: object, **kwargs: object) -> object:
        if video == "b.avi":
            raise UndoConflictError("changed in another window")
        return edit(video, *args, **kwargs)

    monkeypatch.setattr(project, "edit_label_document", second_is_refused)
    saved: list[str] = []

    with pytest.raises(UndoConflictError):
        undo_stack.undo(project, on_video_labels_saved=lambda video, _labels: saved.append(video))

    assert saved == ["a.avi"]
    assert undo_stack.can_undo, "b.avi can still be undone"
    assert undo_stack.can_redo, "a.avi can be redone"


def test_bale_doubts_an_ai_label_its_models_disagree_with() -> None:
    """A proposal no model learned from is scored by the models, not given a default."""
    rng = np.random.default_rng(0)
    records, rows = [], []
    for i in range(24):
        positive = i % 2 == 0
        records.append(_bout(i, positive))
        rows.append(rng.normal(3.0 if positive else -3.0, 0.3, 14))
    records.append(dataclasses.replace(_bout(24, True), trains_models=False))
    rows.append(rng.normal(-3.0, 0.3, 14))
    matrix = BoutFeatureMatrix(
        records=records,
        X_bout=np.asarray(rows, dtype=np.float32),
        stat_names=[f"s{i}" for i in range(14)],
        base_feature_names=["x", "y"],
        stat_to_base_idx=np.repeat(np.arange(2, dtype=np.int32), 7),
        frame_features_by_bout={},
    )

    result = compute_confusion_and_outliers(matrix)

    assert result.oof_top_class[24] == "Not-groom"
    assert result.oof_mean_probs[24] < 0.3
    assert result.confusion_scores[24] > max(result.confusion_scores[:24])


def _bout(bout_id: int, positive: bool) -> BoutRecord:
    """Return a labeled bout, each on its own animal."""
    return BoutRecord(
        bout_id=bout_id,
        source="labeled",
        video=f"v{bout_id // 2}.avi",
        identity=0,
        behavior="groom",
        class_name="groom" if positive else "Not-groom",
        is_positive=positive,
        start_frame=10,
        end_frame=30,
        duration_frames=21,
    )


@pytest.mark.parametrize("multiclass", [False, True])
def test_trimming_an_ai_bout_records_who_proposed_it(project: Project, multiclass: bool) -> None:
    """The frames that stay were an AI's, and trimming the bout confirms them."""
    if multiclass:
        settings = {"settings": {"classifier_mode": ClassifierMode.MULTICLASS}}
        project.settings_manager.save_project_file(settings)
        assert project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS

    apply_bout_edit(
        project,
        "groom",
        video="a.avi",
        identity=0,
        action="trim",
        start_frame=10,
        end_frame=20,
        trim_bounds=(12, 18),
    )

    runs = [(r.start, r.end, r.value, r.editor) for r in _runs(project) if r.end <= 20]
    assert runs == [
        (10, 11, LabelValue.NONE, ALICE),
        (12, 18, LabelValue.BEHAVIOR, Editor("alice", proposed_by=BOBS_AGENT.agent)),
        (19, 20, LabelValue.NONE, ALICE),
    ]


def test_bouts_made_for_another_pose_file_are_not_learned_from(project: Project) -> None:
    """The project's features for them would be those of other animals."""
    document = LabelDocument("b.avi", 120, pose="points-blake2b:" + "0" * 64)
    document.set_label("groom", 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    project.annotation_store.save_labels(document)

    records = collect_labeled_bout_records(project, "groom")

    assert {record.video for record in records} == {"a.avi"}
    # nor do they hide predictions made for the pose file the project has now
    assert {video for video, _ in _load_annotated_frame_masks(project, None, "groom")} == {"a.avi"}


def test_bookmarked_ai_labels_are_not_learned_from(project: Project) -> None:
    """The Bout Visualizer's bookmarks follow the same rules as its other scopes."""
    other_pose = LabelDocument("b.avi", 120, pose="points-blake2b:" + "0" * 64)
    other_pose.set_label("groom", 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    note = TimelineAnnotation("n1", 12, 14, "check", "#FF0000", identity=0, description="#check")
    other_pose.upsert_annotation(note, BOB)
    project.annotation_store.save_labels(other_pose)
    labels, pose = _video_labels(project)
    for annotation_id, start in (("n1", 12), ("n2", 42)):
        labels.document.upsert_annotation(
            dataclasses.replace(note, id=annotation_id, start=start, end=start + 2), BOB
        )
    labels.replace_document(labels._document)
    project.save_annotations(labels, pose)

    records = collect_bookmarked_bout_records(project, behavior="groom")

    # bob's agent proposed the bout from frame 10, and bob made the one from frame 40
    assert [(r.video, r.start_frame, r.trains_models) for r in records] == [
        ("a.avi", 10, False),
        ("a.avi", 40, True),
    ]
