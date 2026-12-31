"""Tests for a Project whose labels are in label format 2 (ADR 0004).

Each test builds a small real project: copies of a 120-frame, three-identity v8 pose file
beside tiny videos. Labels are made through the same objects the GUI uses
(``VideoLabels`` and ``Project.save_annotations``), and other writers (another session, an
agent working through the CLI) are simulated with a second ``Project`` or with
``edit_labels`` on a ``LocalAnnotationStore`` over the same ``jabs/labels`` directory.
"""

from __future__ import annotations

import gzip
import json
import shutil
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

import jabs.io.pose_estimation.pose as pose_module
import jabs.project.project as project_module
from jabs.classifier import MultiClassClassifier
from jabs.core.constants import MULTICLASS_CLASSIFIER_FILENAME
from jabs.core.enums import ClassifierMode, MergeStrategy
from jabs.core.pose_protocol import PoseLike
from jabs.io.annotations import (
    LabelStoreBusy,
    LocalAnnotationStore,
    PoseConflictError,
    ProjectMigratedError,
    edit_labels,
)
from jabs.io.internal.pose_file import convert as pose_convert
from jabs.io.labels import (
    AGENT_ENV_VAR,
    EDITOR_ENV_VAR,
    TRAINING_FILTER,
    Editor,
    EditorMergeConflict,
    LabelDocument,
    LabelFilter,
    LabelFormatError,
    LabelProvenance,
    LabelSource,
    LabelValue,
    MergeConflict,
    TimelineAnnotation,
    encode_jsonl,
    from_v1,
    read_labels,
)
from jabs.io.labels.preferences import PREFERENCE_DIR_ENV_VAR
from jabs.io.project import (
    ProjectPaths,
    UnsupportedLabelFormatError,
    migrate_project,
)
from jabs.project import Project, TimelineAnnotations, get_videos_to_prune
from jabs.project.label_counts_cache import LabelCountsCache
from jabs.project.project_merge import merge_projects
from jabs.project.video_labels import VideoLabels
from jabs.scripts.cli.update_pose import _load_labels as _load_update_pose_labels
from jabs.scripts.cli.update_pose import _orphan_identities

POSE_SOURCE = (
    Path(__file__).parents[2]
    / "packages"
    / "jabs-io"
    / "tests"
    / "data"
    / "legacy-pose"
    / "v8-with-centers.h5"
)
UNUSABLE_POSE = POSE_SOURCE.with_name("v8-unknown-dataset.h5")
"""A pose file that strict conversion refuses, so its video is unusable."""
FRAMES = 120
BEHAVIOR = "groom"
AGENT = "claude-code/claude-opus-5-5"
ALICE = Editor("alice")
BOB = Editor("bob")
ALICE_VIA_AGENT = Editor("alice", agent=AGENT)
BOB_VIA_AGENT = Editor("bob", agent=AGENT)
OTHER_POSE = "points-blake2b:" + "0" * 64

RunTuple = tuple[str, int, int, int, LabelValue, Editor]


@pytest.fixture(autouse=True)
def _isolated_editor_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's labeler name, JABS_EDITOR and JABS_AGENT out of every test."""
    monkeypatch.setenv(PREFERENCE_DIR_ENV_VAR, str(tmp_path / "config"))
    monkeypatch.delenv(EDITOR_ENV_VAR, raising=False)
    monkeypatch.delenv(AGENT_ENV_VAR, raising=False)


def _write_video(path: Path, frames: int = FRAMES) -> None:
    """Write a tiny MJPG video with ``frames`` frames."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    try:
        for _ in range(frames):
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
    finally:
        writer.release()


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """A directory with videos a.avi and b.avi and a legacy pose file for each; no jabs/ yet."""
    directory = tmp_path / "project"
    directory.mkdir()
    for stem in ("a", "b"):
        _write_video(directory / f"{stem}.avi")
        shutil.copyfile(POSE_SOURCE, directory / f"{stem}_pose_est_v8.h5")
    return directory


def _open(project_dir: Path, editor: Editor = ALICE, **kwargs: Any) -> Project:
    """Open a project without session tracking, attributing edits to ``editor``."""
    return Project(project_dir, enable_session_tracker=False, editor=editor, **kwargs)


@pytest.fixture
def project(project_dir: Path) -> Project:
    """A new format 2 project, opened by alice, with the behavior ``groom``."""
    result = _open(project_dir, new_label_format=2)
    result.settings_manager.save_behavior(BEHAVIOR, {})
    assert result.label_format == 2
    return result


def _pose(project: Project, video: str = "a.avi") -> PoseLike:
    """Open a video's pose through the project."""
    return project.load_pose_est(project.video_manager.video_path(video))


def _labels(project: Project, video: str = "a.avi") -> tuple[VideoLabels, PoseLike]:
    """Load a video's labels, or start empty ones attributed to the project's editor."""
    pose = _pose(project, video)
    labels = project.video_manager.load_video_labels(video, pose)
    if labels is None:
        labels = VideoLabels(video, pose.num_frames, editor=project.editor)
    return labels, pose


def _label_file(project_dir: Path, video: str = "a.avi") -> Path:
    """Return the path of a video's format 2 label file."""
    return project_dir / "jabs" / "labels" / f"{Path(video).stem}.jsonl"


def _runs(project_dir: Path, video: str = "a.avi", **kwargs: Any) -> list[RunTuple]:
    """Read a video's label file and return its runs as plain tuples."""
    document = read_labels(_label_file(project_dir, video))
    return [
        (r.behavior, r.identity, r.start, r.end, r.value, r.editor)
        for r in document.runs(**kwargs)
    ]


def _store(project_dir: Path) -> LocalAnnotationStore:
    """Open the project's format 2 label store the way another program would."""
    return LocalAnnotationStore(project_dir / "jabs" / "labels", label_format=2)


def _other_writer_sets(
    project_dir: Path,
    editor: Editor,
    identity: int,
    start: int,
    end: int,
    value: LabelValue,
    video: str = "a.avi",
) -> None:
    """Label frames as another program would, straight through the store."""
    edit_labels(
        _store(project_dir),
        video,
        lambda d: d.set_label(BEHAVIOR, identity, start, end, value, editor),
    )


def _save_baseline(project: Project, video: str = "a.avi") -> None:
    """Save one label on identity 2, so the video has a label file every session loads."""
    labels, pose = _labels(project, video)
    labels.get_track_labels("2", BEHAVIOR).label_behavior(100, 110)
    project.save_annotations(labels, pose)


def _v1_document(
    video: str, labeler: str | None, blocks: list[tuple[int, int, int, bool]]
) -> dict:
    """Return a format 1 document with ``(identity, start, end, present)`` blocks of groom."""
    by_identity: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for identity, start, end, present in blocks:
        by_identity.setdefault(str(identity), {}).setdefault(BEHAVIOR, []).append(
            {"start": start, "end": end, "present": present}
        )
    document: dict[str, Any] = {
        "version": 1,
        "file": video,
        "num_frames": FRAMES,
        "labels": by_identity,
        "unfragmented_labels": by_identity,
    }
    if labeler is not None:
        document["labeler"] = labeler
    return document


def _write_migrated_file(project_dir: Path, video: str, labeler: str) -> None:
    """Write a format 2 label file as migration leaves it: legacy runs and no pose hash."""
    document, _ = from_v1(_v1_document(video, labeler, [(0, 10, 20, True), (1, 30, 39, False)]))
    _label_file(project_dir, video).write_text(encode_jsonl(document), encoding="utf-8")


# ---- creating a format 2 project --------------------------------------------------------


def test_new_project_in_format_2_has_markers(project_dir: Path) -> None:
    """A fresh directory opened with new_label_format=2 becomes a format 2 project."""
    project = _open(project_dir, new_label_format=2)

    jabs_dir = project_dir / "jabs"
    assert project.label_format == 2
    assert (jabs_dir / "annotations").is_file()
    assert "jabs/labels" in (jabs_dir / "annotations").read_text(encoding="utf-8")
    assert (jabs_dir / "labels").is_dir()
    assert (jabs_dir / "labels" / ".gitattributes").read_text(encoding="utf-8") == (
        "*.jsonl text eol=lf merge=jabs-labels\n"
    )
    settings = json.loads((jabs_dir / "project.json").read_text(encoding="utf-8"))
    assert settings["label_format"] == 2
    assert project.annotation_dir == jabs_dir / "labels"


def test_new_project_opens_again_in_format_2(project_dir: Path) -> None:
    """A format 2 project opened again stays format 2 and keeps the marker file."""
    _open(project_dir, new_label_format=2)

    again = _open(project_dir)

    assert again.label_format == 2
    assert (project_dir / "jabs" / "annotations").is_file()


def test_new_project_is_format_2_by_default(project_dir: Path) -> None:
    """A fresh directory opened without new_label_format becomes a format 2 project."""
    project = _open(project_dir)

    assert project.label_format == 2
    assert (project_dir / "jabs" / "annotations").is_file()
    settings = json.loads((project_dir / "jabs" / "project.json").read_text(encoding="utf-8"))
    assert settings["label_format"] == 2


def test_new_label_format_1_creates_a_format_1_project(project_dir: Path) -> None:
    """Asking for format 1 creates a project an earlier JABS version can open."""
    project = _open(project_dir, new_label_format=1)

    assert project.label_format == 1
    assert (project_dir / "jabs" / "annotations").is_dir()
    assert not (project_dir / "jabs" / "labels").exists()
    assert _open(project_dir).label_format == 1


@pytest.mark.parametrize("label_format", [0, 3, "2"])
def test_new_label_format_must_be_1_or_2(project_dir: Path, label_format: object) -> None:
    """Any other label format is refused before anything is written."""
    with pytest.raises(ValueError, match="new_label_format"):
        _open(project_dir, new_label_format=label_format)

    assert not (project_dir / "jabs").exists()


def test_new_label_format_ignored_with_format_1_labels(project_dir: Path) -> None:
    """A directory that already holds format 1 label files stays in format 1."""
    annotations = project_dir / "jabs" / "annotations"
    annotations.mkdir(parents=True)
    (annotations / "a.json").write_text(
        json.dumps(_v1_document("a.avi", "carol", [(0, 10, 20, True)])), encoding="utf-8"
    )

    project = _open(project_dir, new_label_format=2)

    assert project.label_format == 1
    assert annotations.is_dir()
    assert not (project_dir / "jabs" / "labels").exists()


def test_new_label_format_ignored_for_existing_project(project_dir: Path) -> None:
    """An existing format 1 project is not converted by passing new_label_format=2."""
    _open(project_dir, new_label_format=1)

    project = _open(project_dir, new_label_format=2)

    assert project.label_format == 1
    assert (project_dir / "jabs" / "annotations").is_dir()


# ---- saving and loading with editors ------------------------------------------------------


def test_round_trip_keeps_each_editor(project: Project, project_dir: Path) -> None:
    """Two sessions labeling different frames each leave runs that name them."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    saved = project.save_annotations(labels, pose)
    assert not saved.merged

    bob_project = _open(project_dir, editor=BOB)
    bob_labels, bob_pose = _labels(bob_project)
    assert bob_labels.editor == BOB
    bob_labels.get_track_labels("1", BEHAVIOR).label_not_behavior(30, 40)
    bob_project.save_annotations(bob_labels, bob_pose)

    assert _runs(project_dir) == [
        (BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        (BEHAVIOR, 1, 30, 40, LabelValue.NOT_BEHAVIOR, BOB),
    ]
    reloaded, _ = _labels(project)
    values = reloaded.get_track_labels("1", BEHAVIOR).get_labels()
    assert (values[30:41] == LabelValue.NOT_BEHAVIOR).all()
    assert reloaded.document.blame(BEHAVIOR, 0, 15).editor == ALICE
    assert reloaded.document.blame(BEHAVIOR, 1, 35).editor == BOB


def test_relabeling_by_another_person_restamps(project: Project, project_dir: Path) -> None:
    """A person's write re-stamps frames as theirs even when the value does not change."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(labels, pose)

    bob_project = _open(project_dir, editor=BOB)
    bob_labels, bob_pose = _labels(bob_project)
    bob_labels.get_track_labels("0", BEHAVIOR).label_behavior(15, 20)
    bob_project.save_annotations(bob_labels, bob_pose)

    assert _runs(project_dir) == [
        (BEHAVIOR, 0, 10, 14, LabelValue.BEHAVIOR, ALICE),
        (BEHAVIOR, 0, 15, 20, LabelValue.BEHAVIOR, BOB),
    ]


def test_clearing_leaves_a_marker_naming_who_cleared(project: Project, project_dir: Path) -> None:
    """Clearing a label records who removed it, and the frames read as unlabeled."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(labels, pose)

    bob_project = _open(project_dir, editor=BOB)
    bob_labels, bob_pose = _labels(bob_project)
    bob_labels.get_track_labels("0", BEHAVIOR).clear_labels(15, 20)
    bob_project.save_annotations(bob_labels, bob_pose)

    assert _runs(project_dir, include_cleared=True) == [
        (BEHAVIOR, 0, 10, 14, LabelValue.BEHAVIOR, ALICE),
        (BEHAVIOR, 0, 15, 20, LabelValue.NONE, BOB),
    ]
    assert project.load_counts("a.avi", BEHAVIOR)[0]["unfragmented_frame_counts"] == (5, 0)


# ---- saving after someone else saved ------------------------------------------------------


def test_save_merges_with_labels_saved_meanwhile(project: Project, project_dir: Path) -> None:
    """A save that finds another session's save merges both sessions' edits."""
    _save_baseline(project)
    alice_labels, alice_pose = _labels(project)
    bob_project = _open(project_dir, editor=BOB)
    bob_labels, bob_pose = _labels(bob_project)

    alice_labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    assert not project.save_annotations(alice_labels, alice_pose).merged
    bob_labels.get_track_labels("1", BEHAVIOR).label_behavior(30, 40)
    saved = bob_project.save_annotations(bob_labels, bob_pose)

    assert saved.merged
    assert saved.conflicts == []
    assert _runs(project_dir) == [
        (BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        (BEHAVIOR, 1, 30, 40, LabelValue.BEHAVIOR, BOB),
        (BEHAVIOR, 2, 100, 110, LabelValue.BEHAVIOR, ALICE),
    ]
    # bob's labels continue from the merged document, so they show alice's edit and the
    # next save is not a conflict
    assert bob_labels.document is saved.document
    assert (bob_labels.get_track_labels("0", BEHAVIOR).get_labels()[10:21] == 1).all()
    bob_labels.get_track_labels("1", BEHAVIOR).label_behavior(50, 55)
    assert not bob_project.save_annotations(bob_labels, bob_pose).merged
    assert not (project_dir / "jabs" / "label-conflicts").exists()


def test_save_merge_without_base_document(project: Project, project_dir: Path) -> None:
    """Two sessions that each start a video's first labels merge them on the second save."""
    alice_labels, alice_pose = _labels(project)
    bob_project = _open(project_dir, editor=BOB)
    bob_labels, bob_pose = _labels(bob_project)

    alice_labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(alice_labels, alice_pose)
    bob_labels.get_track_labels("1", BEHAVIOR).label_behavior(30, 40)
    saved = bob_project.save_annotations(bob_labels, bob_pose)

    assert saved.merged
    assert {(r[1], r[5]) for r in _runs(project_dir)} == {(0, ALICE), (1, BOB)}


def test_person_label_wins_over_agent_saved_meanwhile(project: Project, project_dir: Path) -> None:
    """A person's conflicting edit is kept over an agent's saved meanwhile, which is kept aside."""
    _save_baseline(project)
    labels, pose = _labels(project)
    _other_writer_sets(project_dir, BOB_VIA_AGENT, 0, 10, 20, LabelValue.BEHAVIOR)

    labels.get_track_labels("0", BEHAVIOR).label_not_behavior(10, 20)
    saved = project.save_annotations(labels, pose)

    assert saved.merged
    assert saved.conflicts
    assert all(isinstance(c, MergeConflict) for c in saved.conflicts)
    assert {(c.track.behavior, c.track.identity) for c in saved.conflicts} == {(BEHAVIOR, 0)}
    assert (BEHAVIOR, 0, 10, 20, LabelValue.NOT_BEHAVIOR, ALICE) in _runs(project_dir)
    conflict_files = list((project_dir / "jabs" / "label-conflicts").glob("a-*.jsonl"))
    assert len(conflict_files) == 1
    kept_aside = read_labels(conflict_files[0])
    assert kept_aside.blame(BEHAVIOR, 0, 15).editor == BOB_VIA_AGENT
    assert kept_aside.labels(BEHAVIOR, 0)[15] == LabelValue.BEHAVIOR


def test_stored_person_label_wins_over_our_agent_edit(project: Project, project_dir: Path) -> None:
    """A person's label saved meanwhile is kept over the open document's agent edit."""
    _save_baseline(project)
    labels, pose = _labels(project)
    labels.editor = ALICE_VIA_AGENT
    _other_writer_sets(project_dir, BOB, 0, 10, 20, LabelValue.BEHAVIOR)

    labels.get_track_labels("0", BEHAVIOR).label_not_behavior(10, 20)
    saved = project.save_annotations(labels, pose)

    assert saved.merged
    assert saved.conflicts
    assert (BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, BOB) in _runs(project_dir)
    assert (labels.get_track_labels("0", BEHAVIOR).get_labels()[10:21] == 1).all()


def test_losing_agent_edit_is_kept_aside(project: Project, project_dir: Path) -> None:
    """An open document's agent edit that loses a conflict is written to label-conflicts."""
    _save_baseline(project)
    labels, pose = _labels(project)
    labels.editor = ALICE_VIA_AGENT
    _other_writer_sets(project_dir, BOB, 0, 10, 20, LabelValue.BEHAVIOR)

    labels.get_track_labels("0", BEHAVIOR).label_not_behavior(10, 20)
    project.save_annotations(labels, pose)

    conflict_files = list((project_dir / "jabs" / "label-conflicts").glob("a-*.jsonl"))
    kept = [read_labels(path) for path in conflict_files]
    assert any(
        document.labels(BEHAVIOR, 0)[15] == LabelValue.NOT_BEHAVIOR
        and document.blame(BEHAVIOR, 0, 15).editor == ALICE_VIA_AGENT
        for document in kept
    )


ALICE_ID = "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11"
OTHER_ID = "a1b2c3d4-e5f6-4789-abcd-ef0123456789"


def test_save_keeps_the_hub_user_ids_it_loaded(project: Project, project_dir: Path) -> None:
    """A project never adds Hub user IDs, but keeps the ones a label file holds."""
    _save_baseline(project)

    def hub_write(document: LabelDocument) -> None:
        document.set_editor_id("alice", ALICE_ID)
        document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE)

    edit_labels(_store(project_dir), "a.avi", hub_write)
    labels, pose = _labels(project)

    labels.get_track_labels("1", BEHAVIOR).label_behavior(30, 40)
    project.save_annotations(labels, pose)

    assert read_labels(_label_file(project_dir)).editor_ids == {"alice": ALICE_ID}


def test_save_merge_keeps_our_user_id_and_sets_theirs_aside(
    project: Project, project_dir: Path
) -> None:
    """Two user IDs for one name are a conflict: ours is saved, the other version kept aside."""
    _save_baseline(project)
    labels, pose = _labels(project)

    def other_write(document: LabelDocument) -> None:
        document.set_editor_id("alice", OTHER_ID)
        document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE)

    edit_labels(_store(project_dir), "a.avi", other_write)
    labels.document.set_editor_id("alice", ALICE_ID)
    labels.get_track_labels("1", BEHAVIOR).label_behavior(30, 40)

    saved = project.save_annotations(labels, pose)

    assert saved.merged
    assert saved.conflicts == [EditorMergeConflict("alice", ALICE_ID, OTHER_ID)]
    assert read_labels(_label_file(project_dir)).editor_ids == {"alice": ALICE_ID}
    kept = [
        read_labels(path) for path in (project_dir / "jabs" / "label-conflicts").glob("a-*.jsonl")
    ]
    assert [document.editor_ids for document in kept] == [{"alice": OTHER_ID}]


def test_save_refuses_when_labels_saved_meanwhile_name_another_pose(
    project: Project, project_dir: Path
) -> None:
    """Labels remapped to another pose meanwhile are not overwritten; ours are kept aside."""
    _save_baseline(project)
    labels, pose = _labels(project)
    stored = _store(project_dir).load_labels("a.avi")
    assert stored is not None
    stored.pose = OTHER_POSE
    _store(project_dir).save_labels(stored, unconditional=True)
    before = _label_file(project_dir).read_bytes()

    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    with pytest.raises(PoseConflictError):
        project.save_annotations(labels, pose)

    assert _label_file(project_dir).read_bytes() == before
    conflict_files = list((project_dir / "jabs" / "label-conflicts").glob("a-*.jsonl"))
    assert len(conflict_files) == 1
    assert read_labels(conflict_files[0]).labels(BEHAVIOR, 0)[15] == LabelValue.BEHAVIOR


# ---- pose hash ----------------------------------------------------------------------------


def test_first_save_records_the_pose_hash(project: Project, project_dir: Path) -> None:
    """Labels without a pose hash are accepted, and the next save records the pose's."""
    _write_migrated_file(project_dir, "a.avi", "carol")
    assert read_labels(_label_file(project_dir)).pose is None

    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(50, 55)
    project.save_annotations(labels, pose)

    assert read_labels(_label_file(project_dir)).pose == pose.data_hash
    header = json.loads(_label_file(project_dir).read_text(encoding="utf-8").splitlines()[0])
    assert header["pose"] == pose.data_hash
    assert header["migrated_from"] == {"version": 1, "labeler": "carol"}


def test_new_labels_record_the_pose_hash(project: Project, project_dir: Path) -> None:
    """A video's first save names the pose its labels were made against."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)

    project.save_annotations(labels, pose)

    assert read_labels(_label_file(project_dir)).pose == pose.data_hash


def test_load_refuses_labels_of_another_pose(project: Project, project_dir: Path) -> None:
    """Labels that name a different pose hash are not loaded."""
    document = LabelDocument("a.avi", FRAMES, pose=OTHER_POSE)
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    _label_file(project_dir).write_text(encode_jsonl(document), encoding="utf-8")

    with pytest.raises(PoseConflictError):
        project.video_manager.load_video_labels("a.avi", _pose(project))
    with pytest.raises(PoseConflictError):
        project.video_manager.load_video_labels("a.avi")


def test_save_refuses_labels_of_another_pose(project: Project, project_dir: Path) -> None:
    """Saving labels that name another pose than the loaded one raises and writes nothing."""
    labels, pose = _labels(project)
    labels.document.pose = OTHER_POSE
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)

    with pytest.raises(PoseConflictError):
        project.save_annotations(labels, pose)

    assert not _label_file(project_dir).exists()


# ---- label counts -------------------------------------------------------------------------


def _label_people_and_agent(project: Project, video: str = "a.avi") -> None:
    """Label a video: alice 10-19 behavior and 20-29 not, her agent 40-44 behavior."""
    labels, pose = _labels(project, video)
    track = labels.get_track_labels("0", BEHAVIOR)
    track.label_behavior(10, 19)
    track.label_not_behavior(20, 29)
    labels.editor = ALICE_VIA_AGENT
    labels.get_track_labels("0", BEHAVIOR).label_behavior(40, 44)
    project.save_annotations(labels, pose)


def test_load_counts_with_and_without_training_filter(project: Project) -> None:
    """The training filter leaves unconfirmed AI labels out of the counts."""
    _label_people_and_agent(project)

    every_label = project.load_counts("a.avi", BEHAVIOR)
    training = project.load_counts("a.avi", BEHAVIOR, project.training_label_filter)

    assert every_label == {
        0: {
            "fragmented_frame_counts": (15, 10),
            "fragmented_bout_counts": (2, 1),
            "unfragmented_frame_counts": (15, 10),
            "unfragmented_bout_counts": (2, 1),
        }
    }
    assert training[0]["unfragmented_frame_counts"] == (10, 10)
    assert training[0]["unfragmented_bout_counts"] == (1, 1)
    assert training[0]["fragmented_frame_counts"] == (10, 10)
    assert project.load_counts("b.avi", BEHAVIOR) == {}


def test_counts_cover_every_video(project: Project) -> None:
    """counts() returns each video's per-identity counts under the filter given."""
    _label_people_and_agent(project, "a.avi")

    counts = project.counts(BEHAVIOR, project.training_label_filter)

    assert set(counts) == {"a.avi", "b.avi"}
    assert counts["a.avi"][0]["unfragmented_frame_counts"] == (10, 10)
    assert counts["b.avi"] == {}


def test_counts_when_the_labels_and_pose_differ_in_length(
    project: Project, project_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One such video has no labels to train on, and the other videos are still counted."""
    _save_baseline(project, "b.avi")
    longer = LabelDocument.new("a.avi", FRAMES + 10)
    longer.pose = OTHER_POSE
    longer.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, ALICE)
    _store(project_dir).save_labels(longer)

    counts = project.counts(BEHAVIOR)

    assert counts["a.avi"][0]["unfragmented_frame_counts"] == (10, 0)
    assert counts["a.avi"][0]["fragmented_frame_counts"] == (0, 0)
    assert counts["b.avi"][2]["fragmented_frame_counts"][0] > 0
    assert any("a.avi" in record.getMessage() for record in caplog.records)


def test_cached_counts_do_not_read_the_labels(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window asks for every video's counts after each edit, for each behavior."""
    _save_baseline(project)
    before = project.counts(BEHAVIOR)
    assert before["a.avi"]
    load = MagicMock(side_effect=project.load_label_document)
    monkeypatch.setattr(project, "load_label_document", load)

    assert project.counts(BEHAVIOR) == before
    load.assert_not_called()

    _other_writer_sets(project_dir, BOB, 0, 10, 19, LabelValue.BEHAVIOR)
    assert project.counts(BEHAVIOR)["a.avi"].keys() == {0, 2}
    load.assert_called_once_with("a.avi")


def test_a_damaged_label_file_does_not_stop_counting_the_others(
    project: Project, project_dir: Path
) -> None:
    """A project with one can still be opened, and the user is told which file it is."""
    _save_baseline(project, "b.avi")
    _label_file(project_dir).write_text("<<<<<<< ours\n", encoding="utf-8")

    counts = _open(project_dir).counts(BEHAVIOR)
    assert counts["a.avi"] == {}
    assert counts["b.avi"]

    project.counts(BEHAVIOR)
    notice = project.mismatched_labels_notice()
    assert notice is not None
    assert "a.avi: its label file can't be read" in notice.details
    assert "a.jsonl" in notice.details


def test_labels_of_another_pose_do_not_enable_training(
    project: Project, project_dir: Path
) -> None:
    """Training leaves such a video out, so only the counts of its labels as made show them."""
    document = LabelDocument("a.avi", FRAMES, pose=OTHER_POSE)
    document.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, ALICE)
    _store(project_dir).save_labels(document)

    # counted once, and then read from the cache
    for session in (project, _open(project_dir)):
        [counts] = session.load_counts("a.avi", BEHAVIOR).values()
        assert counts["fragmented_frame_counts"] == (0, 0)
        assert counts["unfragmented_frame_counts"] == (10, 0)


@pytest.mark.parametrize("left_out", ["excluded", "unusable", "another pose"])
def test_reported_labels_are_the_ones_trained_on(
    project: Project, project_dir: Path, left_out: str
) -> None:
    """Bouts and provenance leave out what training did: b.avi, and AI labels in a.avi."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 19)
    labels.get_track_labels("0", BEHAVIOR).label_not_behavior(30, 39)
    labels.editor = ALICE_VIA_AGENT
    labels.get_track_labels("0", BEHAVIOR).label_behavior(50, 59)
    project.save_annotations(labels, pose)
    other = LabelDocument("b.avi", FRAMES, pose=OTHER_POSE if left_out == "another pose" else None)
    other.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, ALICE)
    _store(project_dir).save_labels(other)
    if left_out == "excluded":
        project.settings_manager.set_video_excluded("b.avi", True)
    elif left_out == "unusable":
        project._mark_unusable("b.avi", "damaged")

    features, _ = project.get_labeled_features(BEHAVIOR)

    assert features["bout_counts"] == {BEHAVIOR: (1, 1)}
    record = LabelProvenance.from_dict(json.loads(features["label_provenance"]))
    assert sum(record.used_frames.values()) == 20
    assert np.count_nonzero(~features["excluded_rows"]) == 20
    assert sum(record.used_bouts.values()) == 2


def test_a_damaged_label_file_is_reported_before_features_are_computed(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The error names the file, instead of a worker failing after a long extraction."""
    _save_baseline(project)
    _save_baseline(project, "b.avi")
    path = _label_file(project_dir, "b.avi")
    path.write_text(path.read_text(encoding="utf-8") + "not JSON\n", encoding="utf-8")
    collect = MagicMock()
    monkeypatch.setattr(project, "_collect_features_parallel", collect)

    for get_features in (
        lambda: project.get_labeled_features(BEHAVIOR),
        project.get_multiclass_labeled_features,
    ):
        with pytest.raises(LabelFormatError, match=r"b\.jsonl"):
            get_features()

    collect.assert_not_called()


def test_the_user_is_told_which_labels_do_not_fit_their_pose(
    project: Project, project_dir: Path
) -> None:
    """Before training, also when the counts come from the cache, and after it."""
    _save_baseline(project, "b.avi")
    document = LabelDocument("a.avi", FRAMES, pose=OTHER_POSE)
    document.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, ALICE)
    _store(project_dir).save_labels(document)

    for session in (project, _open(project_dir)):
        session.counts(BEHAVIOR)
        notice = session.mismatched_labels_notice()
        assert notice is not None
        assert notice.details.startswith("a.avi: its labels were made against a different pose")

    project.get_labeled_features(BEHAVIOR)
    skipped = project.skipped_training_notice([BEHAVIOR])
    assert skipped is not None
    assert skipped.details == notice.details
    assert project.skipped_training_notice(["rear"]) is None

    project.settings_manager.set_video_excluded("a.avi", True)
    assert project.mismatched_labels_notice() is None
    assert project.skipped_training_notice([BEHAVIOR]) is None


def test_agent_only_identity_is_not_a_training_identity(project: Project) -> None:
    """An identity labeled only by an agent contributes nothing to training by default."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    labels.editor = ALICE_VIA_AGENT
    labels.get_track_labels("1", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(labels, pose)

    assert project.labeled_identities([BEHAVIOR]) == {"a.avi": {0}}
    project.training_label_filter = LabelFilter()
    assert project.labeled_identities([BEHAVIOR]) == {"a.avi": {0, 1}}


def _count_pose_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap Project._open_pose_for_annotations to record each video whose pose it opens."""
    opened: list[str] = []
    original: Callable[[Project, str], PoseLike | None] = Project._open_pose_for_annotations

    def counting(self: Project, video: str) -> PoseLike | None:
        opened.append(video)
        return original(self, video)

    monkeypatch.setattr(Project, "_open_pose_for_annotations", counting)
    return opened


def test_label_counts_cache_is_written_and_reused(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Counts are cached in jabs/cache by label version, so only changed labels are counted again."""
    _label_people_and_agent(project)
    opened = _count_pose_opens(monkeypatch)

    first = project.load_counts("a.avi", BEHAVIOR)
    assert opened == ["a.avi"]
    cache_file = project_dir / "jabs" / "cache" / "label_counts.json"
    assert "a.avi" in json.loads(cache_file.read_text(encoding="utf-8"))["videos"]

    assert project.load_counts("a.avi", BEHAVIOR) == first
    reopened = _open(project_dir)
    opened.clear()
    assert reopened.load_counts("a.avi", BEHAVIOR) == first
    assert opened == []

    # another filter is another cache entry
    reopened.load_counts("a.avi", BEHAVIOR, reopened.training_label_filter)
    assert opened == ["a.avi"]
    reopened.load_counts("a.avi", BEHAVIOR, reopened.training_label_filter)
    assert opened == ["a.avi"]

    # changed labels are counted again
    labels, pose = _labels(reopened)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(60, 69)
    reopened.save_annotations(labels, pose)
    changed = reopened.load_counts("a.avi", BEHAVIOR)
    assert changed[0]["unfragmented_frame_counts"] == (25, 10)
    entry = json.loads(cache_file.read_text(encoding="utf-8"))["videos"]["a.avi"]
    assert entry["labels"] == reopened.load_label_document("a.avi").version


# ---- provenance ---------------------------------------------------------------------------


def test_label_provenance_counts_each_source(project: Project, project_dir: Path) -> None:
    """label_provenance counts people's, confirmed, AI and legacy labels, and what is used."""
    pose = _pose(project)
    document = LabelDocument.new("a.avi", FRAMES)
    document.set_label(BEHAVIOR, 0, 0, 9, LabelValue.BEHAVIOR, ALICE)
    document.set_label(BEHAVIOR, 0, 20, 24, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)
    document.set_label(BEHAVIOR, 0, 40, 46, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT)
    document.confirm(BEHAVIOR, 0, 40, 46, ALICE)
    project.save_label_document(document, pose)
    _write_migrated_file(project_dir, "b.avi", "carol")

    record = project.label_provenance([BEHAVIOR])

    assert record.label_filter == project.training_label_filter
    assert record.frames == {
        LabelSource.PERSON: 10,
        LabelSource.CONFIRMED: 7,
        LabelSource.AI: 5,
        LabelSource.LEGACY: 21,
    }
    assert record.used_frames == {
        LabelSource.PERSON: 10,
        LabelSource.CONFIRMED: 7,
        LabelSource.AI: 0,
        LabelSource.LEGACY: 21,
    }
    assert record.bouts[LabelSource.AI] == 1
    assert record.used_bouts[LabelSource.AI] == 0
    assert record.left_out_frames == 5
    assert project.label_provenance(["rear"]).frames == dict.fromkeys(LabelSource, 0)
    everything = project.label_provenance([BEHAVIOR], LabelFilter())
    assert everything.used_frames[LabelSource.AI] == 5


def test_label_provenance_leaves_out_excluded_videos(project: Project) -> None:
    """Videos excluded from training are not counted."""
    _label_people_and_agent(project, "a.avi")
    project.settings_manager.set_video_excluded("a.avi", True)

    record = project.label_provenance([BEHAVIOR])

    assert sum(record.frames.values()) == 0


def test_labeled_features_leave_out_unconfirmed_ai_labels(project: Project) -> None:
    """Training features leave out AI labels by default and include them on request."""
    _label_people_and_agent(project)

    features, _ = project.get_labeled_features(BEHAVIOR)
    assert features["labels"].tolist() == [1] * 10 + [0] * 10
    provenance = json.loads(features["label_provenance"])
    assert provenance["label_filter"] == {"agents": "exclude"}
    assert provenance["frames"]["ai"] == 5
    assert provenance["used_frames"]["ai"] == 0

    project.training_label_filter = LabelFilter()
    features, _ = project.get_labeled_features(BEHAVIOR)
    assert features["labels"].tolist() == [1] * 10 + [0] * 10 + [1] * 5
    assert json.loads(features["label_provenance"])["used_frames"]["ai"] == 5


def test_labeled_features_skip_labels_of_another_pose(project: Project, project_dir: Path) -> None:
    """A video whose labels name another pose is left out of training, with the reason."""
    document = LabelDocument("a.avi", FRAMES, pose=OTHER_POSE)
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    _label_file(project_dir).write_text(encode_jsonl(document), encoding="utf-8")

    features, _ = project.get_labeled_features(BEHAVIOR)

    assert len(features["labels"]) == 0
    assert "a.avi" in project.training_skipped


def test_labeled_features_skip_labels_of_another_length(
    project: Project, project_dir: Path
) -> None:
    """Labels without a pose hash that don't fit the pose are skipped, not an error."""
    document = LabelDocument("a.avi", FRAMES + 10)
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    _label_file(project_dir).write_text(encode_jsonl(document), encoding="utf-8")
    _save_baseline(project, "b.avi")

    features, _ = project.get_labeled_features(BEHAVIOR)

    assert len(features["labels"]) > 0
    assert list(project.training_skipped) == ["a.avi"]


# ---- rename and archive -------------------------------------------------------------------


def _label_two_videos(project: Project) -> None:
    """Label a.avi and b.avi with alice's, her agent's and a cleared run of groom."""
    for video in ("a.avi", "b.avi"):
        labels, pose = _labels(project, video)
        track = labels.get_track_labels("0", BEHAVIOR)
        track.label_behavior(10, 19)
        track.label_behavior(50, 59)
        track.clear_labels(55, 59)
        labels.get_track_labels("1", "rear").label_behavior(0, 5)
        labels.editor = ALICE_VIA_AGENT
        labels.get_track_labels("0", BEHAVIOR).label_behavior(30, 34)
        project.save_annotations(labels, pose)


def _expected_groom_runs(behavior: str) -> list[RunTuple]:
    """Return the groom runs _label_two_videos makes, under another behavior name."""
    return [
        (behavior, 0, 10, 19, LabelValue.BEHAVIOR, ALICE),
        (behavior, 0, 30, 34, LabelValue.BEHAVIOR, ALICE_VIA_AGENT),
        (behavior, 0, 50, 54, LabelValue.BEHAVIOR, ALICE),
        (behavior, 0, 55, 59, LabelValue.NONE, ALICE),
    ]


def test_rename_behavior_keeps_editors(project: Project, project_dir: Path) -> None:
    """Renaming a behavior moves its runs, cleared markers included, keeping every editor."""
    _label_two_videos(project)
    project.settings_manager.save_behavior("rear", {})
    bob_project = _open(project_dir, editor=BOB)

    bob_project.rename_behavior(BEHAVIOR, "grooming")

    for video in ("a.avi", "b.avi"):
        runs = _runs(project_dir, video, include_cleared=True)
        assert [r for r in runs if r[0] == "grooming"] == _expected_groom_runs("grooming")
        assert not [r for r in runs if r[0] == BEHAVIOR]
        assert (
            "rear",
            1,
            0,
            5,
            LabelValue.BEHAVIOR,
            ALICE,
        ) in runs
    assert "grooming" in bob_project.settings_manager.behavior_names
    assert BEHAVIOR not in bob_project.settings_manager.behavior_names


@pytest.mark.parametrize("refused_by", ["binary classifier", "multi-class classifier"])
def test_a_refused_rename_leaves_the_labels_alone(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch, refused_by: str
) -> None:
    """A classifier that refuses the rename does so before any label file is changed."""
    _label_two_videos(project)
    if refused_by == "binary classifier":
        project.project_paths.classifier_dir.mkdir(exist_ok=True)
        (project.project_paths.classifier_dir / f"{BEHAVIOR}.h5").write_bytes(b"not a classifier")
    else:
        classifier = MultiClassClassifier(behavior_names=[BEHAVIOR, "grooming"])
        monkeypatch.setattr(MultiClassClassifier, "from_file", lambda _path: classifier)
        (project.project_paths.classifier_dir / MULTICLASS_CLASSIFIER_FILENAME).touch()
    before = {video: _label_file(project_dir, video).read_bytes() for video in ("a.avi", "b.avi")}

    with pytest.raises(ValueError, match="classifier"):
        project.rename_behavior(BEHAVIOR, "grooming")

    for video, content in before.items():
        assert _label_file(project_dir, video).read_bytes() == content
    assert BEHAVIOR in _open(project_dir).settings_manager.behavior_names


def test_rename_behavior_runs_again_after_stopping(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename that stopped after the first video finishes when run again."""
    _label_two_videos(project)
    calls: list[str] = []

    def fail_second(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[1])
        if len(calls) == 2:
            raise OSError("disk went away")
        return edit_labels(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(project_module, "edit_labels", fail_second)
        with pytest.raises(OSError, match="disk went away"):
            project.rename_behavior(BEHAVIOR, "grooming")

    assert read_labels(_label_file(project_dir, "a.avi")).behaviors() == ["grooming", "rear"]
    assert read_labels(_label_file(project_dir, "b.avi")).behaviors() == [BEHAVIOR, "rear"]
    assert BEHAVIOR in project.settings_manager.behavior_names

    project.rename_behavior(BEHAVIOR, "grooming")

    for video in ("a.avi", "b.avi"):
        runs = _runs(project_dir, video, include_cleared=True)
        assert [r for r in runs if r[0] == "grooming"] == _expected_groom_runs("grooming")
        assert not [r for r in runs if r[0] == BEHAVIOR]
    assert "grooming" in project.settings_manager.behavior_names
    assert BEHAVIOR not in project.settings_manager.behavior_names


def test_rename_behavior_refuses_labels_under_both_names(
    project: Project, project_dir: Path
) -> None:
    """A video with labels under both names refuses the rename before any video changes."""
    _label_two_videos(project)
    labels, pose = _labels(project, "b.avi")
    labels.get_track_labels("2", "grooming").label_behavior(0, 3)
    project.save_annotations(labels, pose)
    before = {v: _label_file(project_dir, v).read_bytes() for v in ("a.avi", "b.avi")}

    with pytest.raises(KeyError):
        project.rename_behavior(BEHAVIOR, "grooming")

    assert {v: _label_file(project_dir, v).read_bytes() for v in ("a.avi", "b.avi")} == before


def _archives(project_dir: Path) -> list[dict[str, Any]]:
    """Read every archive of the groom behavior, oldest name first."""
    result = []
    for path in sorted((project_dir / "jabs" / "archive").glob(f"{BEHAVIOR}_*.json.gz")):
        with gzip.open(path, "rt") as f:
            result.append(json.load(f))
    return result


def _archived_runs(archived: dict[str, Any]) -> list[tuple[int, int, int, str, str | None]]:
    """Return an archived Hub-form document's runs as (identity, start, end, editor, agent)."""
    return [
        (r["identity"], r["start"], r["end"], r["editor"], r.get("agent"))
        for r in archived["runs"]
    ]


def test_archive_behavior_keeps_editors(project: Project, project_dir: Path) -> None:
    """Archiving writes each video's removed tracks in Hub form, with their editors."""
    _label_two_videos(project)

    project.archive_behavior(BEHAVIOR)

    [archive] = _archives(project_dir)
    assert archive["label_format"] == 2
    assert set(archive["videos"]) == {"a.avi", "b.avi"}
    for video in ("a.avi", "b.avi"):
        archived = archive["videos"][video]
        assert archived["jabs_labels"] == 2
        assert archived["video"] == video
        assert archived["num_frames"] == FRAMES
        assert {r["behavior"] for r in archived["runs"]} == {BEHAVIOR}
        assert _archived_runs(archived) == [
            (0, 10, 19, "alice", None),
            (0, 30, 34, "alice", AGENT),
            (0, 50, 54, "alice", None),
            (0, 55, 59, "alice", None),
        ]
        assert [r.get("cleared", False) for r in archived["runs"]] == [False] * 3 + [True]
        assert LabelDocument.from_dict(archived).blame(BEHAVIOR, 0, 31).editor == ALICE_VIA_AGENT
        document = read_labels(_label_file(project_dir, video))
        assert document.behaviors(include_cleared=True) == ["rear"]
        assert document.blame("rear", 1, 0).editor == ALICE
    assert BEHAVIOR not in project.settings_manager.behavior_names


def test_archive_behavior_keeps_labels_saved_while_it_runs(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label saved after the archive was first written is removed, and archived too."""
    _label_two_videos(project)
    write_archive = project_module._write_label_archive
    writes: list[Path] = []

    def write_then_another_program_labels(path: Path, videos: Any) -> None:
        write_archive(path, videos)
        writes.append(path)
        if len(writes) == 1:
            _other_writer_sets(project_dir, BOB, 2, 70, 80, LabelValue.BEHAVIOR)

    monkeypatch.setattr(project_module, "_write_label_archive", write_then_another_program_labels)

    project.archive_behavior(BEHAVIOR)

    [archive] = _archives(project_dir)
    assert len(writes) == 2
    assert (2, 70, 80, "bob", None) in _archived_runs(archive["videos"]["a.avi"])
    assert (2, 70, 80, "bob", None) not in _archived_runs(archive["videos"]["b.avi"])
    assert read_labels(_label_file(project_dir)).behaviors(include_cleared=True) == ["rear"]
    assert not list((project_dir / "jabs" / "archive").glob("*.tmp"))


class _AnHourLater(datetime):
    """A datetime whose now() is an hour ahead, so a second archive gets another name."""

    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        """Return the time an hour from now."""
        return datetime.now(tz) + timedelta(hours=1)


def test_archive_behavior_runs_again_after_stopping(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive that stopped after the first video finishes when run again; nothing is lost."""
    _label_two_videos(project)
    calls: list[str] = []

    def fail_second(*args: Any, **kwargs: Any) -> Any:
        calls.append(args[1])
        if len(calls) == 2:
            raise OSError("disk went away")
        return edit_labels(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(project_module, "edit_labels", fail_second)
        with pytest.raises(OSError, match="disk went away"):
            project.archive_behavior(BEHAVIOR)

    assert read_labels(_label_file(project_dir, "a.avi")).behaviors() == ["rear"]
    assert BEHAVIOR in read_labels(_label_file(project_dir, "b.avi")).behaviors()
    assert BEHAVIOR in project.settings_manager.behavior_names

    monkeypatch.setattr(project_module, "datetime", _AnHourLater)
    project.archive_behavior(BEHAVIOR)

    first, second = _archives(project_dir)
    assert set(first["videos"]) == {"a.avi", "b.avi"}
    assert set(second["videos"]) == {"b.avi"}
    assert _archived_runs(second["videos"]["b.avi"]) == _archived_runs(first["videos"]["b.avi"])
    for video in ("a.avi", "b.avi"):
        assert read_labels(_label_file(project_dir, video)).behaviors(include_cleared=True) == [
            "rear"
        ]
    assert BEHAVIOR not in project.settings_manager.behavior_names


def test_an_archive_that_stops_has_labels_saved_while_it_ran(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They are in the archive as soon as they leave the label file."""
    _label_two_videos(project)

    def edit(store: Any, video: str, *args: Any, **kwargs: Any) -> Any:
        assert kwargs["busy_timeout"] == 0
        if video == "b.avi":
            raise LabelStoreBusy(Path("b.jsonl.lock"))
        _other_writer_sets(project_dir, BOB, 2, 70, 80, LabelValue.BEHAVIOR)
        return edit_labels(store, video, *args, **kwargs)

    monkeypatch.setattr(project_module, "edit_labels", edit)

    with pytest.raises(LabelStoreBusy):
        project.archive_behavior(BEHAVIOR, busy_timeout=0)

    assert read_labels(_label_file(project_dir)).behaviors() == ["rear"]
    [archive] = _archives(project_dir)
    assert (2, 70, 80, "bob", None) in _archived_runs(archive["videos"]["a.avi"])
    assert set(archive["videos"]) == {"a.avi", "b.avi"}


# ---- a format 1 session after migration -----------------------------------------------------


def test_format_1_session_refuses_to_save_after_migration(project_dir: Path) -> None:
    """A session that opened the project in format 1 does not save once it was migrated."""
    project = _open(project_dir, new_label_format=1)
    assert project.label_format == 1
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(labels, pose)

    migrate_project(ProjectPaths(project_dir), lock_timeout=1.0)
    labels_dir = project_dir / "jabs" / "labels"
    before = {p.name: p.read_bytes() for p in labels_dir.iterdir()}
    marker = (project_dir / "jabs" / "annotations").read_bytes()

    labels.get_track_labels("0", BEHAVIOR).label_behavior(30, 40)
    with pytest.raises(ProjectMigratedError):
        project.save_annotations(labels, pose)

    assert {p.name: p.read_bytes() for p in labels_dir.iterdir()} == before
    assert (project_dir / "jabs" / "annotations").read_bytes() == marker
    migrated = read_labels(labels_dir / "a.jsonl")
    assert migrated.labels(BEHAVIOR, 0)[30] == LabelValue.NONE
    assert migrated.blame(BEHAVIOR, 0, 15).editor == Editor("alice", legacy=True)


def test_format_1_session_refuses_to_save_once_labels_dir_exists(project_dir: Path) -> None:
    """A format 1 save is refused as soon as jabs/labels exists, mid-migration too."""
    project = _open(project_dir, new_label_format=1)
    labels, pose = _labels(project)
    (project_dir / "jabs" / "labels").mkdir()

    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    with pytest.raises(ProjectMigratedError):
        project.save_annotations(labels, pose)

    assert not (project_dir / "jabs" / "annotations" / "a.json").exists()


# ---- an interrupted migration ---------------------------------------------------------------


def _format_1_project_with_labels(project_dir: Path) -> None:
    """Make a format 1 project whose a.avi alice labeled."""
    project = _open(project_dir, new_label_format=1)
    project.settings_manager.save_behavior(BEHAVIOR, {})
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
    project.save_annotations(labels, pose)


def _interrupt_after_labels_moved_in(project_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a migration that stops right after step 2, as a crash would leave it."""

    def crash(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("jabs.io.project.migration._finish", crash)
        with pytest.raises(KeyboardInterrupt):
            migrate_project(ProjectPaths(project_dir), lock_timeout=1.0)
    jabs_dir = project_dir / "jabs"
    assert (jabs_dir / "labels" / "a.jsonl").is_file()
    assert (jabs_dir / "annotations" / "a.json").is_file()
    assert "label_format" not in json.loads((jabs_dir / "project.json").read_text())


def _tree(directory: Path) -> dict[str, bytes | None]:
    """Return every path under a directory, with the bytes of each file."""
    return {
        str(p.relative_to(directory)): (p.read_bytes() if p.is_file() else None)
        for p in sorted(directory.rglob("*"))
    }


def test_read_only_open_does_not_recover_a_migration(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only open refuses labels left mid-migration and changes nothing."""
    _format_1_project_with_labels(project_dir)
    _interrupt_after_labels_moved_in(project_dir, monkeypatch)
    before = _tree(project_dir / "jabs")

    with pytest.raises(UnsupportedLabelFormatError, match="interrupted"):
        _open(project_dir, read_only=True)

    assert _tree(project_dir / "jabs") == before


def test_writable_open_recovers_a_migration(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writable open finishes a migration that stopped after the labels moved in."""
    _format_1_project_with_labels(project_dir)
    _interrupt_after_labels_moved_in(project_dir, monkeypatch)

    project = _open(project_dir)

    jabs_dir = project_dir / "jabs"
    assert project.label_format == 2
    assert (jabs_dir / "annotations").is_file()
    assert json.loads((jabs_dir / "project.json").read_text())["label_format"] == 2
    assert not (jabs_dir / "migration-v1.json").exists()
    archives = list((jabs_dir / "archive").glob("annotations-v1-*"))
    assert len(archives) == 1
    assert (archives[0] / "a.json").is_file()
    labels, _ = _labels(project)
    assert labels.document.blame(BEHAVIOR, 0, 15).editor == Editor("alice", legacy=True)
    assert labels.document.migrated_from == {"version": 1, "labeler": "alice"}


def test_writable_open_discards_a_staged_migration(project_dir: Path) -> None:
    """A writable open discards labels only staged by an interrupted migration."""
    _format_1_project_with_labels(project_dir)
    jabs_dir = project_dir / "jabs"
    staging = jabs_dir / "labels.staging"
    staging.mkdir()
    (staging / "a.jsonl").write_text("partial", encoding="utf-8")
    (jabs_dir / "migration-v1.json").write_text('{"files": {}, "archives": []}')

    read_only = _open(project_dir, read_only=True)
    assert read_only.label_format == 1
    assert staging.is_dir()

    project = _open(project_dir)

    assert project.label_format == 1
    assert not staging.exists()
    assert not (jabs_dir / "migration-v1.json").exists()
    assert (jabs_dir / "annotations" / "a.json").is_file()
    labels, _ = _labels(project)
    assert labels.get_track_labels("0", BEHAVIOR).get_labels()[15] == LabelValue.BEHAVIOR


# ---- merging projects ---------------------------------------------------------------------


@pytest.mark.parametrize("source_format", [1, 2])
@pytest.mark.parametrize("pose_opens", [True, False], ids=["usable-pose", "unusable-pose"])
def test_merge_adds_labels_to_a_video_without_any(
    project_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_format: int,
    pose_opens: bool,
) -> None:
    """A video with no labels in the destination gets the source's, with their editors."""
    if not pose_opens:
        monkeypatch.setenv("JABS_STRICT_POSE_CONVERSION", "1")
        shutil.copyfile(UNUSABLE_POSE, project_dir / "a_pose_est_v8.h5")
    source_dir = tmp_path / "source"
    shutil.copytree(project_dir, source_dir)
    _open(source_dir, editor=BOB, new_label_format=source_format)
    if source_format == 1:
        document = _v1_document("a.avi", "bob", [(0, 10, 19, True), (1, 30, 39, False)])
        path = source_dir / "jabs" / "annotations" / "a.json"
        path.write_text(json.dumps(document), encoding="utf-8")
    else:
        document = LabelDocument.new("a.avi", FRAMES)
        document.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, BOB_VIA_AGENT)
        _store(source_dir).save_labels(document)
    source = _open(source_dir, editor=BOB)
    assert source.is_usable("a.avi") == pose_opens
    expected = [
        (r.behavior, r.identity, r.start, r.end, r.value, r.editor)
        for r in source.load_label_document("a.avi").runs()
    ]
    assert expected

    merge_projects(_open(project_dir), source, MergeStrategy.DESTINATION_WINS)

    assert _runs(project_dir) == expected
    assert not (project_dir / "jabs" / "label-conflicts").exists()


# ---- classifier mode ----------------------------------------------------------------------


@pytest.mark.parametrize("label_format", [1, 2])
def test_labels_loaded_after_a_mode_change_follow_the_new_mode(
    project_dir: Path, label_format: int
) -> None:
    """In binary mode "not behavior" can be labeled again; in multi-class mode it can't."""
    project = _open(project_dir, new_label_format=label_format)
    _save_baseline(project)

    def switch(mode: ClassifierMode) -> VideoLabels:
        """Save the mode as the settings dialog does, and load the video's labels."""
        project.settings_manager.save_project_file({"settings": {"classifier_mode": mode}})
        return _labels(project)[0]

    with pytest.raises(ValueError, match="multi-class"):
        track = switch(ClassifierMode.MULTICLASS).get_track_labels("0", BEHAVIOR)
        track.label_not_behavior(100, 109)

    labels = switch(ClassifierMode.BINARY)
    labels.get_track_labels("0", BEHAVIOR).label_not_behavior(100, 109)
    assert labels.document.blame(BEHAVIOR, 0, 100).value is LabelValue.NOT_BEHAVIOR


# ---- sessions that fell behind ------------------------------------------------------------


def test_save_after_the_label_file_was_deleted_writes_all_the_labels(
    project: Project, project_dir: Path
) -> None:
    """The open labels are saved whole, since there is nothing to merge them with."""
    labels, pose = _labels(project)
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 19)
    project.save_annotations(labels, pose)
    _label_file(project_dir).unlink()

    labels.get_track_labels("0", BEHAVIOR).label_behavior(40, 49)
    saved = project.save_annotations(labels, pose)

    assert not saved.merged
    assert [run[2:4] for run in _runs(project_dir)] == [(10, 19), (40, 49)]
    assert not (project_dir / "jabs" / "label-conflicts").exists()


@pytest.mark.parametrize("change", ["archive", "rename"])
def test_a_format_1_session_changes_no_behavior_after_migration(
    project_dir: Path, change: str
) -> None:
    """It no longer sees the labels, so the behavior they belong to must stay as it is."""
    project = _open(project_dir, new_label_format=1)
    project.settings_manager.save_behavior(BEHAVIOR, {})
    _save_baseline(project)
    migrate_project(project.project_paths)

    with pytest.raises(ProjectMigratedError):
        if change == "archive":
            project.archive_behavior(BEHAVIOR)
        else:
            project.rename_behavior(BEHAVIOR, "grooming")

    reopened = _open(project_dir)
    assert reopened.settings_manager.behavior_names == [BEHAVIOR]
    assert {run[0] for run in _runs(project_dir)} == {BEHAVIOR}
    assert not list(project.project_paths.archive_dir.glob("*.json.gz"))


# ---- timeline annotations past the pose's last frame --------------------------------------


def _annotation(start: int, end: int, tag: str) -> TimelineAnnotations.Annotation:
    """Return a new timeline annotation of the whole video."""
    return TimelineAnnotations.Annotation(
        start=start, end=end, tag=tag, color="#FF0000", description=None, identity_index=None
    )


def test_format_1_keeps_annotations_past_the_last_frame(project_dir: Path) -> None:
    """A video can be longer than its pose. Opening and saving it changes no annotation."""
    project = _open(project_dir, new_label_format=1)
    labels, pose = _labels(project)
    for start, end, tag in ((5, 8, "in"), (100, FRAMES + 5, "across"), (125, 128, "after")):
        labels.add_annotation(_annotation(start, end, tag))
    project.save_annotations(labels, pose)
    path = project_dir / "jabs" / "annotations" / "a.json"

    labels, pose = _labels(_open(project_dir))
    labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 19)
    project.save_annotations(labels, pose)

    after = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    assert {(a["start"], a["end"], a["tag"]) for a in after} == {
        (5, 8, "in"),
        (100, FRAMES + 5, "across"),
        (125, 128, "after"),
    }


def test_format_2_saves_an_annotation_up_to_the_last_frame(
    project: Project, project_dir: Path
) -> None:
    """One that ends past the pose's last frame is saved, up to that frame."""
    labels, pose = _labels(project)
    labels.add_annotation(_annotation(0, FRAMES + 9, "all"))

    project.save_annotations(labels, pose)

    [annotation] = read_labels(_label_file(project_dir)).annotations()
    assert (annotation.start, annotation.end, annotation.editor) == (0, FRAMES - 1, ALICE)


def test_migration_clips_annotations_to_the_last_frame(project_dir: Path) -> None:
    """Format 2 has no frames past the pose's, and the migration says what it changed."""
    project = _open(project_dir, new_label_format=1)
    labels, pose = _labels(project)
    labels.add_annotation(_annotation(100, FRAMES + 5, "across"))
    labels.add_annotation(_annotation(125, 128, "after"))
    project.save_annotations(labels, pose)

    result = migrate_project(project.project_paths)

    [annotation] = read_labels(_label_file(project_dir)).annotations()
    assert (annotation.start, annotation.end) == (100, FRAMES - 1)
    messages = "\n".join(result.messages())
    assert "across" in messages
    assert "after" in messages


# ---- pruning, and one filter for everything training reads ----------------------------------


@pytest.mark.parametrize("problem", ["unusable pose", "another pose", "another length"])
def test_pruning_keeps_labeled_videos_whose_pose_does_not_fit(
    project: Project, project_dir: Path, problem: str
) -> None:
    """Their training counts are zero, but their labels are still someone's work."""
    frames = FRAMES + 10 if problem == "another length" else FRAMES
    pose_hash = OTHER_POSE if problem == "another pose" else None
    document = LabelDocument("a.avi", frames, pose=pose_hash)
    document.set_label(BEHAVIOR, 0, 10, 19, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)
    _store(project_dir).save_labels(document)
    if problem == "unusable pose":
        project._mark_unusable("a.avi", "damaged")
    counts = project.load_counts("a.avi", BEHAVIOR, project.training_label_filter)
    assert not any(any(c["fragmented_frame_counts"]) for c in counts.values())

    for behavior in (None, BEHAVIOR):
        pruned = get_videos_to_prune(project, behavior)
        assert [video.video_path.name for video in pruned] == ["b.avi"]


@pytest.mark.parametrize(
    "label_filter",
    [TRAINING_FILTER, LabelFilter(), LabelFilter(users=frozenset({"bob"}))],
    ids=["default", "everything", "one-person"],
)
def test_everything_training_reads_uses_the_same_filter(
    project: Project, label_filter: LabelFilter
) -> None:
    """The features, their counts, and the identities whose features are extracted agree."""
    labels, pose = _labels(project)
    for identity, editor in ((0, ALICE), (1, BOB), (2, ALICE_VIA_AGENT)):
        labels.document.set_label(BEHAVIOR, identity, 10, 29, LabelValue.BEHAVIOR, editor)
    project.save_annotations(labels, pose)
    project.training_label_filter = label_filter
    editors = {0: ALICE, 1: BOB, 2: ALICE_VIA_AGENT}
    expected = {i for i, editor in editors.items() if label_filter.accepts(editor)}

    binary, binary_groups = project.get_labeled_features(BEHAVIOR)
    multiclass, multiclass_groups = project.get_multiclass_labeled_features()

    assert project.labeled_identities([BEHAVIOR]) == {"a.avi": expected}
    counts = project.counts(BEHAVIOR, project.training_label_filter)["a.avi"]
    assert set(counts) == expected
    frames = sum(c["fragmented_frame_counts"][0] for c in counts.values())
    assert len(binary["labels"]) == len(multiclass["labels_by_behavior"][BEHAVIOR]) == frames
    for groups in (binary_groups, multiclass_groups):
        assert {group["identity"] for group in groups.values()} == expected
    provenance = LabelProvenance.from_dict(json.loads(binary["label_provenance"]))
    assert provenance.label_filter == label_filter


# ---- counting from several threads, and after an upgrade ------------------------------------


def test_the_counts_cache_can_be_used_from_several_threads(tmp_path: Path) -> None:
    """BALE's workers count labels while the main window counts them after an edit."""
    cache = LabelCountsCache(tmp_path / "counts.json")
    errors: list[BaseException] = []

    def store(worker: int) -> None:
        try:
            for i in range(150):
                video = f"{worker}-{i}.avi"
                cache.put(video, "v", "p", None, {BEHAVIOR: {}})
                assert cache.get(video, "v", "p", None) == {BEHAVIOR: {}}
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=store, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(json.loads((tmp_path / "counts.json").read_text())["videos"]) == 600


def test_counts_are_made_again_when_the_pose_converter_changes(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy pose file's identity mask and hash come from the converter, not the file."""
    _save_baseline(project)
    project.load_counts("a.avi", BEHAVIOR)
    count = MagicMock(side_effect=project_module.count_document)
    monkeypatch.setattr(project_module, "count_document", count)
    project.load_counts("a.avi", BEHAVIOR)
    count.assert_not_called()

    monkeypatch.setattr(pose_convert, "CONVERTER_REVISION", 99)
    project.load_counts("a.avi", BEHAVIOR)

    count.assert_called()


def test_label_mismatch_says_why_labels_cannot_be_used(
    project: Project, project_dir: Path
) -> None:
    """Labels that name another pose file are not to be learned from."""
    _save_baseline(project)
    document = LabelDocument("b.avi", FRAMES, pose=OTHER_POSE)
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    LocalAnnotationStore(project_dir / "jabs/labels", label_format=2).save_labels(document)

    assert project.label_mismatch("a.avi") is None
    assert "different pose file" in project.label_mismatch("b.avi")
    assert project.label_mismatch("not-in-the-project.avi") is None


# ---- names label files can't hold, in a format 1 project ------------------------------------


@pytest.fixture
def tab_project(project_dir: Path) -> Project:
    """A format 1 project with a behavior pasted with a tab, and labels for it in a.avi."""
    project = _open(project_dir, new_label_format=1)
    for behavior in (BEHAVIOR, "walk", "a\tb"):
        project.settings_manager.save_behavior(behavior, {})
    blocks = [{"start": 10, "end": 20, "present": True}]
    labels = {"0": {BEHAVIOR: blocks, "a\tb": blocks}, "mouse": {BEHAVIOR: blocks}}
    document = {"version": 1, "file": "a.avi", "num_frames": FRAMES, "labels": labels}
    document |= {"unfragmented_labels": labels, "metadata": {"project": {}, "video": {}}}
    project.annotation_store.save_document("a.avi", document)
    return project


def _v1_sections(project: Project) -> list[dict[str, Any]]:
    """Return both label sections of a.avi's format 1 file."""
    stored = project.annotation_store.load_document("a.avi").content
    return [stored["labels"], stored["unfragmented_labels"]]


def test_saving_keeps_labels_jabs_cannot_use(tab_project: Project) -> None:
    """Labeling another behavior must not remove them from the file."""
    before = _v1_sections(tab_project)[0]
    labels, pose = _labels(tab_project)
    labels.get_track_labels("0", "walk").label_behavior(40, 50)

    tab_project.save_annotations(labels, pose)

    for section in _v1_sections(tab_project):
        assert section["0"]["a\tb"] == before["0"]["a\tb"]
        assert section["mouse"] == before["mouse"]
        assert section["0"]["walk"] == [{"start": 40, "end": 50, "present": True}]


def test_a_behavior_with_a_tab_can_be_renamed(tab_project: Project) -> None:
    """The user is told to do this, and gets the labels back."""
    notice = tab_project.unsupported_behaviors_notice()
    assert notice is not None and "'a\\tb'" in notice.details

    tab_project.rename_behavior("a\tb", "rear")

    assert tab_project.unsupported_behaviors_notice() is None
    for section in _v1_sections(tab_project):
        assert section["0"]["rear"] == [{"start": 10, "end": 20, "present": True}]
        assert "a\tb" not in section["0"]
        assert "mouse" in section
    labels, _pose = _labels(tab_project)
    assert labels.document.behaviors() == [BEHAVIOR, "rear"]


@pytest.mark.parametrize("archived", ["a\tb", BEHAVIOR])
def test_archiving_keeps_labels_jabs_cannot_use(
    tab_project: Project, project_dir: Path, archived: str
) -> None:
    """They stay in the file, or go to the archive if their behavior does."""
    tab_project.archive_behavior(archived)

    [path] = (project_dir / "jabs/archive").glob("*.json.gz")
    with gzip.open(path, "rt") as f:
        taken = json.load(f)["a.avi"]["unfragmented_labels"][archived]
    assert "0" in taken
    [_masked, stored] = _v1_sections(tab_project)
    assert archived not in stored["0"]
    assert set(stored["0"]) == {BEHAVIOR, "a\tb"} - {archived}


@pytest.mark.parametrize("name", ["", "x\ty"])
def test_a_behavior_cannot_be_given_a_name_label_files_cannot_hold(
    tab_project: Project, name: str
) -> None:
    """Its labels could not be saved."""
    with pytest.raises(ValueError, match="can't hold"):
        tab_project.rename_behavior("walk", name)


def test_update_pose_refuses_labels_it_would_lose(tab_project: Project) -> None:
    """The updated labels are written over the old ones."""
    store = tab_project.annotation_store
    with pytest.raises(ValueError, match=r"'a\\tb'.*rename-behavior.*a\.json"):
        _load_update_pose_labels(store, "a.avi", "live")

    tab_project.rename_behavior("a\tb", "rear")

    # an identity that is no index is reported as one the pose lacks, which has an option
    document = _load_update_pose_labels(store, "a.avi", "live")
    assert _orphan_identities(document, 3) == ["mouse"]


def test_merge_skips_labels_of_a_behavior_it_would_lose(
    tab_project: Project, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The merged labels could not hold them."""
    other = tmp_path / "other"
    other.mkdir()
    for path in tab_project.dir.glob("a*"):
        shutil.copy2(path, other)
    destination = _open(other, new_label_format=2)

    merge_projects(destination, tab_project, MergeStrategy.DESTINATION_WINS)

    assert "'a\\tb'" in caplog.text
    assert destination.load_label_document("a.avi") is None


def test_labels_jabs_cannot_use_do_not_enable_training(tab_project: Project) -> None:
    """Training does not read them, so they must not count toward it."""
    stored = tab_project.annotation_store.load_document("a.avi").content
    blocks = [{"start": 0, "end": 99, "present": True}]
    for section in ("labels", "unfragmented_labels"):
        stored[section]["-1"] = {BEHAVIOR: blocks}
    tab_project.annotation_store.save_document("a.avi", stored)

    counts = tab_project.load_counts("a.avi", BEHAVIOR)

    assert {i: c["unfragmented_frame_counts"] for i, c in counts.items()} == {0: (11, 0)}
    assert tab_project.load_counts("a.avi", "a\tb") == {}


@pytest.mark.parametrize(
    "labels",
    [{"0": {"a\tb": [(10, 20)]}}, {"mouse": {BEHAVIOR: [(10, 20)]}}],
    ids=["tab", "mouse"],
)
def test_pruning_keeps_a_video_with_only_labels_jabs_cannot_use(
    tab_project: Project, labels: dict[str, dict[str, list[tuple[int, int]]]]
) -> None:
    """Pruning deletes the video and its label file."""
    stored = tab_project.annotation_store.load_document("a.avi").content
    for section in ("labels", "unfragmented_labels"):
        stored[section] = {
            identity: {b: [{"start": s, "end": e, "present": True} for s, e in blocks]}
            for identity, by_behavior in labels.items()
            for b, blocks in by_behavior.items()
        }
    tab_project.annotation_store.save_document("a.avi", stored)

    pruned = [paths.video_path.name for paths in get_videos_to_prune(tab_project)]

    assert pruned == ["b.avi"]


# ---- counting labels while a project loads --------------------------------------------------


@pytest.mark.parametrize("names_pose", [True, False], ids=["saved", "migrated"])
def test_labels_are_counted_before_the_window_needs_them(
    project: Project, project_dir: Path, monkeypatch: pytest.MonkeyPatch, names_pose: bool
) -> None:
    """The loader's thread reads the pose files, and hashes them only if labels name one."""
    document = LabelDocument(
        "a.avi", FRAMES, pose=_pose(project).data_hash if names_pose else None
    )
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    _store(project_dir).save_labels(document)
    loading = _open(project_dir)
    hashed = MagicMock(wraps=pose_module._hash_points)
    monkeypatch.setattr(pose_module, "_hash_points", hashed)
    progress: list[tuple[int, int]] = []

    loading.prepare_label_counts(lambda done, total: progress.append((done, total)))

    assert progress == [(1, 2), (2, 2)]
    assert hashed.call_count == int(names_pose)
    monkeypatch.setattr(loading, "load_pose_est", MagicMock(side_effect=AssertionError))
    counts = loading.counts(BEHAVIOR, loading.training_label_filter)
    assert counts["a.avi"][0]["unfragmented_frame_counts"] == (11, 0)


def test_labels_that_name_a_pose_later_are_still_checked(
    project: Project, project_dir: Path
) -> None:
    """The pose's hash was not read for the migrated labels counted first."""
    document = LabelDocument("a.avi", FRAMES)
    document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    _store(project_dir).save_labels(document)
    assert project.label_mismatch("a.avi") is None

    document.pose = OTHER_POSE
    _store(project_dir).save_labels(document)

    assert "different pose file" in project.label_mismatch("a.avi")


# ---- labels and annotations other tools wrote -----------------------------------------------


def test_merge_without_a_pose_skips_labels_made_for_different_ones(
    project_dir: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pose files are the same now, but the labels are of different animals."""
    monkeypatch.setenv("JABS_STRICT_POSE_CONVERSION", "1")
    projects = []
    for name, pose in (("destination", OTHER_POSE), ("source", OTHER_POSE[:-1] + "1")):
        directory = tmp_path / name
        shutil.copytree(project_dir, directory)
        shutil.copyfile(UNUSABLE_POSE, directory / "a_pose_est_v8.h5")
        opened = _open(directory, new_label_format=2)
        document = LabelDocument("a.avi", FRAMES, pose=pose)
        document.set_label(BEHAVIOR, 0, 10, 20, LabelValue.BEHAVIOR, BOB)
        _store(directory).save_labels(document)
        projects.append(opened)
    destination, source = projects
    before = _label_file(destination.dir).read_bytes()

    merge_projects(destination, source, MergeStrategy.DESTINATION_WINS)

    assert "different pose files in the two projects" in caplog.text
    assert _label_file(destination.dir).read_bytes() == before


@pytest.mark.parametrize(
    ("annotation_id", "extras"),
    [(" a ", None), ("  ", None), ("a", {"display_identity": "7", "kept": 1})],
    ids=["padded-id", "blank-id", "reserved-extras"],
)
def test_saving_leaves_annotations_of_other_tools_alone(
    project: Project, project_dir: Path, annotation_id: str, extras: dict[str, Any] | None
) -> None:
    """An id may be any string, and nothing may be added or taken over by loading and saving."""
    annotation = TimelineAnnotation(annotation_id, 5, 8, "note", "#FF0000", extras=extras)
    document = LabelDocument("a.avi", FRAMES)
    document.upsert_annotation(annotation, ALICE)
    _store(project_dir).save_labels(document)
    bobs = _open(project_dir, editor=BOB)

    for start in (10, 30, 50):
        labels, pose = _labels(bobs)
        labels.get_track_labels("0", BEHAVIOR).label_behavior(start, start + 5)
        bobs.save_annotations(labels, pose)

    [stored] = read_labels(_label_file(project_dir)).annotations()
    assert (stored.id, stored.editor, stored.extras) == (annotation_id, ALICE, extras)


@pytest.mark.parametrize(
    ("annotation_id", "tag"), [("  ", "note"), ("a", "two words")], ids=["blank-id", "other-tag"]
)
def test_merge_keeps_annotations_the_window_cannot_show(
    project: Project, project_dir: Path, tmp_path: Path, annotation_id: str, tag: str
) -> None:
    """A source video can have only annotations, with ids or tags of another tool."""
    source_dir = tmp_path / "source"
    shutil.copytree(project_dir, source_dir)
    _save_baseline(project)
    document = LabelDocument("a.avi", FRAMES)
    document.upsert_annotation(TimelineAnnotation(annotation_id, 5, 8, tag, "#FF0000"), BOB)
    _store(source_dir).save_labels(document)

    merge_projects(project, _open(source_dir), MergeStrategy.DESTINATION_WINS)

    [merged] = read_labels(_label_file(project_dir)).annotations()
    assert (merged.id, merged.tag, merged.editor) == (annotation_id, tag, BOB)
