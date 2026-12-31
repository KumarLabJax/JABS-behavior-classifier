"""update-pose and update-labels on projects whose labels record who made them (format 2).

The end-to-end tests use a real 120-frame v8 pose file and a copy of it with identities 0
and 1 swapped, so a correct remap moves every label of identity 0 to identity 1 and back.
The unit tests drive the format 2 remap of one video with stand-in projects and poses.
"""

import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

import jabs.scripts.cli.update_labels as update_labels
import jabs.scripts.cli.update_pose as update_pose
from jabs.io.annotations import LocalAnnotationStore
from jabs.io.labels import Editor, LabelDocument, LabelValue, TimelineAnnotation
from jabs.io.pose_estimation import conversion_cache, pose_data_hash
from jabs.project import Project

# a 120-frame v8 pose file with three identities and bounding boxes
_V8_POSE = (
    Path(__file__).parents[2]
    / "packages"
    / "jabs-io"
    / "tests"
    / "data"
    / "legacy-pose"
    / "v8-with-centers.h5"
)
_FRAMES = 120

ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor.agent_for(agent="claude-code/test-model", user="alice")
RUNNER = Editor("runner")


@pytest.fixture(autouse=True)
def _isolate(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep conversions out of the per-user cache, and give every touched video 120 frames."""
    user_cache = tmp_path_factory.mktemp("user-cache")
    monkeypatch.setattr(conversion_cache, "user_cache_dir", lambda _app: str(user_cache))
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: _FRAMES)
    )


def _write_swapped_pose(path: Path) -> Path:
    """Write the test pose with identities 0 and 1 swapped."""
    shutil.copyfile(_V8_POSE, path)
    with h5py.File(path, "a") as h5:
        embed = h5["poseest/instance_embed_id"]
        ids = embed[...]
        swapped = ids.copy()
        swapped[ids == 1] = 2
        swapped[ids == 2] = 1
        embed[...] = swapped
        for name in ("poseest/instance_id_center", "poseest/external_identity_mapping"):
            values = h5[name][...]
            h5[name][...] = values[[1, 0, 2]]
    return path


def _make_project(
    project_dir: Path,
    videos: tuple[str, ...] = ("video1.avi",),
    *,
    label_format: int = 2,
    swapped: bool = False,
) -> Path:
    """Create a project directory with a pose file for each video."""
    (project_dir / "jabs").mkdir(parents=True)
    settings: dict[str, object] = {"behavior": {"Walk": {}}}
    if label_format == 2:
        settings["label_format"] = 2
    (project_dir / "jabs" / "project.json").write_text(json.dumps(settings))
    for video in videos:
        (project_dir / video).touch()
        pose = project_dir / f"{Path(video).stem}_pose_est_v8.h5"
        if swapped:
            _write_swapped_pose(pose)
        else:
            shutil.copyfile(_V8_POSE, pose)
    return project_dir


def _new_pose_dir(directory: Path, videos: tuple[str, ...] = ("video1.avi",)) -> Path:
    """Write the swapped pose of each video into a replacement pose directory."""
    directory.mkdir()
    for video in videos:
        _write_swapped_pose(directory / f"{Path(video).stem}_pose_est_v8.h5")
    return directory


def _attributed_labels(document: LabelDocument) -> None:
    """Fill a document with labels by a person, an agent, and a cleared span."""
    document.set_label("Walk", 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    document.set_label("Walk", 0, 21, 25, LabelValue.BEHAVIOR, AGENT)
    document.set_label("Walk", 1, 40, 50, LabelValue.NOT_BEHAVIOR, AGENT)
    document.set_label("Walk", 0, 60, 65, LabelValue.BEHAVIOR, BOB)
    document.clear("Walk", 0, 60, 65, BOB)
    document.upsert_annotation(
        TimelineAnnotation(id="note-1", start=5, end=8, tag="note", color="#ffffff", identity=0),
        ALICE,
    )
    document.upsert_annotation(
        TimelineAnnotation(id="whole-video", start=1, end=3, tag="whole", color="#000000"),
        AGENT,
    )


def _save_labels(project_dir: Path, video: str = "video1.avi", fill=_attributed_labels) -> str:
    """Save labels into a format 2 project through ``Project``, returning the pose hash."""
    project = Project(project_dir, enable_session_tracker=False, editor=ALICE)
    pose = project.load_pose_est(project.video_manager.video_path(video))
    document = LabelDocument.new(video, pose.num_frames)
    fill(document)
    project.save_label_document(document, pose)
    return pose.data_hash


def _store(project_dir: Path) -> LocalAnnotationStore:
    """Return a format 2 project's label store."""
    return LocalAnnotationStore(project_dir / "jabs" / "labels", label_format=2)


def _assert_remapped_to_swapped_identities(document: LabelDocument) -> None:
    """Check that ``_attributed_labels`` moved from identity 0 to 1 and 1 to 0, editors kept."""
    for frame, editor in ((10, ALICE), (20, ALICE), (21, AGENT), (25, AGENT)):
        run = document.blame("Walk", 1, frame)
        assert run is not None and run.value == LabelValue.BEHAVIOR
        assert run.editor == editor
    assert np.all(document.labels("Walk", 0)[10:26] == LabelValue.NONE)
    run = document.blame("Walk", 0, 45)
    assert run is not None and run.value == LabelValue.NOT_BEHAVIOR and run.editor == AGENT
    cleared = document.blame("Walk", 1, 62)
    assert cleared is not None and cleared.value == LabelValue.NONE and cleared.editor == BOB
    annotations = {annotation.id: annotation for annotation in document.annotations()}
    assert annotations["note-1"].identity == 1
    assert annotations["note-1"].editor == ALICE
    assert annotations["whole-video"].identity is None
    assert annotations["whole-video"].editor == AGENT


# ---- update-pose ---------------------------------------------------------------------


def test_update_pose_keeps_attribution_and_records_the_new_pose(tmp_path: Path) -> None:
    """Labels move to the new identities with their editors and agents, on the new pose."""
    project_dir = _make_project(tmp_path / "project")
    old_hash = _save_labels(project_dir)
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")

    _, _, backup_path, _ = update_pose.update_project_pose_in_place(
        project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
    )

    document = _store(project_dir).load_labels("video1.avi")
    assert document is not None
    _assert_remapped_to_swapped_identities(document)
    new_hash = pose_data_hash(project_dir / "video1_pose_est_v8.h5")
    assert new_hash != old_hash
    assert document.pose == new_hash
    # the labels stayed in format 2, and the backup holds them
    assert not list(project_dir.glob("jabs/annotations/*.json"))
    with zipfile.ZipFile(backup_path) as zf:
        assert "jabs/labels/video1.jsonl" in zf.namelist()
    # the GUI accepts the labels with the new pose
    project = Project(project_dir, enable_session_tracker=False)
    assert project.video_manager.load_video_labels("video1.avi") is not None


def test_update_pose_leaves_a_video_whose_labels_were_saved_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Labels another program saves during the run are kept, with the pose they match."""
    videos = ("video1.avi", "video2.avi")
    project_dir = _make_project(tmp_path / "project", videos)
    old_hash = _save_labels(project_dir, "video1.avi")
    _save_labels(project_dir, "video2.avi")
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose", videos)
    old_pose = (project_dir / "video1_pose_est_v8.h5").read_bytes()
    remap = update_pose._run_staged_label_remap

    def save_during_remap(*args, **kwargs):
        store = _store(project_dir)
        document = store.load_labels("video1.avi")
        document.set_label("Walk", 2, 100, 110, LabelValue.BEHAVIOR, BOB)
        store.save_labels(document)
        return remap(*args, **kwargs)

    monkeypatch.setattr(update_pose, "_run_staged_label_remap", save_during_remap)

    with pytest.raises(SystemExit) as excinfo:
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert excinfo.value.code == 1
    stderr = capsys.readouterr().err
    assert "video1.avi: another program saved its labels while the update ran" in stderr
    assert "video2.avi:" not in stderr
    # video1 is as the other program left it: its labels, on the pose they were made with
    kept = _store(project_dir).load_labels("video1.avi")
    assert kept.blame("Walk", 2, 105).editor == BOB
    assert kept.blame("Walk", 0, 15).editor == ALICE
    assert kept.pose == old_hash
    assert (project_dir / "video1_pose_est_v8.h5").read_bytes() == old_pose
    # video2 was updated
    updated = _store(project_dir).load_labels("video2.avi")
    _assert_remapped_to_swapped_identities(updated)
    assert updated.pose == pose_data_hash(project_dir / "video2_pose_est_v8.h5")


def test_update_pose_reports_labels_saved_for_an_unlabeled_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Labels first saved during the run were made on the old pose, so that pose is kept."""
    project_dir = _make_project(tmp_path / "project")
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")
    old_pose = (project_dir / "video1_pose_est_v8.h5").read_bytes()
    remap = update_pose._run_staged_label_remap

    def save_during_remap(*args, **kwargs):
        _save_labels(project_dir)
        return remap(*args, **kwargs)

    monkeypatch.setattr(update_pose, "_run_staged_label_remap", save_during_remap)

    with pytest.raises(SystemExit):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert "video1.avi: another program saved its labels" in capsys.readouterr().err
    assert (project_dir / "video1_pose_est_v8.h5").read_bytes() == old_pose


def test_update_pose_stops_if_labels_change_before_they_are_staged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels saved between the preflight check and staging stop the update unchanged."""
    project_dir = _make_project(tmp_path / "project")
    _save_labels(project_dir)
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")
    old_pose = (project_dir / "video1_pose_est_v8.h5").read_bytes()
    backup = update_pose._create_backup_archive

    def save_during_backup(*args, **kwargs):
        store = _store(project_dir)
        document = store.load_labels("video1.avi")
        document.set_label("Walk", 2, 100, 110, LabelValue.BEHAVIOR, BOB)
        store.save_labels(document)
        return backup(*args, **kwargs)

    monkeypatch.setattr(update_pose, "_create_backup_archive", save_during_backup)

    with pytest.raises(RuntimeError, match="video1.avi while the update was being prepared"):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert _store(project_dir).load_labels("video1.avi").blame("Walk", 2, 105).editor == BOB
    assert (project_dir / "video1_pose_est_v8.h5").read_bytes() == old_pose


def test_update_pose_preflight_reports_unreadable_format2_labels(tmp_path: Path) -> None:
    """A label file that is not valid format 2 is an error about its video."""
    project_dir = _make_project(tmp_path / "project")
    (project_dir / "jabs" / "labels").mkdir()
    (project_dir / "jabs" / "labels" / "video1.jsonl").write_text("not json\n")
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")

    with pytest.raises(ValueError, match=r"video1\.avi live labels cannot be read"):
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)


def test_update_pose_preflight_reports_orphan_identities_in_format2_labels(
    tmp_path: Path,
) -> None:
    """Labels of an identity the pose does not have stop the update at preflight."""
    project_dir = _make_project(tmp_path / "project")

    def orphan(document: LabelDocument) -> None:
        document.set_label("Walk", 5, 1, 2, LabelValue.BEHAVIOR, ALICE)

    _save_labels(project_dir, fill=orphan)
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")

    with pytest.raises(ValueError, match=r"video1\.avi.*identity 5"):
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)


def test_update_pose_finds_labels_first_saved_while_it_checks_the_poses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checking hundreds of pose files takes minutes, in which someone can start labeling."""
    project_dir = _make_project(tmp_path / "project")
    new_pose_dir = _new_pose_dir(tmp_path / "new_pose")
    old_pose = (project_dir / "video1_pose_est_v8.h5").read_bytes()
    check = update_pose._check_video_pose_files

    def save_during_check(job):
        _save_labels(project_dir)
        return check(job)

    monkeypatch.setattr(update_pose, "_check_video_pose_files", save_during_check)

    with pytest.raises(SystemExit):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert "video1.avi: another program saved its labels" in capsys.readouterr().err
    assert (project_dir / "video1_pose_est_v8.h5").read_bytes() == old_pose
    project = Project(project_dir, enable_session_tracker=False)
    assert project.video_manager.load_video_labels("video1.avi") is not None


@pytest.mark.parametrize("command", ["update-pose", "update-labels"])
def test_labels_of_a_replaced_pose_are_refused_with_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """They can only be remapped from the pose file they were made on."""
    project_dir = _make_project(tmp_path / "project")
    _save_labels(project_dir)
    _write_swapped_pose(project_dir / "video1_pose_est_v8.h5")
    before = _store(project_dir).label_version("video1.avi")
    remap = MagicMock()
    module = update_pose if command == "update-pose" else update_labels
    monkeypatch.setattr(module, "_run_staged_label_remap", remap)

    with pytest.raises(ValueError, match=r"video1\.avi: .*put that pose file back"):
        if command == "update-pose":
            update_pose.update_project_pose_in_place(
                project_dir, _new_pose_dir(tmp_path / "new"), min_iou=0.5, skip_feature_gen=True
            )
        else:
            target = _make_project(tmp_path / "target")
            update_labels.update_project_labels_in_place(target, project_dir, min_iou=0.5)

    remap.assert_not_called()
    assert _store(project_dir).label_version("video1.avi") == before


# ---- update-labels -------------------------------------------------------------------


def test_update_labels_keeps_attribution_and_records_the_target_pose(tmp_path: Path) -> None:
    """Labels from a format 2 source arrive on the target's identities with their editors."""
    source = _make_project(tmp_path / "source")
    _save_labels(source)
    target = _make_project(tmp_path / "target", swapped=True)

    update_labels.update_project_labels_in_place(target, source, min_iou=0.5)

    document = _store(target).load_labels("video1.avi")
    assert document is not None
    _assert_remapped_to_swapped_identities(document)
    assert document.pose == pose_data_hash(target / "video1_pose_est_v8.h5")


def test_update_labels_refuses_format2_labels_into_a_format1_target(tmp_path: Path) -> None:
    """A format 1 target cannot record editors or agents, so nothing is copied."""
    source = _make_project(tmp_path / "source")
    _save_labels(source)
    target = _make_project(tmp_path / "target", label_format=1, swapped=True)

    with pytest.raises(ValueError, match="jabs-cli labels migrate"):
        update_labels.update_project_labels_in_place(target, source, min_iou=0.5)

    assert not (target / ".backup").exists()
    assert not list(target.glob("jabs/annotations/*.json"))


def test_update_labels_makes_a_new_target_a_format_2_project(tmp_path: Path) -> None:
    """A target that is not a project yet is created in format 2, so format 2 labels arrive."""
    source = _make_project(tmp_path / "source")
    _save_labels(source)
    target = tmp_path / "target"
    target.mkdir()
    (target / "video1.avi").touch()
    _write_swapped_pose(target / "video1_pose_est_v8.h5")

    update_labels.update_project_labels_in_place(target, source, min_iou=0.5)

    assert json.loads((target / "jabs" / "project.json").read_text())["label_format"] == 2
    document = _store(target).load_labels("video1.avi")
    assert document is not None
    _assert_remapped_to_swapped_identities(document)


def test_update_labels_imports_format1_labels_as_legacy(tmp_path: Path) -> None:
    """Labels from a format 1 source arrive in a format 2 target as legacy labels."""
    source = _make_project(tmp_path / "source", label_format=1)
    (source / "jabs" / "annotations").mkdir()
    (source / "jabs" / "annotations" / "video1.json").write_text(
        json.dumps(
            {
                "file": "video1.avi",
                "num_frames": _FRAMES,
                "labeler": "dave",
                "labels": {},
                "unfragmented_labels": {
                    "0": {"Walk": [{"start": 10, "end": 20, "present": True}]}
                },
            }
        )
    )
    target = _make_project(tmp_path / "target", swapped=True)

    update_labels.update_project_labels_in_place(target, source, min_iou=0.5)

    document = _store(target).load_labels("video1.avi")
    run = document.blame("Walk", 1, 15)
    assert run is not None and run.value == LabelValue.BEHAVIOR
    assert run.editor == Editor("dave", legacy=True)
    assert np.all(document.labels("Walk", 0) == LabelValue.NONE)


def test_update_labels_leaves_target_labels_saved_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Target labels another program saves during the run are not overwritten."""
    source = _make_project(tmp_path / "source")
    _save_labels(source)
    target = _make_project(tmp_path / "target", swapped=True)

    def bob_only(document: LabelDocument) -> None:
        document.set_label("Walk", 2, 100, 110, LabelValue.BEHAVIOR, BOB)

    _save_labels(target, fill=bob_only)
    remap = update_labels._run_staged_label_remap

    def save_during_remap(*args, **kwargs):
        store = _store(target)
        document = store.load_labels("video1.avi")
        document.set_label("Walk", 2, 112, 115, LabelValue.BEHAVIOR, BOB)
        store.save_labels(document)
        return remap(*args, **kwargs)

    monkeypatch.setattr(update_labels, "_run_staged_label_remap", save_during_remap)

    with pytest.raises(SystemExit) as excinfo:
        update_labels.update_project_labels_in_place(target, source, min_iou=0.5)

    assert excinfo.value.code == 1
    assert "video1.avi: another program saved its labels" in capsys.readouterr().err
    kept = _store(target).load_labels("video1.avi")
    assert kept.blame("Walk", 2, 113).editor == BOB
    assert kept.blame("Walk", 1, 15) is None


# ---- the format 2 remap of one video ---------------------------------------------------


def _pose(boxes_by_identity: dict[int, np.ndarray], data_hash: str) -> SimpleNamespace:
    """Return a bbox-only pose stand-in with a pose hash."""
    num_frames = next(iter(boxes_by_identity.values())).shape[0]
    return SimpleNamespace(
        has_bounding_boxes=True,
        num_frames=num_frames,
        num_identities=len(boxes_by_identity),
        identities=list(boxes_by_identity),
        get_bounding_boxes=lambda identity: boxes_by_identity[identity],
        identity_index_to_display=lambda identity: f"id-{identity}",
        data_hash=data_hash,
    )


_NEAR = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
_FAR = np.array([[[50.0, 50.0], [60.0, 60.0]]] * 10)
_AWAY = np.array([[[200.0, 200.0], [210.0, 210.0]]] * 10)


def _projects(document: LabelDocument, source_pose, dest_pose) -> tuple[MagicMock, MagicMock]:
    """Return stand-in source and format 2 destination projects for one video."""
    source = MagicMock()
    source.load_label_document.return_value = document
    source.load_pose_est.return_value = source_pose
    dest = MagicMock()
    dest.label_format = 2
    dest.editor = RUNNER
    dest.load_pose_est.return_value = dest_pose
    return source, dest


def test_remap_document_attributes_its_own_annotations_to_the_tool() -> None:
    """Failure annotations name the tool as an agent of whoever ran it."""
    document = LabelDocument("video1.avi", 10, pose="old")
    document.set_label("Walk", 1, 3, 4, LabelValue.BEHAVIOR, ALICE)
    source, dest = _projects(
        document, _pose({0: _NEAR, 1: _FAR}, "old"), _pose({0: _NEAR, 1: _AWAY}, "new")
    )

    success, skipped = update_pose._remap_labels_for_video(
        "video1.avi", source, dest, 0.5, annotate_failures=True, tool_agent="jabs-cli/test"
    )

    assert (success, skipped) == (0, 1)
    saved = dest.save_label_document.call_args[0][0]
    (failure,) = saved.annotations()
    assert failure.tag == "behavior-remap-failed"
    assert failure.editor == Editor("runner", agent="jabs-cli/test")
    assert saved.pose == "new"


def test_remap_document_moves_cleared_spans_without_counting_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A cleared span follows its animal, quietly."""
    document = LabelDocument("video1.avi", 10)
    document.set_label("Walk", 0, 2, 5, LabelValue.BEHAVIOR, BOB)
    document.clear("Walk", 0, 2, 5, BOB)
    source, dest = _projects(
        document, _pose({0: _NEAR, 1: _FAR}, "old"), _pose({0: _FAR, 1: _NEAR}, "new")
    )

    assert update_pose._remap_labels_for_video("video1.avi", source, dest, 0.5) == (0, 0)

    saved = dest.save_label_document.call_args[0][0]
    cleared = saved.blame("Walk", 1, 3)
    assert cleared is not None and cleared.value == LabelValue.NONE and cleared.editor == BOB
    assert saved.blame("Walk", 0, 3) is None
    assert "WARNING" not in capsys.readouterr().err


def test_remap_document_reports_collisions_and_keeps_the_persons_label(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two identities mapped onto one: the overlap is reported and a person's label wins."""
    document = LabelDocument("video1.avi", 10)
    document.set_label("Walk", 0, 2, 5, LabelValue.BEHAVIOR, ALICE)
    document.set_label("Walk", 1, 4, 7, LabelValue.NOT_BEHAVIOR, AGENT)
    source, dest = _projects(
        document, _pose({0: _NEAR, 1: _NEAR}, "old"), _pose({0: _NEAR}, "new")
    )

    assert update_pose._remap_labels_for_video("video1.avi", source, dest, 0.5) == (2, 0)

    saved = dest.save_label_document.call_args[0][0]
    labels = saved.labels("Walk", 0)
    assert list(labels[2:6]) == [LabelValue.BEHAVIOR] * 4
    assert list(labels[6:8]) == [LabelValue.NOT_BEHAVIOR] * 2
    assert saved.blame("Walk", 0, 4).editor == ALICE
    stderr = capsys.readouterr().err
    assert "src_id=1 -> dst_id=0 frames=4-7" in stderr
    assert "(0 identical, 2 conflicting frame(s))" in stderr


def test_remap_document_skips_labels_of_another_pose(capsys: pytest.CaptureFixture[str]) -> None:
    """Labels made against a pose other than the source pose are not remapped from it."""
    document = LabelDocument("video1.avi", 10, pose="some-other-pose")
    document.set_label("Walk", 0, 2, 5, LabelValue.BEHAVIOR, ALICE)
    source, dest = _projects(document, _pose({0: _NEAR}, "old"), _pose({0: _NEAR}, "new"))

    assert update_pose._remap_labels_for_video("video1.avi", source, dest, 0.5) == (0, 0)

    dest.save_label_document.assert_not_called()
    assert "different pose file" in capsys.readouterr().err


def test_remap_document_skips_orphan_identities_with_one_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The --tolerate-orphan-identities guard counts an orphan pair's bouts as skipped."""
    document = LabelDocument("video1.avi", 10)
    document.set_label("Walk", 0, 1, 2, LabelValue.BEHAVIOR, ALICE)
    document.set_label("Walk", 3, 3, 4, LabelValue.BEHAVIOR, ALICE)
    document.set_label("Walk", 3, 6, 7, LabelValue.NOT_BEHAVIOR, ALICE)
    source, dest = _projects(document, _pose({0: _NEAR}, "old"), _pose({0: _NEAR}, "new"))

    assert update_pose._remap_labels_for_video("video1.avi", source, dest, 0.5) == (1, 2)

    saved = dest.save_label_document.call_args[0][0]
    assert saved.identities() == [0]
    assert capsys.readouterr().err.count("src_id=3 not present in source pose") == 1
