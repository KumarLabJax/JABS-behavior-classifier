"""Tests for opening a project with ``Project(read_only=True)`` (KLAUS-910)."""

import json
import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.core.exceptions import ProjectReadOnlyError
from jabs.core.utils import hash_file
from jabs.io.pose_estimation.conversion_cache import CACHE_DIR_ENV, ensure_converted
from jabs.io.project import ProjectReader, UnsupportedLabelFormatError
from jabs.project import Project
from jabs.project.video_labels import VideoLabels

DATA_DIR = Path(__file__).parent.parent / "data"
BEHAVIOR = "grooming"


def _snapshot(root: Path) -> dict[str, tuple]:
    """Record every file and directory under ``root``: its type, mtime, and file content."""
    snapshot: dict[str, tuple] = {}
    for path in [root, *sorted(root.rglob("*"))]:
        stat = path.lstat()
        key = path.relative_to(root).as_posix()
        if path.is_file():
            snapshot[key] = ("file", stat.st_mtime_ns, path.read_bytes())
        else:
            snapshot[key] = ("dir", stat.st_mtime_ns)
    return snapshot


@pytest.fixture(autouse=True)
def user_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Send conversions outside a project to a temporary per-user cache."""
    cache = tmp_path / "user_cache"
    monkeypatch.setenv(CACHE_DIR_ENV, str(cache))
    return cache


def _build_template(root: Path, conversions: Path, label_format: int) -> Path:
    """Build a project in ``label_format`` with labels on both of its videos.

    ``video1`` has a unified pose file and ``video2`` a legacy one, which a read-only
    open must not convert into the project's cache.
    """
    root.mkdir()
    legacy = conversions.parent / "src" / "video1_pose_est_v6.h5"
    legacy.parent.mkdir(exist_ok=True)
    shutil.copyfile(DATA_DIR / "sample_pose_est_v6.h5", legacy)
    converted = ensure_converted(legacy, hash_file(legacy), conversions)
    shutil.copyfile(converted, root / "video1_pose.h5")
    shutil.copyfile(DATA_DIR / "sample_pose_est_v3.h5", root / "video2_pose_est_v3.h5")
    for video in ("video1.avi", "video2.avi"):
        (root / video).touch()

    project = Project(root, enable_session_tracker=False, new_label_format=label_format)
    project.settings_manager.save_behavior(BEHAVIOR, {})
    for video in ("video1.avi", "video2.avi"):
        pose = project.load_pose_est(project.video_manager.video_path(video))
        labels = VideoLabels(video, pose.num_frames)
        labels.get_track_labels("0", BEHAVIOR).label_behavior(10, 20)
        project.save_annotations(labels, pose)
    # the legacy file's conversion was written into the project cache above; remove it
    # so a read-only open that converted it there would be caught
    shutil.rmtree(root / "jabs" / "cache" / "converted")
    return root


@pytest.fixture(scope="module")
def template_project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A format 2 project opened once for writing, with labels on both of its videos.

    Built once, since converting the pose files takes seconds; tests use a copy (see
    :func:`project_dir`).
    """
    tmp_path = tmp_path_factory.mktemp("template")
    return _build_template(tmp_path / "project", tmp_path / "conversions", label_format=2)


@pytest.fixture(scope="module")
def format_1_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same project in label format 1, for the tests of an interrupted migration."""
    tmp_path = tmp_path_factory.mktemp("format_1_template")
    return _build_template(tmp_path / "project", tmp_path / "conversions", label_format=1)


@pytest.fixture
def project_dir(template_project: Path, tmp_path: Path) -> Path:
    """A copy of the template project; files keep their modification times."""
    return Path(shutil.copytree(template_project, tmp_path / "project"))


@pytest.fixture
def format_1_project_dir(format_1_template: Path, tmp_path: Path) -> Path:
    """A copy of the format 1 template project; files keep their modification times."""
    return Path(shutil.copytree(format_1_template, tmp_path / "project"))


def _read_everything(project: Project) -> None:
    """Call the methods that read a project, including those that open pose files."""
    for video in project.video_manager.videos:
        project.video_manager.load_video_labels(video)
        project.load_counts(video, BEHAVIOR)
        project.load_pose_est(project.video_manager.video_path(video))
    project.counts(BEHAVIOR)
    project.labeled_identities([BEHAVIOR])
    project.get_overlapping_behavior_label_videos()
    project.saved_classifier_info(BEHAVIOR)
    project.prediction_manager.load_predictions("video1.avi", BEHAVIOR)
    _ = project.settings, project.cache_format, project.get_project_defaults()


def test_read_only_open_leaves_the_folder_unchanged(project_dir: Path, user_cache: Path) -> None:
    """Opening read-only, and reading, changes no content and no modification time."""
    before = _snapshot(project_dir)

    project = Project(project_dir, read_only=True)
    _read_everything(project)
    ProjectReader(project_dir).labeled_videos()

    assert _snapshot(project_dir) == before
    assert project.read_only
    assert project.counts(BEHAVIOR)["video1.avi"][0]["unfragmented_bout_counts"] == (1, 0)
    # the legacy pose file was converted into the per-user cache instead
    assert list((user_cache / "converted").glob("video2.*.h5"))


def test_read_only_open_of_a_never_opened_folder_creates_nothing(tmp_path: Path) -> None:
    """A folder of videos and pose files gets no jabs directory from a read-only open."""
    root = tmp_path / "videos"
    root.mkdir()
    (root / "video2.avi").touch()
    shutil.copyfile(DATA_DIR / "sample_pose_est_v3.h5", root / "video2_pose_est_v3.h5")
    before = _snapshot(root)

    project = Project(root, read_only=True)

    assert project.video_manager.videos == ["video2.avi"]
    assert project.settings_manager.behavior_names == []
    assert _snapshot(root) == before


def test_read_only_open_rescans_a_changed_pose_file_without_caching_it(
    project_dir: Path,
) -> None:
    """A pose file newer than its cache entry is scanned, and the cache is left stale."""
    pose = project_dir / "video2_pose_est_v3.h5"
    stat = pose.stat()
    os.utime(pose, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    before = _snapshot(project_dir)

    project = Project(project_dir, read_only=True)

    assert project.video_manager.get_video_identity_count("video2.avi") > 0
    assert _snapshot(project_dir) == before


def test_read_only_validation_creates_nothing(tmp_path: Path) -> None:
    """A folder that is not a project is refused without creating anything."""
    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        Project(tmp_path, read_only=True)

    assert list(tmp_path.iterdir()) == []


def test_read_only_project_has_no_session(project_dir: Path) -> None:
    """Session tracking is off for a read-only project, even when asked for."""
    project = Project(project_dir, enable_session_tracker=True, read_only=True)

    assert not project.session_tracker.enabled
    with pytest.raises(ProjectReadOnlyError):
        project.session_tracker.enabled = True
    assert not (project_dir / "jabs" / "session").exists() or not any(
        (project_dir / "jabs" / "session").iterdir()
    )


def _labels(project: Project) -> VideoLabels:
    """Return the saved labels of video1."""
    return project.video_manager.load_video_labels("video1.avi")


SAVES: dict[str, Callable[[Project], object]] = {
    "save_annotations": lambda p: p.save_annotations(_labels(p), None),
    "annotation_store": lambda p: p.annotation_store.save_document("video1.avi", {}),
    "save_behavior": lambda p: p.settings_manager.save_behavior("rearing", {}),
    "set_video_excluded": lambda p: p.settings_manager.set_video_excluded("video1.avi", True),
    "archive_behavior": lambda p: p.archive_behavior(BEHAVIOR),
    "rename_behavior": lambda p: p.rename_behavior(BEHAVIOR, "preening"),
    "save_classifier": lambda p: p.save_classifier(mock.Mock(), BEHAVIOR),
    "save_predictions": lambda p: p.save_predictions(
        mock.Mock(), "video1.avi", {0: np.zeros(1)}, {0: np.zeros(1)}, BEHAVIOR, mock.Mock()
    ),
    "clear_cache": lambda p: p.clear_cache(),
    "clear_feature_cache": lambda p: p.clear_feature_cache(),
    "prepare_poses": lambda p: p.prepare_poses(lambda done, total: None),
    "refresh_feature_manager": lambda p: p.refresh_feature_manager(),
    "get_labeled_features": lambda p: p.get_labeled_features(BEHAVIOR),
    "get_multiclass_labeled_features": lambda p: p.get_multiclass_labeled_features(),
    "remove_video": lambda p: p.video_manager.remove_video("video1.avi"),
}


@pytest.mark.parametrize("save", SAVES.values(), ids=SAVES.keys())
def test_every_save_raises_and_writes_nothing(
    project_dir: Path, save: Callable[[Project], object]
) -> None:
    """Each method that would write raises, and the folder stays as it was."""
    project = Project(project_dir, read_only=True)
    before = _snapshot(project_dir)

    with pytest.raises(ProjectReadOnlyError, match="read-only"):
        save(project)

    assert _snapshot(project_dir) == before
    assert project.video_manager.videos == ["video1.avi", "video2.avi"]


def test_writable_open_is_unchanged(project_dir: Path) -> None:
    """A project opened without read_only still saves."""
    project = Project(project_dir, enable_session_tracker=False)

    project.settings_manager.save_behavior("rearing", {})

    assert not project.read_only
    assert "rearing" in json.loads((project_dir / "jabs" / "project.json").read_text())["behavior"]


def _set_label_format(project_dir: Path, value: int) -> None:
    """Record a label format in project.json."""
    project_file = project_dir / "jabs" / "project.json"
    content = json.loads(project_file.read_text())
    content[LABEL_FORMAT_KEY] = value
    project_file.write_text(json.dumps(content))


def test_read_only_open_refuses_labels_it_cannot_read(project_dir: Path) -> None:
    """A project in a label format newer than this release is refused, not opened as unlabeled."""
    _set_label_format(project_dir, 3)

    with pytest.raises(UnsupportedLabelFormatError, match="format 3"):
        Project(project_dir, read_only=True)


def test_read_only_open_reports_an_interrupted_migration_without_recovering_it(
    format_1_project_dir: Path,
) -> None:
    """New labels already moved into jabs/labels/ are reported and left as they are."""
    (format_1_project_dir / "jabs" / "labels").mkdir()
    before = _snapshot(format_1_project_dir)

    with pytest.raises(UnsupportedLabelFormatError, match="interrupted"):
        Project(format_1_project_dir, read_only=True)

    assert _snapshot(format_1_project_dir) == before


def test_read_only_open_warns_of_a_staged_migration_and_keeps_it(
    format_1_project_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A migration that stopped while staging is still format 1: it opens, with a warning."""
    (format_1_project_dir / "jabs" / "labels.staging").mkdir()
    before = _snapshot(format_1_project_dir)

    with caplog.at_level(logging.WARNING):
        project = Project(format_1_project_dir, read_only=True)

    assert project.label_format_status.readable
    assert "labels.staging" in caplog.text
    assert project.counts(BEHAVIOR)["video1.avi"]
    assert _snapshot(format_1_project_dir) == before


def test_read_only_open_uses_the_projects_pose_conversion(
    project_dir: Path, user_cache: Path
) -> None:
    """A conversion already in the project's cache is opened, not made again elsewhere."""
    writable = Project(project_dir, enable_session_tracker=False)
    writable.load_pose_est(writable.video_manager.video_path("video2.avi")).close()
    del writable
    before = _snapshot(project_dir)

    project = Project(project_dir, read_only=True)
    with project.load_pose_est(project.video_manager.video_path("video2.avi")) as pose:
        assert pose.num_frames > 0

    assert _snapshot(project_dir) == before
    assert not (user_cache / "converted").exists()


def test_writable_open_discards_an_interrupted_migrations_staging(
    format_1_project_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A writable open recovers a migration that stopped while staging: it is discarded."""
    (format_1_project_dir / "jabs" / "labels.staging").mkdir()

    with caplog.at_level(logging.WARNING):
        project = Project(format_1_project_dir, enable_session_tracker=False)

    assert not (format_1_project_dir / "jabs" / "labels.staging").exists()
    assert project.label_format == 1
    assert "staged labels" in caplog.text


def test_writable_open_finishes_a_migration_with_its_labels_in_place(
    format_1_project_dir: Path,
) -> None:
    """A writable open finishes a migration that stopped after moving the new labels in."""
    (format_1_project_dir / "jabs" / "labels").mkdir()

    project = Project(format_1_project_dir, enable_session_tracker=False)

    assert project.label_format == 2
    assert (format_1_project_dir / "jabs" / "annotations").is_file()


@pytest.mark.parametrize(
    ("state", "read_only"),
    [("format-3", True), ("format-3", False), ("labels-in-place", True)],
    ids=["format-3-read-only", "format-3-writable", "labels-in-place-read-only"],
)
def test_any_open_refuses_labels_it_cannot_read_and_writes_nothing(
    format_1_project_dir: Path, read_only: bool, state: str
) -> None:
    """An open that can't read the labels does not go on with the format 1 labels, and writes nothing.

    A read-only open never recovers an interrupted migration, so it refuses one too.
    """
    if state == "format-3":
        _set_label_format(format_1_project_dir, 3)
    else:
        (format_1_project_dir / "jabs" / "labels").mkdir()
    shutil.rmtree(format_1_project_dir / "jabs" / "session")
    before = _snapshot(format_1_project_dir)

    with pytest.raises(UnsupportedLabelFormatError):
        Project(format_1_project_dir, enable_session_tracker=True, read_only=read_only)

    assert _snapshot(format_1_project_dir) == before
