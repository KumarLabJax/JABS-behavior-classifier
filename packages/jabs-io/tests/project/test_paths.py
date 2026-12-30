"""Tests for jabs.io.project.ProjectPaths."""

import os
import shutil
from pathlib import Path

import pytest

from jabs.core.enums import ClassifierMode
from jabs.io.project import ProjectPaths, saved_classifier_files


@pytest.fixture
def base_path(tmp_path):
    """Fixture to provide a temporary base path."""
    return tmp_path / "test_project"


def test_project_paths_initialization(base_path):
    """Test that ProjectPaths initializes paths correctly."""
    project_paths = ProjectPaths(base_path)

    assert project_paths.project_dir == base_path
    assert project_paths.video_dir == base_path
    assert project_paths.pose_dir == base_path
    assert project_paths.jabs_dir == base_path / "jabs"
    assert project_paths.annotations_dir == base_path / "jabs" / "annotations"
    assert project_paths.feature_dir == base_path / "jabs" / "features"
    assert project_paths.prediction_dir == base_path / "jabs" / "predictions"
    assert project_paths.classifier_dir == base_path / "jabs" / "classifiers"
    assert project_paths.archive_dir == base_path / "jabs" / "archive"
    assert project_paths.project_file == base_path / "jabs" / "project.json"
    assert project_paths.cache_dir == base_path / "jabs" / "cache"


def test_create_directories(base_path):
    """Test that create_directories creates all necessary directories."""
    project_paths = ProjectPaths(base_path)
    project_paths.create_directories(validate=False)

    assert project_paths.jabs_dir.exists()
    assert project_paths.annotations_dir.exists()
    assert project_paths.feature_dir.exists()
    assert project_paths.prediction_dir.exists()
    assert project_paths.classifier_dir.exists()
    assert project_paths.archive_dir.exists()
    assert project_paths.cache_dir.exists()


def test_create_directories_validation_rejects_empty_directory(tmp_path):
    """Test that validation rejects a directory with no videos or poses."""
    project_dir = tmp_path / "empty_project"
    project_dir.mkdir()

    project_paths = ProjectPaths(project_dir)

    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        project_paths.create_directories(validate=True)


def test_create_directories_validation_rejects_videos_only(tmp_path):
    """Test that validation rejects a directory with only videos (no poses)."""
    project_dir = tmp_path / "videos_only"
    project_dir.mkdir()

    # Create dummy video files
    (project_dir / "video1.mp4").touch()
    (project_dir / "video2.avi").touch()

    project_paths = ProjectPaths(project_dir)

    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        project_paths.create_directories(validate=True)


def test_create_directories_validation_rejects_poses_only(tmp_path):
    """Test that validation rejects a directory with only poses (no videos)."""
    project_dir = tmp_path / "poses_only"
    project_dir.mkdir()

    # Create dummy pose files
    (project_dir / "video1_pose_est_v8.h5").touch()
    (project_dir / "video2_pose_est_v8.h5").touch()

    project_paths = ProjectPaths(project_dir)

    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        project_paths.create_directories(validate=True)


def test_create_directories_validation_accepts_split_video_and_pose_dirs(tmp_path):
    """Validation should honor custom video_dir and pose_dir."""
    project_dir = tmp_path / "project_root"
    video_dir = tmp_path / "videos"
    pose_dir = tmp_path / "poses"
    project_dir.mkdir()
    video_dir.mkdir()
    pose_dir.mkdir()

    (video_dir / "video1.mp4").touch()
    (pose_dir / "video1_pose_est_v8.h5").touch()

    project_paths = ProjectPaths(project_dir, video_dir=video_dir, pose_dir=pose_dir)
    project_paths.create_directories(validate=True)

    assert project_paths.jabs_dir.exists()
    assert project_paths.annotations_dir.exists()


def test_create_directories_validation_skipped_if_jabs_dir_exists(tmp_path):
    """Test that validation is skipped if jabs directory already exists."""
    project_dir = tmp_path / "existing_project"
    project_dir.mkdir()

    project_paths = ProjectPaths(project_dir)

    # Create jabs directory first (no validation needed)
    project_paths.create_directories(validate=False)

    # Now try again with validation=True but no videos/poses
    # Should succeed because jabs dir already exists
    project_paths.create_directories(validate=True)

    assert project_paths.jabs_dir.exists()


def test_create_directories_ignores_dotfile_videos_and_poses(tmp_path):
    """AppleDouble '._*' sidecars must not make a directory look like a JABS project.

    macOS creates a ``._<name>`` sidecar for every file on non-APFS/HFS+ volumes
    (e.g. exFAT external drives). Those match ``pathlib`` globs but are not real
    videos or valid pose HDF5 files, so a directory containing only sidecars is
    not a valid project.
    """
    (tmp_path / "._vid.mp4").touch()
    (tmp_path / "._vid_pose_est_v8.h5").touch()

    paths = ProjectPaths(base_path=tmp_path)
    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        paths.create_directories(validate=True)


def test_create_directories_validates_real_project(tmp_path):
    """A directory with a real video and pose file passes validation even alongside sidecars."""
    (tmp_path / "vid.mp4").touch()
    data_dir = Path(__file__).parent.parent / "data" / "legacy-pose"
    shutil.copy(data_dir / "v8-with-centers.h5", tmp_path / "vid_pose_est_v8.h5")
    # AppleDouble sidecars sitting next to the real files must not interfere.
    (tmp_path / "._vid.mp4").touch()
    (tmp_path / "._vid_pose_est_v8.h5").touch()

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=True)  # should not raise

    assert paths.jabs_dir.is_dir()


def test_validate_passes_an_existing_project(tmp_path):
    """A directory with a jabs directory passes without its videos being checked."""
    (tmp_path / "jabs").mkdir()

    ProjectPaths(tmp_path).validate()


def test_validate_creates_nothing(tmp_path):
    """Validating a directory that is not a project raises and creates nothing."""
    with pytest.raises(ValueError, match="does not appear to be a valid JABS project"):
        ProjectPaths(tmp_path).validate()

    assert list(tmp_path.iterdir()) == []


def test_create_directories_does_not_create_label_format_2_directories(base_path):
    """Only a migration creates jabs/labels and jabs/labels.staging."""
    paths = ProjectPaths(base_path)
    paths.create_directories(validate=False)

    assert paths.labels_dir == base_path / "jabs" / "labels"
    assert paths.labels_staging_dir == base_path / "jabs" / "labels.staging"
    assert not paths.labels_dir.exists()
    assert not paths.labels_staging_dir.exists()


@pytest.mark.parametrize(
    ("behavior", "mode", "name"),
    [
        ("grooming", ClassifierMode.BINARY, "grooming.h5"),
        ("Left Turn", ClassifierMode.BINARY, "Left_Turn.h5"),
        ("grooming", ClassifierMode.MULTICLASS, "_multiclass.h5"),
        (None, ClassifierMode.MULTICLASS, "_multiclass.h5"),
    ],
    ids=["binary", "binary-safe-name", "multiclass", "multiclass-no-behavior"],
)
def test_classifier_file(base_path, behavior, mode, name):
    """A classifier is named after its behavior, or is the multi-class project's one file."""
    assert ProjectPaths(base_path).classifier_file(behavior, mode) == (
        base_path / "jabs" / "classifiers" / name
    )


def test_classifier_file_requires_behavior_in_binary_mode(base_path):
    """A binary classifier cannot be named without its behavior."""
    with pytest.raises(ValueError, match="behavior is required"):
        ProjectPaths(base_path).classifier_file(None, ClassifierMode.BINARY)


@pytest.mark.parametrize(
    ("video", "name"),
    [("a.avi", "a.h5"), ("a.b.mp4", "a.b.h5"), ("dir/a.avi", "a.h5")],
    ids=["simple", "dotted", "with-directory"],
)
def test_prediction_file(base_path, video, name):
    """A video's predictions are named after the video, in the predictions directory."""
    assert ProjectPaths(base_path).prediction_file(video) == (
        base_path / "jabs" / "predictions" / name
    )


def test_saved_classifier_files_newest_first(tmp_path):
    """Both the classifier and an older pickle of it are returned, newest first."""
    current = tmp_path / "grooming.h5"
    pickle = tmp_path / "grooming.pickle"
    current.write_bytes(b"new")
    pickle.write_bytes(b"old")
    os.utime(pickle, ns=(0, current.stat().st_mtime_ns + 1_000_000_000))

    assert saved_classifier_files(current) == [pickle, current]


def test_saved_classifier_files_none_saved(tmp_path):
    """A classifier that was never saved has no files."""
    assert saved_classifier_files(tmp_path / "grooming.h5") == []


def test_saved_classifier_files_leaves_out_files_it_cannot_examine(tmp_path):
    """A name too long for the file system reads as no saved classifier, not an error."""
    assert saved_classifier_files(tmp_path / f"{'x' * 300}.h5") == []


def test_saved_classifier_files_leaves_out_a_file_removed_while_listing(tmp_path, monkeypatch):
    """A file removed between being found and being examined is left out."""
    current = tmp_path / "grooming.h5"
    current.write_bytes(b"new")
    (tmp_path / "grooming.pickle").write_bytes(b"old")
    real_stat = Path.stat

    def stat(path, *args, **kwargs):
        if path.suffix == ".pickle":
            raise FileNotFoundError(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)

    assert saved_classifier_files(current) == [current]
