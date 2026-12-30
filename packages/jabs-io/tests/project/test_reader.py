"""Tests for jabs.io.project.ProjectReader."""

import json
from pathlib import Path

import pytest

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.core.enums import CacheFormat, ClassifierMode
from jabs.io.project import (
    InterruptedMigration,
    ProjectReader,
    UnsupportedLabelFormatError,
    pose_attribute_cache,
)

LABELS = {"file": "a.avi", "num_frames": 100, "labels": {"0": {"grooming": []}}}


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


def _write_json(path: Path, content: object) -> None:
    """Write ``content`` as JSON, creating the parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def _cache_entry(pose: Path) -> dict:
    """Return a pose attribute cache entry that matches ``pose`` as it is now."""
    return {
        "token": pose_attribute_cache.pose_token(pose),
        "pose_file": pose.name,
        "hdf5_frame_count": 100,
        "identity_count": 2,
        "static_objects": [],
        "lixit_keypoints": 0,
        "has_cm_per_pixel": True,
        "capabilities": [],
    }


def _write_parquet_cache(identity_dir: Path, identity: int) -> None:
    """Write the metadata of a Parquet feature cache for one identity."""
    _write_json(
        identity_dir / "metadata.json",
        {
            "identity": identity,
            "feature_version": 21,
            "pose_hash": "abc",
            "num_frames": 100,
            "distance_scale_factor": None,
            "cached_window_sizes": [],
        },
    )


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """A project with videos a to c, labels for a, two classifiers, and caches.

    ``a.avi`` has a unified pose file with a current pose attribute cache entry, a
    prediction file and a feature cache. ``b.avi`` has a legacy pose file whose cache
    entry is stale. ``c.avi`` has no pose file.
    """
    root = tmp_path / "project"
    root.mkdir()
    for video in ("a.avi", "b.avi", "c.avi"):
        (root / video).write_bytes(b"video")
    (root / "a_pose.h5").write_bytes(b"pose a")
    (root / "b_pose_est_v3.h5").write_bytes(b"pose b")

    jabs = root / "jabs"
    _write_json(
        jabs / "project.json",
        {
            "behavior": {"grooming": {}, "rearing": {}, "walking": {}},
            "settings": {"cache_format": "parquet"},
        },
    )
    _write_json(jabs / "annotations" / "a.json", LABELS)
    _write_json(jabs / "annotations" / "orphan.json", LABELS)
    (jabs / "classifiers").mkdir()
    (jabs / "classifiers" / "grooming.h5").write_bytes(b"classifier")
    (jabs / "classifiers" / "rearing.pickle").write_bytes(b"old classifier")
    (jabs / "predictions").mkdir()
    (jabs / "predictions" / "a.h5").write_bytes(b"predictions")
    _write_parquet_cache(jabs / "features" / "a" / "1", identity=1)
    _write_parquet_cache(jabs / "features" / "a" / "0", identity=0)

    b_entry = _cache_entry(root / "b_pose_est_v3.h5")
    b_entry["token"] = "0:0"
    pose_attribute_cache.save(
        jabs / "cache" / "pose_attribute_cache.json",
        {"a.avi": _cache_entry(root / "a_pose.h5"), "b.avi": b_entry},
    )
    return root


def test_reader_lists_the_project(project_dir: Path) -> None:
    """Every listing reports what the project folder holds."""
    reader = ProjectReader(project_dir)
    jabs = project_dir / "jabs"

    assert reader.settings.behavior_names == ["grooming", "rearing", "walking"]
    assert reader.settings.cache_format is CacheFormat.PARQUET
    assert reader.videos() == ["a.avi", "b.avi", "c.avi"]
    assert reader.pose_files() == {
        "a.avi": project_dir / "a_pose.h5",
        "b.avi": project_dir / "b_pose_est_v3.h5",
        "c.avi": None,
    }
    assert reader.labeled_videos() == ["a.avi"]
    labels = reader.load_labels("a.avi")
    assert labels is not None
    assert (labels.video, labels.num_frames, labels.behaviors()) == ("a.avi", 100, [])
    assert reader.load_labels("b.avi") is None
    assert reader.classifier_files() == {
        "grooming": jabs / "classifiers" / "grooming.h5",
        "rearing": jabs / "classifiers" / "rearing.pickle",
    }
    assert reader.prediction_files() == {"a.avi": jabs / "predictions" / "a.h5"}
    assert [cache.identity for cache in reader.feature_caches("a.avi")] == [0, 1]
    assert reader.feature_caches("b.avi") == ()


def test_pose_attributes_come_only_from_current_cache_entries(project_dir: Path) -> None:
    """A stale cache entry is left out rather than refreshed by opening the pose file."""
    attributes = ProjectReader(project_dir).pose_attributes()

    assert set(attributes) == {"a.avi"}
    assert attributes["a.avi"].frame_count == 100
    assert attributes["a.avi"].identity_count == 2


def test_reading_changes_nothing(project_dir: Path) -> None:
    """Calling every method leaves the folder's contents and modification times as they were."""
    before = _snapshot(project_dir)

    reader = ProjectReader(project_dir)
    reader.videos()
    reader.pose_files()
    reader.pose_attributes()
    reader.label_format_status()
    reader.labeled_videos()
    for video in reader.videos():
        reader.load_labels(video)
        reader.feature_caches(video)
    reader.classifier_files()
    reader.prediction_files()

    assert _snapshot(project_dir) == before


def test_reader_of_a_never_opened_folder(tmp_path: Path) -> None:
    """A folder of videos with no jabs directory reads as defaults, and stays that way."""
    (tmp_path / "a.avi").write_bytes(b"video")
    (tmp_path / "a_pose.h5").write_bytes(b"pose")
    before = _snapshot(tmp_path)

    reader = ProjectReader(tmp_path)

    assert reader.settings.behavior_names == []
    assert reader.videos() == ["a.avi"]
    assert reader.labeled_videos() == []
    assert reader.pose_attributes() == {}
    assert reader.classifier_files() == {}
    assert reader.prediction_files() == {}
    assert _snapshot(tmp_path) == before


def test_reader_with_separate_video_and_pose_directories(tmp_path: Path) -> None:
    """Videos and pose files are found in the directories given."""
    videos = tmp_path / "videos"
    poses = tmp_path / "poses"
    videos.mkdir()
    poses.mkdir()
    (videos / "a.avi").write_bytes(b"video")
    (poses / "a_pose.h5").write_bytes(b"pose")

    project = tmp_path / "project"
    project.mkdir()

    reader = ProjectReader(project, video_dir=videos, pose_dir=poses)

    assert reader.pose_files() == {"a.avi": poses / "a_pose.h5"}


def test_reader_requires_a_directory(tmp_path: Path) -> None:
    """A path that is not a directory is refused."""
    with pytest.raises(NotADirectoryError):
        ProjectReader(tmp_path / "missing")


def test_multiclass_classifier_is_every_behaviors_classifier(project_dir: Path) -> None:
    """In multi-class mode every behavior maps to the project's one classifier."""
    _write_json(
        project_dir / "jabs" / "project.json",
        {
            "behavior": {"grooming": {}, "rearing": {}},
            "settings": {"classifier_mode": ClassifierMode.MULTICLASS.value},
        },
    )
    classifier = project_dir / "jabs" / "classifiers" / "_multiclass.h5"
    classifier.write_bytes(b"classifier")

    reader = ProjectReader(project_dir)

    assert reader.classifier_file() == classifier
    assert reader.classifier_files() == {"grooming": classifier, "rearing": classifier}


def test_classifier_file_requires_behavior_in_binary_mode(project_dir: Path) -> None:
    """A binary project needs a behavior to name its classifier."""
    with pytest.raises(ValueError, match="behavior is required"):
        ProjectReader(project_dir).classifier_file()


def test_format_3_labels_are_refused_not_reported_missing(project_dir: Path) -> None:
    """Labels in a format this release cannot read raise instead of reading as none."""
    _write_json(project_dir / "jabs" / "project.json", {LABEL_FORMAT_KEY: 3})
    reader = ProjectReader(project_dir)

    assert reader.label_format_status().label_format == 3
    with pytest.raises(UnsupportedLabelFormatError, match="format 3"):
        reader.labeled_videos()
    with pytest.raises(UnsupportedLabelFormatError):
        reader.load_labels("a.avi")


def test_interrupted_migration_is_reported_and_left_alone(project_dir: Path) -> None:
    """Labels moved into jabs/labels/ by an unfinished migration are reported, not recovered."""
    labels_dir = project_dir / "jabs" / "labels"
    labels_dir.mkdir()
    before = _snapshot(project_dir)

    reader = ProjectReader(project_dir)
    status = reader.label_format_status()

    assert status.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE
    with pytest.raises(UnsupportedLabelFormatError, match="interrupted"):
        reader.labeled_videos()
    assert _snapshot(project_dir) == before


def test_staged_migration_still_reads_format_1(project_dir: Path) -> None:
    """A migration that stopped before moving its labels in leaves format 1 readable."""
    (project_dir / "jabs" / "labels.staging").mkdir()

    reader = ProjectReader(project_dir)

    assert reader.label_format_status().interrupted_migration is InterruptedMigration.STAGED
    assert reader.labeled_videos() == ["a.avi"]
    assert (project_dir / "jabs" / "labels.staging").is_dir()


def test_classifier_files_skips_names_that_cannot_be_file_names(project_dir: Path) -> None:
    """A behavior with no file-safe name, or one too long, has no classifier to list."""
    _write_json(
        project_dir / "jabs" / "project.json",
        {"behavior": {"grooming": {}, "!!!": {}, "x" * 300: {}}},
    )

    assert ProjectReader(project_dir).classifier_files() == {
        "grooming": project_dir / "jabs" / "classifiers" / "grooming.h5"
    }
