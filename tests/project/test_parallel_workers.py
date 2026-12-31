"""Tests for parallel_workers — scan_video_metadata and the feature-load workers."""

import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import CacheFormat
from jabs.io.annotations import LocalAnnotationStore, write_document
from jabs.io.pose_estimation.conversion_cache import open_unified
from jabs.project.parallel_workers import (
    BinaryFeatureResult,
    MulticlassFeatureResult,
    VideoScanJobSpec,
    VideoScanResult,
    _load_label_document,
    _warn_on_frame_count_mismatch,
    collect_binary_labeled_features,
    collect_multiclass_labeled_features,
    scan_video_metadata,
)
from jabs.project.track_labels import TrackLabels
from jabs.project.video_labels import VideoLabels


class _MockPose:
    """Simple pose-estimation test double."""

    def __init__(self, mask: np.ndarray):
        self._mask = mask
        self.identities = [0]
        self.num_frames = int(mask.shape[0])

    def identity_mask(self, identity: int) -> np.ndarray:
        assert identity == 0
        return self._mask


def test_collect_labeled_features_multiclass_filters_and_aligns(
    monkeypatch, tmp_path: Path
) -> None:
    """Multiclass worker keeps only explicitly behavior-labeled, in-mask frames."""
    labels = VideoLabels("video.avi", 6)
    labels.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR).label_behavior(1, 2)
    labels.get_track_labels("0", "Walk").label_behavior(3, 3)
    labels.get_track_labels("0", "Run").label_behavior(4, 4)

    pose = _MockPose(mask=np.array([1, 1, 1, 1, 0, 1], dtype=np.uint8))

    class _FakeIdentityFeatures:
        def __init__(self, *args, **kwargs):
            pass

        def get_per_frame_flat(self, labels_arr: np.ndarray) -> dict[str, np.ndarray]:
            included = labels_arr != TrackLabels.Label.NONE
            return {"per_feature": np.arange(included.sum(), dtype=np.float32)}

        def get_window_features(
            self,
            window_size: int,
            labels_arr: np.ndarray,
        ) -> dict[str, np.ndarray]:
            included = labels_arr != TrackLabels.Label.NONE
            return {"window_feature": np.arange(included.sum(), dtype=np.float32)}

        @staticmethod
        def merge_window_features(window_features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return window_features

    monkeypatch.setattr("jabs.project.parallel_workers.open_pose_file", lambda *_: pose)
    monkeypatch.setattr(
        "jabs.project.parallel_workers.get_fps_and_nframes", lambda *_: (30, pose.num_frames)
    )
    monkeypatch.setattr(
        "jabs.project.parallel_workers._load_label_document", lambda *_: labels.document
    )
    monkeypatch.setattr("jabs.project.parallel_workers.fe.IdentityFeatures", _FakeIdentityFeatures)

    result = collect_multiclass_labeled_features(
        {
            "video": "video.avi",
            "video_path": tmp_path / "video.avi",
            "pose_path": tmp_path / "video_pose_est_v6.h5",
            "annotations_path": tmp_path / "video.json",
            "feature_dir": tmp_path / "features",
            "cache_dir": tmp_path / "cache",
            "behavior_settings": {"window_size": 3},
            "behavior_names": ["Walk", "Run"],
            "cache_format": CacheFormat.HDF5.value,
            "label_filter": {},
            "exclusive": False,
        }
    )

    assert len(result["per_frame"]) == 1
    assert len(result["window"]) == 1
    assert result["per_frame"][0].shape[0] == 3
    assert result["window"][0].shape[0] == 3
    assert result["group_keys"] == [("video.avi", 0)]

    labels_by_behavior = result["labels_by_behavior"][0]
    assert np.array_equal(
        labels_by_behavior[MULTICLASS_NONE_BEHAVIOR],
        np.array(
            [
                TrackLabels.Label.BEHAVIOR,
                TrackLabels.Label.BEHAVIOR,
                TrackLabels.Label.NONE,
            ],
            dtype=np.int8,
        ),
    )
    assert np.array_equal(
        labels_by_behavior["Walk"],
        np.array(
            [
                TrackLabels.Label.NONE,
                TrackLabels.Label.NONE,
                TrackLabels.Label.BEHAVIOR,
            ],
            dtype=np.int8,
        ),
    )
    # Frame 4 had a Run label but identity mask was false there, so it is excluded.
    assert np.array_equal(
        labels_by_behavior["Run"],
        np.array(
            [
                TrackLabels.Label.NONE,
                TrackLabels.Label.NONE,
                TrackLabels.Label.NONE,
            ],
            dtype=np.int8,
        ),
    )


@pytest.mark.parametrize("cache_format", list(CacheFormat))
@pytest.mark.parametrize(
    "collect",
    [collect_binary_labeled_features, collect_multiclass_labeled_features],
    ids=["binary", "multiclass"],
)
def test_collected_features_do_not_depend_on_the_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    collect: Callable[..., BinaryFeatureResult | MulticlassFeatureResult],
    cache_format: CacheFormat,
) -> None:
    """Features computed on a first run and read back on the next give the same tables.

    The column order matters as much as the values: it changes what some classifiers
    learn from the same data and seed.
    """
    pose_path = Path(__file__).parents[1] / "data" / "sample_pose_est_v5.h5"
    n_frames = 1800
    labels = VideoLabels("sample.avi", n_frames)
    labels.get_track_labels("0", "Walk").label_behavior(100, 120)
    monkeypatch.setattr(
        "jabs.project.parallel_workers.get_fps_and_nframes", lambda *_: (30, n_frames)
    )
    monkeypatch.setattr(
        "jabs.project.parallel_workers._load_label_document", lambda *_: labels.document
    )
    job = {
        "video": "sample.avi",
        "video_path": tmp_path / "sample.avi",
        "pose_path": pose_path,
        "annotations_path": tmp_path / "sample.json",
        "feature_dir": tmp_path / "features",
        "cache_dir": tmp_path / "cache",
        "behavior_settings": {"window_size": 5},
        "behavior_name": "Walk",
        "behavior_names": ["Walk"],
        "cache_format": cache_format.value,
        "label_filter": {},
        "exclusive": False,
    }

    computed = collect(job)
    cached = collect(job)

    for table in ("per_frame", "window"):
        assert len(computed[table]) == 1
        pd.testing.assert_frame_equal(computed[table][0], cached[table][0])


def test_collect_labeled_features_multiclass_requires_behavior_names(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Multiclass worker validates required behavior_names input."""
    labels = VideoLabels("video.avi", 2)
    labels.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR).label_behavior(0, 0)
    pose = _MockPose(mask=np.array([1, 1], dtype=np.uint8))
    monkeypatch.setattr("jabs.project.parallel_workers.open_pose_file", lambda *_: pose)
    monkeypatch.setattr(
        "jabs.project.parallel_workers.get_fps_and_nframes", lambda *_: (30, pose.num_frames)
    )
    monkeypatch.setattr(
        "jabs.project.parallel_workers._load_label_document", lambda *_: labels.document
    )

    with pytest.raises(ValueError, match="behavior_names is required"):
        collect_multiclass_labeled_features(
            {
                "video": "video.avi",
                "video_path": tmp_path / "video.avi",
                "pose_path": tmp_path / "video_pose_est_v6.h5",
                "annotations_path": tmp_path / "video.json",
                "feature_dir": tmp_path / "features",
                "cache_dir": tmp_path / "cache",
                "behavior_settings": {"window_size": 3},
                "behavior_names": None,
                "cache_format": CacheFormat.HDF5.value,
                "label_filter": {},
                "exclusive": False,
            }
        )


# ---------------------------------------------------------------------------
# scan_video_metadata — integration test with real pose files
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent.parent / "data"
LEGACY_CORPUS = (
    Path(__file__).parents[2] / "packages" / "jabs-io" / "tests" / "data" / "legacy-pose"
)


@pytest.mark.parametrize(
    (
        "pose_filename",
        "hdf5_frame_count",
        "identity_count",
        "static_objects",
        "has_cm_per_pixel",
    ),
    [
        ("sample_pose_est_v3.h5", 1800, 5, [], False),
        ("sample_pose_est_v6.h5", 3600, 4, ["corners"], True),
    ],
    ids=["v3", "v6"],
)
def test_scan_video_metadata_reports_pose_file_contents(
    tmp_path: Path,
    pose_filename: str,
    hdf5_frame_count: int,
    identity_count: int,
    static_objects: list[str],
    has_cm_per_pixel: bool,
) -> None:
    """scan_video_metadata reports the values stored in a real pose file.

    Args:
        tmp_path: Temporary project directory.
        pose_filename: Sample pose file to scan.
        hdf5_frame_count: Expected frame count of the pose file.
        identity_count: Expected number of identities in the pose file.
        static_objects: Expected static object names in the pose file.
        has_cm_per_pixel: Whether the pose file carries a cm_per_pixel scale.
    """
    video_name = "test_video.mp4"
    video_path = tmp_path / video_name
    video_path.touch()
    pose_path = tmp_path / pose_filename
    shutil.copy(DATA_DIR / pose_filename, pose_path)

    job = VideoScanJobSpec(
        video=video_name,
        video_path=video_path,
        pose_path=pose_path,
        scan_frame_counts=False,
    )

    result = scan_video_metadata(job)

    assert result["video"] == video_name
    assert result["hdf5_frame_count"] == hdf5_frame_count
    assert result["video_frame_count"] is None  # scan_frame_counts=False
    assert result["identity_count"] == identity_count
    assert result["static_objects"] == static_objects
    assert result["lixit_keypoints"] == 0
    assert result["has_cm_per_pixel"] is has_cm_per_pixel
    assert result["error"] is None


def test_scan_video_metadata_reports_an_unscannable_pose_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pose file the scan cannot read gives an ``error`` result instead of raising.

    Args:
        tmp_path: Temporary project directory.
        monkeypatch: Sets strict conversion, which refuses the file.
    """
    monkeypatch.setenv("JABS_STRICT_POSE_CONVERSION", "1")  # lenient opens it
    video_path = tmp_path / "vid.mp4"
    video_path.touch()
    pose_path = tmp_path / "vid_pose_est_v8.h5"
    shutil.copy(LEGACY_CORPUS / "v8-unknown-dataset.h5", pose_path)

    job = VideoScanJobSpec(
        video="vid.mp4",
        video_path=video_path,
        pose_path=pose_path,
        scan_frame_counts=True,
    )
    result = scan_video_metadata(job)

    assert result["error"]
    assert result["video"] == "vid.mp4"
    assert result["identity_count"] == 0
    assert result["static_objects"] == []
    assert result["capabilities"] == []
    assert result["video_frame_count"] is None


def _v5_pose_with_lixit(tmp_path: Path, lixit: np.ndarray) -> Path:
    """Copy the v5 sample pose file and give it a ``lixit`` static object.

    Args:
        tmp_path: Directory to write the copy into.
        lixit: Array to store as the ``static_objects/lixit`` dataset.

    Returns:
        Path to the copied pose file.
    """
    pose_path = tmp_path / "vid_pose_est_v5.h5"
    shutil.copy(DATA_DIR / "sample_pose_est_v5.h5", pose_path)
    with h5py.File(pose_path, "r+") as pose_h5:
        pose_h5.create_dataset("static_objects/lixit", data=lixit)
    return pose_path


@pytest.mark.parametrize(
    ("lixit", "has_lixit", "lixit_keypoints"),
    [
        (np.zeros((2, 3, 2), dtype=np.uint16), True, 3),
        (np.zeros((2, 2), dtype=np.uint16), True, 1),
        (np.zeros((0, 3, 2), dtype=np.uint16), False, 0),
        (np.zeros((0, 2), dtype=np.uint16), False, 0),
    ],
    ids=["three-keypoint", "one-keypoint", "empty-three-keypoint", "empty-one-keypoint"],
)
def test_scan_video_metadata_lixit_matches_the_pose_reader(
    tmp_path: Path,
    lixit: np.ndarray,
    has_lixit: bool,
    lixit_keypoints: int,
) -> None:
    """An empty lixit dataset is reported the way the pose reader treats it: absent.

    A project whose scan reported a lixit the pose reader drops would offer the
    lixit landmark features in the GUI while LandmarkFeatureGroup never enables
    them, so the two have to agree.

    Args:
        tmp_path: Temporary project directory.
        lixit: Lixit dataset to store in the pose file.
        has_lixit: Whether "lixit" should be reported as a static object.
        lixit_keypoints: Lixit keypoint count the scan should report.
    """
    video_path = tmp_path / "vid.mp4"
    video_path.touch()
    pose_path = _v5_pose_with_lixit(tmp_path, lixit)

    job = VideoScanJobSpec(
        video="vid.mp4",
        video_path=video_path,
        pose_path=pose_path,
        scan_frame_counts=False,
    )
    result = scan_video_metadata(job)

    assert ("lixit" in result["static_objects"]) is has_lixit
    assert "corners" in result["static_objects"]  # the sample file's own static object
    assert result["lixit_keypoints"] == lixit_keypoints

    # the pose reader is the authority the scan has to agree with
    with open_unified(pose_path, tmp_path / "cache") as pose_est:
        assert ("lixit" in pose_est.static_objects) is has_lixit
        assert pose_est.num_lixit_keypoints == lixit_keypoints


# ---------------------------------------------------------------------------
# VideoManager with pre-loaded scan_results — no I/O for metadata/frame check
# ---------------------------------------------------------------------------


def test_video_manager_with_scan_results_no_pose_open(tmp_path):
    """VideoManager._load_video_metadata uses scan_results without opening pose files."""
    from jabs.project.project_paths import ProjectPaths
    from jabs.project.settings_manager import SettingsManager
    from jabs.project.video_manager import VideoManager

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=False)

    data_dir = Path(__file__).parent.parent / "data"
    (tmp_path / "video1.avi").touch()
    shutil.copy(data_dir / "sample_pose_est_v3.h5", tmp_path / "video1_pose_est_v3.h5")

    sm = SettingsManager(paths)

    scan_results: dict[str, VideoScanResult] = {
        "video1.avi": VideoScanResult(
            video="video1.avi",
            hdf5_frame_count=100,
            video_frame_count=None,
            identity_count=2,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=False,
            capabilities=[],
            error=None,
        )
    }

    with patch("jabs.project.video_manager.open_pose_file") as mock_open:
        vm = VideoManager(
            paths,
            sm,
            enable_video_check=False,
            scan_results=scan_results,
            annotation_store=LocalAnnotationStore(paths.annotations_dir),
        )

    mock_open.assert_not_called()
    assert vm.get_video_identity_count("video1.avi") == 2
    assert vm.total_project_identities == 2


def test_video_manager_with_scan_results_frame_count_validation(tmp_path):
    """VideoManager._validate_video_frame_counts uses scan_results frame counts."""
    from jabs.project.project_paths import ProjectPaths
    from jabs.project.settings_manager import SettingsManager
    from jabs.project.video_manager import VideoManager

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=False)

    data_dir = Path(__file__).parent.parent / "data"
    (tmp_path / "video1.avi").touch()
    shutil.copy(data_dir / "sample_pose_est_v3.h5", tmp_path / "video1_pose_est_v3.h5")

    sm = SettingsManager(paths)
    scan_results: dict[str, VideoScanResult] = {
        "video1.avi": VideoScanResult(
            video="video1.avi",
            hdf5_frame_count=100,
            video_frame_count=100,
            identity_count=1,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=True,
            capabilities=[],
            error=None,
        )
    }

    vm = VideoManager(
        paths,
        sm,
        enable_video_check=True,
        scan_results=scan_results,
        annotation_store=LocalAnnotationStore(paths.annotations_dir),
    )
    assert vm.videos == ["video1.avi"]


def test_video_manager_scan_results_frame_mismatch_raises(tmp_path):
    """Frame count mismatch in scan_results triggers ValueError."""
    from jabs.project.project_paths import ProjectPaths
    from jabs.project.settings_manager import SettingsManager
    from jabs.project.video_manager import VideoManager

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=False)

    data_dir = Path(__file__).parent.parent / "data"
    (tmp_path / "video1.avi").touch()
    shutil.copy(data_dir / "sample_pose_est_v3.h5", tmp_path / "video1_pose_est_v3.h5")

    sm = SettingsManager(paths)
    scan_results: dict[str, VideoScanResult] = {
        "video1.avi": VideoScanResult(
            video="video1.avi",
            hdf5_frame_count=100,
            video_frame_count=99,  # mismatch
            identity_count=1,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=True,
            capabilities=[],
            error=None,
        )
    }

    with pytest.raises(ValueError, match="frame counts differ"):
        VideoManager(
            paths,
            sm,
            enable_video_check=True,
            scan_results=scan_results,
            annotation_store=LocalAnnotationStore(paths.annotations_dir),
        )


# ---------------------------------------------------------------------------
# FeatureManager with pre-loaded scan_results — no HDF5 opens
# ---------------------------------------------------------------------------


def test_warn_on_frame_count_mismatch_logs_warning(caplog):
    """A video/pose frame-count mismatch emits a warning naming the video."""
    with caplog.at_level(logging.WARNING):
        _warn_on_frame_count_mismatch("video1.avi", 100, 90)
    assert any("video1.avi" in m and "does not match" in m for m in caplog.messages)


def test_warn_on_frame_count_mismatch_silent_when_equal(caplog):
    """No warning is emitted when the frame counts match."""
    with caplog.at_level(logging.WARNING):
        _warn_on_frame_count_mismatch("video1.avi", 100, 100)
    assert not any("does not match" in m for m in caplog.messages)


def test_feature_manager_with_scan_results_no_hdf5_open(tmp_path):
    """FeatureManager.__initialize_pose_data skips HDF5 opens when scan_results provided."""
    from jabs.project.feature_manager import FeatureManager
    from jabs.project.project_paths import ProjectPaths

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=False)

    data_dir = Path(__file__).parent.parent / "data"
    (tmp_path / "video1.avi").touch()
    shutil.copy(data_dir / "sample_pose_est_v3.h5", tmp_path / "video1_pose_est_v3.h5")

    scan_results: dict[str, VideoScanResult] = {
        "video1.avi": VideoScanResult(
            video="video1.avi",
            hdf5_frame_count=100,
            video_frame_count=None,
            identity_count=3,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=True,
            capabilities=[],
            error=None,
        )
    }

    fm = FeatureManager(paths, ["video1.avi"], scan_results=scan_results)
    assert fm.is_cm_unit


def test_feature_manager_scan_results_no_cm_per_pixel(tmp_path):
    """FeatureManager detects pixel-only project from scan_results."""
    from jabs.project.feature_manager import FeatureManager
    from jabs.project.project_paths import ProjectPaths

    paths = ProjectPaths(base_path=tmp_path)
    paths.create_directories(validate=False)

    data_dir = Path(__file__).parent.parent / "data"
    (tmp_path / "video1.avi").touch()
    shutil.copy(data_dir / "sample_pose_est_v3.h5", tmp_path / "video1_pose_est_v3.h5")

    scan_results: dict[str, VideoScanResult] = {
        "video1.avi": VideoScanResult(
            video="video1.avi",
            hdf5_frame_count=100,
            video_frame_count=None,
            identity_count=1,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=False,
            capabilities=[],
            error=None,
        )
    }

    fm = FeatureManager(paths, ["video1.avi"], scan_results=scan_results)
    assert not fm.is_cm_unit


def test_load_video_labels_reads_the_document_from_a_path(tmp_path: Path) -> None:
    """Workers parse the annotation document by path, with no store involved."""
    path = tmp_path / "video1.json"
    write_document(
        path,
        {
            "file": "video1.avi",
            "num_frames": 10,
            "labels": {"0": {"Walk": [{"start": 0, "end": 4, "present": True}]}},
        },
    )

    labels = _load_label_document(path, False)

    assert labels is not None
    assert labels.video == "video1.avi"


def test_load_video_labels_returns_none_for_an_unlabeled_video(tmp_path: Path) -> None:
    """A video with no annotation file contributes no labels to training."""
    assert _load_label_document(tmp_path / "absent.json", False) is None
