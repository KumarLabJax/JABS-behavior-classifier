import io
import json
import logging
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, patch

import h5py
import pytest

from jabs.core.utils import hash_file
from jabs.io.annotations import LabelStoreBusy
from jabs.io.internal.pose_file import PoseFile, PoseFileError, read_pose_file, write_pose_file
from jabs.io.internal.pose_file.convert import convert_legacy
from jabs.io.pose_estimation import Pose
from jabs.project import Project, TimelineAnnotations
from jabs.project.project_merge import MergeStrategy, merge_projects
from jabs.project.video_labels import VideoLabels

# a legacy pose file the converter refuses, so its video is unusable
LEGACY_CORPUS = (
    Path(__file__).parents[2] / "packages" / "jabs-io" / "tests" / "data" / "legacy-pose"
)
UNUSABLE_POSE = LEGACY_CORPUS / "v8-unknown-dataset.h5"


@pytest.fixture(autouse=True)
def _strict_pose_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the unknown-dataset fixture, as only strict conversion does.

    Lenient conversion (the default) opens it, leaving the dataset behind.
    """
    monkeypatch.setenv("JABS_STRICT_POSE_CONVERSION", "1")


USABLE_POSE = LEGACY_CORPUS / "v8-with-centers.h5"


class DummyPoseEst:
    """Dummy pose estimator for testing purposes."""

    def identity_mask(self, identity):
        """Return a dummy identity mask."""
        return None

    @property
    def external_identities(self):
        """Return a dummy external identities list."""
        return None


@pytest.fixture
def mock_projects_with_labels(tmp_path):
    """Fixture to create two mock projects with video labels for testing merging."""
    dest = MagicMock()
    src = MagicMock()
    dest.label_format = src.label_format = 1

    dest.project_paths.project_dir = tmp_path / "dest"
    src.project_paths.project_dir = tmp_path / "src"
    dest.project_paths.video_dir = dest.project_paths.project_dir
    dest.project_paths.pose_dir = dest.project_paths.project_dir
    src.project_paths.video_dir = src.project_paths.project_dir
    src.project_paths.pose_dir = src.project_paths.project_dir
    dest.project_paths.project_dir.mkdir()
    src.project_paths.project_dir.mkdir()

    (src.project_paths.project_dir / "video2.mp4").write_bytes(b"dummy video content")
    (src.project_paths.project_dir / "video2_pose_est_v6.h5").write_bytes(b"dummy pose content")

    dest.video_manager.videos = ["video1.mp4"]
    src.video_manager.videos = ["video1.mp4", "video2.mp4"]
    dest.video_manager.video_path.side_effect = lambda v: dest.project_paths.project_dir / v
    src.video_manager.video_path.side_effect = lambda v: src.project_paths.project_dir / v

    dest.settings_manager.behavior_names = ["foo"]
    src.settings_manager.behavior_names = ["foo", "bar"]
    src.settings_manager.settings.behaviors = {"foo": {"name": "foo"}, "bar": {"name": "bar"}}
    dest.settings_manager.save_behavior = MagicMock()

    def pose_obj(hash_val):
        obj = MagicMock()
        obj.hash = hash_val
        obj.num_identities = 1
        obj.num_frames = 1000
        return obj

    dest.load_pose_est.side_effect = lambda p: pose_obj("hash1")
    src.load_pose_est.side_effect = lambda p: pose_obj("hash1")
    src.video_manager.get_cached_pose_path.side_effect = (
        lambda v: src.project_paths.pose_dir / f"{Path(v).stem}_pose_est_v6.h5"
    )

    dest_label = VideoLabels("video1.mp4", 1000)
    src_label = VideoLabels("video1.mp4", 1000)

    dest_label.get_track_labels("0", "foo").label_behavior(100, 200)
    dest_label.get_track_labels("0", "foo").label_not_behavior(300, 400)
    src_label.get_track_labels("0", "foo").label_behavior(150, 250)
    src_label.get_track_labels("0", "foo").label_not_behavior(50, 150)
    src_label.get_track_labels("0", "foo").label_not_behavior(350, 450)
    # source BEHAVIOR inside the destination's NOT_BEHAVIOR block: the only conflict where
    # BEHAVIOR_WINS and DESTINATION_WINS disagree
    src_label.get_track_labels("0", "foo").label_behavior(320, 340)

    dest.video_manager.load_video_labels.side_effect = (
        lambda v: dest_label if v == "video1.mp4" else None
    )
    src.video_manager.load_video_labels.side_effect = (
        lambda v: src_label if v == "video1.mp4" else MagicMock()
    )
    dest.save_annotations = MagicMock()

    yield dest, src, dest_label, src_label


@pytest.mark.parametrize(
    "strategy,expected_behavior,expected_not_behavior",
    [
        (
            MergeStrategy.BEHAVIOR_WINS,
            [(100, 250), (320, 340)],  # expected_behavior
            [(50, 99), (300, 319), (341, 450)],  # expected_not_behavior
        ),
        (
            MergeStrategy.NOT_BEHAVIOR_WINS,
            [(151, 250)],
            [(50, 150), (300, 450)],
        ),
        (
            MergeStrategy.DESTINATION_WINS,
            [(100, 250)],
            [(50, 99), (300, 450)],
        ),
    ],
)
def test_merge_projects_label_merging(
    mock_projects_with_labels, strategy, expected_behavior, expected_not_behavior
):
    """Test merging two projects with labels using different strategies."""
    dest, src, dest_label, src_label = mock_projects_with_labels

    merge_projects(dest, src, strategy)

    saved_labels = [
        call_args[0][0]
        for call_args in dest.save_annotations.call_args_list
        if isinstance(call_args[0][0], VideoLabels) and call_args[0][0].filename == "video1.mp4"
    ]
    assert saved_labels, "No merged labels saved for video1"
    merged_label = saved_labels[0]

    pose_est = DummyPoseEst()
    merged_dict = merged_label.as_dict(pose_est)

    expected = VideoLabels("video1.mp4", 1000)
    track = expected.get_track_labels("0", "foo")
    for start, end in expected_behavior:
        track.label_behavior(start, end)
    for start, end in expected_not_behavior:
        track.label_not_behavior(start, end)
    expected_dict = expected.as_dict(pose_est)

    def sort_blocks(d):
        # Recursively sort lists of dicts by 'start' and 'end'
        if isinstance(d, dict):
            return {k: sort_blocks(v) for k, v in d.items()}
        if isinstance(d, list) and d and isinstance(d[0], dict):
            return sorted([sort_blocks(x) for x in d], key=lambda x: (x["start"], x["end"]))
        return d

    assert sort_blocks(merged_dict) == sort_blocks(expected_dict)


def test_merge_projects_copies_unique_video_and_pose_to_split_dirs(tmp_path):
    """Unique source videos should be copied into the destination's configured video and pose dirs."""
    dest = MagicMock()
    src = MagicMock()
    dest.label_format = src.label_format = 1

    dest.project_paths.project_dir = tmp_path / "dest"
    dest.project_paths.video_dir = dest.project_paths.project_dir / "videos"
    dest.project_paths.pose_dir = dest.project_paths.project_dir / "poses"
    src.project_paths.project_dir = tmp_path / "src"
    src.project_paths.video_dir = src.project_paths.project_dir / "videos"
    src.project_paths.pose_dir = src.project_paths.project_dir / "poses"

    for path in (
        dest.project_paths.video_dir,
        dest.project_paths.pose_dir,
        src.project_paths.video_dir,
        src.project_paths.pose_dir,
    ):
        path.mkdir(parents=True)

    (src.project_paths.video_dir / "video2.mp4").write_bytes(b"dummy video content")
    (src.project_paths.pose_dir / "video2_pose_est_v6.h5").write_bytes(b"dummy pose content")

    dest.video_manager.videos = []
    src.video_manager.videos = ["video2.mp4"]
    src.video_manager.video_path.side_effect = lambda v: src.project_paths.video_dir / v
    src.video_manager.get_cached_pose_path.side_effect = (
        lambda v: src.project_paths.pose_dir / f"{Path(v).stem}_pose_est_v6.h5"
    )
    src.video_manager.load_video_labels.return_value = None
    dest.settings_manager.behavior_names = []
    src.settings_manager.behavior_names = []

    merge_projects(dest, src, MergeStrategy.DESTINATION_WINS)

    assert (dest.project_paths.video_dir / "video2.mp4").read_bytes() == b"dummy video content"
    assert (dest.project_paths.pose_dir / "video2_pose_est_v6.h5").read_bytes() == (
        b"dummy pose content"
    )


def test_merge_projects_unique_labeled_video_falls_back_to_direct_pose_path(tmp_path):
    """Unique labeled videos should recover from stale destination inventory via direct pose path."""
    dest = MagicMock()
    src = MagicMock()
    dest.label_format = src.label_format = 1

    dest.project_paths.project_dir = tmp_path / "dest"
    dest.project_paths.video_dir = dest.project_paths.project_dir / "videos"
    dest.project_paths.pose_dir = dest.project_paths.project_dir / "poses"
    dest.project_paths.cache_dir = dest.project_paths.project_dir / "cache"
    src.project_paths.project_dir = tmp_path / "src"
    src.project_paths.video_dir = src.project_paths.project_dir / "videos"
    src.project_paths.pose_dir = src.project_paths.project_dir / "poses"

    for path in (
        dest.project_paths.video_dir,
        dest.project_paths.pose_dir,
        src.project_paths.video_dir,
        src.project_paths.pose_dir,
    ):
        path.mkdir(parents=True)

    (src.project_paths.video_dir / "video2.mp4").write_bytes(b"dummy video content")
    (src.project_paths.pose_dir / "video2_pose_est_v6.h5").write_bytes(b"dummy pose content")

    dest.video_manager.videos = []
    src.video_manager.videos = ["video2.mp4"]
    src.video_manager.video_path.side_effect = lambda v: src.project_paths.video_dir / v
    src.video_manager.get_cached_pose_path.side_effect = (
        lambda v: src.project_paths.pose_dir / f"{Path(v).stem}_pose_est_v6.h5"
    )
    dest.video_manager.get_cached_pose_path.side_effect = ValueError("video2.mp4 not in project")

    dest.settings_manager.behavior_names = []
    src.settings_manager.behavior_names = []

    src_labels = VideoLabels("video2.mp4", 100)
    src_labels.get_track_labels("0", "foo").label_behavior(1, 10)
    src.video_manager.load_video_labels.return_value = src_labels

    src_pose = MagicMock()
    src_pose.hash = "hash1"
    src_pose.num_identities = 1
    src.load_pose_est.return_value = src_pose

    # Destination check_video_name-gated path can fail for unique videos.
    dest.load_pose_est.side_effect = ValueError("video2.mp4 not in project")

    dest_pose = MagicMock()
    dest_pose.hash = "hash1"
    dest_pose.num_identities = 1
    dest_pose.num_frames = 100
    with patch("jabs.project.project_merge.open_pose_file", return_value=dest_pose):
        merge_projects(dest, src, MergeStrategy.DESTINATION_WINS)

    dest.load_pose_est.assert_called_once()
    dest.video_manager.get_cached_pose_path.assert_not_called()
    dest.save_annotations.assert_called_once_with(src_labels, dest_pose)


def _real_project(project_dir: Path, videos: dict[str, Path]) -> "Project":
    """Create a format 1 project whose videos are stubs beside copies of the given pose files."""
    project_dir.mkdir(parents=True, exist_ok=True)
    for video, pose in videos.items():
        (project_dir / video).touch()
        shutil.copyfile(pose, project_dir / f"{Path(video).stem}_pose_est_v8.h5")
    return Project(project_dir, enable_session_tracker=False, new_label_format=1)


def _labels_document(project: "Project", video: str) -> dict:
    """Return the saved annotation document of a video."""
    return json.loads(project.annotation_store.document_path(video).read_text())


def _write_labels(
    project_dir: Path,
    video: str,
    blocks: list[tuple[int, int, bool]],
    annotations: list[dict] | None = None,
) -> None:
    """Write an annotation document for identity 0 and behavior ``foo``."""
    labels = VideoLabels(video, 120)
    track = labels.get_track_labels("0", "foo")
    for start, end, present in blocks:
        (track.label_behavior if present else track.label_not_behavior)(start, end)
    if annotations:
        for ann in annotations:
            labels.add_annotation(
                TimelineAnnotations.Annotation(
                    start=ann["start"],
                    end=ann["end"],
                    tag=ann["tag"],
                    color=ann["color"],
                    description=ann.get("description"),
                    identity_index=ann.get("identity"),
                    id=ann.get("id"),
                    extras=ann.get("extras"),
                )
            )
    document = labels.as_dict(DummyPoseEst())
    document["external_identities"] = {"0": "mouse_a"}
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (annotations_dir / f"{Path(video).stem}.json").write_text(json.dumps(document))


def _foo_blocks(document: dict, key: str = "unfragmented_labels") -> list[tuple[int, int, bool]]:
    """Return identity 0's ``foo`` blocks of a document as tuples."""
    return [(b["start"], b["end"], b["present"]) for b in document[key]["0"]["foo"]]


def test_merge_copies_annotations_of_an_unusable_video(tmp_path: Path) -> None:
    """A video whose pose the converter refuses still has its annotations merged."""
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    src = _real_project(tmp_path / "src", {"bad.avi": UNUSABLE_POSE})
    dest = _real_project(tmp_path / "dest", {"ok.avi": USABLE_POSE})
    assert not src.is_usable("bad.avi")

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    merged = Project(tmp_path / "dest", enable_session_tracker=False)
    document = _labels_document(merged, "bad.avi")
    assert _foo_blocks(document) == [(10, 20, True)]
    # no pose to fragment by, so the usable blocks are the labeled blocks
    assert _foo_blocks(document, "labels") == [(10, 20, True)]
    assert document["external_identities"] == {"0": "mouse_a"}


def test_merge_merges_annotations_of_an_unusable_video_in_both_projects(tmp_path: Path) -> None:
    """Both projects label the unusable video: the documents merge by the strategy."""
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    _write_labels(tmp_path / "dest", "bad.avi", [(15, 30, False)])
    src = _real_project(tmp_path / "src", {"bad.avi": UNUSABLE_POSE})
    dest = _real_project(tmp_path / "dest", {"bad.avi": UNUSABLE_POSE})

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    document = _labels_document(dest, "bad.avi")
    assert _foo_blocks(document) == [(10, 20, True), (21, 30, False)]


def test_merge_skips_annotations_of_an_unusable_video_whose_pose_differs(
    tmp_path: Path,
) -> None:
    """The pose-hash check still applies when the pose is unusable."""
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    _write_labels(tmp_path / "dest", "bad.avi", [(15, 30, False)])
    src = _real_project(tmp_path / "src", {"bad.avi": UNUSABLE_POSE})
    dest = _real_project(tmp_path / "dest", {"bad.avi": UNUSABLE_POSE})
    with h5py.File(dest.video_manager.get_cached_pose_path("bad.avi"), "a") as h5:
        h5.attrs["changed"] = 1

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert _foo_blocks(_labels_document(dest, "bad.avi")) == [(15, 30, False)]


@pytest.mark.parametrize("has_labels", [True, False], ids=["labels", "timeline-only"])
def test_merge_of_an_unusable_video_with_another_frame_count_in_each_project(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, has_labels: bool
) -> None:
    """Its labels are skipped with a warning, and later videos are still merged.

    Timeline annotations alone are merged, whatever the frame counts.
    """
    note = {"start": 5, "end": 9, "tag": "note", "color": "#FF0000"}
    _write_labels(tmp_path / "src", "a.avi", [(10, 20, True)] if has_labels else [], [note])
    _write_labels(tmp_path / "src", "b.avi", [(30, 40, True)])
    _write_labels(tmp_path / "dest", "a.avi", [(15, 30, False)])
    path = tmp_path / "src" / "jabs" / "annotations" / "a.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"num_frames": 100}))
    poses = {"a.avi": UNUSABLE_POSE, "b.avi": USABLE_POSE}
    src, dest = (_real_project(tmp_path / p, poses) for p in ("src", "dest"))
    assert not dest.is_usable("a.avi")
    before = _labels_document(dest, "a.avi")

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    after = _labels_document(dest, "a.avi")
    warned = any("a.avi" in r.getMessage() and "100" in r.getMessage() for r in caplog.records)
    assert warned == has_labels
    if has_labels:
        assert after == before
    else:
        assert [a["tag"] for a in after["annotations"]] == ["note"]
        assert _foo_blocks(after) == [(15, 30, False)]
    assert _foo_blocks(_labels_document(dest, "b.avi")) == [(30, 40, True)]


def _unified_project(project_dir: Path, video: str, pose: PoseFile, created: str) -> "Project":
    """Create a format 1 project with one stub video and a pose file written at ``created``."""
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / video).touch()
    write_pose_file(pose, project_dir / f"{Path(video).stem}_pose.h5", created=created)
    return Project(project_dir, enable_session_tracker=False, new_label_format=1)


@pytest.fixture
def converted_pose(tmp_path: Path) -> PoseFile:
    """``USABLE_POSE`` as a unified pose file."""
    path = tmp_path / "converted_pose.h5"
    convert_legacy(USABLE_POSE, path)
    return read_pose_file(path)


@pytest.mark.parametrize("source_is_legacy", [False, True], ids=["converted-again", "legacy"])
def test_merge_compares_the_poses_and_not_the_files(
    tmp_path: Path, converted_pose: PoseFile, source_is_legacy: bool
) -> None:
    """Labels are merged when two different pose files hold the same pose."""
    _write_labels(tmp_path / "src", "shared.avi", [(10, 20, True)])
    _write_labels(tmp_path / "dest", "shared.avi", [(15, 30, False)])
    if source_is_legacy:
        src = _real_project(tmp_path / "src", {"shared.avi": USABLE_POSE})
    else:
        src = _unified_project(
            tmp_path / "src", "shared.avi", converted_pose, "2026-01-01T00:00:00Z"
        )
    dest = _unified_project(
        tmp_path / "dest", "shared.avi", converted_pose, "2026-02-01T00:00:00Z"
    )
    paths = [p.video_manager.get_cached_pose_path("shared.avi") for p in (src, dest)]
    assert hash_file(paths[0]) != hash_file(paths[1])

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert _foo_blocks(_labels_document(dest, "shared.avi")) == [(10, 20, True), (21, 30, False)]


def test_merge_skips_annotations_of_a_usable_video_whose_pose_differs(
    tmp_path: Path, converted_pose: PoseFile, caplog: pytest.LogCaptureFixture
) -> None:
    """With the animals under other identities, it warns and leaves the destination alone."""
    _write_labels(tmp_path / "src", "shared.avi", [(10, 20, True)])
    _write_labels(tmp_path / "dest", "shared.avi", [(15, 30, False)])
    created = "2026-01-01T00:00:00Z"
    src = _unified_project(tmp_path / "src", "shared.avi", converted_pose, created)
    swapped = replace(
        converted_pose,
        components=tuple(
            replace(c, data=c.data[:, ::-1].copy()) if "slot" in c.axes else c
            for c in converted_pose.components
        ),
    )
    dest = _unified_project(tmp_path / "dest", "shared.avi", swapped, created)
    assert src.is_usable("shared.avi")
    assert dest.is_usable("shared.avi")

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert any("shared.avi" in r.getMessage() for r in caplog.records)
    assert _foo_blocks(_labels_document(dest, "shared.avi")) == [(15, 30, False)]


@pytest.mark.parametrize("error", [OSError("read failed"), PoseFileError("read failed")])
def test_merge_skips_a_video_whose_pose_cannot_be_read_again_to_compare(
    tmp_path: Path,
    converted_pose: PoseFile,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    """It warns and leaves the destination alone, and later videos are still merged."""
    _write_labels(tmp_path / "src", "a.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "b.avi", [(30, 40, True)])
    _write_labels(tmp_path / "dest", "a.avi", [(15, 30, False)])
    # only a.avi's files differ, so only its poses have to be compared
    for project, month in (("src", "01"), ("dest", "02")):
        (tmp_path / project / "a.avi").touch()
        write_pose_file(
            converted_pose, tmp_path / project / "a_pose.h5", created=f"2026-{month}-01T00:00:00Z"
        )
    created = "2026-01-01T00:00:00Z"
    src = _unified_project(tmp_path / "src", "b.avi", converted_pose, created)
    dest = _unified_project(tmp_path / "dest", "b.avi", converted_pose, created)
    monkeypatch.setattr(Pose, "data_hash", property(mock.Mock(side_effect=error)))

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert any(
        "a.avi" in r.getMessage() and "read failed" in r.getMessage() for r in caplog.records
    )
    assert _foo_blocks(_labels_document(dest, "a.avi")) == [(15, 30, False)]
    assert _foo_blocks(_labels_document(dest, "b.avi")) == [(30, 40, True)]


@pytest.mark.parametrize("identity", ["7", "-1", "mouse"])
@pytest.mark.parametrize(
    ("labeled_in", "stray_in"),
    [("src", "src"), ("both", "src"), ("both", "dest")],
    ids=["new-to-destination", "in-source", "in-destination"],
)
def test_merge_skips_labels_of_an_identity_the_pose_lacks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    labeled_in: str,
    stray_in: str,
    identity: str,
) -> None:
    """Such a video is skipped with a warning, and later videos are still merged."""
    _write_labels(tmp_path / "src", "a.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "b.avi", [(30, 40, True)])
    if labeled_in == "both":
        _write_labels(tmp_path / "dest", "a.avi", [(15, 30, False)])
    annotations = tmp_path / "dest" / "jabs" / "annotations"
    stray = tmp_path / stray_in / "jabs" / "annotations" / "a.json"
    document = json.loads(stray.read_text())
    for section in ("labels", "unfragmented_labels"):
        document[section][identity] = document[section]["0"]
    stray.write_text(json.dumps(document))
    poses = {"a.avi": USABLE_POSE, "b.avi": USABLE_POSE}
    src = _real_project(tmp_path / "src", poses)
    dest = _real_project(tmp_path / "dest", poses)
    before = (annotations / "a.json").read_bytes() if labeled_in == "both" else None

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert any("a.avi" in r.getMessage() and identity in r.getMessage() for r in caplog.records)
    if before is None:
        assert not (annotations / "a.json").exists()
    else:
        assert (annotations / "a.json").read_bytes() == before
    assert _foo_blocks(_labels_document(dest, "b.avi")) == [(30, 40, True)]


@pytest.mark.parametrize(
    ("labeled_in", "wrong_in"),
    [
        (["src"], ["src"]),
        (["src", "dest"], ["src"]),
        (["src", "dest"], ["dest"]),
        (["src", "dest"], ["src", "dest"]),
    ],
    ids=["new-to-destination", "in-source", "in-destination", "in-both"],
)
def test_merge_skips_labels_with_another_frame_count_than_the_pose(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, labeled_in: list[str], wrong_in: list[str]
) -> None:
    """Such a video is skipped with a warning, and later videos are still merged."""
    for project in labeled_in:
        _write_labels(tmp_path / project, "a.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "b.avi", [(30, 40, True)])
    for project in wrong_in:
        path = tmp_path / project / "jabs" / "annotations" / "a.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"num_frames": 100}))
    poses = {"a.avi": USABLE_POSE, "b.avi": USABLE_POSE}
    src = _real_project(tmp_path / "src", poses)
    dest = _real_project(tmp_path / "dest", poses)
    destination_labels = tmp_path / "dest" / "jabs" / "annotations" / "a.json"
    before = destination_labels.read_bytes() if "dest" in labeled_in else None

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert any(
        r.levelno == logging.WARNING and "a.avi" in r.getMessage() and "100" in r.getMessage()
        for r in caplog.records
    )
    after = destination_labels.read_bytes() if destination_labels.exists() else None
    assert after == before
    assert _foo_blocks(_labels_document(dest, "b.avi")) == [(30, 40, True)]


def test_merge_keeps_timeline_annotations_whatever_the_frame_count(tmp_path: Path) -> None:
    """Without behavior labels, a frame count that differs from the pose does no harm."""
    note = {"start": 5, "end": 9, "tag": "note", "color": "#FF0000"}
    _write_labels(tmp_path / "src", "a.avi", [], [note])
    _write_labels(tmp_path / "dest", "a.avi", [(10, 20, True)])
    path = tmp_path / "src" / "jabs" / "annotations" / "a.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"num_frames": 100}))
    src, dest = (_real_project(tmp_path / p, {"a.avi": USABLE_POSE}) for p in ("src", "dest"))

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    document = _labels_document(dest, "a.avi")
    assert [a["tag"] for a in document["annotations"]] == ["note"]
    assert _foo_blocks(document) == [(10, 20, True)]


# passes the metadata scan, but the converter refuses it: identity 2 is held twice
CONVERSION_REFUSED_POSE = LEGACY_CORPUS / "v8-duplicate-embed.h5"


def test_merge_falls_back_when_a_pose_is_refused_at_conversion(tmp_path: Path) -> None:
    """A pose the scan accepts but the converter refuses does not stop the merge.

    Its annotations are merged without the pose, and later videos are still merged.
    """
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "extra.avi", [(30, 40, True)])
    src = _real_project(
        tmp_path / "src", {"bad.avi": CONVERSION_REFUSED_POSE, "extra.avi": USABLE_POSE}
    )
    dest = _real_project(tmp_path / "dest", {"ok.avi": USABLE_POSE})
    assert src.is_usable("bad.avi")  # the scan does not see the problem

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    merged = Project(tmp_path / "dest", enable_session_tracker=False)
    assert _foo_blocks(_labels_document(merged, "bad.avi")) == [(10, 20, True)]
    assert _foo_blocks(_labels_document(merged, "extra.avi")) == [(30, 40, True)]


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions, not root"
)
def test_merge_skips_a_video_whose_pose_cannot_be_read(tmp_path: Path) -> None:
    """An unreadable pose file skips that video's annotations, not the rest of the merge."""
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "extra.avi", [(30, 40, True)])
    _write_labels(tmp_path / "dest", "bad.avi", [(15, 30, False)])
    src = _real_project(tmp_path / "src", {"bad.avi": USABLE_POSE, "extra.avi": USABLE_POSE})
    dest = _real_project(tmp_path / "dest", {"bad.avi": USABLE_POSE})
    unreadable = dest.video_manager.get_cached_pose_path("bad.avi")
    unreadable.chmod(0)
    try:
        dest = Project(tmp_path / "dest", enable_session_tracker=False)
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)
    finally:
        unreadable.chmod(0o644)

    merged = Project(tmp_path / "dest", enable_session_tracker=False)
    assert _foo_blocks(_labels_document(merged, "bad.avi")) == [(15, 30, False)]
    assert _foo_blocks(_labels_document(merged, "extra.avi")) == [(30, 40, True)]


def test_merge_skips_a_video_whose_destination_pose_is_gone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A destination with no pose file for the video skips its annotations, with a warning."""
    _write_labels(tmp_path / "src", "bad.avi", [(10, 20, True)])
    _write_labels(tmp_path / "src", "extra.avi", [(30, 40, True)])
    _write_labels(tmp_path / "dest", "bad.avi", [(15, 30, False)])
    src = _real_project(tmp_path / "src", {"bad.avi": UNUSABLE_POSE, "extra.avi": USABLE_POSE})
    dest = _real_project(tmp_path / "dest", {"bad.avi": USABLE_POSE})
    # removed after the destination was opened
    dest.video_manager.get_cached_pose_path("bad.avi").unlink()

    with caplog.at_level(logging.WARNING, logger="jabs.project.project_merge"):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert any("bad.avi" in r.getMessage() for r in caplog.records)
    annotations = tmp_path / "dest" / "jabs" / "annotations"
    assert _foo_blocks(json.loads((annotations / "bad.json").read_text())) == [(15, 30, False)]
    assert _foo_blocks(json.loads((annotations / "extra.json").read_text())) == [(30, 40, True)]


@pytest.mark.parametrize("pose_file", [USABLE_POSE, UNUSABLE_POSE], ids=["usable", "unusable"])
def test_merge_projects_merges_timeline_annotations_and_unknown_fields(
    tmp_path: Path, pose_file: Path
) -> None:
    """merge_projects preserves timeline annotations, IDs, and extra fields from both projects."""
    shared_id = "shared-ann-1"
    src_only_id = "src-ann-2"
    _write_labels(
        tmp_path / "dest",
        "shared.avi",
        [(0, 5, True)],
        annotations=[
            {
                "id": shared_id,
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#111111",
                "description": "dest annotation",
                "extras": {"author": "dest_user"},
            }
        ],
    )
    _write_labels(
        tmp_path / "src",
        "shared.avi",
        [(20, 25, True)],
        annotations=[
            {
                "id": shared_id,
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#999999",
                "description": "src conflicting annotation",
            },
            {
                "id": src_only_id,
                "start": 10,
                "end": 12,
                "tag": "shake",
                "color": "#222222",
                "description": "src distinct id annotation",
                "extras": {"author": "src_user", "qc_flag": True},
            },
        ],
    )
    src = _real_project(tmp_path / "src", {"shared.avi": pose_file})
    dest = _real_project(tmp_path / "dest", {"shared.avi": pose_file})

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    document = _labels_document(dest, "shared.avi")
    by_id = {entry["id"]: entry for entry in document["annotations"]}
    assert set(by_id) == {shared_id, src_only_id}
    assert by_id[shared_id]["description"] == "dest annotation"
    assert by_id[shared_id]["author"] == "dest_user"
    assert by_id[src_only_id]["description"] == "src distinct id annotation"
    assert by_id[src_only_id]["author"] == "src_user"
    assert by_id[src_only_id]["qc_flag"] is True


@pytest.mark.parametrize("pose_file", [USABLE_POSE, UNUSABLE_POSE], ids=["usable", "unusable"])
@pytest.mark.parametrize(
    ("dest_labeled", "expected"),
    [
        (False, "Adding annotations for video shared.avi"),
        (True, "Merging annotations for video shared.avi"),
    ],
    ids=["adding", "merging"],
)
def test_merge_reports_annotation_progress_on_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    pose_file: Path,
    dest_labeled: bool,
    expected: str,
) -> None:
    """Progress reaches the CLI user whether or not the pose file can be opened.

    ``jabs-cli`` installs no logging handler, so a progress line logged at INFO
    never reaches the user; both merge paths must report on stdout.
    """
    _write_labels(tmp_path / "src", "shared.avi", [(10, 20, True)])
    if dest_labeled:
        _write_labels(tmp_path / "dest", "shared.avi", [(30, 40, True)])
    src = _real_project(tmp_path / "src", {"shared.avi": pose_file})
    dest = _real_project(tmp_path / "dest", {"shared.avi": pose_file})

    merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    assert expected in capsys.readouterr().out


@pytest.mark.parametrize("pose_file", [USABLE_POSE, UNUSABLE_POSE], ids=["usable", "unusable"])
def test_merge_survives_a_video_name_stdout_cannot_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pose_file: Path
) -> None:
    """A progress line that stdout can't encode is escaped rather than ending the merge."""
    video = "マウス.avi"
    _write_labels(tmp_path / "src", video, [(10, 20, True)])
    src = _real_project(tmp_path / "src", {video: pose_file})
    dest = _real_project(tmp_path / "dest", {video: pose_file})
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)

    merge_projects(dest, src, MergeStrategy.DESTINATION_WINS)

    stdout.flush()
    output = stdout.buffer.getvalue().decode("cp1252")
    assert r"Adding annotations for video \u30de\u30a6\u30b9.avi" in output
    assert _foo_blocks(_labels_document(dest, video)) == [(10, 20, True)]


def test_merge_leaves_out_behavior_settings_jabs_cannot_use(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An unusable setting in the source is dropped with a warning, and the merge finishes."""
    _write_labels(tmp_path / "src", "a.avi", [(10, 20, True)])
    _real_project(tmp_path / "src", {"a.avi": USABLE_POSE})
    project_file = tmp_path / "src" / "jabs" / "project.json"
    content = json.loads(project_file.read_text())
    content["behavior"] = {"foo": {"balance_labels": "no", "window_size": 9, "later": 1}}
    project_file.write_text(json.dumps(content))
    src = _real_project(tmp_path / "src", {})
    dest = _real_project(tmp_path / "dest", {"ok.avi": USABLE_POSE})

    with caplog.at_level(logging.WARNING):
        merge_projects(dest, src, MergeStrategy.BEHAVIOR_WINS)

    merged = dest.settings_manager.get_behavior("foo")
    assert (merged["window_size"], merged["later"]) == (9, 1)
    assert merged["balance_labels"] is dest.get_project_defaults()["balance_labels"]
    assert "balance_labels must be true or false" in caplog.text
    assert _foo_blocks(_labels_document(dest, "a.avi")) == [(10, 20, True)]


def test_merge_goes_on_after_a_video_that_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The others are merged, and the caller learns which one was not and why."""
    for video in ("a.avi", "b.avi"):
        _write_labels(tmp_path / "src", video, [(10, 20, True)])
    poses = {"a.avi": USABLE_POSE, "b.avi": USABLE_POSE}
    src, dest = (_real_project(tmp_path / p, poses) for p in ("src", "dest"))
    save = dest.save_annotations

    def busy(labels: VideoLabels, pose: object) -> object:
        if labels.filename == "a.avi":
            raise LabelStoreBusy(Path("a.jsonl.lock"))
        return save(labels, pose)

    monkeypatch.setattr(dest, "save_annotations", busy)
    monkeypatch.setattr("jabs.project.project_merge.BUSY_TIMEOUT", 0.3)

    not_merged = merge_projects(dest, src, MergeStrategy.DESTINATION_WINS)

    assert list(not_merged) == ["a.avi"]
    assert "Another program is saving" in not_merged["a.avi"]
    assert _foo_blocks(_labels_document(dest, "b.avi")) == [(10, 20, True)]
