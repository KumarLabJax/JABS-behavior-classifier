import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import numpy.typing as npt
import pytest
from click.testing import CliRunner

import jabs.scripts.cli.update_pose as update_pose
from jabs.core.enums import PoseCapability
from jabs.core.types import SegmentationWindow
from jabs.core.utils import hash_file
from jabs.io.annotations import LocalAnnotationStore
from jabs.io.internal.pose_file import PoseFileError
from jabs.io.labels import from_v1
from jabs.io.pose_estimation import conversion_cache
from jabs.io.pose_estimation.conversion_cache import ensure_converted
from jabs.project import TimelineAnnotations, VideoLabels
from jabs.project.project_paths import ProjectPaths
from jabs.project.settings_manager import SettingsManager
from jabs.project.timeline_annotations import is_valid_tag
from jabs.scripts.cli.cli import cli
from jabs.scripts.cli.label_remap_matching import MatchMetric, MatchSettings


def _make_pose(identities, boxes_by_identity, *, num_identities=None):
    """Build a simple bbox-capable pose object for remap tests.

    ``num_identities`` defaults to ``len(identities)`` (the consistent case). Pass an
    explicit value to simulate a pose file whose total identity count diverges from
    the iterable returned by ``.identities`` — e.g. annotations that reference an
    identity index the pose can no longer supply.
    """
    num_frames = next(iter(boxes_by_identity.values())).shape[0]
    identity_list = list(identities)
    return SimpleNamespace(
        has_bounding_boxes=True,
        num_frames=num_frames,
        num_identities=num_identities if num_identities is not None else len(identity_list),
        identities=identity_list,
        get_bounding_boxes=lambda identity: boxes_by_identity[identity],
        identity_index_to_display=lambda identity: f"id-{identity}",
    )


@pytest.fixture(autouse=True)
def _user_cache_in_tmp(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep conversions made without a project cache out of the real per-user cache."""
    user_cache = tmp_path_factory.mktemp("user-cache")
    monkeypatch.setattr(conversion_cache, "user_cache_dir", lambda _app: str(user_cache))


# a 120-frame v8 pose file; the metadata tests replace its model metadata
_V8_POSE = (
    Path(__file__).parents[2]
    / "packages"
    / "jabs-io"
    / "tests"
    / "data"
    / "legacy-pose"
    / "v8-with-centers.h5"
)


def _write_pose_file_with_metadata(
    pose_path: Path,
    metadata: dict[str, object] | None = None,
    *,
    raw_json: str | None = None,
) -> None:
    """Write a small v8 pose file with the given model metadata, or none."""
    shutil.copyfile(_V8_POSE, pose_path)
    with h5py.File(pose_path, "a") as pose_h5:
        pose_grp = pose_h5["poseest"]
        pose_grp.attrs.pop("model_metadata_json", None)
        if raw_json is not None:
            pose_grp.attrs["model_metadata_json"] = raw_json
        elif metadata is not None:
            pose_grp.attrs["model_metadata_json"] = json.dumps(metadata)


def _fake_scan(frames: int, identities: int, source_format: str = "pose_est_v8"):
    """Return a ``scan_pose_metadata`` stand-in describing every pose file alike."""
    metadata = SimpleNamespace(
        source_format=source_format,
        capabilities=frozenset({PoseCapability.BOUNDING_BOXES, PoseCapability.SOCIAL}),
        frames=frames,
        num_identities=identities,
    )
    return lambda _path: metadata


def _make_metadata_project(pose_paths: dict[str, Path]) -> SimpleNamespace:
    """Build a minimal project stub for metadata injection tests."""
    return SimpleNamespace(
        # no project cache: conversions go to the per-user cache, kept in tmp by a fixture
        project_paths=SimpleNamespace(cache_dir=None),
        video_manager=SimpleNamespace(
            videos=list(pose_paths),
            get_cached_pose_path=lambda video: pose_paths[video],
        ),
        settings_manager=MagicMock(),
    )


def _v1_labels(video: str, num_frames: int = 10, **content: object) -> str:
    """Return a minimal valid format 1 label document for ``video``, as JSON."""
    return json.dumps({"file": video, "num_frames": num_frames, "labels": {}, **content})


def test_project_videos_lists_sorted_video_files(tmp_path: Path) -> None:
    """Only video files are listed, by name, without their directory."""
    for name in ("b.mp4", "a.avi", "a_pose_est_v6.h5", "notes.txt"):
        (tmp_path / name).touch()

    assert update_pose._project_videos(tmp_path) == ["a.avi", "b.mp4"]


def test_project_videos_excludes_appledouble_sidecars(tmp_path: Path) -> None:
    """A macOS '._*' sidecar is not a project video, matching the rest of JABS.

    Counting one as a video would send the pose file check after
    ``._video_pose_est_v*.h5``, which is not valid HDF5, and fail the update of
    a project that is fine.
    """
    (tmp_path / "video.mp4").touch()
    (tmp_path / "._video.mp4").touch()
    (tmp_path / ".DS_Store").touch()

    assert update_pose._project_videos(tmp_path) == ["video.mp4"]


def test_preflight_selects_only_latest_replacement_pose(tmp_path, monkeypatch):
    """Preflight should keep only the latest replacement pose file for each video."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()

    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text(_v1_labels("video1.avi"))

    (new_pose_dir / "video1_pose_est_v8.h5").touch()
    (new_pose_dir / "video1_pose_est_v7.h5").touch()

    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader,
        "get_nframes_from_file",
        staticmethod(lambda _path: 10),
    )

    videos, replacement_pose_files, live_annotations, identity_counts, _ = (
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)
    )

    assert videos == ["video1.avi"]
    assert replacement_pose_files == {"video1.avi": new_pose_dir / "video1_pose_est_v8.h5"}
    assert live_annotations == {"video1.avi"}
    assert identity_counts == {"video1.avi": 2}


@pytest.mark.parametrize(
    ("unwritable", "message"),
    [
        (Path("jabs") / "annotations" / "video1.json", "live annotation file is not writable"),
        (Path("jabs") / "annotations", "live annotations directory is not writable"),
    ],
    ids=["annotation-file", "annotations-directory"],
)
def test_preflight_rejects_nonwritable_live_annotation_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unwritable: Path,
    message: str,
) -> None:
    """Preflight should fail before backup if a live annotation target is not writable.

    Args:
        tmp_path: Temporary directory for the project.
        monkeypatch: Fixture used to stub the pose reader and ``os.access``.
        unwritable: Path, relative to the project, that ``os.access`` reports as not writable.
        message: Expected error message for that path.
    """
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()

    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text(_v1_labels("video1.avi"))

    (new_pose_dir / "video1_pose_est_v8.h5").touch()

    unwritable_path = project_dir / unwritable

    def fake_access(path, mode):
        return not (Path(path) == unwritable_path and mode & os.W_OK)

    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader,
        "get_nframes_from_file",
        staticmethod(lambda _path: 10),
    )
    monkeypatch.setattr(update_pose.os, "access", fake_access)

    with pytest.raises(PermissionError, match=message):
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)


def test_preflight_allows_timeline_annotations(tmp_path, monkeypatch):
    """Preflight should allow source timeline annotations because they are remapped."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()

    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (new_pose_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text(
        """
        {
          "version": 1,
          "file": "video1.avi",
          "num_frames": 10,
          "labels": {},
          "unfragmented_labels": {},
          "metadata": {"project": {}, "video": {}},
          "annotations": [
            {"start": 1, "end": 2, "tag": "note", "color": "#ffffff"}
          ]
        }
        """
    )

    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader,
        "get_nframes_from_file",
        staticmethod(lambda _path: 10),
    )

    videos, replacement_pose_files, live_annotations, identity_counts, _ = (
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)
    )

    assert videos == ["video1.avi"]
    assert replacement_pose_files == {"video1.avi": new_pose_dir / "video1_pose_est_v8.h5"}
    assert live_annotations == {"video1.avi"}


def test_update_pose_subcommand_invokes_update_project_pose_in_place(tmp_path, monkeypatch):
    """The jabs-cli update-pose subcommand should forward parsed options to the core update helper."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    project_dir.mkdir()
    new_pose_dir.mkdir()

    captured = {}

    def fake_update_project_pose_in_place(
        project_dir_arg,
        new_pose_dir_arg,
        min_iou,
        *,
        verbose,
        annotate_failures,
        drop_timeline_annotations,
        skip_feature_gen,
        tolerate_orphan_identities,
        match_settings,
        processes,
    ):
        captured.update(
            {
                "match_settings": match_settings,
                "processes": processes,
                "project_dir": project_dir_arg,
                "new_pose_dir": new_pose_dir_arg,
                "min_iou": min_iou,
                "verbose": verbose,
                "annotate_failures": annotate_failures,
                "drop_timeline_annotations": drop_timeline_annotations,
                "skip_feature_gen": skip_feature_gen,
                "tolerate_orphan_identities": tolerate_orphan_identities,
            }
        )
        return 3, 1, project_dir / ".backup" / "update_pose_test.zip", "skipped_by_option"

    monkeypatch.setattr(
        update_pose,
        "update_project_pose_in_place",
        fake_update_project_pose_in_place,
    )

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "update-pose",
            str(project_dir),
            str(new_pose_dir),
            "--min-iou-thresh",
            "0.75",
            "--min-mask-iou",
            "0.6",
            "--match-by",
            "segmentation",
            "--no-split-blocks",
            "--min-run-frames",
            "5",
            "-p",
            "3",
            "--verbose",
            "--annotate-failures",
            "--drop-timeline-annotations",
            "--skip-feature-gen",
            "--tolerate-orphan-identities",
        ],
    )

    assert result.exit_code == 0
    assert captured == {
        "project_dir": project_dir,
        "new_pose_dir": new_pose_dir,
        "min_iou": 0.75,
        "match_settings": MatchSettings(
            min_bbox_iou=0.75,
            min_mask_iou=0.6,
            match_by=MatchMetric.SEGMENTATION,
            split_blocks=False,
            min_run_frames=5,
        ),
        "processes": 3,
        "verbose": True,
        "annotate_failures": True,
        "drop_timeline_annotations": True,
        "skip_feature_gen": True,
        "tolerate_orphan_identities": True,
    }
    assert "Backup archive:" in result.output
    assert "Pose update summary: 3 label parts assigned, 1 label parts skipped" in result.output
    assert "Feature regeneration: skipped (--skip-feature-gen)." in result.output


def test_load_preexisting_window_sizes_returns_explicit_project_values(tmp_path):
    """Feature regeneration should use only explicit window sizes already stored on disk."""
    project_dir = tmp_path / "project"
    project_file = project_dir / "jabs" / "project.json"
    project_file.parent.mkdir(parents=True)
    project_file.write_text('{"window_sizes": [2, 5, 10]}')

    assert update_pose._load_preexisting_window_sizes(project_dir) == (2, 5, 10)


def test_load_preexisting_window_sizes_returns_empty_when_missing(tmp_path):
    """Missing window sizes in project.json should mean no automatic feature regeneration."""
    project_dir = tmp_path / "project"
    project_file = project_dir / "jabs" / "project.json"
    project_file.parent.mkdir(parents=True)
    project_file.write_text("{}")

    assert update_pose._load_preexisting_window_sizes(project_dir) == ()


def test_regenerate_features_after_update_calls_run_initialize_project(tmp_path, monkeypatch):
    """Automatic regeneration should call the shared jabs-init implementation directly."""
    project_dir = tmp_path / "project"
    backup_path = project_dir / ".backup" / "update_pose_test.zip"

    captured = {}

    def fake_run_initialize_project(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        update_pose,
        "run_initialize_project",
        fake_run_initialize_project,
    )

    status = update_pose._regenerate_features_after_update(
        project_dir,
        (2, 5),
        backup_path,
        skip_feature_gen=False,
    )

    assert status == "regenerated"
    assert captured == {
        "force": False,
        "processes": update_pose.DEFAULT_PROCESSES,
        "window_sizes": (2, 5),
        "force_pixel_distances": False,
        "metadata_path": None,
        "skip_feature_generation": False,
        "project_dir": project_dir,
    }


def test_inject_consistent_pose_model_metadata_merges_into_project(tmp_path):
    """Consistent replacement pose metadata should be merged into project metadata."""
    metadata = {
        "detection_model_name": "detector:backbone",
        "detection_max_instances": 4,
        "pose_model_name": "pose:backbone",
    }
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    _write_pose_file_with_metadata(pose_a, metadata)
    _write_pose_file_with_metadata(pose_b, metadata)
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    returned = update_pose._inject_consistent_pose_model_metadata(project)

    assert returned == metadata
    project.settings_manager.set_project_metadata.assert_called_once_with(
        {"project": metadata},
        replace=False,
    )


def test_inject_consistent_pose_model_metadata_warns_when_missing(tmp_path, capsys):
    """Missing metadata across the whole replacement pose set should only warn."""
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    _write_pose_file_with_metadata(pose_a)
    _write_pose_file_with_metadata(pose_b)
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    returned = update_pose._inject_consistent_pose_model_metadata(project)

    assert returned is None
    project.settings_manager.set_project_metadata.assert_not_called()
    assert "missing model_metadata_json" in capsys.readouterr().err


def test_inject_consistent_pose_model_metadata_rejects_mixed_presence(tmp_path):
    """Replacement pose metadata must be present for every video or none of them."""
    metadata = {"pose_model_name": "pose:backbone"}
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    _write_pose_file_with_metadata(pose_a, metadata)
    _write_pose_file_with_metadata(pose_b)
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    with pytest.raises(ValueError, match="inconsistent model metadata presence"):
        update_pose._inject_consistent_pose_model_metadata(project)


def test_inject_consistent_pose_model_metadata_rejects_mismatch(tmp_path):
    """Replacement pose metadata should fail when files disagree."""
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    _write_pose_file_with_metadata(pose_a, {"pose_model_name": "pose:a"})
    _write_pose_file_with_metadata(pose_b, {"pose_model_name": "pose:b"})
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    with pytest.raises(ValueError, match="inconsistent model metadata"):
        update_pose._inject_consistent_pose_model_metadata(project)


def test_inject_consistent_pose_model_metadata_allows_non_whitelist_differences(tmp_path):
    """Differences outside the whitelist should not block metadata injection."""
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    metadata_a = {
        "pose_model_name": "pose:a",
        "pose_model_version": "1.0.0",
        "detection_model_name": "detector:a",
        "detection_model_version": "2.0.0",
        "config_files": ["a.yaml"],
    }
    metadata_b = {
        "pose_model_name": "pose:a",
        "pose_model_version": "1.0.0",
        "detection_model_name": "detector:a",
        "detection_model_version": "2.0.0",
        "config_files": ["b.yaml"],
    }
    _write_pose_file_with_metadata(pose_a, metadata_a)
    _write_pose_file_with_metadata(pose_b, metadata_b)
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    returned = update_pose._inject_consistent_pose_model_metadata(project)

    assert returned == metadata_a
    project.settings_manager.set_project_metadata.assert_called_once_with(
        {"project": metadata_a},
        replace=False,
    )


def test_inject_consistent_pose_model_metadata_rejects_inconsistent_missing_whitelist_key(
    tmp_path,
):
    """A whitelisted key must be either present for every file or absent for every file."""
    pose_a = tmp_path / "video1_pose_est_v8.h5"
    pose_b = tmp_path / "video2_pose_est_v8.h5"
    _write_pose_file_with_metadata(
        pose_a,
        {
            "pose_model_name": "pose:a",
            "detection_model_name": "detector:a",
            "detection_model_version": "2.0.0",
        },
    )
    _write_pose_file_with_metadata(
        pose_b,
        {
            "pose_model_name": "pose:a",
            "pose_model_version": "1.0.0",
            "detection_model_name": "detector:a",
            "detection_model_version": "2.0.0",
        },
    )
    project = _make_metadata_project({"video1.avi": pose_a, "video2.avi": pose_b})

    with pytest.raises(ValueError, match="pose_model_version"):
        update_pose._inject_consistent_pose_model_metadata(project)


def test_update_project_pose_in_place_uses_preexisting_window_sizes_for_feature_regen(
    tmp_path, monkeypatch
):
    """The live update flow should pass raw on-disk window sizes into feature regeneration.

    It should also run its steps in a safe order: backup before the live project is modified,
    and feature regeneration only after the update is applied.
    """
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    project_file = project_dir / "jabs" / "project.json"
    project_file.parent.mkdir(parents=True)
    project_file.write_text('{"window_sizes": [2, 5]}')
    new_pose_dir.mkdir()

    captured = {}
    sequence = []

    monkeypatch.setattr(
        update_pose,
        "_preflight_update_inputs",
        lambda *_args, **_kwargs: (
            sequence.append("preflight")
            or (
                ["video1.avi"],
                {"video1.avi": new_pose_dir / "video1_pose_est_v8.h5"},
                set(),
                {"video1.avi": 2},
                {},
            )
        ),
    )

    def fake_create_backup_archive(project_dir_arg, videos_arg):
        sequence.append("backup")
        captured["backup_project_dir"] = project_dir_arg
        captured["backup_videos"] = videos_arg
        return project_dir_arg / ".backup" / "update_pose_test.zip"

    monkeypatch.setattr(update_pose, "_create_backup_archive", fake_create_backup_archive)
    monkeypatch.setattr(
        update_pose, "_seed_stage_project", lambda *_args, **_kwargs: sequence.append("seed")
    )
    monkeypatch.setattr(
        update_pose,
        "Project",
        lambda *args, **kwargs: SimpleNamespace(project_paths=SimpleNamespace()),
    )
    monkeypatch.setattr(
        update_pose, "_inject_consistent_pose_model_metadata", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        update_pose,
        "_require_staged_poses_open",
        lambda *_args, **_kwargs: sequence.append("open-staged"),
    )
    monkeypatch.setattr(
        update_pose,
        "_run_staged_label_remap",
        lambda *_args, **_kwargs: (sequence.append("remap") or (3, 1)),
    )
    monkeypatch.setattr(
        update_pose, "_refresh_project_identity_counts", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        update_pose, "_apply_live_update", lambda *_args, **_kwargs: sequence.append("apply")
    )

    def fake_regenerate_features_after_update(
        project_dir_arg,
        window_sizes_arg,
        backup_path_arg,
        skip_feature_gen_arg,
        processes,
    ):
        sequence.append("regen")
        captured["regen_processes"] = processes
        captured["regen_project_dir"] = project_dir_arg
        captured["regen_window_sizes"] = window_sizes_arg
        captured["regen_backup_path"] = backup_path_arg
        captured["regen_skip_feature_gen"] = skip_feature_gen_arg
        return "regenerated"

    monkeypatch.setattr(
        update_pose,
        "_regenerate_features_after_update",
        fake_regenerate_features_after_update,
    )

    total_success, total_skipped, backup_path, feature_regen_status = (
        update_pose.update_project_pose_in_place(
            project_dir,
            new_pose_dir,
            min_iou=0.5,
            processes=3,
        )
    )

    assert (total_success, total_skipped) == (3, 1)
    assert backup_path == project_dir / ".backup" / "update_pose_test.zip"
    assert feature_regen_status == "regenerated"
    assert captured == {
        "backup_project_dir": project_dir.resolve(),
        "backup_videos": ["video1.avi"],
        "regen_project_dir": project_dir.resolve(),
        "regen_window_sizes": (2, 5),
        "regen_backup_path": project_dir.resolve() / ".backup" / "update_pose_test.zip",
        "regen_skip_feature_gen": False,
        "regen_processes": 3,
    }
    # Preflight must run before backup, backup before the live project is modified,
    # seed before remap, remap before apply, and feature regeneration after apply.
    assert sequence.index("preflight") < sequence.index("backup")
    assert sequence.index("backup") < sequence.index("apply")
    assert sequence.index("seed") < sequence.index("remap")
    assert sequence.index("open-staged") < sequence.index("remap")
    assert sequence.index("remap") < sequence.index("apply")
    assert sequence.index("apply") < sequence.index("regen")


def test_remap_labels_for_video_remaps_timeline_annotations():
    """Timeline annotations should be preserved and identity-scoped annotations remapped."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1], {1: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=2,
            tag="global_note",
            color="#ffffff",
            description="global",
            identity_index=None,
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=3,
            end=4,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=0,
            display_identity="id-0",
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    assert success_count == 0
    assert skipped_count == 0
    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == [
        {
            "start": 1,
            "end": 2,
            "tag": "global_note",
            "color": "#ffffff",
            "description": "global",
        },
        {
            "start": 3,
            "end": 4,
            "tag": "identity_note",
            "color": "#ff0000",
            "description": "identity",
            "identity": 1,
        },
    ]


@pytest.mark.parametrize("split_blocks", [False, True])
def test_remap_of_annotations_past_the_last_pose_frame(
    capsys: pytest.CaptureFixture[str], split_blocks: bool
) -> None:
    """A video can be longer than its pose, whose frames are all an identity can be matched on."""
    boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    source_project, dest_project = MagicMock(), MagicMock()
    source_project.load_pose_est.return_value = _make_pose([0], {0: boxes})
    dest_project.load_pose_est.return_value = _make_pose([1], {1: boxes})
    notes = [
        {"start": start, "end": end, "tag": tag, "color": "#ff0000", "identity": 0}
        for start, end, tag in ((7, 14, "across"), (12, 14, "after"))
    ]
    source_project.video_manager.load_video_labels.return_value = VideoLabels.load(
        {"file": "video1.avi", "num_frames": 10, "labels": {}, "annotations": notes}
    )

    update_pose._remap_labels_for_video(
        "video1.avi",
        source_project,
        dest_project,
        min_iou=0.5,
        match_settings=MatchSettings(split_blocks=split_blocks),
    )

    saved = dest_project.save_annotations.call_args[0][0].timeline_annotations.serialize()
    assert [(a["start"], a["end"], a["tag"], a["identity"]) for a in saved] == [
        (7, 9, "across", 1)
    ]
    assert "tag=after" in capsys.readouterr().err


def test_remap_labels_for_video_skips_unmatched_identity_annotation(capsys):
    """Identity-scoped timeline annotations should warn and be skipped when no match meets IoU."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[50.0, 50.0], [60.0, 60.0]]] * 10)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1], {1: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=3,
            end=4,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=0,
            display_identity="id-0",
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    assert success_count == 0
    assert skipped_count == 0
    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == []

    stderr = capsys.readouterr().err
    assert "annotation tag=identity_note src_id=0 frames=3-4" in stderr
    assert "Skipping annotation." in stderr


def test_remap_labels_for_video_suppresses_duplicate_annotations():
    """Duplicate remapped annotations should only be written once."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)

    source_pose = _make_pose([0, 1], {0: src_boxes, 1: src_boxes})
    dest_pose = _make_pose([2], {2: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=3,
            end=4,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=0,
            display_identity="id-0",
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=3,
            end=4,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=1,
            display_identity="id-1",
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    assert success_count == 0
    assert skipped_count == 0
    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == [
        {
            "start": 3,
            "end": 4,
            "tag": "identity_note",
            "color": "#ff0000",
            "description": "identity",
            "identity": 2,
        }
    ]


def test_remap_labels_for_video_preserves_annotation_ids_and_extras() -> None:
    """Remapping keeps IDs and extras, allows same-span IDs, and mints IDs on splits."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    absent = np.full_like(src_boxes, np.nan)
    frame_idx = np.arange(10)[:, None, None]
    dst_box_a = np.where(frame_idx < 5, src_boxes, absent)
    dst_box_b = np.where(frame_idx >= 5, src_boxes, absent)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1, 2], {1: dst_box_a, 2: dst_box_b})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=0,
            end=2,
            tag="global_note",
            color="#ffffff",
            description="global",
            id="id-global",
            extras={"author": "vkumar"},
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=3,
            tag="shake",
            color="#111111",
            description="first id",
            identity_index=0,
            id="id-same-1",
            extras={"custom": 1},
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=3,
            tag="shake",
            color="#111111",
            description="second id",
            identity_index=0,
            id="id-same-2",
            extras={"custom": 2},
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=8,
            tag="split_note",
            color="#222222",
            description="spans handoff",
            identity_index=0,
            id="id-split-src",
            extras={"author": "split_user"},
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    entries = saved_labels.timeline_annotations.serialize()
    by_tag = {}
    for entry in entries:
        by_tag.setdefault(entry["tag"], []).append(entry)

    assert len(by_tag["global_note"]) == 1
    assert by_tag["global_note"][0]["id"] == "id-global"
    assert by_tag["global_note"][0]["author"] == "vkumar"

    same_ids = {e["id"]: e for e in by_tag["shake"]}
    assert set(same_ids) == {"id-same-1", "id-same-2"}
    assert same_ids["id-same-1"]["identity"] == 1
    assert same_ids["id-same-1"]["custom"] == 1
    assert same_ids["id-same-2"]["identity"] == 1
    assert same_ids["id-same-2"]["custom"] == 2

    split_entries = sorted(by_tag["split_note"], key=lambda e: e["start"])
    assert len(split_entries) == 2
    assert [(e["start"], e["end"], e["identity"]) for e in split_entries] == [
        (1, 4, 1),
        (5, 8, 2),
    ]
    assert split_entries[0]["id"] != split_entries[1]["id"]
    assert all(e["id"] != "id-split-src" for e in split_entries)
    assert all(e["author"] == "split_user" for e in split_entries)


def test_remap_labels_for_video_skips_orphan_and_invalid_timeline_identities(capsys) -> None:
    """Out-of-range, negative, and bool timeline annotation identities warn and skip."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)

    source_pose = _make_pose([0], {0: src_boxes}, num_identities=1)
    dest_pose = _make_pose([0], {0: dst_boxes}, num_identities=1)

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1, end=2, tag="valid_note", color="#111111", identity_index=0, id="valid-id"
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1, end=2, tag="orphan_note", color="#222222", identity_index=2, id="orphan-id"
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1, end=2, tag="neg_note", color="#333333", identity_index=-1
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1, end=2, tag="bool_note", color="#444444", identity_index=True
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert [e["id"] for e in saved_labels.timeline_annotations.serialize()] == ["valid-id"]
    stderr = capsys.readouterr().err
    assert "tag=orphan_note src_id=2 not present in source pose" in stderr
    assert "tag=neg_note" in stderr and "invalid identity -1" in stderr
    assert "tag=bool_note" in stderr and "invalid identity True" in stderr


def test_remap_labels_for_video_keeps_id_when_split_has_single_accepted_run() -> None:
    """A 2-run split where only 1 run meets IoU preserves the original annotation ID."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    absent = np.full_like(src_boxes, np.nan)
    low_iou_boxes = np.array([[[0.0, 0.0], [5.0, 5.0]]] * 10)
    frame_idx = np.arange(10)[:, None, None]
    dst_box_a = np.where(frame_idx < 5, src_boxes, absent)
    dst_box_b = np.where(frame_idx >= 5, low_iou_boxes, absent)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1, 2], {1: dst_box_a, 2: dst_box_b})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=8,
            tag="partial_split",
            color="#112233",
            identity_index=0,
            id="id-partial-orig",
            extras={"author": "alice"},
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
    )

    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == [
        {
            "start": 1,
            "end": 4,
            "tag": "partial_split",
            "color": "#112233",
            "identity": 1,
            "id": "id-partial-orig",
            "author": "alice",
        }
    ]


def test_remap_labels_for_video_drops_source_timeline_annotations():
    """Existing source timeline annotations should be discarded when requested."""
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1], {1: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=1,
            end=2,
            tag="global_note",
            color="#ffffff",
            description="global",
            identity_index=None,
        )
    )
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=3,
            end=4,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=0,
            display_identity="id-0",
        )
    )

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        drop_timeline_annotations=True,
    )

    assert success_count == 0
    assert skipped_count == 0
    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == []


@pytest.mark.parametrize(
    ("videos", "expected_videos"),
    [(["a.avi"], ["a.avi"]), (None, ["a.avi", "b.avi"])],
    ids=["explicit-videos-list", "falls-back-to-source-videos"],
)
def test_run_staged_label_remap_iterates_expected_videos(
    monkeypatch: pytest.MonkeyPatch,
    videos: list[str] | None,
    expected_videos: list[str],
) -> None:
    """``_run_staged_label_remap`` iterates ``videos`` when given, else the source project's videos.

    Args:
        monkeypatch: Fixture used to stub the per-video remap.
        videos: Value passed as ``videos``; ``None`` omits the explicit list.
        expected_videos: Videos the per-video remap should be called with, in order.
    """
    captured = []

    def fake_remap(video, *_args, **_kwargs):
        captured.append(video)
        return (1, 0)

    monkeypatch.setattr(update_pose, "_remap_labels_for_video", fake_remap)

    label_source_project = MagicMock()
    label_source_project.video_manager.videos = ["a.avi", "b.avi"]
    label_dest_project = MagicMock()

    success, skipped = update_pose._run_staged_label_remap(
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        verbose=False,
        annotate_failures=False,
        drop_timeline_annotations=False,
        videos=videos,
    )

    assert captured == expected_videos
    assert (success, skipped) == (len(expected_videos), 0)


def test_remap_labels_for_video_failure_tag_fits_within_max_tag_len():
    """Failure tags (behavior and not-behavior) must satisfy the timeline-annotation tag rule.

    Without this constraint the failure annotation would be written to disk but
    silently dropped on the next load (``TimelineAnnotations.load`` rejects tags
    longer than ``MAX_TAG_LEN`` or with invalid characters). The description phrase
    customization should not influence the tag itself.
    """
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[50.0, 50.0], [60.0, 60.0]]] * 10)

    source_pose = _make_pose([0], {0: src_boxes})
    dest_pose = _make_pose([1], {1: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    track_labels = source_labels.get_track_labels("0", "Grooming")
    track_labels.label_behavior(3, 4)
    track_labels.label_not_behavior(6, 7)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
        failure_description_phrase="label update",
    )

    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    annotations = saved_labels.timeline_annotations.serialize()
    # one failure annotation for the behavior block and one for the not-behavior block
    assert len(annotations) == 2
    assert all(is_valid_tag(annotation["tag"]) for annotation in annotations)
    # a reload keeps every failure annotation instead of dropping any for an invalid tag
    assert len(TimelineAnnotations.load(annotations)) == len(annotations)
    assert all(
        "label remap failed during label update" in annotation["description"]
        for annotation in annotations
    )


def test_orphan_identities_detects_label_track_identities():
    """Label track identities at or above num_identities are reported."""
    block = [{"start": 1, "end": 2, "present": True}]
    document, _ = from_v1(
        {
            "file": "video1.avi",
            "num_frames": 10,
            "unfragmented_labels": {
                "0": {"Grooming": block},
                "2": {"Grooming": block},
                "3": {"Grooming": block},
            },
            "labels": {},
        }
    )

    assert update_pose._orphan_identities(document, 2) == [2, 3]


def test_orphan_identities_ignores_identities_without_labels():
    """An identity entry with no blocks has no labels to remap, so it is not an orphan."""
    document, _ = from_v1(
        {
            "file": "video1.avi",
            "num_frames": 10,
            "unfragmented_labels": {"0": {"Grooming": []}, "2": {"Grooming": []}},
            "labels": {},
        }
    )

    assert update_pose._orphan_identities(document, 2) == []


def test_orphan_identities_detects_timeline_annotation_identity():
    """Identity-scoped timeline annotation entries are also checked."""
    document, _ = from_v1(
        {
            "file": "video1.avi",
            "num_frames": 10,
            "labels": {},
            "annotations": [
                {"start": 1, "end": 2, "tag": "note", "color": "#fff"},
                {"start": 3, "end": 4, "tag": "n", "color": "#fff", "identity": 0},
                {"start": 5, "end": 6, "tag": "n", "color": "#fff", "identity": 5},
            ],
        }
    )

    assert update_pose._orphan_identities(document, 2) == [5]


def test_orphan_identities_ignores_bool_and_negative_identities() -> None:
    """Boolean and negative identity values in annotations are ignored by orphan scan."""
    document, _ = from_v1(
        {
            "file": "video1.avi",
            "num_frames": 10,
            "labels": {},
            "annotations": [
                {"start": 0, "end": 1, "tag": "n", "color": "#fff", "identity": True},
                {"start": 2, "end": 3, "tag": "n", "color": "#fff", "identity": -2},
                {"start": 4, "end": 5, "tag": "n", "color": "#fff", "identity": 3},
            ],
        }
    )
    assert update_pose._orphan_identities(document, 1) == [3]


def test_orphan_identities_handles_clean_labels():
    """Consistent labels yield an empty list."""
    block = [{"start": 1, "end": 2, "present": False}]
    document, _ = from_v1(
        {
            "file": "video1.avi",
            "num_frames": 10,
            "unfragmented_labels": {"0": {"Grooming": block}, "1": {"Grooming": block}},
            "labels": {},
        }
    )

    assert update_pose._orphan_identities(document, 2) == []


def test_preflight_reports_unreadable_live_labels(tmp_path, monkeypatch):
    """Labels that cannot be read stop the update at preflight, naming the video."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (new_pose_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text("{}")  # no file or num_frames
    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 10)
    )

    with pytest.raises(ValueError, match=r"video1\.avi live labels cannot be read"):
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)


def test_handle_orphan_identities_raises_by_default_listing_every_offender():
    """The composite error must list every video and identity, not just the first."""
    issues = [
        ("video1.avi", 2, [2, 3]),
        ("video2.avi", 3, [4]),
    ]

    with pytest.raises(ValueError) as excinfo:
        update_pose._handle_orphan_identities(issues, source_label="source")

    msg = str(excinfo.value)
    assert "video1.avi" in msg
    assert "video2.avi" in msg
    assert "identity 2, 3" in msg
    assert "identity 4" in msg
    # Should describe the remediation, not just the problem.
    assert "Clean up" in msg or "clean up" in msg
    # Should mention the escape-hatch flag so users discover it from the error.
    assert "--tolerate-orphan-identities" in msg


def test_handle_orphan_identities_warns_when_tolerated(capsys):
    """With ``tolerate=True``, issues are reported via stderr and execution continues."""
    issues = [("video1.avi", 2, [2, 3])]

    update_pose._handle_orphan_identities(issues, source_label="source", tolerate=True)

    stderr = capsys.readouterr().err
    assert "WARNING" in stderr
    assert "video1.avi" in stderr
    assert "identity 2, 3" in stderr
    assert "--tolerate-orphan-identities" in stderr


def test_handle_orphan_identities_noop_when_empty(capsys: pytest.CaptureFixture[str]) -> None:
    """No exception, no output, regardless of tolerate."""
    update_pose._handle_orphan_identities([])
    update_pose._handle_orphan_identities([], tolerate=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_handle_orphan_identities_message_handles_zero_identities():
    """A pose with ``num_identities == 0`` must not render an inverted range."""
    issues = [("video1.avi", 0, [0, 1])]

    with pytest.raises(ValueError) as excinfo:
        update_pose._handle_orphan_identities(issues, source_label="source")

    msg = str(excinfo.value)
    assert "pose has 0 identities" in msg
    assert "no valid indices" in msg
    # Guard against a regression to the "0 to -1" phrasing.
    assert "-1" not in msg


def test_preflight_update_inputs_raises_on_orphan_source_identities(tmp_path, monkeypatch):
    """Preflight must abort before any mutation when source labels reference orphans."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()

    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (new_pose_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text(
        _v1_labels(
            "video1.avi",
            unfragmented_labels={
                "0": {"Grooming": [{"start": 1, "end": 2, "present": True}]},
                "2": {"Grooming": [{"start": 3, "end": 4, "present": True}]},
            },
        )
    )

    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader,
        "get_nframes_from_file",
        staticmethod(lambda _path: 10),
    )

    with pytest.raises(ValueError, match=r"video1\.avi.*identity 2"):
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)


def test_preflight_update_inputs_tolerates_orphans_and_warns(tmp_path, monkeypatch, capsys):
    """``tolerate_orphan_identities=True`` swaps the preflight error for a warning."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()

    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    (project_dir / "video1_pose_est_v8.h5").touch()
    (new_pose_dir / "video1_pose_est_v8.h5").touch()
    (annotations_dir / "video1.json").write_text(
        _v1_labels(
            "video1.avi",
            unfragmented_labels={
                "0": {"Grooming": [{"start": 1, "end": 2, "present": True}]},
                "2": {"Grooming": [{"start": 3, "end": 4, "present": True}]},
            },
        )
    )

    monkeypatch.setattr(update_pose, "scan_pose_metadata", _fake_scan(frames=10, identities=2))
    monkeypatch.setattr(
        update_pose.VideoReader,
        "get_nframes_from_file",
        staticmethod(lambda _path: 10),
    )

    videos, _, live_annotations, *_ = update_pose._preflight_update_inputs(
        project_dir, new_pose_dir, tolerate_orphan_identities=True
    )

    assert videos == ["video1.avi"]
    assert "video1.avi" in live_annotations

    stderr = capsys.readouterr().err
    assert "WARNING" in stderr
    assert "identity 2" in stderr


def test_remap_labels_for_video_inline_guard_skips_orphan_blocks(capsys):
    """When preflight is tolerated, the inline guard skips orphan (identity, behavior) pairs.

    Without the guard, ``_find_best_identity`` would crash on
    ``_bboxes_for_identity(src_pose, src_identity)`` for any out-of-range source
    identity. The guard preserves all valid identities' blocks and reports a
    single warning per skipped pair.
    """
    src_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)
    dst_boxes = np.array([[[0.0, 0.0], [10.0, 10.0]]] * 10)

    source_pose = _make_pose([0, 1], {0: src_boxes, 1: src_boxes}, num_identities=2)
    dest_pose = _make_pose([0, 1, 2], {0: dst_boxes, 1: dst_boxes, 2: dst_boxes})

    source_labels = VideoLabels("video1.avi", 10)
    source_labels.get_track_labels("0", "Grooming").label_behavior(1, 2)
    orphan_track = source_labels.get_track_labels("2", "Grooming")
    orphan_track.label_behavior(3, 4)
    orphan_track.label_not_behavior(5, 6)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose

    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
    )

    assert success_count == 1
    assert skipped_count == 2

    stderr = capsys.readouterr().err
    assert "src_id=2 not present in source pose" in stderr
    assert "behavior=Grooming" in stderr

    # No failure annotation is written for the orphan blocks even with
    # --annotate-failures, since the root cause is in source.
    saved_labels = label_dest_project.save_annotations.call_args[0][0]
    assert saved_labels.timeline_annotations.serialize() == []


def test_apply_live_update_replaces_pose_set_and_clears_derived_files(tmp_path):
    """Applying a staged pose update should replace annotations/project metadata and swap the pose set."""
    project_dir = tmp_path / "project"
    live_annotations_dir = project_dir / "jabs" / "annotations"
    live_predictions_dir = project_dir / "jabs" / "predictions"
    live_cache_dir = project_dir / "jabs" / "cache"
    live_annotations_dir.mkdir(parents=True)
    live_predictions_dir.mkdir(parents=True)
    live_cache_dir.mkdir(parents=True)

    live_annotation = live_annotations_dir / "video1.json"
    live_annotation.write_text('{"live": 1}')
    live_project_file = project_dir / "jabs" / "project.json"
    live_project_file.write_text('{"behavior": {"Walk": {}, "Rear": {}}}')
    (project_dir / "video1_pose_est_v8.h5").write_text("old-v8")
    (project_dir / "video1_pose_est_v6.h5").write_text("old-v6")
    (live_predictions_dir / "video1.h5").write_text("prediction")
    (live_cache_dir / "cache.bin").write_text("cache")

    stage_root = tmp_path / "stage"
    staged_annotations_dir = stage_root / "jabs" / "annotations"
    staged_annotations_dir.mkdir(parents=True)
    staged_annotation = staged_annotations_dir / "video1.json"
    staged_annotation.write_text('{"staged": 1}')
    staged_project_file = stage_root / "jabs" / "project.json"
    staged_project_file.write_text('{"behavior": {"Walk": {}}, "staged": 1}')

    new_pose_dir = tmp_path / "new_pose"
    new_pose_dir.mkdir()
    replacement_pose = new_pose_dir / "video1_pose_est_v7.h5"
    replacement_pose.write_text("new-v7")

    label_dest_project = SimpleNamespace(
        annotation_store=LocalAnnotationStore(staged_annotations_dir),
        project_paths=SimpleNamespace(project_file=staged_project_file),
    )

    update_pose._apply_live_update(
        project_dir,
        label_dest_project,
        ["video1.avi"],
        {"video1.avi": replacement_pose},
        {"video1.avi"},
        project_dir / ".backup" / "update_pose_test.zip",
        {"behavior": {"Walk": {}}},
    )

    assert json.loads(live_annotation.read_text()) == {"staged": 1}
    assert json.loads(live_project_file.read_text()) == {
        "behavior": {"Walk": {}, "Rear": {}},
        "staged": 1,
        "window_sizes": [5],
    }
    assert not (project_dir / "video1_pose_est_v8.h5").exists()
    assert not (project_dir / "video1_pose_est_v6.h5").exists()
    assert (project_dir / "video1_pose_est_v7.h5").read_text() == "new-v7"
    assert not live_predictions_dir.exists()
    assert not live_cache_dir.exists()


def test_restore_cleanup_paths_includes_created_pose_and_annotation(tmp_path):
    """Cleanup path calculation should include files the failed apply may have created."""
    project_dir = tmp_path / "project"
    staged_annotations_dir = tmp_path / "stage" / "jabs" / "annotations"
    staged_annotations_dir.mkdir(parents=True)
    (staged_annotations_dir / "video1.json").write_text("staged-annotation")

    replacement_pose = tmp_path / "new_pose" / "video1_pose_est_v7.h5"
    replacement_pose.parent.mkdir(parents=True)
    replacement_pose.write_text("new-v7")

    cleanup_paths = update_pose._restore_cleanup_paths(
        project_dir,
        ["video1.avi"],
        {"video1.avi": replacement_pose},
        LocalAnnotationStore(staged_annotations_dir),
        LocalAnnotationStore(project_dir / "jabs" / "annotations"),
    )

    assert cleanup_paths == [
        project_dir / "jabs" / "annotations" / "video1.json",
        project_dir / "video1_pose_est_v7.h5",
    ]


def test_apply_live_update_failure_prints_cleanup_and_restore_instructions(
    tmp_path, monkeypatch, capsys
):
    """A failed live apply should print cleanup steps for newly created files before restore."""
    project_dir = tmp_path / "project"
    live_annotations_dir = project_dir / "jabs" / "annotations"
    live_predictions_dir = project_dir / "jabs" / "predictions"
    live_annotations_dir.mkdir(parents=True)
    live_predictions_dir.mkdir(parents=True)

    (project_dir / "jabs" / "project.json").write_text('{"behavior": {"Walk": {}, "Rear": {}}}')
    (project_dir / "video1_pose_est_v8.h5").write_text("old-v8")
    (live_predictions_dir / "video1.h5").write_text("prediction")

    stage_root = tmp_path / "stage"
    staged_annotations_dir = stage_root / "jabs" / "annotations"
    staged_annotations_dir.mkdir(parents=True)
    (staged_annotations_dir / "video1.json").write_text('{"staged": 1}')
    staged_project_file = stage_root / "jabs" / "project.json"
    staged_project_file.write_text('{"behavior": {"Walk": {}}, "staged": 1}')

    new_pose_dir = tmp_path / "new_pose"
    new_pose_dir.mkdir()
    replacement_pose = new_pose_dir / "video1_pose_est_v7.h5"
    replacement_pose.write_text("new-v7")

    label_dest_project = SimpleNamespace(
        annotation_store=LocalAnnotationStore(staged_annotations_dir),
        project_paths=SimpleNamespace(project_file=staged_project_file),
    )

    def fail_rmtree(_path):
        raise RuntimeError("boom")

    monkeypatch.setattr(update_pose.shutil, "rmtree", fail_rmtree)

    with pytest.raises(SystemExit):
        update_pose._apply_live_update(
            project_dir,
            label_dest_project,
            ["video1.avi"],
            {"video1.avi": replacement_pose},
            set(),
            project_dir / ".backup" / "update_pose_test.zip",
            {"behavior": {"Walk": {}}},
        )

    stderr = capsys.readouterr().err
    assert "boom" in stderr
    assert "rm -f" in stderr
    assert "video1_pose_est_v7.h5" in stderr
    assert "jabs/annotations/video1.json" in stderr
    assert "unzip -o .backup/update_pose_test.zip" in stderr


def _diagonal_band(n: int, *, anti: bool = False) -> np.ndarray:
    """A thin diagonal band filling the n x n box from corner to corner."""
    band = np.array([[0, 0], [3, 0], [n, n - 3], [n, n], [n - 3, n], [0, 3]], dtype=np.int32)
    if anti:
        band[:, 0] = n - band[:, 0]
    return band


def _padded_windows(seg: npt.NDArray[np.integer]) -> list[SegmentationWindow]:
    """One segmentation window from -1 padded (frames, contours, vertices, 2) contours.

    A slot holds a contour when its first x is not -1; its points are the leading ones
    before the first -1 x. The fakes pack their contours first already.
    """
    padding = seg[..., 0] == -1
    exists = ~padding[..., 0]
    lengths = np.where(padding.any(axis=-1), padding.argmax(axis=-1), seg.shape[2])
    return [
        SegmentationWindow(
            contours=seg.astype(np.int32),
            contour_count=exists.sum(axis=-1).astype(np.uint32),
            contour_length=np.where(exists, lengths, 0).astype(np.uint32),
            external_flag=None,
            start=0,
        )
    ]


def _make_seg_pose(boxes_by_identity, bands_by_identity):
    """Build a v8-style pose fake with bounding boxes and one mask contour per frame."""
    pose = _make_pose(list(boxes_by_identity), boxes_by_identity)
    num_frames = pose.num_frames
    seg = {
        identity: np.broadcast_to(band, (num_frames, 1, *band.shape)).copy()
        for identity, band in bands_by_identity.items()
    }
    pose.has_segmentation = True
    pose.iter_segmentation = lambda identity, block=300: _padded_windows(seg[identity])
    return pose


def test_remap_labels_for_video_prefers_segmentation_and_reports_disagreement(capsys):
    """Segmentation decides the identity; disagreeing boxes warn and, if asked, annotate."""
    frames = 10
    box = np.array([[[0.0, 0.0], [40.0, 40.0]]] * frames)
    shifted_box = np.array([[[2.0, 2.0], [42.0, 42.0]]] * frames)
    # destination identity 1 has exactly the source's box but lies along the other
    # diagonal; identity 0 has the source's mask with a slightly offset box
    source_pose = _make_seg_pose({0: box}, {0: _diagonal_band(40)})
    dest_pose = _make_seg_pose(
        {0: shifted_box, 1: box},
        {0: _diagonal_band(40), 1: _diagonal_band(40, anti=True)},
    )

    source_labels = VideoLabels("video1.avi", frames)
    source_labels.get_track_labels("0", "walk").label_behavior(2, 6)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose
    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
    )

    assert (success_count, skipped_count) == (1, 0)
    saved = label_dest_project.save_annotations.call_args[0][0]
    walk_0 = saved.get_track_labels("0", "walk").get_labels()
    assert np.all(walk_0[2:7] == saved.get_track_labels("0", "walk").Label.BEHAVIOR)
    assert "1" not in {identity for identity, _, _ in saved.iter_identity_behavior_labels()}

    stderr = capsys.readouterr().err
    assert "segmentation and bounding boxes disagree" in stderr
    [annotation] = saved.timeline_annotations.serialize()
    assert annotation["tag"] == "remap-metric-disagreement"
    assert is_valid_tag(annotation["tag"])
    assert (annotation["start"], annotation["end"]) == (2, 6)


def test_remap_labels_for_video_match_by_bbox_keeps_box_only_choice():
    """--match-by bbox assigns the block by bounding boxes alone."""
    frames = 10
    box = np.array([[[0.0, 0.0], [40.0, 40.0]]] * frames)
    shifted_box = np.array([[[2.0, 2.0], [42.0, 42.0]]] * frames)
    source_pose = _make_seg_pose({0: box}, {0: _diagonal_band(40)})
    dest_pose = _make_seg_pose(
        {0: shifted_box, 1: box},
        {0: _diagonal_band(40), 1: _diagonal_band(40, anti=True)},
    )
    source_labels = VideoLabels("video1.avi", frames)
    source_labels.get_track_labels("0", "walk").label_behavior(2, 6)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose
    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        match_settings=MatchSettings(match_by=MatchMetric.BBOX),
    )

    saved = label_dest_project.save_annotations.call_args[0][0]
    assert {identity for identity, _, _ in saved.iter_identity_behavior_labels()} == {"1"}


def test_remap_labels_for_video_splits_block_at_identity_handoff(capsys):
    """A labeled block is split when the destination hands the animal to a new identity."""
    frames = 10
    box = np.array([[[0.0, 0.0], [40.0, 40.0]]] * frames)
    absent = np.full_like(box, np.nan)
    band = _diagonal_band(40)
    source_pose = _make_seg_pose({0: box}, {0: band})
    dest_pose = _make_seg_pose(
        {
            1: np.where(np.arange(frames)[:, None, None] < 5, box, absent),
            2: np.where(np.arange(frames)[:, None, None] >= 5, box, absent),
        },
        {1: band, 2: band},
    )
    seg = {
        1: np.where(np.arange(frames)[:, None, None, None] < 5, band, -1).astype(np.int32),
        2: np.where(np.arange(frames)[:, None, None, None] >= 5, band, -1).astype(np.int32),
    }
    dest_pose.iter_segmentation = lambda identity, block=300: _padded_windows(seg[identity])
    dest_pose.identities = [1, 2]

    source_labels = VideoLabels("video1.avi", frames)
    source_labels.get_track_labels("0", "walk").label_behavior(1, 8)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose
    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
    )

    assert (success_count, skipped_count) == (2, 0)
    saved = label_dest_project.save_annotations.call_args[0][0]
    behavior = saved.get_track_labels("1", "walk").Label.BEHAVIOR
    assert np.flatnonzero(
        saved.get_track_labels("1", "walk").get_labels() == behavior
    ).tolist() == [1, 2, 3, 4]
    assert np.flatnonzero(
        saved.get_track_labels("2", "walk").get_labels() == behavior
    ).tolist() == [5, 6, 7, 8]
    assert "SPLIT:" in capsys.readouterr().out
    [annotation] = saved.timeline_annotations.serialize()
    assert annotation["tag"] == "remap-split"
    assert is_valid_tag(annotation["tag"])
    assert (annotation["start"], annotation["end"]) == (1, 8)


def test_remap_labels_for_video_flags_ambiguous_split(capsys):
    """A block whose best match keeps changing is warned about and tagged for review."""
    frames, run = 24, 4  # destination alternates between identities 1 and 2 every 4 frames
    box = np.array([[[0.0, 0.0], [40.0, 40.0]]] * frames)
    absent = np.full_like(box, np.nan)
    band = _diagonal_band(40)
    owner = (np.arange(frames) // run) % 2 + 1
    source_pose = _make_seg_pose({0: box}, {0: band})
    dest_pose = _make_seg_pose(
        {i: np.where((owner == i)[:, None, None], box, absent) for i in (1, 2)},
        {1: band, 2: band},
    )
    seg = {
        i: np.where((owner == i)[:, None, None, None], band, -1).astype(np.int32) for i in (1, 2)
    }
    dest_pose.iter_segmentation = lambda identity, block=300: _padded_windows(seg[identity])
    dest_pose.identities = [1, 2]

    source_labels = VideoLabels("video1.avi", frames)
    source_labels.get_track_labels("0", "walk").label_behavior(0, frames - 1)

    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose
    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")

    success_count, _ = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
    )

    assert success_count == frames // run
    assert "likely overlapping animals" in capsys.readouterr().err
    [annotation] = label_dest_project.save_annotations.call_args[0][
        0
    ].timeline_annotations.serialize()
    assert annotation["tag"] == "remap-ambiguous-split"
    assert is_valid_tag(annotation["tag"])


def _crossed_projects(source_labels):
    """Projects whose destination boxes favor identity 1 while masks favor identity 0."""
    frames = source_labels.num_frames
    box = np.array([[[0.0, 0.0], [40.0, 40.0]]] * frames)
    shifted_box = np.array([[[2.0, 2.0], [42.0, 42.0]]] * frames)
    source_pose = _make_seg_pose({0: box}, {0: _diagonal_band(40)})
    dest_pose = _make_seg_pose(
        {0: shifted_box, 1: box},
        {0: _diagonal_band(40), 1: _diagonal_band(40, anti=True)},
    )
    label_source_project = MagicMock()
    label_source_project.video_manager.video_path.return_value = Path("video1.avi")
    label_source_project.video_manager.load_video_labels.return_value = source_labels
    label_source_project.load_pose_est.return_value = source_pose
    label_dest_project = MagicMock()
    label_dest_project.video_manager.video_path.return_value = Path("video1.avi")
    label_dest_project.load_pose_est.return_value = dest_pose
    label_dest_project.project_paths.annotations_dir = Path("/tmp/stage-annotations")
    return label_source_project, label_dest_project


def test_disagreement_is_reported_even_when_the_part_is_rejected(capsys):
    """A disagreement on a part that fails its threshold is still warned and annotated."""
    source_labels = VideoLabels("video1.avi", 10)
    source_labels.get_track_labels("0", "walk").label_behavior(2, 6)
    label_source_project, label_dest_project = _crossed_projects(source_labels)

    success_count, skipped_count = update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
        match_settings=MatchSettings(min_mask_iou=1.01),  # nothing can pass
    )

    assert (success_count, skipped_count) == (0, 1)
    stderr = capsys.readouterr().err
    assert "segmentation and bounding boxes disagree" in stderr
    assert "no match accepted" in stderr
    tags = {
        a["tag"]
        for a in label_dest_project.save_annotations.call_args[0][
            0
        ].timeline_annotations.serialize()
    }
    assert {"remap-metric-disagreement", "behavior-remap-failed"} <= tags


def test_identity_annotation_disagreement_is_annotated(capsys):
    """--annotate-failures marks disagreements on identity-scoped timeline annotations too."""
    source_labels = VideoLabels("video1.avi", 10)
    source_labels.add_annotation(
        TimelineAnnotations.Annotation(
            start=2,
            end=6,
            tag="identity_note",
            color="#ff0000",
            description="identity",
            identity_index=0,
            display_identity="id-0",
        )
    )
    label_source_project, label_dest_project = _crossed_projects(source_labels)

    update_pose._remap_labels_for_video(
        "video1.avi",
        label_source_project,
        label_dest_project,
        min_iou=0.5,
        annotate_failures=True,
    )

    annotations = label_dest_project.save_annotations.call_args[0][
        0
    ].timeline_annotations.serialize()
    by_tag = {a["tag"]: a for a in annotations}
    assert by_tag["identity_note"]["identity"] == 0
    assert "remap-metric-disagreement" in by_tag
    assert "segmentation and bounding boxes disagree" in capsys.readouterr().err


class _SerialPool:
    """Stand-in for multiprocessing.Pool that runs the initializer and jobs in-process."""

    def __init__(self, processes, initializer=None, initargs=()):
        self.processes = processes
        if initializer is not None:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, func, iterable):
        return map(func, iterable)


def _fake_remap(printed: list[str]):
    """A _remap_labels_for_video stand-in that prints per-video lines and returns counts."""

    def remap(video, label_source_project, label_dest_project, min_iou, **kwargs):
        printed.append(video)
        print(f"out {video}")
        print(f"err {video}", file=sys.stderr)
        return len(video), 1

    return remap


def test_run_staged_label_remap_in_parallel_keeps_video_order(monkeypatch, capsys):
    """Parallel remaps print each video's output in order and add up the counts."""
    pools = []

    def make_pool(*args, **kwargs):
        pools.append(_SerialPool(*args, **kwargs))
        return pools[-1]

    printed: list[str] = []
    monkeypatch.setattr(update_pose, "Pool", make_pool)
    monkeypatch.setattr(update_pose, "_remap_labels_for_video", _fake_remap(printed))
    dest_project = MagicMock()

    totals = update_pose._run_staged_label_remap(
        MagicMock(),
        dest_project,
        0.5,
        False,
        False,
        False,
        videos=["a.avi", "bb.avi", "ccc.avi"],
        processes=8,
    )

    assert totals == (5 + 6 + 7, 3)
    assert pools[0].processes == 3  # never more workers than videos
    dest_project.settings_manager.update_version.assert_called_once()
    out = capsys.readouterr()
    assert out.out.splitlines() == ["out a.avi", "out bb.avi", "out ccc.avi"]
    assert out.err.splitlines() == ["err a.avi", "err bb.avi", "err ccc.avi"]


def test_run_staged_label_remap_single_process_runs_in_this_process(monkeypatch, capsys):
    """processes=1 remaps the videos in this process without starting a pool."""

    def no_pool(*args, **kwargs):
        raise AssertionError("no pool should be started")

    printed: list[str] = []
    monkeypatch.setattr(update_pose, "Pool", no_pool)
    monkeypatch.setattr(update_pose, "_remap_labels_for_video", _fake_remap(printed))

    totals = update_pose._run_staged_label_remap(
        MagicMock(), MagicMock(), 0.5, False, False, False, videos=["a.avi", "bb.avi"], processes=1
    )

    assert totals == (5 + 6, 2)
    assert printed == ["a.avi", "bb.avi"]
    assert capsys.readouterr().out.splitlines() == ["out a.avi", "out bb.avi"]


def test_remap_video_worker_returns_captured_output(monkeypatch, capsys):
    """The worker returns what the remap printed instead of printing it."""
    monkeypatch.setattr(update_pose, "_remap_labels_for_video", _fake_remap([]))
    update_pose._init_remap_worker(
        update_pose._RemapWorkerContext(
            MagicMock(), MagicMock(), 0.5, False, False, False, "pose update", None
        )
    )

    result = update_pose._remap_video_worker("a.avi")

    assert (result.success, result.skipped) == (5, 1)
    assert (result.stdout, result.stderr) == ("out a.avi\n", "err a.avi\n")
    assert capsys.readouterr() == ("", "")


def test_preflight_checks_pose_files_in_parallel_in_video_order(tmp_path, monkeypatch):
    """With processes > 1, pose files are checked in a pool and handled in video order."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs").mkdir(parents=True)
    new_pose_dir.mkdir()
    videos = ["a.avi", "b.avi", "c.avi"]
    monkeypatch.setattr(update_pose.Project, "is_valid_project_directory", lambda _p: True)
    monkeypatch.setattr(update_pose, "_project_videos", lambda _p: videos)
    monkeypatch.setattr(update_pose, "_validate_live_update_targets", lambda *_a: None)
    pools = []

    def make_pool(*args, **kwargs):
        pools.append(_SerialPool(*args, **kwargs))
        return pools[-1]

    monkeypatch.setattr(update_pose, "Pool", make_pool)
    monkeypatch.setattr(
        update_pose,
        "_check_video_pose_files",
        lambda job: update_pose._VideoPoseCheck(
            job[0], new_pose_dir / f"{job[0]}.h5", 2, 8, len(job[0]) + 1
        ),
    )

    result = update_pose._preflight_update_inputs(project_dir, new_pose_dir, processes=4)

    assert pools[0].processes == 3
    assert result.videos == videos
    assert list(result.replacement_pose_files) == videos
    assert result.replacement_identity_counts == {"a.avi": 6, "b.avi": 6, "c.avi": 6}


def test_refresh_identity_counts_uses_known_counts_without_reopening_pose_files():
    """Known identity counts are written directly; only unknown videos are reopened."""
    project = MagicMock()
    project.video_manager.videos = ["a.avi", "b.avi"]
    project.settings_manager.project_settings = {"video_files": {"a.avi": {"identities": 9}}}
    project.load_pose_est.return_value = SimpleNamespace(num_identities=4)

    update_pose._refresh_project_identity_counts(project, {"a.avi": 3})

    project.load_pose_est.assert_called_once()  # only b.avi
    saved = project.settings_manager.save_project_file.call_args[0][0]["video_files"]
    assert saved == {"a.avi": {"identities": 3}, "b.avi": {"identities": 4}}


def test_run_staged_label_remap_is_serial_when_videos_share_an_annotation_file(
    monkeypatch, capsys
):
    """a.avi and a.mp4 share a.json, so they are remapped one at a time, in order."""

    def no_pool(*args, **kwargs):
        raise AssertionError("no pool should be started")

    printed: list[str] = []
    monkeypatch.setattr(update_pose, "Pool", no_pool)
    monkeypatch.setattr(update_pose, "_remap_labels_for_video", _fake_remap(printed))

    update_pose._run_staged_label_remap(
        MagicMock(), MagicMock(), 0.5, False, False, False, videos=["a.avi", "a.mp4"], processes=8
    )

    assert printed == ["a.avi", "a.mp4"]
    assert "share an annotation file" in capsys.readouterr().err


_REFUSED_AT_CONVERSION = _V8_POSE.parent / "v8-duplicate-embed.h5"


def test_preflight_skips_the_live_pose_of_an_unlabeled_video(tmp_path, monkeypatch):
    """An unlabeled video's live pose is not opened, so a bad one does not block the update.

    Replacing an unusable pose file is the documented remedy for it, so its being
    unusable must not stop the update.
    """
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations_dir = project_dir / "jabs" / "annotations"
    annotations_dir.mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    for video, live in (("a", _REFUSED_AT_CONVERSION), ("b", _V8_POSE)):
        (project_dir / f"{video}.avi").touch()
        shutil.copyfile(live, project_dir / f"{video}_pose_est_v8.h5")
        shutil.copyfile(_V8_POSE, new_pose_dir / f"{video}_pose_est_v8.h5")
    (annotations_dir / "b.json").write_text(_v1_labels("b.avi", 120))
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )

    videos, replacement_pose_files, live_annotations, _counts, _ = (
        update_pose._preflight_update_inputs(project_dir, new_pose_dir)
    )

    assert videos == ["a.avi", "b.avi"]
    assert set(replacement_pose_files) == {"a.avi", "b.avi"}
    assert live_annotations == {"b.avi"}


def test_remap_labels_for_video_does_not_open_the_pose_of_an_unlabeled_video(capsys):
    """With no labels to remap, neither pose file is opened."""
    source = MagicMock()
    source.annotation_store.has_document.return_value = False
    source.load_pose_est.side_effect = AssertionError("source pose opened")
    destination = MagicMock()
    destination.load_pose_est.side_effect = AssertionError("destination pose opened")

    assert update_pose._remap_labels_for_video("a.avi", source, destination, 0.5) == (0, 0)
    assert "No labels in source for a.avi" in capsys.readouterr().out


def test_preflight_reads_the_pose_files_without_converting(tmp_path, monkeypatch):
    """Validation reads the facts it checks from a metadata scan, converting nothing.

    A full open converts a legacy file, which the staged project then repeats, so a
    large legacy project took conversion time just to be validated.
    """
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs" / "annotations").mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    (project_dir / "video1.avi").touch()
    shutil.copyfile(_V8_POSE, project_dir / "video1_pose_est_v8.h5")
    shutil.copyfile(_V8_POSE, new_pose_dir / "video1_pose_est_v8.h5")
    (project_dir / "jabs" / "annotations" / "video1.json").write_text(
        _v1_labels("video1.avi", 120)
    )
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    convert = MagicMock(side_effect=AssertionError("a pose file was converted"))
    monkeypatch.setattr(conversion_cache, "convert_legacy", convert)

    preflight = update_pose._preflight_update_inputs(project_dir, new_pose_dir)

    assert preflight.replacement_identity_counts == {"video1.avi": 3}
    convert.assert_not_called()
    assert not (project_dir / "jabs" / "cache").exists()


def test_model_metadata_is_read_without_converting(tmp_path, monkeypatch):
    """The replacement poses' model metadata is read from the file, not a conversion."""
    pose_path = tmp_path / "video1_pose_est_v8.h5"
    _write_pose_file_with_metadata(pose_path, {"pose_model_name": "m"})
    convert = MagicMock(side_effect=AssertionError("a pose file was converted"))
    monkeypatch.setattr(conversion_cache, "convert_legacy", convert)

    project = _make_metadata_project({"video1.avi": pose_path})

    assert update_pose._inject_consistent_pose_model_metadata(project) == {"pose_model_name": "m"}
    convert.assert_not_called()


@pytest.mark.parametrize("kind", ["legacy", "unified"])
@pytest.mark.parametrize(
    ("raw_json", "match"),
    [("{not json", "not valid JSON"), ("[1, 2]", "must be a JSON object")],
    ids=["invalid-json", "not-an-object"],
)
def test_corrupt_model_metadata_is_refused(tmp_path, kind, raw_json, match):
    """Model metadata that is not a JSON object is an error, as on main, not "no metadata".

    Counted as none, the other replacement files' metadata could be injected for it.
    """
    legacy = tmp_path / "video1_pose_est_v8.h5"
    _write_pose_file_with_metadata(legacy, raw_json=raw_json)
    pose_path = legacy
    if kind == "unified":
        converted = ensure_converted(legacy, hash_file(legacy), tmp_path / "cache")
        pose_path = tmp_path / "video1_pose.h5"
        shutil.copyfile(converted, pose_path)
    project = _make_metadata_project(
        {"video1.avi": pose_path, "video2.avi": _metadata_pose(tmp_path / "video2_pose_est_v8.h5")}
    )

    with pytest.raises(ValueError, match=match):
        update_pose._inject_consistent_pose_model_metadata(project)


def _metadata_pose(path: Path) -> Path:
    """Write a pose file with valid model metadata."""
    _write_pose_file_with_metadata(path, {"pose_model_name": "m"})
    return path


@pytest.mark.parametrize(
    "skip_feature_gen", [False, True], ids=["feature-gen", "skip-feature-gen"]
)
def test_a_replacement_the_converter_refuses_is_not_installed(
    tmp_path, monkeypatch, skip_feature_gen
):
    """A replacement the scan accepts but the converter refuses stops the update.

    Validation reads metadata only, so the refusal must be caught where the staged
    project converts the replacements, before anything is applied, even for an
    unlabeled video whose pose the remap never opens.
    """
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs" / "annotations").mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    for video, replacement in (("a", _REFUSED_AT_CONVERSION), ("b", _V8_POSE)):
        (project_dir / f"{video}.avi").touch()
        shutil.copyfile(_V8_POSE, project_dir / f"{video}_pose_est_v8.h5")
        shutil.copyfile(replacement, new_pose_dir / f"{video}_pose_est_v8.h5")
        # the same model metadata (none) on both, so only the refusal can stop the update
        with h5py.File(new_pose_dir / f"{video}_pose_est_v8.h5", "a") as h5:
            h5["poseest"].attrs.pop("model_metadata_json", None)
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    live_pose = (project_dir / "a_pose_est_v8.h5").read_bytes()

    with pytest.raises(ValueError, match=r"a\.avi.*(identity|embed)"):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=skip_feature_gen
        )

    assert (project_dir / "a_pose_est_v8.h5").read_bytes() == live_pose


def test_an_update_converts_each_replacement_once(tmp_path, monkeypatch):
    """Preflight converts nothing; the staged project converts each replacement once."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs" / "annotations").mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    for video in ("a", "b"):
        (project_dir / f"{video}.avi").touch()
        shutil.copyfile(_V8_POSE, project_dir / f"{video}_pose_est_v8.h5")
        shutil.copyfile(_V8_POSE, new_pose_dir / f"{video}_pose_est_v8.h5")
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    convert = MagicMock(wraps=conversion_cache.convert_legacy)
    monkeypatch.setattr(conversion_cache, "convert_legacy", convert)

    update_pose.update_project_pose_in_place(
        project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
    )

    converted = sorted(call.args[0].name for call in convert.call_args_list)
    assert converted == ["a_pose_est_v8.h5", "b_pose_est_v8.h5"]


def test_an_update_keeps_settings_saved_while_it_runs(tmp_path, monkeypatch):
    """Settings the GUI saves during the update are kept, on disk and in the open session."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs" / "annotations").mkdir(parents=True)
    new_pose_dir.mkdir()
    project_file = project_dir / "jabs" / "project.json"
    project_file.write_text('{"behavior": {"Walk": {"window_size": 5}}}')
    (project_dir / "a.avi").touch()
    shutil.copyfile(_V8_POSE, project_dir / "a_pose_est_v8.h5")
    shutil.copyfile(_V8_POSE, new_pose_dir / "a_pose_est_v8.h5")
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    gui = SettingsManager(ProjectPaths(project_dir))
    remap = update_pose._run_staged_label_remap

    def save_during_remap(*args, **kwargs):
        gui.save_behavior("Rear", {"window_size": 9})
        gui.save_project_file({"window_sizes": [5, 9]})
        return remap(*args, **kwargs)

    monkeypatch.setattr(update_pose, "_run_staged_label_remap", save_during_remap)

    update_pose.update_project_pose_in_place(
        project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
    )
    gui.save_project_file()

    saved = json.loads(project_file.read_text())
    assert set(saved["behavior"]) == {"Walk", "Rear"}
    assert saved["window_sizes"] == [5, 9]
    assert saved["video_files"]["a.avi"]["identities"] > 0
    assert set(gui.behavior_names) == {"Rear", "Walk"}


def test_an_update_stops_if_a_behavior_was_renamed_while_it_ran(tmp_path, monkeypatch):
    """The staged labels use the old name, so nothing is applied."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    annotations = project_dir / "jabs" / "annotations"
    annotations.mkdir(parents=True)
    new_pose_dir.mkdir()
    project_file = project_dir / "jabs" / "project.json"
    project_file.write_text('{"behavior": {"Walk": {}, "Rear": {}}}')
    (project_dir / "a.avi").touch()
    shutil.copyfile(_V8_POSE, project_dir / "a_pose_est_v8.h5")
    shutil.copyfile(_V8_POSE, new_pose_dir / "a_pose_est_v8.h5")
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    remap = update_pose._run_staged_label_remap

    def rename_during_remap(*args, **kwargs):
        SettingsManager(ProjectPaths(project_dir)).rename_behavior("Walk", "Run")
        return remap(*args, **kwargs)

    monkeypatch.setattr(update_pose, "_run_staged_label_remap", rename_during_remap)

    with pytest.raises(RuntimeError, match="renamed or removed behaviors.*: Walk"):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert set(json.loads(project_file.read_text())["behavior"]) == {"Run", "Rear"}
    assert not list(annotations.iterdir())


def test_a_conversion_pose_refuses_is_not_installed(tmp_path, monkeypatch):
    """A replacement that converts but that Pose refuses also stops the update before applying."""
    project_dir = tmp_path / "project"
    new_pose_dir = tmp_path / "new_pose"
    (project_dir / "jabs" / "annotations").mkdir(parents=True)
    new_pose_dir.mkdir()
    (project_dir / "jabs" / "project.json").write_text("{}")
    for video in ("a", "b"):
        (project_dir / f"{video}.avi").touch()
        shutil.copyfile(_V8_POSE, project_dir / f"{video}_pose_est_v8.h5")
        shutil.copyfile(_V8_POSE, new_pose_dir / f"{video}_pose_est_v8.h5")
    monkeypatch.setattr(
        update_pose.VideoReader, "get_nframes_from_file", staticmethod(lambda _path: 120)
    )
    real_pose = update_pose.Pose

    def refusing_pose(pose_path, **kwargs):
        if kwargs.get("source_path", pose_path).name.startswith("a_"):
            raise PoseFileError(f"{pose_path}: refused by Pose")
        return real_pose(pose_path, **kwargs)

    monkeypatch.setattr(update_pose, "Pose", refusing_pose)
    live_pose = (project_dir / "a_pose_est_v8.h5").read_bytes()

    with pytest.raises(ValueError, match=r"a\.avi.*refused by Pose"):
        update_pose.update_project_pose_in_place(
            project_dir, new_pose_dir, min_iou=0.5, skip_feature_gen=True
        )

    assert (project_dir / "a_pose_est_v8.h5").read_bytes() == live_pose
