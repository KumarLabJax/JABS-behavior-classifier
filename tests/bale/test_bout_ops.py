"""Pure Qt-free unit tests for `jabs.bale.bout_ops`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import h5py
import numpy as np
import pytest

from jabs.bale.bout_ops import (
    DEFAULT_VIDEO_FPS,
    build_batch_edit_items,
    filter_batch_action_indices,
    frames_to_seconds,
    is_manual_label,
    read_external_identities,
    relabel_record,
    resolve_video_fps,
    select_batch_targets,
)
from jabs.bale.models import BoutRecord
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.io.internal.pose_file import PoseFileError
from jabs.pose_estimation.errors import PoseOpenError
from jabs.project import Project
from jabs.project.video_manager import VideoManager


def _make_bout(
    bout_id: int,
    *,
    source: str = "predicted",
    video: str = "v1.mp4",
    identity: int = 0,
    behavior: str = "Grooming",
    class_name: str = "Grooming",
    is_positive: bool = True,
) -> BoutRecord:
    return BoutRecord(
        bout_id=bout_id,
        source=source,
        video=video,
        identity=identity,
        behavior=behavior,
        class_name=class_name,
        is_positive=is_positive,
        start_frame=0,
        end_frame=29,
        duration_frames=30,
    )


def _mock_project(tmp_path: Path) -> tuple[MagicMock, MagicMock]:
    proj = MagicMock(spec=Project)
    vm = MagicMock(spec=VideoManager)
    proj.video_manager = vm
    vm.get_cached_pose_path.return_value = tmp_path / "missing_pose.h5"
    vm.video_path.return_value = tmp_path / "missing.mp4"
    return proj, vm


@pytest.mark.parametrize(
    ("source", "bout_id", "unlabeled_ids", "expected"),
    [
        ("labeled", 10, frozenset(), True),
        ("labeled", 11, frozenset({11}), False),
        ("predicted", 12, frozenset(), False),
    ],
    ids=["labeled_active", "labeled_cleared", "predicted"],
)
def test_is_manual_label(
    source: str,
    bout_id: int,
    unlabeled_ids: frozenset[int],
    expected: bool,
) -> None:
    """Check manual-label classification across labeled, cleared, and predicted bouts."""
    rec = _make_bout(bout_id, source=source)
    assert is_manual_label(rec, unlabeled_bout_ids=unlabeled_ids) is expected


def test_select_batch_targets_deduplicates_skips_deleted_and_partitions() -> None:
    """Verify batch selection deduplication, deleted skip, and label partitioning."""
    recs = [
        _make_bout(10, source="labeled"),
        _make_bout(11, source="labeled", class_name="Not-Grooming", is_positive=False),
        _make_bout(12, source="predicted", video="v2.mp4", identity=1),
        _make_bout(13, source="labeled", video="v2.mp4", identity=1),
    ]
    sel = select_batch_targets(
        recs,
        [0, 1, 2, 3, 2, -1, 99],
        deleted_bout_ids={13},
        unlabeled_bout_ids={11},
    )
    assert sel.all_indices == [0, 1, 2]
    assert sel.manual_indices == [0]
    assert sel.prediction_indices == [1, 2]


@pytest.mark.parametrize(
    ("action", "include_manual", "expected"),
    [
        ("clear_label", False, []),
        ("clear_label", True, [0]),
        ("set_behavior", False, [1, 2]),
        ("set_behavior", True, [0, 1, 2]),
        ("set_not_behavior", False, [1, 2]),
        ("set_not_behavior", True, [0, 1, 2]),
    ],
    ids=[
        "clear_skip_manual",
        "clear_include_manual",
        "pos_skip_manual",
        "pos_include_manual",
        "neg_skip_manual",
        "neg_include_manual",
    ],
)
def test_filter_batch_action_indices(
    action: str,
    include_manual: bool,
    expected: list[int],
) -> None:
    """Verify batch action filtering respects the manual-label overwrite guard."""
    recs = [
        _make_bout(10, source="labeled"),
        _make_bout(11, source="labeled"),
        _make_bout(12, source="predicted"),
    ]
    sel = select_batch_targets(recs, [0, 1, 2], unlabeled_bout_ids={11})
    assert filter_batch_action_indices(sel, action, include_manual=include_manual) == expected


def test_build_batch_edit_items_fallback_behavior_and_provenance() -> None:
    """Verify batch item construction falls back on None/empty behavior names."""
    recs = [
        _make_bout(10, source="labeled", behavior="Grooming"),
        _make_bout(11, source="labeled", behavior=MULTICLASS_NONE_BEHAVIOR, is_positive=False),
        _make_bout(12, source="predicted", behavior=""),
    ]
    items = build_batch_edit_items(
        recs,
        [0, 1, 2, -1, 99],
        target_behavior="Grooming",
        unlabeled_bout_ids={11},
    )
    assert [it.behavior for it in items] == ["Grooming", "Grooming", "Grooming"]
    assert [it.source_is_predicted for it in items] == [False, True, True]


@pytest.mark.parametrize(
    ("is_multiclass", "is_positive", "target", "expected_cls", "expected_beh"),
    [
        (False, False, "Grooming", "Not-Grooming", "Grooming"),
        (False, True, "Grooming", "Grooming", "Grooming"),
        (True, False, "Turn_Left", MULTICLASS_NONE_BEHAVIOR, MULTICLASS_NONE_BEHAVIOR),
        (True, True, "Turn_Right", "Turn_Right", "Turn_Right"),
    ],
    ids=["binary_neg", "binary_pos", "mc_neg", "mc_pos"],
)
def test_relabel_record(
    is_multiclass: bool,
    is_positive: bool,
    target: str,
    expected_cls: str,
    expected_beh: str,
) -> None:
    """Verify in-memory BoutRecord relabeling for binary and multi-class modes."""
    rec = _make_bout(14, source="predicted", behavior="", class_name="", is_positive=False)
    assigned = relabel_record(
        rec,
        target_behavior=target,
        is_positive=is_positive,
        is_multiclass=is_multiclass,
        default_behavior="Turn_Left",
    )
    assert assigned == expected_cls
    assert rec.source == "labeled"
    assert rec.is_positive is is_positive
    assert rec.behavior == expected_beh


def test_resolve_video_fps_prefers_live_pose_and_cache(tmp_path: Path) -> None:
    """Verify cache and live pose fps take precedence over disk probes."""
    proj, vm = _mock_project(tmp_path)
    cache: dict[str, float] = {}
    assert (
        resolve_video_fps(proj, "v60.mp4", live_pose=SimpleNamespace(fps=60.0), cache=cache)
        == 60.0
    )
    assert cache["v60.mp4"] == 60.0
    # Cached hit skips both manifest and video-stream probes
    assert resolve_video_fps(proj, "v60.mp4", cache=cache) == 60.0
    vm.get_cached_pose_path.assert_not_called()
    vm.video_path.assert_not_called()
    proj.load_pose_est.assert_not_called()


def test_resolve_video_fps_reads_unified_pose_manifest_without_load_pose_est(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify unified pose fps is read from manifest and closed without loading Pose."""
    proj, vm = _mock_project(tmp_path)
    pose_file = tmp_path / "cage1_pose.h5"
    pose_file.write_bytes(b"stub")
    vm.get_cached_pose_path.return_value = pose_file

    closed = {"count": 0}

    class DummyReader:
        def __init__(self, path: Path) -> None:
            self.path = path
            self.manifest = {"video": {"fps": 45.0}}

        def __enter__(self) -> DummyReader:
            return self

        def __exit__(self, *_args: object) -> None:
            closed["count"] += 1

    monkeypatch.setattr("jabs.bale.bout_ops.ComponentReader", DummyReader)

    cache: dict[str, float] = {}
    assert resolve_video_fps(proj, "cage1.mp4", cache=cache) == 45.0
    assert closed["count"] == 1
    proj.load_pose_est.assert_not_called()


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda p: PoseOpenError(p, "corrupt pose file"),
        lambda _p: PoseFileError("bad manifest"),
    ],
    ids=["pose_open_error", "pose_file_error"],
)
def test_resolve_video_fps_catches_pose_errors_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc_factory: object,
) -> None:
    """Verify corrupt pose manifest errors fall back cleanly to DEFAULT_VIDEO_FPS."""
    proj, vm = _mock_project(tmp_path)
    pose_file = tmp_path / "bad_pose.h5"
    pose_file.write_bytes(b"stub")
    vm.get_cached_pose_path.return_value = pose_file

    def raise_reader(path: Path) -> None:
        raise exc_factory(path)  # type: ignore[operator]

    monkeypatch.setattr("jabs.bale.bout_ops.ComponentReader", raise_reader)
    assert resolve_video_fps(proj, "bad.mp4") == DEFAULT_VIDEO_FPS


def test_resolve_video_fps_skips_legacy_pose_and_reads_video_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify legacy pose files fall back to VideoManager.video_path header fps."""
    proj, vm = _mock_project(tmp_path)
    legacy_pose = tmp_path / "v120_pose_est_v6.h5"
    legacy_pose.write_bytes(b"stub")
    vid_file = tmp_path / "v120.mp4"
    vid_file.write_bytes(b"stub")
    vm.get_cached_pose_path.return_value = legacy_pose
    vm.video_path.side_effect = lambda v: vid_file if v == "v120.mp4" else tmp_path / "missing.mp4"

    reader_spy = MagicMock()
    monkeypatch.setattr("jabs.bale.bout_ops.ComponentReader", reader_spy)
    monkeypatch.setattr("jabs.bale.bout_ops.get_fps_and_nframes", lambda _p: (120, 3600))

    assert resolve_video_fps(proj, "v120.mp4") == 120.0
    vm.video_path.assert_called_once_with("v120.mp4")
    reader_spy.assert_not_called()
    proj.load_pose_est.assert_not_called()


def test_resolve_video_fps_legacy_live_pose_does_not_open_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify an active legacy live_pose skips redundant pose manifest probing."""
    proj, vm = _mock_project(tmp_path)
    reader_spy = MagicMock()
    monkeypatch.setattr("jabs.bale.bout_ops.ComponentReader", reader_spy)
    assert (
        resolve_video_fps(
            proj,
            "v_legacy.mp4",
            live_pose=SimpleNamespace(num_frames=220),
        )
        == DEFAULT_VIDEO_FPS
    )
    vm.get_cached_pose_path.assert_not_called()
    reader_spy.assert_not_called()
    proj.load_pose_est.assert_not_called()


@pytest.mark.parametrize(
    "bad_fps",
    [None, 0, -30.0, float("nan"), float("inf"), True, "not-a-number"],
    ids=["none", "zero", "negative", "nan", "inf", "bool", "str"],
)
def test_resolve_video_fps_defaults_for_invalid_values(
    tmp_path: Path,
    bad_fps: object,
) -> None:
    """Verify non-positive, NaN, infinite, bool, or malformed fps values default to 30.0."""
    proj, _vm = _mock_project(tmp_path)
    assert resolve_video_fps(proj, "v.mp4", live_pose=SimpleNamespace(fps=bad_fps)) == 30.0


@pytest.mark.parametrize(
    ("frames", "fps", "expected_sec"),
    [
        (30, 30.0, 1.0),
        (30, 60.0, 0.5),
        (30, 15.0, 2.0),
        (30, 0.0, 1.0),
        (30, -5.0, 1.0),
    ],
    ids=["30fps", "60fps", "15fps", "zero_fallback", "neg_fallback"],
)
def test_frames_to_seconds(frames: int, fps: float, expected_sec: float) -> None:
    """Verify frame-to-second conversion with invalid fps fallback."""
    assert frames_to_seconds(frames, fps) == pytest.approx(expected_sec)


def test_read_external_identities_from_a_unified_pose_file(
    tmp_path: Path, write_unified_pose: Callable[..., Path]
) -> None:
    """A unified pose file's names come from its jabs.identity.external_ids component."""
    path = write_unified_pose(tmp_path / "v_pose.h5", ["EAR-L", "EAR-R"])
    assert read_external_identities(path) == ["EAR-L", "EAR-R"]


def test_read_external_identities_unified_without_names(
    tmp_path: Path, write_unified_pose: Callable[..., Path]
) -> None:
    """A unified pose file without the component has no names."""
    assert read_external_identities(write_unified_pose(tmp_path / "v_pose.h5", None)) is None


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (np.array([b"EAR-L", b"EAR-R"]), ["EAR-L", "EAR-R"]),
        (np.array(["A", "B"], dtype=h5py.string_dtype()), ["A", "B"]),
        (np.array([101, 102]), ["101", "102"]),
    ],
    ids=["bytes", "strings", "integers"],
)
def test_read_external_identities_from_a_legacy_pose_file(
    tmp_path: Path, data: np.ndarray, expected: list[str]
) -> None:
    """A legacy pose file's names come from poseest/external_identity_mapping."""
    path = tmp_path / "v_pose_est_v6.h5"
    with h5py.File(path, "w") as pose_h5:
        pose_h5.create_group("poseest").create_dataset("external_identity_mapping", data=data)
    assert read_external_identities(path) == expected


def test_read_external_identities_legacy_without_names(tmp_path: Path) -> None:
    """A legacy pose file without the dataset has no names."""
    path = tmp_path / "v_pose_est_v6.h5"
    with h5py.File(path, "w") as pose_h5:
        pose_h5.create_group("poseest")
    assert read_external_identities(path) is None
