"""BALE and ``IdentityFeatures`` agree on a feature cache.

Both read the same files, BALE to show features and ``IdentityFeatures`` to train and
predict. For the same cache and settings they must use the same columns and reach the same
verdict on whether the cache can be used, or BALE explains a classifier with features it
never saw.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import jabs.bale.bout_extractor as be
from jabs.core.enums import CacheFormat, PoseCapability
from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
from jabs.feature_extraction import FEATURE_VERSION, IdentityFeatures
from jabs.feature_extraction.base_features import BaseFeatureGroup
from jabs.feature_extraction.landmark_features import LandmarkFeatureGroup
from jabs.feature_extraction.segmentation_features import SegmentationFeatureGroup
from jabs.feature_extraction.social_features import SocialFeatureGroup
from jabs.io.feature_cache import per_frame_files
from jabs.io.feature_cache.hdf5 import HDF5FeatureCacheWriter
from jabs.io.feature_cache.parquet import ParquetFeatureCacheWriter
from jabs.io.pose_estimation import Pose, open_pose_file

_SAMPLE_V6 = Path(__file__).parents[1] / "data" / "sample_pose_est_v6.h5"
_VIDEO = "sample.mp4"
_ALL_GROUPS = (
    BaseFeatureGroup,
    SocialFeatureGroup,
    SegmentationFeatureGroup,
    LandmarkFeatureGroup,
)


@pytest.fixture(scope="module")
def pose(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Pose]:
    """A multi-mouse pose whose format has social and segmentation features."""
    directory = tmp_path_factory.mktemp("pose")
    path = directory / "sample_pose_est_v6.h5"
    shutil.copyfile(_SAMPLE_V6, path)
    with open_pose_file(path, cache_dir=directory / "cache") as opened:
        assert {PoseCapability.SOCIAL, PoseCapability.SEGMENTATION} <= opened.capabilities
        yield opened


@pytest.fixture(params=[CacheFormat.PARQUET, CacheFormat.HDF5], ids=["parquet", "hdf5"])
def cache_format(request: pytest.FixtureRequest) -> CacheFormat:
    """Run the test once per cache format."""
    return request.param


@pytest.fixture(autouse=True)
def _no_tracks_in_memory() -> Iterator[None]:
    """Make BALE read every track from disk."""
    be.clear_bout_extractor_cache()
    yield
    be.clear_bout_extractor_cache()


def _write_cache(
    feature_dir: Path,
    pose: Pose,
    cache_format: CacheFormat,
    *,
    with_social: bool = True,
    **metadata: Any,
) -> Path:
    """Write a cache with one column per feature module and return its directory.

    Args:
        feature_dir: The project's feature directory.
        pose: Pose the cache is for.
        cache_format: Format to write.
        with_social: Whether to include the social modules.
        **metadata: Metadata fields to change from what ``pose`` calls for.
    """
    modules = [
        module
        for group in _ALL_GROUPS
        if with_social or group is not SocialFeatureGroup
        for module in group.module_names()
    ]
    features = {
        f"{module} value": np.full(pose.num_frames, i, dtype=np.float32)
        for i, module in enumerate(modules)
    }
    features[f"{modules[0]} value"][5] = np.nan
    features["point_mask point_mask NOSE"] = np.ones(pose.num_frames, dtype=np.uint16)
    fields: dict[str, Any] = {
        "feature_version": FEATURE_VERSION,
        "identity": 0,
        "num_frames": pose.num_frames,
        "pose_hash": pose.hash,
        "distance_scale_factor": None,
        "avg_wall_length": None,
        "converter_revision": pose.converter_revision,
    }
    writer = (
        ParquetFeatureCacheWriter()
        if cache_format is CacheFormat.PARQUET
        else HDF5FeatureCacheWriter()
    )
    identity_dir = feature_dir / Path(_VIDEO).stem / "0"
    writer.write_per_frame(
        identity_dir,
        FeatureCacheMetadata(**(fields | metadata)),
        PerFrameCacheData(frame_valid=np.ones(pose.num_frames, dtype=np.uint8), features=features),
    )
    return identity_dir


def _load_with_bale(feature_dir: Path, pose: Pose, settings: dict[str, Any]) -> tuple[Any, str]:
    """Load identity 0 the way BALE does for a project of poses like ``pose``."""
    project: Any = SimpleNamespace(feature_manager=SimpleNamespace(can_use_social_features=True))
    return be._load_track_per_frame_array_with_status(
        feature_dir,
        _VIDEO,
        0,
        settings=settings,
        feature_dir=feature_dir,
        expected_pose_hash=pose.hash,
        expected_converter_revision=pose.converter_revision,
        validate_pose_params=True,
        require_social=be.requires_social_columns(project, settings),
    )


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"social": True, "segmentation": True, "static_objects": {"corners": True}},
        {"social": False},
        {"segmentation": False},
        {"static_objects": {"corners": False, "lixit": True, "food_hopper": False}},
        {"social": False, "segmentation": False, "static_objects": {"lixit": False}},
    ],
    ids=["unset", "on", "social_off", "segmentation_off", "landmarks_off", "mixed"],
)
def test_same_columns_and_values(
    tmp_path: Path,
    pose: Pose,
    cache_format: CacheFormat,
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same settings keep the same columns, in the same order, through both paths."""
    _write_cache(tmp_path, pose, cache_format)

    def _fail(*_args: object) -> None:
        raise AssertionError("features were recomputed instead of loaded")

    monkeypatch.setattr(
        IdentityFeatures, "_IdentityFeatures__initialize_from_pose_estimation", _fail
    )
    trained_on = IdentityFeatures(_VIDEO, 0, tmp_path, pose, op_settings=settings)
    flat = {
        column: values
        for column, values in trained_on.get_per_frame_flat().items()
        # classifiers use keypoint validity as a feature; BALE shows measurements only
        if not column.startswith("point_mask ")
    }
    track, status = _load_with_bale(tmp_path, pose, settings)

    assert status == "ok"
    matrix, frame_valid, columns = track
    assert columns == list(flat)
    # BALE shows a missing value as 0
    np.testing.assert_array_equal(matrix, np.nan_to_num(np.column_stack(list(flat.values()))))
    assert frame_valid.all()


def _damage(identity_dir: Path, cache_format: CacheFormat) -> None:
    """Overwrite the file that holds the per-frame features."""
    per_frame_files(identity_dir, cache_format)[-1].write_bytes(b"damaged")


def _delete(identity_dir: Path, cache_format: CacheFormat) -> None:
    """Delete the file that holds the per-frame features."""
    per_frame_files(identity_dir, cache_format)[-1].unlink()


@pytest.mark.parametrize(
    ("written", "change", "bale_status"),
    [
        ({}, None, "ok"),
        ({"feature_version": FEATURE_VERSION - 1}, None, "stale"),
        ({"pose_hash": "another pose"}, None, "stale"),
        ({"distance_scale_factor": 0.5}, None, "stale"),
        ({"converter_revision": 9999}, None, "stale"),
        ({"with_social": False}, None, "stale"),
        ({"num_frames": 1}, None, "stale"),
        ({}, _damage, "stale"),
        ({}, _delete, "missing"),
    ],
    ids=[
        "current",
        "feature_version",
        "pose_hash",
        "distance_scale",
        "converter_revision",
        "no_social_columns",
        "row_count",
        "damaged",
        "deleted",
    ],
)
def test_same_verdict(
    tmp_path: Path,
    pose: Pose,
    cache_format: CacheFormat,
    written: dict[str, Any],
    change: Callable[[Path, CacheFormat], None] | None,
    bale_status: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``IdentityFeatures`` recomputes exactly the caches BALE reports as unusable."""
    identity_dir = _write_cache(tmp_path, pose, cache_format, **written)
    if change is not None:
        change(identity_dir, cache_format)
    recomputed: list[bool] = []
    monkeypatch.setattr(
        IdentityFeatures,
        "_IdentityFeatures__initialize_from_pose_estimation",
        lambda _self, _pose: recomputed.append(True),
    )

    # BALE first: IdentityFeatures may delete a cache it can't read
    _, status = _load_with_bale(tmp_path, pose, {"social": True})
    IdentityFeatures(_VIDEO, 0, tmp_path, pose, op_settings={"social": True})

    assert status == bale_status
    assert bool(recomputed) is (bale_status != "ok")


def test_cache_of_another_length_is_recomputed(
    tmp_path: Path, pose: Pose, cache_format: CacheFormat, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache that is consistent but has too few frames for the pose is not used."""
    _write_cache(tmp_path, pose, cache_format)
    monkeypatch.setattr(type(pose), "num_frames", pose.num_frames + 1)
    recomputed: list[bool] = []
    monkeypatch.setattr(
        IdentityFeatures,
        "_IdentityFeatures__initialize_from_pose_estimation",
        lambda _self, _pose: recomputed.append(True),
    )

    IdentityFeatures(_VIDEO, 0, tmp_path, pose)

    assert recomputed == [True]


def test_bale_reports_a_column_that_is_not_numeric_as_stale(tmp_path: Path, pose: Pose) -> None:
    """A column BALE can't put in its matrix makes the cache unusable, not BALE crash."""
    identity_dir = _write_cache(tmp_path, pose, CacheFormat.PARQUET)
    path = per_frame_files(identity_dir, CacheFormat.PARQUET)[-1]
    table = pq.read_table(path)
    text = pa.array(["x"] * table.num_rows)
    pq.write_table(table.append_column("angles text", text), path)

    assert _load_with_bale(tmp_path, pose, {}) == (None, "stale")


def test_bale_does_not_keep_a_track_that_changed_while_loading(
    tmp_path: Path, pose: Pose, cache_format: CacheFormat, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache rewritten during a load isn't kept in memory under the old files' stamp."""
    identity_dir = _write_cache(tmp_path, pose, cache_format)
    load = be.load_cached_per_frame

    def load_then_rewrite(*args: Any, **kwargs: Any) -> Any:
        result = load(*args, **kwargs)
        path = per_frame_files(identity_dir, cache_format)[-1]
        os.utime(path, ns=(0, path.stat().st_mtime_ns + 1_000_000_000))
        return result

    monkeypatch.setattr(be, "load_cached_per_frame", load_then_rewrite)

    _, status = _load_with_bale(tmp_path, pose, {})

    assert status == "ok"
    assert not be._TRACK_ARRAY_CACHE
