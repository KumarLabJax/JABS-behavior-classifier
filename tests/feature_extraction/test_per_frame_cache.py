"""``load_cached_per_frame``: which caches it accepts and which columns it reads."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jabs.core.enums import CacheFormat
from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
from jabs.feature_extraction import per_frame_cache
from jabs.feature_extraction.per_frame_cache import (
    CacheExpectation,
    CacheStatus,
    PoseParams,
    load_cached_per_frame,
    per_frame_cache_stamp,
)
from jabs.io.feature_cache import per_frame_files
from jabs.io.feature_cache.hdf5 import HDF5FeatureCacheWriter
from jabs.io.feature_cache.parquet import ParquetFeatureCacheWriter

_N_FRAMES = 12
_POSE = PoseParams("pose hash", distance_scale_factor=0.5, converter_revision=3)
_EXPECTED = CacheExpectation(feature_version=7, pose=_POSE)

_BASE = "angles angle"
_SOCIAL = "closest_distances closest social distance"
_HUDDLE = "huddle_features social contact count"
_SEGMENTATION = "moments m00"
_CORNERS = "corner_distances distance to corner"
_MASK = "point_mask point_mask NOSE"
_ALL_COLUMNS = (_BASE, _SOCIAL, _CORNERS, _HUDDLE, _SEGMENTATION, _MASK)


@pytest.fixture(params=[CacheFormat.PARQUET, CacheFormat.HDF5], ids=["parquet", "hdf5"])
def cache_format(request: pytest.FixtureRequest) -> CacheFormat:
    """Run the test once per cache format."""
    return request.param


def _write_cache(
    identity_dir: Path, cache_format: CacheFormat, columns: tuple[str, ...] = _ALL_COLUMNS
) -> dict[str, np.ndarray]:
    """Write a cache matching ``_EXPECTED`` and return the features in it."""
    features: dict[str, np.ndarray] = {
        column: np.arange(_N_FRAMES, dtype=np.float64) + i for i, column in enumerate(columns)
    }
    if _MASK in features:
        features[_MASK] = np.ones(_N_FRAMES, dtype=np.uint16)
    metadata = FeatureCacheMetadata(
        feature_version=_EXPECTED.feature_version,
        identity=0,
        num_frames=_N_FRAMES,
        pose_hash=_POSE.pose_hash,
        distance_scale_factor=_POSE.distance_scale_factor,
        avg_wall_length=None,
        converter_revision=_POSE.converter_revision,
    )
    writer = (
        ParquetFeatureCacheWriter()
        if cache_format is CacheFormat.PARQUET
        else HDF5FeatureCacheWriter()
    )
    frame_valid = np.ones(_N_FRAMES, dtype=np.uint8)
    frame_valid[3] = 0
    writer.write_per_frame(
        identity_dir, metadata, PerFrameCacheData(frame_valid=frame_valid, features=features)
    )
    return features


def test_loads_every_column_unchanged_without_settings(
    tmp_path: Path, cache_format: CacheFormat
) -> None:
    """Without settings every column comes back with its values and dtype as cached."""
    written = _write_cache(tmp_path, cache_format)

    result = load_cached_per_frame(tmp_path, _EXPECTED)

    assert result.status is CacheStatus.OK
    assert result.data is not None
    assert list(result.data.features) == sorted(written)
    for column, values in written.items():
        np.testing.assert_array_equal(result.data.features[column], values)
        assert result.data.features[column].dtype == values.dtype
    assert result.data.frame_valid.tolist() == [1, 1, 1, 0] + [1] * 8


@pytest.mark.parametrize(
    ("settings", "dropped"),
    [
        ({"social": False}, {_SOCIAL, _HUDDLE}),
        ({"segmentation": False}, {_SEGMENTATION}),
        ({"static_objects": {"corners": False}}, {_CORNERS}),
    ],
    ids=["social", "segmentation", "corners"],
)
def test_settings_choose_the_columns(
    tmp_path: Path, cache_format: CacheFormat, settings: dict, dropped: set[str]
) -> None:
    """A setting that is off leaves out its own feature group's columns only."""
    _write_cache(tmp_path, cache_format)

    result = load_cached_per_frame(tmp_path, _EXPECTED, settings)

    assert result.data is not None
    assert set(result.data.features) == set(_ALL_COLUMNS) - dropped


def test_point_mask_can_be_left_out(tmp_path: Path, cache_format: CacheFormat) -> None:
    """Callers that want measurements only can skip the keypoint-validity columns."""
    _write_cache(tmp_path, cache_format)

    result = load_cached_per_frame(tmp_path, _EXPECTED, include_point_mask=False)

    assert result.data is not None
    assert set(result.data.features) == set(_ALL_COLUMNS) - {_MASK}


@pytest.mark.parametrize(
    "expected",
    [
        replace(_EXPECTED, feature_version=8),
        replace(_EXPECTED, pose=replace(_POSE, pose_hash="other")),
        replace(_EXPECTED, pose=replace(_POSE, distance_scale_factor=None)),
        replace(_EXPECTED, pose=replace(_POSE, converter_revision=4)),
    ],
    ids=["feature_version", "pose_hash", "distance_scale", "converter_revision"],
)
def test_mismatched_cache_is_stale(
    tmp_path: Path, cache_format: CacheFormat, expected: CacheExpectation
) -> None:
    """A cache computed by other code or from another pose is stale."""
    _write_cache(tmp_path, cache_format)

    result = load_cached_per_frame(tmp_path, expected)

    assert result.status is CacheStatus.STALE
    assert result.data is None
    assert result.reason


def test_unknown_pose_accepts_any_pose_but_checks_the_version(
    tmp_path: Path, cache_format: CacheFormat
) -> None:
    """With no pose to compare, only the feature version decides."""
    _write_cache(tmp_path, cache_format)

    accepted = load_cached_per_frame(tmp_path, replace(_EXPECTED, pose=None))
    other_version = load_cached_per_frame(tmp_path, CacheExpectation(8, None))

    assert accepted.status is CacheStatus.OK
    assert other_version.status is CacheStatus.STALE


def test_required_social_columns(tmp_path: Path, cache_format: CacheFormat) -> None:
    """A cache without social columns is stale only for a caller that needs them."""
    _write_cache(tmp_path / "with", cache_format)
    _write_cache(tmp_path / "without", cache_format, (_BASE, _SEGMENTATION))
    needs_social = replace(_EXPECTED, require_social=True)

    assert load_cached_per_frame(tmp_path / "with", needs_social).status is CacheStatus.OK
    assert load_cached_per_frame(tmp_path / "without", needs_social).status is CacheStatus.STALE
    assert load_cached_per_frame(tmp_path / "without", _EXPECTED).status is CacheStatus.OK


def test_cache_without_features_is_unreadable(tmp_path: Path, cache_format: CacheFormat) -> None:
    """JABS never writes a cache without features, so one that has none is damaged."""
    _write_cache(tmp_path, cache_format, ())

    result = load_cached_per_frame(tmp_path, _EXPECTED)

    assert result.status is CacheStatus.UNREADABLE
    assert result.data is None


def test_missing_cache(tmp_path: Path) -> None:
    """A directory that is absent or empty holds no cache."""
    assert load_cached_per_frame(tmp_path / "none", _EXPECTED).status is CacheStatus.MISSING
    assert load_cached_per_frame(tmp_path, _EXPECTED).status is CacheStatus.MISSING
    assert per_frame_cache_stamp(tmp_path) is None


def test_parquet_cache_missing_a_file(tmp_path: Path) -> None:
    """Metadata alone is a missing cache; features alone are an interrupted write."""
    _write_cache(tmp_path / "metadata", CacheFormat.PARQUET)
    (tmp_path / "metadata" / "per_frame.parquet").unlink()
    _write_cache(tmp_path / "features", CacheFormat.PARQUET)
    (tmp_path / "features" / "metadata.json").unlink()

    metadata_only = load_cached_per_frame(tmp_path / "metadata", _EXPECTED)
    features_only = load_cached_per_frame(tmp_path / "features", _EXPECTED)

    assert metadata_only.status is CacheStatus.MISSING
    assert features_only.status is CacheStatus.UNREADABLE
    assert per_frame_cache_stamp(tmp_path / "metadata") is None


@pytest.mark.parametrize("pose", [_POSE, None], ids=["known_pose", "unknown_pose"])
def test_damaged_cache_is_unreadable_and_left_alone(
    tmp_path: Path, cache_format: CacheFormat, pose: PoseParams | None
) -> None:
    """Loading a damaged cache reports it and changes nothing on disk."""
    _write_cache(tmp_path, cache_format)
    per_frame_files(tmp_path, cache_format)[-1].write_bytes(b"damaged")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    result = load_cached_per_frame(tmp_path, replace(_EXPECTED, pose=pose))

    assert result.status is CacheStatus.UNREADABLE
    assert result.data is None
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_only_what_is_used_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The auxiliary arrays are never read, nor are the features of a stale cache."""
    _write_cache(tmp_path, CacheFormat.PARQUET, (_BASE, _SEGMENTATION))
    path = tmp_path / "per_frame.parquet"
    table = pq.read_table(path)
    corners = pa.array(np.zeros(_N_FRAMES))
    pq.write_table(table.append_column("_jabs_closest_corners", corners), path)
    read: list[list[str]] = []
    read_columns = pq.ParquetFile.read

    def spy(self: pq.ParquetFile, columns: list[str]) -> pa.Table:
        read.append(columns)
        return read_columns(self, columns=columns)

    monkeypatch.setattr(pq.ParquetFile, "read", spy)

    usable = load_cached_per_frame(tmp_path, _EXPECTED)
    stale = load_cached_per_frame(tmp_path, replace(_EXPECTED, require_social=True))

    assert usable.status is CacheStatus.OK
    assert stale.status is CacheStatus.STALE
    assert read == [["_jabs_frame_valid", _BASE, _SEGMENTATION], ["_jabs_frame_valid"]]


@pytest.mark.parametrize("error", [KeyError, ValueError, TypeError])
def test_selection_bug_is_not_reported_as_a_damaged_cache(
    tmp_path: Path,
    cache_format: CacheFormat,
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    """A bug while choosing columns surfaces as itself, or a good cache would be deleted."""
    _write_cache(tmp_path, cache_format)

    def broken(_column: str) -> str:
        raise error("selection bug")

    monkeypatch.setattr(per_frame_cache, "module_of", broken)

    with pytest.raises(error, match="selection bug"):
        load_cached_per_frame(tmp_path, _EXPECTED)


@pytest.mark.parametrize("missing", ["version", "num_frames", "frame_valid", "features/per_frame"])
def test_hdf5_cache_missing_a_part_is_unreadable(tmp_path: Path, missing: str) -> None:
    """An HDF5 cache without an attribute or dataset every cache has is damaged."""
    _write_cache(tmp_path, CacheFormat.HDF5)
    with h5py.File(tmp_path / "features.h5", "r+") as f:
        del (f.attrs if missing in f.attrs else f)[missing]

    assert load_cached_per_frame(tmp_path, _EXPECTED).status is CacheStatus.UNREADABLE


def test_stamp_changes_with_every_file_a_load_reads(
    tmp_path: Path, cache_format: CacheFormat
) -> None:
    """The stamp is stable until one of the files behind the features changes."""
    _write_cache(tmp_path, cache_format)
    stamp = per_frame_cache_stamp(tmp_path)
    assert stamp is not None
    assert per_frame_cache_stamp(tmp_path) == stamp

    for path in per_frame_files(tmp_path, cache_format):
        previous = per_frame_cache_stamp(tmp_path)
        mtime = path.stat().st_mtime_ns + 1_000_000_000
        os.utime(path, ns=(mtime, mtime))
        assert per_frame_cache_stamp(tmp_path) != previous


def test_stamp_changes_when_a_rewritten_file_keeps_its_mtime(
    tmp_path: Path, cache_format: CacheFormat
) -> None:
    """A rewrite within the file system's time resolution is noticed by its new size.

    The file is rewritten in place, as JABS's cache writers do.
    """
    _write_cache(tmp_path, cache_format)
    stamp = per_frame_cache_stamp(tmp_path)
    path = per_frame_files(tmp_path, cache_format)[-1]
    before = path.stat()
    path.write_bytes(path.read_bytes() + b"more")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert per_frame_cache_stamp(tmp_path) != stamp
