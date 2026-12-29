"""Tests for ParquetFeatureCacheReader and ParquetFeatureCacheWriter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from jabs.core.exceptions import DistanceScaleException, FeatureVersionException, PoseHashException
from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
from jabs.io.feature_cache import detect_cache_format
from jabs.io.feature_cache.parquet import (
    PARQUET_FORMAT_VERSION,
    ParquetFeatureCacheReader,
    ParquetFeatureCacheWriter,
)

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

_N_FRAMES = 50
_FEATURE_VERSION = 10
_POSE_HASH = "deadbeef"
_DISTANCE_SCALE: float | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _metadata(**overrides) -> FeatureCacheMetadata:
    """Return a FeatureCacheMetadata with sensible defaults."""
    return FeatureCacheMetadata(
        feature_version=overrides.get("feature_version", _FEATURE_VERSION),
        identity=overrides.get("identity", 0),
        num_frames=overrides.get("num_frames", _N_FRAMES),
        pose_hash=overrides.get("pose_hash", _POSE_HASH),
        distance_scale_factor=overrides.get("distance_scale_factor", _DISTANCE_SCALE),
        avg_wall_length=overrides.get("avg_wall_length"),
    )


def _flat_features(rng: np.random.Generator, n: int = 5) -> dict[str, npt.NDArray[np.float64]]:
    """Return a flat feature dict with n synthetic columns."""
    return {f"mod feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(n)}


def _per_frame_data(
    rng: np.random.Generator,
    *,
    with_aux: bool = False,
) -> PerFrameCacheData:
    """Return a PerFrameCacheData; optionally populate all optional fields."""
    frame_valid = rng.integers(0, 2, size=_N_FRAMES, dtype=np.uint8)
    features = _flat_features(rng)
    if not with_aux:
        return PerFrameCacheData(frame_valid=frame_valid, features=features)
    return PerFrameCacheData(
        frame_valid=frame_valid,
        features=features,
        closest_identities=rng.integers(0, 3, size=_N_FRAMES, dtype=np.int64),
        closest_fov_identities=rng.integers(0, 3, size=_N_FRAMES, dtype=np.int64),
        closest_corners=rng.standard_normal(_N_FRAMES),
        closest_lixit=rng.integers(0, 3, size=_N_FRAMES, dtype=np.uint8),
        wall_distances={
            "top": rng.standard_normal(_N_FRAMES),
            "bottom": rng.standard_normal(_N_FRAMES),
        },
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def writer() -> ParquetFeatureCacheWriter:
    """Return a ParquetFeatureCacheWriter instance."""
    return ParquetFeatureCacheWriter()


@pytest.fixture
def reader() -> ParquetFeatureCacheReader:
    """Return a ParquetFeatureCacheReader configured with the default test values."""
    return ParquetFeatureCacheReader(_FEATURE_VERSION, _POSE_HASH, _DISTANCE_SCALE)


# ---------------------------------------------------------------------------
# Round-trip tests
# ---------------------------------------------------------------------------


def test_parquet_per_frame_round_trip(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Written per-frame arrays must be recovered identically on read."""
    rng = np.random.default_rng(0)
    identity_dir = tmp_path / "identity_0"
    data = _per_frame_data(rng)

    writer.write_per_frame(identity_dir, _metadata(), data)
    result = reader.read_per_frame(identity_dir)

    np.testing.assert_array_equal(result.frame_valid, data.frame_valid)
    assert set(result.features) == set(data.features)
    for key in data.features:
        np.testing.assert_array_almost_equal(result.features[key], data.features[key], err_msg=key)
    assert result.closest_identities is None
    assert result.closest_corners is None
    assert result.closest_lixit is None
    assert result.wall_distances == {}


def test_parquet_window_round_trip(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Written window arrays must be recovered identically on read."""
    rng = np.random.default_rng(1)
    identity_dir = tmp_path / "identity_0"
    window_size = 5
    window_data = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(4)}

    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))
    writer.write_window(identity_dir, _metadata(), window_size, window_data)
    result = reader.read_window(identity_dir, window_size)

    assert set(result) == set(window_data)
    for key in window_data:
        np.testing.assert_array_almost_equal(result[key], window_data[key], err_msg=key)


def test_parquet_multiple_window_sizes(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Both window sizes are readable and cached_window_sizes is updated correctly."""
    rng = np.random.default_rng(2)
    identity_dir = tmp_path / "identity_0"
    data_5 = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)}
    data_10 = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)}

    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))
    writer.write_window(identity_dir, _metadata(), 5, data_5)
    writer.write_window(identity_dir, _metadata(), 10, data_10)

    metadata = reader.read_metadata(identity_dir)
    assert metadata.cached_window_sizes == frozenset({5, 10})

    result_5 = reader.read_window(identity_dir, 5)
    result_10 = reader.read_window(identity_dir, 10)
    for key in data_5:
        np.testing.assert_array_almost_equal(result_5[key], data_5[key], err_msg=key)
    for key in data_10:
        np.testing.assert_array_almost_equal(result_10[key], data_10[key], err_msg=key)


def test_parquet_rewriting_per_frame_deletes_old_window_files(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Window features of the previous per-frame features don't stay behind on disk."""
    rng = np.random.default_rng(26)
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(rng))
    for window_size in (5, 10):
        writer.write_window(tmp_path, _metadata(), window_size, _flat_features(rng))
    assert reader.read_metadata(tmp_path).cached_window_sizes == {5, 10}

    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(rng))

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "metadata.json",
        "per_frame.parquet",
    ]
    assert reader.read_metadata(tmp_path).cached_window_sizes == frozenset()


def test_parquet_rewriting_per_frame_keeps_a_window_file_it_cannot_delete(
    tmp_path,
    writer: ParquetFeatureCacheWriter,
    reader: ParquetFeatureCacheReader,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The new cache is written by then, so the file is only logged and left behind.

    Windows refuses to delete a file another process has open.
    """
    rng = np.random.default_rng(27)
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(rng))
    writer.write_window(tmp_path, _metadata(), 5, _flat_features(rng))

    def refuse(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(13, "The process cannot access the file", str(self))

    monkeypatch.setattr(Path, "unlink", refuse)
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(rng))

    assert reader.read_metadata(tmp_path).cached_window_sizes == frozenset()
    assert "Unable to delete the replaced" in caplog.text


# ---------------------------------------------------------------------------
# Sentinel / write-ordering test
# ---------------------------------------------------------------------------


def test_parquet_metadata_sentinel(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """detect_cache_format returns None when only per_frame.parquet exists (no metadata.json).

    This simulates a crash between the Parquet write and the metadata.json write,
    ensuring the incomplete cache is safely ignored.
    """
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    # Simulate an incomplete write: per_frame.parquet present, metadata.json absent.
    (identity_dir / "per_frame.parquet").touch()

    assert detect_cache_format(identity_dir) is None


# ---------------------------------------------------------------------------
# Validation mismatch tests
# ---------------------------------------------------------------------------


def test_parquet_version_mismatch_feature(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """FeatureVersionException raised when stored feature_version differs from expected."""
    rng = np.random.default_rng(3)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    bad_reader = ParquetFeatureCacheReader(_FEATURE_VERSION + 1, _POSE_HASH, _DISTANCE_SCALE)
    with pytest.raises(FeatureVersionException):
        bad_reader.read_per_frame(identity_dir)


def test_parquet_version_mismatch_format(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """FeatureVersionException raised when stored format_version differs from PARQUET_FORMAT_VERSION."""
    rng = np.random.default_rng(4)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    # Overwrite metadata.json with a wrong format_version.
    metadata_path = identity_dir / "metadata.json"
    raw = json.loads(metadata_path.read_text())
    raw["format_version"] = PARQUET_FORMAT_VERSION + 99
    metadata_path.write_text(json.dumps(raw))

    with pytest.raises(FeatureVersionException):
        reader.read_per_frame(identity_dir)


def test_parquet_pose_hash_mismatch(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """PoseHashException raised when stored pose_hash differs from expected."""
    rng = np.random.default_rng(5)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    bad_reader = ParquetFeatureCacheReader(_FEATURE_VERSION, "wronghash", _DISTANCE_SCALE)
    with pytest.raises(PoseHashException):
        bad_reader.read_per_frame(identity_dir)


def test_parquet_distance_scale_mismatch(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """DistanceScaleException raised when stored distance_scale_factor differs from expected."""
    rng = np.random.default_rng(6)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    bad_reader = ParquetFeatureCacheReader(_FEATURE_VERSION, _POSE_HASH, 0.25)
    with pytest.raises(DistanceScaleException):
        bad_reader.read_per_frame(identity_dir)


def test_parquet_window_size_not_cached(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """AttributeError raised when the requested window size was never written."""
    rng = np.random.default_rng(7)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    with pytest.raises(AttributeError):
        reader.read_window(identity_dir, window_size=99)


# ---------------------------------------------------------------------------
# Error recovery tests
# ---------------------------------------------------------------------------


def test_parquet_partial_loss_per_frame(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """OSError raised when per_frame.parquet is missing; reading leaves the other files alone."""
    rng = np.random.default_rng(8)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))
    writer.write_window(
        identity_dir,
        _metadata(),
        5,
        {f"mod op f_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)},
    )

    (identity_dir / "per_frame.parquet").unlink()

    with pytest.raises(OSError):
        reader.read_per_frame(identity_dir)

    assert (identity_dir / "metadata.json").exists()
    assert (identity_dir / "window_5.parquet").exists()


def test_parquet_partial_loss_window(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """AttributeError raised when a window file is missing; only that size is removed from metadata."""
    rng = np.random.default_rng(9)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))
    writer.write_window(
        identity_dir,
        _metadata(),
        5,
        {f"mod op f_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)},
    )
    writer.write_window(
        identity_dir,
        _metadata(),
        10,
        {f"mod op f_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)},
    )

    (identity_dir / "window_5.parquet").unlink()

    with pytest.raises(AttributeError):
        reader.read_window(identity_dir, 5)

    # Only size 5 must be removed; size 10 must remain.
    metadata = reader.read_metadata(identity_dir)
    assert 5 not in metadata.cached_window_sizes
    assert 10 in metadata.cached_window_sizes


# ---------------------------------------------------------------------------
# Auxiliary field tests
# ---------------------------------------------------------------------------


def test_parquet_auxiliary_optional_absent(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Reads correctly when no social or landmark auxiliary fields are present."""
    rng = np.random.default_rng(10)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng, with_aux=False))
    result = reader.read_per_frame(identity_dir)

    assert result.closest_identities is None
    assert result.closest_fov_identities is None
    assert result.closest_corners is None
    assert result.closest_lixit is None
    assert result.wall_distances == {}


def test_parquet_auxiliary_present(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """All optional auxiliary arrays round-trip correctly."""
    rng = np.random.default_rng(11)
    identity_dir = tmp_path / "identity_0"
    data = _per_frame_data(rng, with_aux=True)
    meta = _metadata(avg_wall_length=42.5)
    writer.write_per_frame(identity_dir, meta, data)
    result = reader.read_per_frame(identity_dir)

    np.testing.assert_array_equal(result.closest_identities, data.closest_identities)
    np.testing.assert_array_equal(result.closest_fov_identities, data.closest_fov_identities)
    np.testing.assert_array_almost_equal(result.closest_corners, data.closest_corners)
    np.testing.assert_array_equal(result.closest_lixit, data.closest_lixit)
    assert set(result.wall_distances) == set(data.wall_distances)
    for direction in data.wall_distances:
        np.testing.assert_array_almost_equal(
            result.wall_distances[direction],
            data.wall_distances[direction],
            err_msg=direction,
        )


# ---------------------------------------------------------------------------
# Compression test
# ---------------------------------------------------------------------------


def test_parquet_lz4_compression(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """per_frame.parquet and window Parquet files must use LZ4 compression."""
    rng = np.random.default_rng(12)
    identity_dir = tmp_path / "identity_0"
    window_data = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)}

    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))
    writer.write_window(identity_dir, _metadata(), 5, window_data)

    for parquet_path in [identity_dir / "per_frame.parquet", identity_dir / "window_5.parquet"]:
        file_metadata = pq.read_metadata(parquet_path)
        for rg_idx in range(file_metadata.num_row_groups):
            row_group = file_metadata.row_group(rg_idx)
            for col_idx in range(row_group.num_columns):
                compression = row_group.column(col_idx).compression
                assert compression.lower() == "lz4", (
                    f"{parquet_path.name} column {col_idx} uses {compression!r}, expected LZ4"
                )


def test_parquet_no_dictionary_encoding(tmp_path, writer: ParquetFeatureCacheWriter) -> None:
    """Feature caches are written without dictionary encoding.

    Most feature columns are continuous floats, so dictionary encoding slows the write
    and enlarges the file overall.
    """
    rng = np.random.default_rng(13)
    identity_dir = tmp_path / "identity_0"
    window_data = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)}

    writer.write_per_frame(
        identity_dir, _metadata(avg_wall_length=42.5), _per_frame_data(rng, with_aux=True)
    )
    writer.write_window(identity_dir, _metadata(), 5, window_data)

    for parquet_path in [identity_dir / "per_frame.parquet", identity_dir / "window_5.parquet"]:
        file_metadata = pq.read_metadata(parquet_path)
        for rg_idx in range(file_metadata.num_row_groups):
            row_group = file_metadata.row_group(rg_idx)
            for col_idx in range(row_group.num_columns):
                column = row_group.column(col_idx)
                assert not column.has_dictionary_page, (
                    f"{parquet_path.name} column {column.path_in_schema} is dictionary encoded"
                )


def test_parquet_reads_dictionary_encoded_cache(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Caches written with dictionary encoding, as earlier versions did, still read back."""
    rng = np.random.default_rng(14)
    identity_dir = tmp_path / "identity_0"
    data = _per_frame_data(rng, with_aux=True)
    window_data = {f"mod op feat_{i}": rng.standard_normal(_N_FRAMES) for i in range(3)}
    writer.write_per_frame(identity_dir, _metadata(avg_wall_length=42.5), data)
    writer.write_window(identity_dir, _metadata(), 5, window_data)

    # rewrite both files the way earlier versions did, with pyarrow's default encoding
    for parquet_path in [identity_dir / "per_frame.parquet", identity_dir / "window_5.parquet"]:
        pq.write_table(pq.read_table(parquet_path), parquet_path, compression="lz4")
        row_group = pq.read_metadata(parquet_path).row_group(0)
        for col_idx in range(row_group.num_columns):
            assert row_group.column(col_idx).has_dictionary_page

    per_frame = reader.read_per_frame(identity_dir)
    window = reader.read_window(identity_dir, 5)

    np.testing.assert_array_equal(per_frame.frame_valid, data.frame_valid)
    for key in data.features:
        np.testing.assert_array_equal(per_frame.features[key], data.features[key], err_msg=key)
    np.testing.assert_array_equal(per_frame.closest_identities, data.closest_identities)
    np.testing.assert_array_equal(per_frame.closest_fov_identities, data.closest_fov_identities)
    np.testing.assert_array_equal(per_frame.closest_corners, data.closest_corners)
    np.testing.assert_array_equal(per_frame.closest_lixit, data.closest_lixit)
    assert set(per_frame.wall_distances) == set(data.wall_distances)
    for direction in data.wall_distances:
        np.testing.assert_array_equal(
            per_frame.wall_distances[direction], data.wall_distances[direction], err_msg=direction
        )
    for key in window_data:
        np.testing.assert_array_equal(window[key], window_data[key], err_msg=key)


@pytest.mark.parametrize(
    ("written", "expected", "valid"),
    [(None, None, True), (1, 1, True), (1, 2, False), (None, 1, False), (1, None, False)],
    ids=["unified", "same-revision", "other-revision", "unconverted-cache", "converted-cache"],
)
def test_parquet_converter_revision_must_match(
    tmp_path,
    writer: ParquetFeatureCacheWriter,
    written: int | None,
    expected: int | None,
    valid: bool,
) -> None:
    """Features computed from a conversion by another converter revision are stale."""
    identity_dir = tmp_path / "identity_0"
    metadata = FeatureCacheMetadata(
        feature_version=_FEATURE_VERSION,
        identity=0,
        num_frames=_N_FRAMES,
        pose_hash=_POSE_HASH,
        converter_revision=written,
    )
    writer.write_per_frame(identity_dir, metadata, _per_frame_data(np.random.default_rng(9)))

    reader = ParquetFeatureCacheReader(_FEATURE_VERSION, _POSE_HASH, _DISTANCE_SCALE, expected)
    if valid:
        assert reader.read_metadata(identity_dir).converter_revision == written
    else:
        with pytest.raises(PoseHashException):
            reader.read_per_frame(identity_dir)


# ---------------------------------------------------------------------------
# Partial column reads
# ---------------------------------------------------------------------------


def test_parquet_read_per_frame_columns(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Only the selected columns are read, in order, with the frame-valid mask."""
    rng = np.random.default_rng(5)
    identity_dir = tmp_path / "identity_0"
    data = _per_frame_data(rng, with_aux=True)
    writer.write_per_frame(identity_dir, _metadata(avg_wall_length=10.0), data)

    seen: list[str] = []

    def select(all_cols: list[str]) -> list[str]:
        seen.extend(all_cols)
        return ["mod feat_3", "mod feat_1"]

    features, frame_valid, columns = reader.read_per_frame_columns(identity_dir, select)

    assert "_jabs_frame_valid" in seen and "mod feat_0" in seen
    assert columns == ["mod feat_3", "mod feat_1"]
    assert features.dtype == np.float32
    assert features.shape == (_N_FRAMES, 2)
    np.testing.assert_array_almost_equal(features[:, 0], data.features["mod feat_3"], decimal=5)
    np.testing.assert_array_almost_equal(features[:, 1], data.features["mod feat_1"], decimal=5)
    np.testing.assert_array_equal(frame_valid, data.frame_valid > 0)
    assert frame_valid.dtype == np.bool_


def test_parquet_read_per_frame_columns_keeps_nan(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """NaN feature values are returned as is; the caller decides how to treat them."""
    rng = np.random.default_rng(6)
    identity_dir = tmp_path / "identity_0"
    data = _per_frame_data(rng)
    data.features["mod feat_0"][3] = np.nan
    writer.write_per_frame(identity_dir, _metadata(), data)

    features, _, _ = reader.read_per_frame_columns(identity_dir, lambda cols: ["mod feat_0"])

    assert np.isnan(features[3, 0])


def test_parquet_read_per_frame_columns_none_selected(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Selecting no columns returns an empty feature array with one row per frame."""
    rng = np.random.default_rng(7)
    identity_dir = tmp_path / "identity_0"
    writer.write_per_frame(identity_dir, _metadata(), _per_frame_data(rng))

    features, frame_valid, columns = reader.read_per_frame_columns(identity_dir, lambda cols: [])

    assert features.shape == (_N_FRAMES, 0)
    assert frame_valid.shape == (_N_FRAMES,)
    assert columns == []


def test_parquet_read_per_frame_columns_without_frame_valid(
    tmp_path, reader: ParquetFeatureCacheReader
) -> None:
    """A per-frame file without the frame-valid column treats every frame as valid."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    pq.write_table(pa.table({"mod feat_0": [1.0, 2.0, 3.0]}), identity_dir / "per_frame.parquet")

    features, frame_valid, _ = reader.read_per_frame_columns(identity_dir, lambda cols: cols)

    np.testing.assert_array_equal(features[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(frame_valid, [True, True, True])


def test_parquet_read_per_frame_columns_empty_without_frame_valid(
    tmp_path, reader: ParquetFeatureCacheReader
) -> None:
    """Selecting no columns without _jabs_frame_valid still returns exact row count."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    pq.write_table(pa.table({"mod feat_0": [1.0, 2.0, 3.0]}), identity_dir / "per_frame.parquet")

    features, frame_valid, columns = reader.read_per_frame_columns(identity_dir, lambda cols: [])

    assert features.shape == (3, 0)
    assert frame_valid.shape == (3,)
    assert np.all(frame_valid)
    assert columns == []


def test_parquet_read_per_frame_columns_empty_with_frame_valid(
    tmp_path, reader: ParquetFeatureCacheReader
) -> None:
    """Selecting no columns with _jabs_frame_valid present still returns the mask and row count."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "_jabs_frame_valid": pa.array([1, 0, 1], type=pa.uint8()),
                "mod feat_0": [1.0, 2.0, 3.0],
            }
        ),
        identity_dir / "per_frame.parquet",
    )

    features, frame_valid, columns = reader.read_per_frame_columns(identity_dir, lambda cols: [])

    assert features.shape == (3, 0)
    np.testing.assert_array_equal(frame_valid, [True, False, True])
    assert columns == []


def test_parquet_read_per_frame_columns_deduplicates_and_passes_use_threads(
    tmp_path, monkeypatch: pytest.MonkeyPatch, reader: ParquetFeatureCacheReader
) -> None:
    """Duplicate requested columns are read once and use_threads is forwarded faithfully."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "_jabs_frame_valid": pa.array([1, 0, 1], type=pa.uint8()),
                "mod feat_0": [1.0, 2.0, 3.0],
                "mod feat_1": [4.0, 5.0, 6.0],
            }
        ),
        identity_dir / "per_frame.parquet",
    )

    seen_calls: list[tuple[list[str], bool]] = []
    orig_read = pq.ParquetFile.read

    def _spy_read(
        self: pq.ParquetFile,
        *args: object,
        columns: list[str] | None = None,
        use_threads: bool = True,
        **kwargs: object,
    ) -> pa.Table:
        """Record columns and use_threads forwarded to ParquetFile.read."""
        seen_calls.append((list(columns or []), bool(use_threads)))
        return orig_read(self, *args, columns=columns, use_threads=use_threads, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read", _spy_read)

    features, frame_valid, columns = reader.read_per_frame_columns(
        identity_dir,
        lambda cols: ["mod feat_0", "_jabs_frame_valid", "mod feat_0"],
    )

    assert columns == ["mod feat_0", "_jabs_frame_valid", "mod feat_0"]
    assert features.shape == (3, 3)
    np.testing.assert_array_equal(features[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(features[:, 1], [1.0, 0.0, 1.0])
    np.testing.assert_array_equal(features[:, 2], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(frame_valid, [True, False, True])
    assert seen_calls == [(["_jabs_frame_valid", "mod feat_0"], True)]

    reader.read_per_frame_columns(identity_dir, lambda cols: ["mod feat_1"], use_threads=False)
    assert seen_calls[-1] == (["_jabs_frame_valid", "mod feat_1"], False)


def test_parquet_read_per_frame_columns_does_not_delete_on_error(
    tmp_path, reader: ParquetFeatureCacheReader
) -> None:
    """An unreadable file raises and is left in place."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    bad = identity_dir / "per_frame.parquet"
    bad.write_bytes(b"not parquet")

    with pytest.raises(pa.ArrowException):
        reader.read_per_frame_columns(identity_dir, lambda cols: cols)
    assert bad.exists()


def test_parquet_read_per_frame_selected_columns(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """A selector sees feature columns only; the auxiliary arrays are read regardless."""
    data = _per_frame_data(np.random.default_rng(20), with_aux=True)
    writer.write_per_frame(tmp_path, _metadata(avg_wall_length=10.0), data)
    offered: list[str] = []

    def select(columns: list[str]) -> list[str]:
        offered.extend(columns)
        return ["mod feat_3", "mod feat_1"]

    result = reader.read_per_frame(tmp_path, select)

    assert offered == sorted(data.features)
    assert list(result.features) == ["mod feat_3", "mod feat_1"]
    np.testing.assert_array_equal(result.features["mod feat_3"], data.features["mod feat_3"])
    np.testing.assert_array_equal(result.frame_valid, data.frame_valid)
    np.testing.assert_array_equal(result.closest_identities, data.closest_identities)
    assert set(result.wall_distances) == {"top", "bottom"}


def test_parquet_auxiliary_arrays_can_be_left_out(
    tmp_path: Path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """A caller that only uses the features skips the auxiliary arrays."""
    data = _per_frame_data(np.random.default_rng(27), with_aux=True)
    writer.write_per_frame(tmp_path, _metadata(avg_wall_length=10.0), data)

    result = reader.read_per_frame(tmp_path, include_auxiliary=False)

    np.testing.assert_array_equal(result.frame_valid, data.frame_valid)
    assert set(result.features) == set(data.features)
    assert result.closest_identities is None
    assert result.closest_fov_identities is None
    assert result.closest_corners is None
    assert result.closest_lixit is None
    assert result.wall_distances == {}


def test_parquet_unreadable_per_frame_is_left_alone(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """Reading a damaged per-frame file raises OSError without deleting anything."""
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(np.random.default_rng(21)))
    (tmp_path / "per_frame.parquet").write_bytes(b"damaged")

    with pytest.raises(OSError):
        reader.read_per_frame(tmp_path)

    assert (tmp_path / "per_frame.parquet").read_bytes() == b"damaged"
    assert (tmp_path / "metadata.json").exists()


def test_parquet_per_frame_row_count_must_match_metadata(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """A per-frame file with another number of rows than the metadata records is unreadable."""
    data = _per_frame_data(np.random.default_rng(22))
    writer.write_per_frame(tmp_path, _metadata(num_frames=_N_FRAMES + 1), data)

    with pytest.raises(OSError, match=f"expected {_N_FRAMES + 1} rows, got {_N_FRAMES}"):
        reader.read_per_frame(tmp_path)


def test_parquet_per_frame_without_frame_valid_is_unreadable(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """A problem found while converting the columns is reported like any other damage."""
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(np.random.default_rng(23)))
    path = tmp_path / "per_frame.parquet"
    pq.write_table(pq.read_table(path).drop_columns(["_jabs_frame_valid"]), path)

    with pytest.raises(OSError, match="Unreadable per-frame cache"):
        reader.read_per_frame(tmp_path)


def test_parquet_selector_error_is_not_reported_as_an_unreadable_cache(
    tmp_path, writer: ParquetFeatureCacheWriter, reader: ParquetFeatureCacheReader
) -> None:
    """A bug in the caller's selector surfaces as itself, so nobody deletes a good cache."""
    writer.write_per_frame(tmp_path, _metadata(), _per_frame_data(np.random.default_rng(24)))

    def select(columns: list[str]) -> list[str]:
        raise RuntimeError("selector bug")

    with pytest.raises(RuntimeError, match="selector bug"):
        reader.read_per_frame(tmp_path, select)
