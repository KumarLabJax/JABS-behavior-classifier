"""Tests for IdentityFeatures auto-detection and Parquet cache round-trip."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

import jabs.feature_extraction.features as features_module
import jabs.io.pose_estimation as pose_est_module
from jabs.core.enums import CacheFormat
from jabs.core.pose_protocol import PoseLike
from jabs.core.utils import pose_file_stem
from jabs.feature_extraction.feature_timing import (
    GROUP_SETUP_FEATURE,
    FeatureTimings,
    TimingStage,
)
from jabs.feature_extraction.features import IdentityFeatures
from jabs.io.feature_cache import detect_cache_format
from jabs.io.feature_cache.hdf5 import HDF5FeatureCacheReader
from jabs.project.track_labels import TrackLabels

_SAMPLE_POSE_V5 = Path(__file__).parent.parent / "data" / "sample_pose_est_v5.h5"

_SOURCE_FILE = "sample_pose_est_v5.h5"
_IDENTITY = 0
_WINDOW_SIZE = 5


@pytest.fixture(scope="module")
def pose_est_v5():
    """Load the sample v5 pose estimation from a temporary copy.

    Yields:
        Pose: Pose estimation object backed by a temporary file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        pose_path = Path(tmpdir) / _SAMPLE_POSE_V5.name
        shutil.copy(_SAMPLE_POSE_V5, pose_path)
        yield pose_est_module.open_pose_file(pose_path)


def _make_identity_features(
    pose_est,
    directory,
    *,
    force: bool,
    cache_format: CacheFormat = CacheFormat.HDF5,
) -> IdentityFeatures:
    """Construct an IdentityFeatures instance with consistent settings."""
    return IdentityFeatures(
        source_file=_SOURCE_FILE,
        identity=_IDENTITY,
        directory=directory,
        pose_est=pose_est,
        force=force,
        op_settings={},
        cache_format=cache_format,
    )


# ---------------------------------------------------------------------------
# detect_cache_format tests
# ---------------------------------------------------------------------------


def test_autodetect_parquet(tmp_path) -> None:
    """detect_cache_format returns PARQUET when metadata.json is present."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    (identity_dir / "metadata.json").touch()

    assert detect_cache_format(identity_dir) == CacheFormat.PARQUET


def test_autodetect_hdf5(tmp_path) -> None:
    """detect_cache_format returns HDF5 when features.h5 is present and metadata.json is absent."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    (identity_dir / "features.h5").touch()

    assert detect_cache_format(identity_dir) == CacheFormat.HDF5


def test_autodetect_none(tmp_path) -> None:
    """detect_cache_format returns None when neither sentinel file is present."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()

    assert detect_cache_format(identity_dir) is None


def test_autodetect_parquet_takes_priority(tmp_path) -> None:
    """detect_cache_format returns PARQUET when both metadata.json and features.h5 are present."""
    identity_dir = tmp_path / "identity_0"
    identity_dir.mkdir()
    (identity_dir / "metadata.json").touch()
    (identity_dir / "features.h5").touch()

    assert detect_cache_format(identity_dir) == CacheFormat.PARQUET


# ---------------------------------------------------------------------------
# Parquet round-trip integration tests
# ---------------------------------------------------------------------------


def test_identity_features_parquet_round_trip(tmp_path, pose_est_v5) -> None:
    """Per-frame features loaded from a Parquet cache must equal freshly computed values."""
    computed = _make_identity_features(
        pose_est_v5, tmp_path, force=True, cache_format=CacheFormat.PARQUET
    )
    cached = _make_identity_features(
        pose_est_v5, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )

    computed_flat = IdentityFeatures.merge_per_frame_features(computed.get_per_frame())
    cached_flat = IdentityFeatures.merge_per_frame_features(cached.get_per_frame())

    assert set(computed_flat) == set(cached_flat)
    for key in computed_flat:
        np.testing.assert_array_almost_equal(cached_flat[key], computed_flat[key], err_msg=key)


def test_identity_features_parquet_window_round_trip(
    tmp_path: Path, pose_est_v5_short: PoseLike
) -> None:
    """Window features loaded from a Parquet cache must equal freshly computed values."""
    computed = _make_identity_features(
        pose_est_v5_short, tmp_path, force=True, cache_format=CacheFormat.PARQUET
    )
    computed_window = computed.get_window_features(_WINDOW_SIZE, force=True)

    cached = _make_identity_features(
        pose_est_v5_short, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )
    cached_window = cached.get_window_features(_WINDOW_SIZE)

    computed_flat = IdentityFeatures.merge_window_features(computed_window)
    cached_flat = IdentityFeatures.merge_window_features(cached_window)

    assert set(computed_flat) == set(cached_flat)
    for key in computed_flat:
        np.testing.assert_array_almost_equal(cached_flat[key], computed_flat[key], err_msg=key)


def test_window_cache_readable_after_first_compute(
    tmp_path: Path,
    pose_est_v5_short: PoseLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single IdentityFeatures instance can load window features it just wrote.

    Regression test: when no cache exists at construction time, _reader was left
    as None after writing the per-frame cache, causing every get_window_features()
    call on the same instance to recompute instead of loading from disk.
    """
    # First call with no existing cache — writes per-frame cache and initializes reader.
    instance = _make_identity_features(pose_est_v5_short, tmp_path, force=False)

    # The regression: _reader was left None after the first compute.  The fix
    # initializes it inside __init__ so this assertion catches a regression before
    # get_window_features is even called.
    assert instance._reader is not None, "_reader must be set after first compute"

    # Count window recomputes. A silent recompute returns the same values as a cache
    # load, so comparing the two results cannot tell them apart. The method is
    # name-mangled, hence the spelled-out attribute name.
    compute_window = "_IdentityFeatures__compute_window_features"
    real_compute_window = getattr(IdentityFeatures, compute_window)
    computed_window_sizes: list[int] = []

    def _counting_compute_window(self: IdentityFeatures, window_size: int):
        computed_window_sizes.append(window_size)
        return real_compute_window(self, window_size)

    monkeypatch.setattr(IdentityFeatures, compute_window, _counting_compute_window)

    # First get_window_features call: computes and writes window cache.
    first = instance.get_window_features(_WINDOW_SIZE)

    # Second call on the same instance: must load from cache, not recompute.
    second = instance.get_window_features(_WINDOW_SIZE)

    assert computed_window_sizes == [_WINDOW_SIZE]

    first_flat = IdentityFeatures.merge_window_features(first)
    second_flat = IdentityFeatures.merge_window_features(second)

    assert set(first_flat) == set(second_flat)
    for key in first_flat:
        np.testing.assert_array_equal(second_flat[key], first_flat[key], err_msg=key)


def _flat_window(
    instance: IdentityFeatures, *, force: bool = False
) -> features_module.FlatFeatureMap:
    """Return an instance's window features for ``_WINDOW_SIZE`` as a flat dict."""
    return IdentityFeatures.merge_window_features(
        instance.get_window_features(_WINDOW_SIZE, force=force)
    )


def _forbid_window_compute(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make computing window features fail, so a test can require a cache hit."""

    def _fail(self: IdentityFeatures, window_size: int) -> None:
        raise AssertionError("window features were recomputed instead of loaded")

    monkeypatch.setattr(IdentityFeatures, "_IdentityFeatures__compute_window_features", _fail)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_float64_to_float32_converts_only_float64_and_clips_overflow() -> None:
    """Finite values beyond float32's range are clipped; infinities, NaN and non-floats keep."""
    largest = np.finfo(np.float32).max
    arrays = {
        "values": np.array([1e39, -1e39, np.inf, -np.inf, np.nan, 1.5]),
        "mask": np.array([1, 0], dtype=np.uint16),
    }

    features_module._float64_to_float32(arrays)

    assert arrays["values"].dtype == np.float32
    np.testing.assert_array_equal(
        arrays["values"],
        np.array([largest, -largest, np.inf, -np.inf, np.nan, 1.5], dtype=np.float32),
    )
    assert arrays["mask"].dtype == np.uint16


def test_window_features_are_float32_rounded_from_float64(
    pose_est_v5_short: PoseLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Window features are computed in float64 and rounded to float32, not computed in float32.

    The classifiers already train on float32 features, so rounding here must give
    exactly the values the classifier saw before.
    """
    with monkeypatch.context() as patch:
        patch.setattr(features_module, "_float64_to_float32", lambda _arrays: None)
        reference = _flat_window(_make_identity_features(pose_est_v5_short, None, force=True))
    float64_names = [name for name, values in reference.items() if values.dtype == np.float64]
    assert float64_names, "no float64 window features to check"

    window = _flat_window(_make_identity_features(pose_est_v5_short, None, force=True))

    assert {values.dtype for values in window.values()} == {np.dtype(np.float32)}
    for name in float64_names:
        np.testing.assert_array_equal(
            window[name], reference[name].astype(np.float32), err_msg=name
        )


@pytest.mark.parametrize(
    "cache_format", [CacheFormat.PARQUET, CacheFormat.HDF5], ids=["parquet", "hdf5"]
)
def test_cached_window_features_match_a_fresh_compute_exactly(
    tmp_path: Path,
    pose_est_v5_short: PoseLike,
    monkeypatch: pytest.MonkeyPatch,
    cache_format: CacheFormat,
) -> None:
    """A window cache hit returns exactly the float32 values a fresh compute returns."""
    fresh = _flat_window(
        _make_identity_features(
            pose_est_v5_short, tmp_path, force=True, cache_format=cache_format
        ),
        force=True,
    )
    _forbid_window_compute(monkeypatch)

    cached = _flat_window(
        _make_identity_features(
            pose_est_v5_short, tmp_path, force=False, cache_format=cache_format
        )
    )

    assert set(cached) == set(fresh)
    for name, values in fresh.items():
        assert cached[name].dtype == np.float32, name
        np.testing.assert_array_equal(cached[name], values, err_msg=name)


@pytest.mark.parametrize(
    "cache_format", [CacheFormat.PARQUET, CacheFormat.HDF5], ids=["parquet", "hdf5"]
)
def test_float64_window_cache_loads_as_float32(
    tmp_path: Path,
    pose_est_v5_short: PoseLike,
    monkeypatch: pytest.MonkeyPatch,
    cache_format: CacheFormat,
) -> None:
    """A window cache written before window features were float32 still loads, as float32."""
    with monkeypatch.context() as patch:
        patch.setattr(features_module, "_float64_to_float32", lambda _arrays: None)
        old = _flat_window(
            _make_identity_features(
                pose_est_v5_short, tmp_path, force=True, cache_format=cache_format
            ),
            force=True,
        )
    assert any(values.dtype == np.float64 for values in old.values())
    _forbid_window_compute(monkeypatch)

    loaded = _flat_window(
        _make_identity_features(
            pose_est_v5_short, tmp_path, force=False, cache_format=cache_format
        )
    )

    for name, values in old.items():
        assert loaded[name].dtype == np.float32, name
        np.testing.assert_array_equal(loaded[name], values.astype(np.float32), err_msg=name)


def test_window_compute_after_flat_per_frame_cache_hit(
    tmp_path: Path, pose_est_v5_short: PoseLike
) -> None:
    """Window recompute works after per-frame flat cache access.

    Regression test: when per-frame data came from the flattened cache path,
    _per_frame could remain None. If a window-size cache miss then forced
    recomputation, window feature modules received None and crashed.
    """
    # Seed a cache so the next instance loads _per_frame_flat from disk.
    _make_identity_features(
        pose_est_v5_short, tmp_path, force=True, cache_format=CacheFormat.PARQUET
    )
    cached = _make_identity_features(
        pose_est_v5_short, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )

    labels = np.full(cached._num_frames, TrackLabels.Label.BEHAVIOR, dtype=np.int8)
    per_frame_flat = cached.get_per_frame_flat(labels)
    assert per_frame_flat

    # Use a distinct window size to force a window-cache miss/recompute path.
    window_features = cached.get_window_features(_WINDOW_SIZE + 2, labels)
    assert {"angles", "pairwise_distances"} <= set(window_features)

    window_flat = IdentityFeatures.merge_window_features(window_features)
    assert window_flat
    assert len({values.shape for values in window_flat.values()}) == 1


def test_label_filtered_getters_select_the_same_frames(
    tmp_path: Path, pose_est_v5_short: PoseLike
) -> None:
    """Every labels-filtered getter keeps exactly the same rows.

    ``get_per_frame``, ``get_per_frame_flat`` and ``get_window_features`` all accept
    a label array and narrow their arrays to the frames that are labeled *and* that
    the identity exists in. A classifier is trained on rows one of them returned and
    scored against rows another returned, so if the three ever stopped agreeing the
    rows would silently pair with the wrong frames' labels instead of failing.
    """
    # seed the cache, then reopen so the flat per-frame path is the one exercised
    _make_identity_features(pose_est_v5_short, tmp_path, force=True)
    features = _make_identity_features(pose_est_v5_short, tmp_path, force=False)
    assert features._per_frame_flat is not None

    identity_mask = np.asarray(pose_est_v5_short.identity_mask(_IDENTITY))
    # the shortened fixture keeps a gap in identity 0, so the mask really does bite
    assert np.count_nonzero(identity_mask == 0) > 0

    labels = np.full(features._num_frames, TrackLabels.Label.NONE, dtype=np.int8)
    labels[::3] = TrackLabels.Label.BEHAVIOR
    labels[1::3] = TrackLabels.Label.NOT_BEHAVIOR

    expected = np.count_nonzero((labels != TrackLabels.Label.NONE) & (identity_mask != 0))
    assert 0 < expected < features._num_frames

    per_frame_flat = features.get_per_frame_flat(labels)
    assert per_frame_flat
    assert {values.shape[0] for values in per_frame_flat.values()} == {expected}

    per_frame = features.get_per_frame(labels)
    assert per_frame
    assert {values.shape[0] for module in per_frame.values() for values in module.values()} == {
        expected
    }

    window_flat = IdentityFeatures.merge_window_features(
        features.get_window_features(_WINDOW_SIZE, labels)
    )
    assert window_flat
    assert {values.shape[0] for values in window_flat.values()} == {expected}


def test_get_features_arrays_cover_every_frame(
    tmp_path: Path, pose_est_v5_short: PoseLike
) -> None:
    """get_features() returns frame-aligned arrays plus the valid-frame indexes.

    The feature arrays hold one row per frame of the video, including frames the
    identity is absent from, and ``frame_indexes`` separately lists the frames it
    is present in. ``Classifier.predict_proba()`` depends on that split: it indexes
    its result rows with ``frame_indexes`` directly, which is only correct while
    both use the same frame numbering.
    """
    features = _make_identity_features(pose_est_v5_short, tmp_path, force=True)
    result = features.get_features(_WINDOW_SIZE)

    identity_mask = pose_est_v5_short.identity_mask(_IDENTITY)
    # the shortened sample keeps a gap in identity 0, so the indexes are a real subset
    assert np.count_nonzero(identity_mask == 0) > 0

    for group in ("per_frame", "window"):
        assert result[group]
        for name, values in result[group].items():
            assert values.shape[0] == pose_est_v5_short.num_frames, f"{group} {name}"

    np.testing.assert_array_equal(result["frame_indexes"], np.flatnonzero(identity_mask == 1))


def test_force_with_format_change_removes_stale_sentinel(tmp_path, pose_est_v5) -> None:
    """force=True with a different cache_format removes the old sentinel before writing.

    Regression test: when an existing Parquet cache (metadata.json) was present
    and force=True + cache_format=HDF5 wrote a new features.h5, the stale
    metadata.json remained. Subsequent force=False runs would find metadata.json
    first and read the stale Parquet cache instead of the freshly written HDF5 one.
    """
    # Write an initial Parquet cache.
    _make_identity_features(pose_est_v5, tmp_path, force=True, cache_format=CacheFormat.PARQUET)
    identity_dir = tmp_path / pose_file_stem(_SOURCE_FILE) / str(_IDENTITY)
    assert (identity_dir / "metadata.json").exists()

    # Force-recompute into HDF5 format.
    _make_identity_features(pose_est_v5, tmp_path, force=True, cache_format=CacheFormat.HDF5)

    # The stale Parquet sentinel must be gone; only the HDF5 file should remain.
    assert not (identity_dir / "metadata.json").exists()
    assert not any(identity_dir.glob("*.parquet"))
    assert (identity_dir / "features.h5").exists()

    # A subsequent force=False run must read the HDF5 cache, not a stale Parquet one.
    reloaded = _make_identity_features(pose_est_v5, tmp_path, force=False)
    assert isinstance(reloaded._reader, HDF5FeatureCacheReader)
    assert reloaded._per_frame_flat is not None, "per-frame features must load from the cache"


def test_feature_dir_matches_for_pose_and_video_source(tmp_path, pose_est_v5) -> None:
    """Identity feature directory is the same for pose and video source filenames.

    The cache path must not depend on whether the caller passes the pose filename
    (jabs-classify / jabs-cli compute-features) or the video filename (jabs-init /
    GUI). Both must resolve to the same directory.
    """
    pose_source = IdentityFeatures(
        source_file="sample_pose_est_v5.h5",
        identity=_IDENTITY,
        directory=tmp_path,
        pose_est=pose_est_v5,
        op_settings={},
    )
    video_source = IdentityFeatures(
        source_file="sample.mp4",
        identity=_IDENTITY,
        directory=tmp_path,
        pose_est=pose_est_v5,
        op_settings={},
    )

    assert pose_source._identity_feature_dir == video_source._identity_feature_dir
    assert pose_source._identity_feature_dir == tmp_path / "sample" / str(_IDENTITY)


def test_legacy_cache_dir_is_renamed(tmp_path, pose_est_v5, caplog) -> None:
    """A legacy ``<name>_pose_est_vN`` cache dir is renamed to ``<name>`` on construction.

    Cached features computed by the previous CLI layout must remain discoverable
    after the normalization fix.
    """
    legacy = tmp_path / "sample_pose_est_v5"
    legacy_identity = legacy / str(_IDENTITY)
    legacy_identity.mkdir(parents=True)
    sentinel = legacy_identity / "features.h5"
    sentinel.touch()

    with caplog.at_level("INFO", logger="jabs.feature_extraction.features"):
        instance = _make_identity_features(pose_est_v5, tmp_path, force=False)

    normalized = tmp_path / "sample"
    assert not legacy.exists(), "legacy dir should be renamed away"
    assert (normalized / str(_IDENTITY) / "features.h5").exists()
    assert instance._identity_feature_dir == normalized / str(_IDENTITY)
    assert any("renaming legacy feature cache" in r.message for r in caplog.records)


def test_legacy_cache_dir_left_alone_on_collision(tmp_path, pose_est_v5) -> None:
    """If the normalized destination already exists, the legacy dir is not renamed.

    This protects against collisions when multiple pose files in the same directory
    would normalize to the same stem (e.g. ``sample_pose_est_v5.h5`` and
    ``sample_pose_est_v6.h5`` both normalize to ``sample``).
    """
    legacy = tmp_path / "sample_pose_est_v5"
    legacy.mkdir()
    (legacy / "marker").touch()

    normalized = tmp_path / "sample"
    normalized.mkdir()
    (normalized / "other_marker").touch()

    _make_identity_features(pose_est_v5, tmp_path, force=False)

    assert legacy.exists(), "legacy dir must be preserved on collision"
    assert (legacy / "marker").exists()
    assert (normalized / "other_marker").exists()


def test_legacy_rename_failure_is_non_fatal(tmp_path, pose_est_v5, caplog, monkeypatch) -> None:
    """A rename failure logs a warning and lets construction proceed.

    Best-effort migration: an OS-level rename error must not abort feature
    extraction. The worst case is a recomputed cache.
    """
    legacy = tmp_path / "sample_pose_est_v5"
    legacy.mkdir()
    (legacy / "marker").touch()

    def _raise(self, *args, **kwargs):
        raise PermissionError("simulated rename failure")

    monkeypatch.setattr(Path, "rename", _raise)

    with caplog.at_level("WARNING", logger="jabs.feature_extraction.features"):
        instance = _make_identity_features(pose_est_v5, tmp_path, force=False)

    assert instance._identity_feature_dir == tmp_path / "sample" / str(_IDENTITY)
    assert legacy.exists(), "legacy dir untouched after failed rename"
    assert any("failed to rename" in r.message for r in caplog.records)


def test_timings_cover_computed_features_but_not_cache_hits(tmp_path, pose_est_v5_short) -> None:
    """A timing collector records computed features and skips cached ones."""
    timings = FeatureTimings()
    features = IdentityFeatures(
        source_file=_SOURCE_FILE,
        identity=_IDENTITY,
        directory=tmp_path,
        pose_est=pose_est_v5_short,
        force=True,
        op_settings={},
        timings=timings,
    )
    features.get_window_features(_WINDOW_SIZE, force=True)

    stages = {(key.group, key.feature, key.stage) for key in timings.stats()}
    assert ("base", "angles", TimingStage.PER_FRAME) in stages
    assert ("base", "angles", TimingStage.WINDOW) in stages
    assert ("social", GROUP_SETUP_FEATURE, TimingStage.SETUP) in stages

    cached = FeatureTimings()
    reloaded = IdentityFeatures(
        source_file=_SOURCE_FILE,
        identity=_IDENTITY,
        directory=tmp_path,
        pose_est=pose_est_v5_short,
        force=False,
        op_settings={},
        timings=cached,
    )
    reloaded.get_window_features(_WINDOW_SIZE)
    assert len(cached) == 0


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_unreadable_parquet_cache_is_cleared_and_recomputed(
    pose_est_v5_short: PoseLike, tmp_path: Path, damage: str
) -> None:
    """Without readable per-frame features the whole cache goes, window files included."""
    first = _make_identity_features(
        pose_est_v5_short, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )
    first.get_window_features(_WINDOW_SIZE)
    identity_dir = tmp_path / pose_file_stem(_SOURCE_FILE) / str(_IDENTITY)
    assert (identity_dir / f"window_{_WINDOW_SIZE}.parquet").exists()
    if damage == "corrupt":
        (identity_dir / "per_frame.parquet").write_bytes(b"damaged")
    else:
        (identity_dir / "per_frame.parquet").unlink()

    recomputed = _make_identity_features(
        pose_est_v5_short, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )

    assert not (identity_dir / f"window_{_WINDOW_SIZE}.parquet").exists()
    expected = first.get_per_frame_flat()
    reloaded = _make_identity_features(
        pose_est_v5_short, tmp_path, force=False, cache_format=CacheFormat.PARQUET
    )
    assert reloaded._per_frame_flat is not None, "per-frame features must load from the cache"
    for features in (recomputed, reloaded):
        flat = features.get_per_frame_flat()
        assert set(flat) == set(expected)
        for column, values in expected.items():
            np.testing.assert_array_equal(flat[column], values, err_msg=column)
