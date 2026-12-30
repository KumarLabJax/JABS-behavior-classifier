"""Social features are skipped for single-mouse pose files when settings leave them out."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import jabs.io.pose_estimation as pose_est_module
from jabs.core.enums import CacheFormat, PoseCapability
from jabs.core.pose_protocol import PoseLike
from jabs.feature_extraction.features import IdentityFeatures
from jabs.feature_extraction.social_features import SocialFeatureGroup

_SOCIAL_MODULES = set(SocialFeatureGroup.module_names())
_WINDOW_SIZE = 2


@pytest.fixture
def single_mouse_pose(tmp_path: Path, single_mouse_v4: Callable[[Path], Path]) -> PoseLike:
    """A one-identity pose file whose format supports social features."""
    pose = pose_est_module.open_pose_file(single_mouse_v4(tmp_path / "one_pose_est_v4.h5"))
    assert PoseCapability.SOCIAL in pose.capabilities
    assert pose.num_identities == 1
    return pose


def _features(
    pose: PoseLike,
    directory: Path | None,
    op_settings: dict | None,
    cache_format: CacheFormat = CacheFormat.PARQUET,
) -> IdentityFeatures:
    """IdentityFeatures for identity 0 of ``pose``."""
    return IdentityFeatures(
        "one_pose_est_v4.h5",
        0,
        directory,
        pose,
        op_settings=op_settings,
        cache_format=cache_format,
    )


def _social_keys(flat: dict) -> list[str]:
    """Flat feature keys that belong to a social feature module."""
    return [k for k in flat if k.split(" ", 1)[0] in _SOCIAL_MODULES]


def _forbid_social(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make computing any social feature fail."""

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("social features were computed")

    monkeypatch.setattr(SocialFeatureGroup, "per_frame", _fail)
    monkeypatch.setattr(SocialFeatureGroup, "window", _fail)


def _forbid_recompute(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make computing per-frame or window features fail, so a test requires cache hits."""

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("features were recomputed instead of loaded")

    monkeypatch.setattr(
        IdentityFeatures, "_IdentityFeatures__initialize_from_pose_estimation", _fail
    )
    monkeypatch.setattr(IdentityFeatures, "_IdentityFeatures__compute_window_features", _fail)


def test_single_mouse_skips_social_when_settings_leave_it_out(
    tmp_path: Path, single_mouse_pose: PoseLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With social off, a one-mouse file computes no social features."""
    _forbid_social(monkeypatch)

    features = _features(single_mouse_pose, tmp_path / "features", {"social": False})
    window = IdentityFeatures.merge_window_features(features.get_window_features(_WINDOW_SIZE))

    assert window
    assert not _social_keys(window)


@pytest.mark.parametrize("op_settings", [{"social": True}, None, {}], ids=["on", "none", "unset"])
def test_single_mouse_computes_social_when_wanted(
    tmp_path: Path, single_mouse_pose: PoseLike, op_settings: dict | None
) -> None:
    """Social features are still computed when the settings ask for them or say nothing."""
    features = _features(single_mouse_pose, tmp_path / "features", op_settings)

    assert _social_keys(features.get_per_frame_flat())
    window = features.get_window_features(_WINDOW_SIZE)
    assert _social_keys(IdentityFeatures.merge_window_features(window))


def test_multi_mouse_still_computes_social_when_off(
    tmp_path: Path, pose_est_v5_short: PoseLike, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only one-mouse files skip social features; with several mice they are kept."""
    assert pose_est_v5_short.num_identities > 1
    calls = []
    original = SocialFeatureGroup.per_frame

    def _spy(self: SocialFeatureGroup, identity: int) -> dict:
        calls.append(identity)
        return original(self, identity)

    monkeypatch.setattr(SocialFeatureGroup, "per_frame", _spy)

    _features(pose_est_v5_short, None, {"social": False})

    assert calls == [0]


@pytest.mark.parametrize("cache_format", [CacheFormat.PARQUET, CacheFormat.HDF5])
def test_cache_without_social_is_recomputed_when_needed(
    tmp_path: Path, single_mouse_pose: PoseLike, cache_format: CacheFormat
) -> None:
    """A cache written without social features is recomputed once they are needed."""
    directory = tmp_path / "features"
    skipped = _features(single_mouse_pose, directory, {"social": False}, cache_format)
    skipped.get_window_features(_WINDOW_SIZE)

    needed = _features(single_mouse_pose, directory, {"social": True}, cache_format)

    assert _social_keys(needed.get_per_frame_flat())
    window = needed.get_window_features(_WINDOW_SIZE)
    assert _social_keys(IdentityFeatures.merge_window_features(window))


@pytest.mark.parametrize("cache_format", [CacheFormat.PARQUET, CacheFormat.HDF5])
def test_cache_with_social_is_reused_when_not_needed(
    tmp_path: Path,
    single_mouse_pose: PoseLike,
    cache_format: CacheFormat,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cache that already holds social features is loaded, not recomputed, with social off."""
    directory = tmp_path / "features"
    _features(single_mouse_pose, directory, {"social": True}, cache_format).get_window_features(
        _WINDOW_SIZE
    )
    _forbid_recompute(monkeypatch)

    features = _features(single_mouse_pose, directory, {"social": False}, cache_format)
    window = features.get_window_features(_WINDOW_SIZE)

    # social columns are in the cache but filtered out by the settings
    assert window
    assert not _social_keys(IdentityFeatures.merge_window_features(window))
