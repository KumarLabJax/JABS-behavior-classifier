"""Tests for the pose data hash: ``Pose.data_hash`` and ``pose_data_hash``."""

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from jabs.core.utils import hash_file
from jabs.feature_extraction.features import FEATURE_VERSION, IdentityFeatures
from jabs.feature_extraction.per_frame_cache import (
    CacheExpectation,
    CacheStatus,
    PoseParams,
    load_cached_per_frame,
)
from jabs.io.internal.pose_file import read_pose_file, write_pose_file
from jabs.io.internal.pose_file.convert import convert_legacy
from jabs.io.pose_estimation import Pose, PoseOpenError, conversion_cache, pose_data_hash

from .conftest import KEYPOINTS, make_points
from .contract import sample_path

Factory = Callable[..., Path]

# The factory's default file (6 frames, 2 identities), with one missing coordinate.
_PINNED = "points-blake2b:c2fd033a16a4adf03f0517fac34ca58246eb8adc806cfee7949b905210d793e5"


def _points_with_a_gap() -> npt.NDArray[np.float32]:
    """Return the factory's default points with one keypoint missing."""
    points = make_points(6, 2)
    points[2, 1, 0] = np.nan
    return points


def test_value_is_pinned(pose_file_factory: Factory) -> None:
    """The hash is stored with labels, so its value for a given pose must never change."""
    assert pose_data_hash(pose_file_factory(points=_points_with_a_gap())) == _PINNED


def test_same_when_only_the_created_date_differs(
    pose_file_factory: Factory, tmp_path: Path
) -> None:
    """Two files written from one pose at different times have one data hash."""
    first = pose_file_factory()
    second = tmp_path / "again_pose.h5"
    write_pose_file(read_pose_file(first), second, created="2027-01-01T00:00:00Z")

    assert hash_file(first) != hash_file(second)
    assert pose_data_hash(first) == pose_data_hash(second)


@pytest.mark.parametrize(
    "difference",
    [
        {"cm_per_pixel": 0.05},
        {"fps": None},
        {"bbox": True},
        {"segmentation": True},
        {"external_ids": ["a", "b"]},
        {"static_objects": {"corners": np.zeros((4, 1, 2), dtype=np.float32)}},
        {"point_valid": np.zeros((6, 2, KEYPOINTS), dtype=bool)},
        {"slot_usable": np.zeros((6, 2), dtype=bool)},
        {"convert_extra": {"note": "converted"}},
    ],
    ids=lambda difference: next(iter(difference)),
)
def test_covers_only_the_pose(pose_file_factory: Factory, difference: dict[str, object]) -> None:
    """Nothing in the file but the identities' coordinates changes the hash."""
    plain = pose_data_hash(pose_file_factory())
    assert pose_data_hash(pose_file_factory("other_pose.h5", **difference)) == plain


def test_ignores_slots_without_an_identity(pose_file_factory: Factory) -> None:
    """Labels belong to identities, so an instance that is not one does not count."""
    points = make_points(6, 3)
    changed = points.copy()
    changed[:, 2] += 1

    first = pose_file_factory(slots=3, identity=2, points=points)
    second = pose_file_factory("other_pose.h5", slots=3, identity=2, points=changed)
    assert (
        pose_data_hash(first)
        == pose_data_hash(second)
        == pose_data_hash(pose_file_factory("two_pose.h5"))
    )


def test_ignores_how_zero_and_nan_are_stored(pose_file_factory: Factory) -> None:
    """-0.0 is 0.0, and every NaN is the same missing coordinate."""
    points = make_points(6, 2)
    points[0, 0, 0] = 0.0
    points[1, 0, 0] = np.nan
    other = points.copy()
    other[0, 0, 0] = -0.0
    other[1, 0, 0] = np.array(0xFFC00001, dtype=np.uint32).view(np.float32)
    assert points.tobytes() != other.tobytes()

    first = pose_file_factory(points=points)
    assert pose_data_hash(first) == pose_data_hash(pose_file_factory("b_pose.h5", points=other))


def _swapped(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Swap the two animals from frame 3 on."""
    points[3:] = points[3:, ::-1].copy()
    return points


def _moved(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Move one keypoint in one frame."""
    points[5, 1, 11, 1] += 0.25
    return points


def _missing(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Remove one keypoint in one frame."""
    points[0, 0, 0] = np.nan
    return points


@pytest.mark.parametrize("change", [_swapped, _moved, _missing])
def test_differs_when_the_pose_does(
    pose_file_factory: Factory,
    change: Callable[[npt.NDArray[np.float32]], npt.NDArray[np.float32]],
) -> None:
    """Animals that swap identities, and any changed coordinate, change the hash."""
    changed = pose_file_factory("other_pose.h5", points=change(make_points(6, 2)))
    assert pose_data_hash(changed) != pose_data_hash(pose_file_factory())


def test_differs_when_the_same_values_have_another_shape(pose_file_factory: Factory) -> None:
    """Six frames of two animals are not twelve frames of one."""
    points = make_points(6, 2)
    first = pose_file_factory(points=points)
    second = pose_file_factory(
        "other_pose.h5",
        frames=12,
        slots=1,
        identity=1,
        points=points.reshape(12, 1, KEYPOINTS, 2),
    )
    assert pose_data_hash(first) != pose_data_hash(second)


@pytest.mark.parametrize("version", [3, 4, 5])
def test_legacy_file_and_its_conversion_agree(
    version: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy file has its conversion's hash, and hashing it leaves no conversion behind."""
    user_cache = tmp_path / "user-cache"
    monkeypatch.setattr(conversion_cache, "user_cache_dir", lambda _app: str(user_cache))
    legacy = tmp_path / f"vid_pose_est_v{version}.h5"
    shutil.copyfile(sample_path(version), legacy)
    converted = tmp_path / "vid_pose.h5"
    convert_legacy(legacy, converted)

    assert pose_data_hash(legacy) == pose_data_hash(converted)
    assert not list(user_cache.rglob("*.h5"))


def test_open_pose_agrees_and_keeps_its_hash(pose_file_factory: Factory) -> None:
    """``Pose.data_hash`` is the function's value, and stays readable after closing."""
    path = pose_file_factory()
    with Pose(path) as pose:
        value = pose.data_hash
    assert pose.data_hash == value == pose_data_hash(path)


def test_not_a_pose_file(tmp_path: Path) -> None:
    """A file that cannot be opened as a pose is refused."""
    path = tmp_path / "vid_pose.h5"
    path.write_bytes(b"not HDF5")
    with pytest.raises(PoseOpenError):
        pose_data_hash(path)


def _cache_status(path: Path, identity_dir: Path) -> CacheStatus:
    """Return whether an identity's cached features can be used with a pose file."""
    with Pose(path) as pose:
        params = PoseParams(pose.hash, converter_revision=pose.converter_revision)
        return load_cached_per_frame(
            identity_dir, CacheExpectation(FEATURE_VERSION, params)
        ).status


@pytest.mark.parametrize(
    "edit",
    [
        {"cm_per_pixel": 0.06},
        {"static_objects": {"corners": np.ones((4, 1, 2), dtype=np.float32)}},
        {"segmentation": False},
        {"bbox": True},
        {"point_valid": np.zeros((6, 2, KEYPOINTS), dtype=bool)},
    ],
    ids=lambda edit: next(iter(edit)),
)
def test_cached_features_do_not_go_by_the_data_hash(
    pose_file_factory: Factory, tmp_path: Path, edit: dict[str, object]
) -> None:
    """Features also depend on what the data hash leaves out, so such an edit makes them stale."""
    base = {
        "cm_per_pixel": 0.05,
        "static_objects": {"corners": np.zeros((4, 1, 2), dtype=np.float32)},
        "segmentation": True,
    }
    original = pose_file_factory(**base)
    edited = pose_file_factory("edited_pose.h5", **(base | edit))
    with Pose(original) as pose:
        IdentityFeatures("vid.mp4", 0, tmp_path / "features", pose)
    identity_dir = tmp_path / "features" / "vid" / "0"

    assert pose_data_hash(edited) == pose_data_hash(original)
    assert _cache_status(original, identity_dir) is CacheStatus.OK
    assert _cache_status(edited, identity_dir) is CacheStatus.STALE
