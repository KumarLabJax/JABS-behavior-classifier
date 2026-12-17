"""Tests for the per-frame positions a path image traces."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from shapely.geometry import MultiPoint
from shapely.geometry.base import BaseGeometry

from jabs.core.pose_skeleton import KeypointIndex
from jabs.path_image import HULL_CENTROID, point_choices, tracked_positions

_FRAMES = 6
_KEYPOINTS = len(KeypointIndex)


class StubPose:
    """Pose stand-in: keypoint ``k`` of frame ``f`` sits at ``(10 * f + k, 100 + k)``.

    Args:
        absent: Frames the identity is absent from.
        invalid_nose: Frames whose nose keypoint is invalid.
        no_hull: Frames with no convex hull.
    """

    def __init__(
        self,
        absent: tuple[int, ...] = (),
        invalid_nose: tuple[int, ...] = (),
        no_hull: tuple[int, ...] = (),
    ) -> None:
        frames = np.arange(_FRAMES, dtype=np.float32)[:, None]
        keypoints = np.arange(_KEYPOINTS, dtype=np.float32)[None, :]
        self._points = np.stack(
            [10 * frames + keypoints, np.broadcast_to(100 + keypoints, (_FRAMES, _KEYPOINTS))],
            axis=-1,
        )
        self._point_mask = np.ones((_FRAMES, _KEYPOINTS), dtype=bool)
        self._point_mask[list(invalid_nose), KeypointIndex.NOSE] = False
        self._identity_mask = np.ones(_FRAMES, dtype=bool)
        self._identity_mask[list(absent)] = False
        self._no_hull = set(no_hull)

    @property
    def num_frames(self) -> int:
        """Number of frames."""
        return _FRAMES

    def get_identity_poses(
        self, identity: int
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Return every frame's points and point mask."""
        return self._points, self._point_mask

    def identity_mask(self, identity: int) -> npt.NDArray[np.bool_]:
        """Return the frames the identity is present on."""
        return self._identity_mask

    def get_identity_convex_hulls(self, identity: int) -> list[BaseGeometry | None]:
        """Return a square hull centered on ``(10 * f + 5, 50)`` per frame."""
        hulls: list[BaseGeometry | None] = []
        for f in range(_FRAMES):
            if f in self._no_hull:
                hulls.append(None)
            else:
                x = 10 * f
                hulls.append(
                    MultiPoint([(x, 45), (x + 10, 45), (x + 10, 55), (x, 55)]).convex_hull
                )
        return hulls


def test_point_choices_lists_hull_centroid_then_every_keypoint() -> None:
    """The derived point comes first, then each keypoint's lowercase name."""
    choices = point_choices()
    assert choices[0] == HULL_CENTROID
    assert choices[1:] == [k.name.lower() for k in KeypointIndex]


@pytest.mark.parametrize("point", ["nose", "NOSE", "Nose"], ids=["lower", "upper", "mixed"])
def test_keypoint_positions(point: str) -> None:
    """A keypoint traces that keypoint's (x, y), matched case-insensitively."""
    positions = tracked_positions(StubPose(), 0, point)
    assert positions.shape == (_FRAMES, 2)
    assert positions.dtype == np.float64
    np.testing.assert_array_equal(positions[:, 0], 10 * np.arange(_FRAMES))
    np.testing.assert_array_equal(positions[:, 1], 100)


def test_keypoint_other_than_nose() -> None:
    """The requested keypoint's column is the one returned."""
    positions = tracked_positions(StubPose(), 0, "base_neck")
    np.testing.assert_array_equal(
        positions[:, 0], 10 * np.arange(_FRAMES) + KeypointIndex.BASE_NECK
    )


def test_invalid_keypoint_frames_are_nan() -> None:
    """A frame where the keypoint is invalid is NaN; the others are not."""
    positions = tracked_positions(StubPose(invalid_nose=(2, 3)), 0, "nose")
    invalid = np.isnan(positions).all(axis=1)
    np.testing.assert_array_equal(invalid, [False, False, True, True, False, False])


def test_absent_identity_frames_are_nan_for_keypoints_and_hulls() -> None:
    """A frame the identity is absent from is NaN whatever point is traced."""
    pose = StubPose(absent=(0, 5))
    for point in ("nose", HULL_CENTROID):
        invalid = np.isnan(tracked_positions(pose, 0, point)).all(axis=1)
        np.testing.assert_array_equal(invalid, [True, False, False, False, False, True])


def test_hull_centroid_positions() -> None:
    """hull-centroid traces the centroid of each frame's convex hull."""
    positions = tracked_positions(StubPose(), 0, HULL_CENTROID)
    np.testing.assert_allclose(positions[:, 0], 10 * np.arange(_FRAMES) + 5)
    np.testing.assert_allclose(positions[:, 1], 50)


def test_frames_without_a_hull_are_nan() -> None:
    """A frame with no hull (too few keypoints) is NaN."""
    positions = tracked_positions(StubPose(no_hull=(1, 4)), 0, HULL_CENTROID)
    invalid = np.isnan(positions).all(axis=1)
    np.testing.assert_array_equal(invalid, [False, True, False, False, True, False])


def test_unknown_point_raises() -> None:
    """A name that is neither a derived point nor a keypoint is refused."""
    with pytest.raises(ValueError, match="unknown point 'tail'"):
        tracked_positions(StubPose(), 0, "tail")
