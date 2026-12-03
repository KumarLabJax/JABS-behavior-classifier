"""Unit tests for jabs.core.utils.pose_util module."""

import numpy as np
import pytest
from shapely.geometry import MultiPoint
from shapely.geometry.base import BaseGeometry

from jabs.core.utils.pose_util import build_identity_mask, identity_centroids, identity_hull_at


class _StubPose:
    """Minimal pose stand-in exposing only what ``identity_centroids`` reads.

    Args:
        mask: Per-frame identity mask, one entry per frame.
        hulls: Per-frame convex hulls, ``None`` where no hull could be built.
    """

    def __init__(self, mask: np.ndarray, hulls: list) -> None:
        self.num_frames = len(mask)
        self._mask = mask
        self._hulls = hulls

    def identity_mask(self, identity: int) -> np.ndarray:
        """Return the per-frame identity mask."""
        return self._mask

    def get_identity_convex_hulls(self, identity: int) -> list:
        """Return the per-frame convex hulls."""
        return self._hulls


@pytest.fixture
def square_hull():
    """A unit square hull centered on (0.5, 0.5)."""
    return MultiPoint([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]).convex_hull


def test_identity_centroids_returns_hull_center(square_hull) -> None:
    """A present frame with a hull gets that hull's centroid."""
    poses = _StubPose(np.array([1], dtype=np.uint8), [square_hull])

    centroids = identity_centroids(poses, 0)

    assert centroids.shape == (1, 2)
    assert centroids.dtype == np.float32
    np.testing.assert_allclose(centroids[0], [0.5, 0.5])


def test_identity_centroids_absent_frame_is_nan(square_hull) -> None:
    """A frame the identity is absent from is NaN even if a hull is present."""
    poses = _StubPose(np.array([0], dtype=np.uint8), [square_hull])

    centroids = identity_centroids(poses, 0)

    assert np.isnan(centroids[0]).all()


def test_identity_centroids_present_frame_without_hull_is_nan(square_hull) -> None:
    """A present frame with no convex hull is NaN rather than raising.

    ``identity_mask()`` needs only one valid body keypoint on pose v3 while a convex
    hull needs three, so a frame can be masked present and still have no hull.
    """
    poses = _StubPose(np.array([1, 1, 0], dtype=np.uint8), [square_hull, None, None])

    centroids = identity_centroids(poses, 0)

    assert centroids.shape == (3, 2)
    np.testing.assert_allclose(centroids[0], [0.5, 0.5])
    assert np.isnan(centroids[1]).all()
    assert np.isnan(centroids[2]).all()


def test_identity_centroids_no_frames() -> None:
    """A pose with no frames yields an empty (0, 2) array."""
    poses = _StubPose(np.array([], dtype=np.uint8), [])

    centroids = identity_centroids(poses, 0)

    assert centroids.shape == (0, 2)


def _reference_identity_centroids(poses: _StubPose) -> np.ndarray:
    """Original per-frame implementation of ``identity_centroids``, kept as a reference."""
    centroids = np.full((poses.num_frames, 2), np.nan, dtype=np.float32)
    hulls = poses.get_identity_convex_hulls(0)
    for i in np.arange(poses.num_frames)[poses.identity_mask(0) == 1]:
        if hulls[i] is not None:
            centroids[i, :] = np.asarray(hulls[i].centroid.xy).squeeze()
    return centroids


@pytest.mark.parametrize("mask_dtype", [np.uint8, bool], ids=["uint8", "bool"])
def test_identity_centroids_matches_per_frame_reference(mask_dtype: type) -> None:
    """Vectorized centroids equal the original per-frame computation on mixed frames.

    Covers polygon hulls, the line and point hulls produced by collinear or coincident
    keypoints, frames without a hull, and frames the identity is absent from.
    """
    rng = np.random.default_rng(seed=3)
    hulls = []
    for i in range(60):
        points = rng.uniform(0.0, 800.0, (6, 2))
        if i % 7 == 0:
            points[:, 1] = points[0, 1]  # collinear: LineString hull
        if i % 11 == 0:
            points[:] = points[0]  # coincident: Point hull
        hulls.append(None if i % 5 == 0 else MultiPoint(points).convex_hull)
    mask = (rng.random(60) > 0.2).astype(mask_dtype)
    poses = _StubPose(mask, hulls)

    np.testing.assert_array_equal(
        identity_centroids(poses, 0), _reference_identity_centroids(poses)
    )


def test_build_identity_mask_ignores_tail_keypoints() -> None:
    """Only the body keypoints count; the two tail keypoints never do."""
    # three valid body keypoints -> present; tail-only -> absent
    point_mask = np.array(
        [
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=np.uint16,
    )

    mask = build_identity_mask(point_mask, min_valid_keypoints=3)

    np.testing.assert_array_equal(mask, [1, 0])


def test_build_identity_mask_applies_threshold() -> None:
    """A frame is present only once it reaches ``min_valid_keypoints``."""
    point_mask = np.zeros((4, 12), dtype=np.uint16)
    for frame in range(4):
        point_mask[frame, :frame] = 1

    np.testing.assert_array_equal(
        build_identity_mask(point_mask, min_valid_keypoints=1), [0, 1, 1, 1]
    )
    np.testing.assert_array_equal(
        build_identity_mask(point_mask, min_valid_keypoints=3), [0, 0, 0, 1]
    )


def test_build_identity_mask_identity_indexed_input() -> None:
    """An ``(#identities, #frames, #keypoints)`` mask keeps its leading axes."""
    point_mask = np.zeros((2, 3, 12), dtype=bool)
    point_mask[0, 1, :3] = True
    point_mask[1, 2, :5] = True

    mask = build_identity_mask(point_mask, min_valid_keypoints=3)

    assert mask.shape == (2, 3)
    np.testing.assert_array_equal(mask, [[0, 1, 0], [0, 0, 1]])


def test_build_identity_mask_returns_uint8() -> None:
    """The mask is uint8 0/1, the dtype the pose readers cache to HDF5."""
    point_mask = np.ones((2, 12), dtype=np.uint16)

    mask = build_identity_mask(point_mask, min_valid_keypoints=3)

    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}


def test_build_identity_mask_no_frames() -> None:
    """An empty frame axis yields an empty mask rather than raising."""
    mask = build_identity_mask(np.zeros((0, 12), dtype=np.uint16), min_valid_keypoints=3)

    assert mask.shape == (0,)


@pytest.mark.parametrize(
    ("frame_index", "expected_index"),
    [(0, 0), (1, None), (2, 2), (-1, None), (3, None), (10, None)],
    ids=["first", "no-hull", "last", "negative", "one-past-end", "far-past-end"],
)
def test_identity_hull_at(
    square_hull: BaseGeometry, frame_index: int, expected_index: int | None
) -> None:
    """In-range frames return that frame's hull; frames outside the video return None."""
    hulls = [square_hull, None, square_hull.buffer(1.0)]
    poses = _StubPose(np.ones(len(hulls), dtype=np.uint8), hulls)

    expected = None if expected_index is None else hulls[expected_index]
    assert identity_hull_at(poses, 0, frame_index) is expected
