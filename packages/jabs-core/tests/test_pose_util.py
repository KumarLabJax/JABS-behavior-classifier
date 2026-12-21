"""Unit tests for jabs.core.utils.pose_util module."""

from collections.abc import Callable
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.geometry.base import BaseGeometry

from jabs.core.types import SegmentationWindow
from jabs.core.utils import pose_util
from jabs.core.utils.pose_util import (
    build_identity_mask,
    contours_center_of_mass,
    identity_anchor_at,
    identity_centroids,
    identity_contours_at,
    identity_hull_at,
)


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


# -- segmentation anchor ----------------------------------------------------------

# counter-clockwise 10x10 square from (0, 0); center (5, 5), area 100
_SQUARE_10 = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.int32)


class _SegStubPose(_StubPose):
    """Stub pose with one frame of segmentation per entry of ``frames``.

    Args:
        frames: Per-frame list of ``(contour, is_external)`` pairs; a contour is an
            ``(L, 2)`` array, and an empty list means no contours on that frame.
        hulls: Per-frame convex hulls, ``None`` where there is none.
        has_flags: Whether the window carries external flags.
        has_segmentation: Whether the pose file has segmentation at all.
    """

    def __init__(
        self,
        frames: list[list[tuple[npt.NDArray[np.int32], bool]]],
        hulls: list[BaseGeometry | None] | None = None,
        has_flags: bool = True,
        has_segmentation: bool = True,
    ) -> None:
        hulls = [None] * len(frames) if hulls is None else hulls
        super().__init__(np.ones(len(frames), dtype=np.uint8), hulls)
        self.has_segmentation = has_segmentation
        capacity_c = max(1, max(len(f) for f in frames))
        capacity_p = max(1, max((len(c) for f in frames for c, _ in f), default=1))
        n = len(frames)
        # padding is filled with junk that must never be read
        self._contours = np.full((n, capacity_c, capacity_p, 2), -999, dtype=np.int32)
        self._count = np.zeros(n, dtype=np.uint32)
        self._length = np.zeros((n, capacity_c), dtype=np.uint32)
        self._flags = np.zeros((n, capacity_c), dtype=bool) if has_flags else None
        for i, frame in enumerate(frames):
            self._count[i] = len(frame)
            for c, (contour, external) in enumerate(frame):
                self._contours[i, c, : len(contour)] = contour
                self._length[i, c] = len(contour)
                if self._flags is not None:
                    self._flags[i, c] = external

    def segmentation_window(self, identity: int, start: int, stop: int) -> SegmentationWindow:
        """Return the frames ``[start, stop)``."""
        return SegmentationWindow(
            contours=self._contours[start:stop],
            contour_count=self._count[start:stop],
            contour_length=self._length[start:stop],
            external_flag=None if self._flags is None else self._flags[start:stop],
            start=start,
        )


def test_center_of_mass_square() -> None:
    """A single square's center of mass is its center."""
    assert contours_center_of_mass([_SQUARE_10], np.array([True])) == pytest.approx((5.0, 5.0))


def test_center_of_mass_independent_of_winding() -> None:
    """A clockwise contour gives the same center as a counter-clockwise one."""
    clockwise = _SQUARE_10[::-1]
    assert contours_center_of_mass([clockwise], np.array([True])) == pytest.approx((5.0, 5.0))


def test_center_of_mass_weights_blobs_by_area() -> None:
    """Several blobs are weighted by their areas, not counted equally."""
    # area 100 centered on (5, 5) and area 400 centered on (30, 10)
    big = np.array([[20, 0], [40, 0], [40, 20], [20, 20]], dtype=np.int32)
    center = contours_center_of_mass([_SQUARE_10, big], np.array([True, True]))
    assert center == pytest.approx(((100 * 5 + 400 * 30) / 500, (100 * 5 + 400 * 10) / 500))


def test_center_of_mass_subtracts_holes() -> None:
    """A hole removes its area from the blob it sits in."""
    outer = np.array([[0, 0], [20, 0], [20, 10], [0, 10]], dtype=np.int32)  # area 200
    hole = np.array([[12, 2], [18, 2], [18, 8], [12, 8]], dtype=np.int32)  # area 36 at (15, 5)
    center = contours_center_of_mass([outer, hole], np.array([True, False]))
    assert center == pytest.approx(((200 * 10 - 36 * 15) / 164, 5.0))


@pytest.mark.parametrize(
    "contours",
    [
        [],
        [np.array([[3, 4]], dtype=np.int32)],
        [np.array([[0, 0], [5, 5]], dtype=np.int32)],
        [np.array([[0, 0], [5, 5], [10, 10]], dtype=np.int32)],
    ],
    ids=["none", "single-point", "two-points", "collinear"],
)
def test_center_of_mass_without_area_is_none(contours: list[npt.NDArray[np.int32]]) -> None:
    """Contours that enclose no area have no center of mass."""
    assert contours_center_of_mass(contours, np.ones(len(contours), dtype=bool)) is None


def test_identity_contours_at_skips_padding_and_empty_slots() -> None:
    """Only real points of non-empty contours are returned, with their flags."""
    empty = np.zeros((0, 2), dtype=np.int32)
    hole = np.array([[2, 2], [4, 2], [4, 4]], dtype=np.int32)
    poses = _SegStubPose([[(_SQUARE_10, True), (empty, True), (hole, False)]])

    contours, flags = identity_contours_at(poses, 0, 0)

    assert len(contours) == 2
    np.testing.assert_array_equal(contours[0], _SQUARE_10)
    np.testing.assert_array_equal(contours[1], hole)
    np.testing.assert_array_equal(flags, [True, False])


def test_identity_contours_at_without_flags_treats_all_as_external() -> None:
    """A source with no external flags has every contour external."""
    poses = _SegStubPose([[(_SQUARE_10, False)]], has_flags=False)
    _, flags = identity_contours_at(poses, 0, 0)
    np.testing.assert_array_equal(flags, [True])


@pytest.mark.parametrize("frame_index", [-1, 1], ids=["negative", "past-end"])
def test_identity_contours_at_out_of_range_is_empty(frame_index: int) -> None:
    """A frame outside the video has no contours."""
    contours, flags = identity_contours_at(_SegStubPose([[(_SQUARE_10, True)]]), 0, frame_index)
    assert contours == []
    assert len(flags) == 0


def test_identity_anchor_at_prefers_segmentation(square_hull: BaseGeometry) -> None:
    """With segmentation on the frame, the anchor is its center of mass, not the hull's."""
    poses = _SegStubPose([[(_SQUARE_10, True)]], hulls=[square_hull])
    anchor = identity_anchor_at(poses, 0, 0)
    assert (anchor.x, anchor.y) == pytest.approx((5.0, 5.0))


def test_identity_anchor_at_without_hull_uses_segmentation() -> None:
    """A frame with segmentation but no hull still gets an anchor."""
    anchor = identity_anchor_at(_SegStubPose([[(_SQUARE_10, True)]]), 0, 0)
    assert (anchor.x, anchor.y) == pytest.approx((5.0, 5.0))


@pytest.mark.parametrize(
    "poses_factory",
    [
        lambda hull: _SegStubPose([[(_SQUARE_10, True)]], [hull], has_segmentation=False),
        lambda hull: _SegStubPose([[]], [hull]),
        lambda hull: _SegStubPose([[(np.array([[3, 4]], dtype=np.int32), True)]], [hull]),
    ],
    ids=["no-segmentation-in-file", "no-contours-on-frame", "contours-without-area"],
)
def test_identity_anchor_at_falls_back_to_hull(
    square_hull: BaseGeometry, poses_factory: Callable[[BaseGeometry], _SegStubPose]
) -> None:
    """Without usable segmentation on the frame, the anchor is the hull centroid."""
    anchor = identity_anchor_at(poses_factory(square_hull), 0, 0)
    assert (anchor.x, anchor.y) == pytest.approx((0.5, 0.5))


class _ReaderError(Exception):
    """Stand-in for a reader's own error type, such as jabs-io's PoseFileError."""


@pytest.mark.parametrize(
    "error",
    [
        OSError("corrupt block"),
        ValueError("reader is closed"),
        KeyError("contours"),
        _ReaderError("shape disagrees with manifest"),
    ],
    ids=["os", "value", "key", "reader"],
)
def test_identity_anchor_at_unreadable_segmentation_falls_back_to_hull(
    square_hull: BaseGeometry, error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed segmentation read anchors on the hull and warns only once."""
    monkeypatch.setattr(pose_util, "_segmentation_read_failure_logged", False)
    poses = _SegStubPose([[(_SQUARE_10, True)]], hulls=[square_hull])
    poses.segmentation_window = mock.Mock(side_effect=error)
    warning = mock.Mock()
    monkeypatch.setattr(pose_util.logger, "warning", warning)

    for _ in range(2):
        anchor = identity_anchor_at(poses, 0, 0)
        assert (anchor.x, anchor.y) == pytest.approx((0.5, 0.5))
    warning.assert_called_once()


@pytest.mark.parametrize("frame_index", [-1, 1], ids=["negative", "past-end"])
def test_identity_anchor_at_out_of_range_is_none(
    square_hull: BaseGeometry, frame_index: int
) -> None:
    """A frame outside the video has no anchor."""
    poses = _SegStubPose([[(_SQUARE_10, True)]], hulls=[square_hull])
    assert identity_anchor_at(poses, 0, frame_index) is None


def _square(x0: int, y0: int, size: int) -> npt.NDArray[np.int32]:
    """Return a square contour with corner ``(x0, y0)`` and side ``size``."""
    return np.array(
        [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size]], dtype=np.int32
    )


def test_identity_anchor_at_uses_the_largest_blob() -> None:
    """A stray second blob does not pull the anchor off the animal."""
    poses = _SegStubPose([[(_square(0, 0, 40), True), (_square(100, 100, 10), True)]])
    anchor = identity_anchor_at(poses, 0, 0)
    assert (anchor.x, anchor.y) == pytest.approx((20.0, 20.0))


def test_identity_anchor_at_counts_only_the_largest_blobs_holes() -> None:
    """A hole in the largest blob shifts its center; a hole elsewhere does not."""
    frame = [
        (_square(0, 0, 40), True),
        (_square(5, 5, 10), False),  # off-center, inside the largest blob
        (_square(100, 100, 10), True),
        (_square(102, 102, 4), False),
    ]
    anchor = identity_anchor_at(_SegStubPose([frame]), 0, 0)
    expected = contours_center_of_mass(
        [_square(0, 0, 40), _square(5, 5, 10)], np.array([True, False])
    )
    assert (anchor.x, anchor.y) == pytest.approx(expected)


def test_identity_anchor_at_counts_a_hole_that_starts_on_the_outline() -> None:
    """A hole behind a 1-pixel wall starts on the blob's outline and still counts."""
    hole = np.array([[0, 20], [10, 15], [10, 25]], dtype=np.int32)  # first point on the edge
    anchor = identity_anchor_at(_SegStubPose([[(_square(0, 0, 40), True), (hole, False)]]), 0, 0)
    expected = contours_center_of_mass([_square(0, 0, 40), hole], np.array([True, False]))
    assert (anchor.x, anchor.y) == pytest.approx(expected)


def test_identity_anchor_at_ignores_holes_of_a_blob_nested_in_a_hole() -> None:
    """A hole of a blob sitting inside one of the largest blob's holes is not its hole."""
    shell = _square(0, 0, 60)
    own_hole = _square(35, 35, 20)
    frame = [
        (shell, True),
        (own_hole, False),
        (_square(40, 40, 10), True),  # a stray blob inside own_hole
        (_square(41, 41, 3), False),  # the stray blob's hole
    ]
    anchor = identity_anchor_at(_SegStubPose([frame]), 0, 0)
    expected = contours_center_of_mass([shell, own_hole], np.array([True, False]))
    assert (anchor.x, anchor.y) == pytest.approx(expected)


def test_identity_anchor_at_ranks_blobs_by_covered_area() -> None:
    """A thin ring-shaped stray detection does not outrank a solid animal.

    The ring's outline encloses 2500 px but its 2 px wall covers only 384; the solid
    animal covers 900.
    """
    frame = [
        (_square(0, 0, 30), True),
        (_square(100, 0, 50), True),
        (_square(102, 2, 46), False),
    ]
    anchor = identity_anchor_at(_SegStubPose([frame]), 0, 0)
    assert (anchor.x, anchor.y) == pytest.approx((15.0, 15.0))


def test_identity_anchor_at_curled_mask_stays_on_the_mask() -> None:
    """A C-shaped mask, whose center of mass is in the gap, anchors inside the mask."""
    curled = np.array(
        [[0, 0], [30, 0], [30, 10], [10, 10], [10, 30], [30, 30], [30, 40], [0, 40]],
        dtype=np.int32,
    )
    center = contours_center_of_mass([curled], np.array([True]))
    assert not Polygon(curled).contains(Point(center))  # the case under test

    anchor = identity_anchor_at(_SegStubPose([[(curled, True)]]), 0, 0)

    assert Polygon(curled).contains(anchor)


def test_identity_anchor_at_without_segmentation_or_hull_is_none() -> None:
    """A frame with neither segmentation nor a hull has no anchor."""
    assert identity_anchor_at(_SegStubPose([[]]), 0, 0) is None
