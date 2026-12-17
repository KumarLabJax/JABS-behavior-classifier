"""Per-frame positions of the point a path image traces for one identity.

The traced point is either one of the skeleton's keypoints or a point derived from the
pose, such as the centroid of the keypoints' convex hull. Derived points are looked up
by name in ``_DERIVED_POINTS``, so a new one (the segmentation centroid, say) is one
more entry there.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import numpy.typing as npt
import shapely

from jabs.core.pose_skeleton import KeypointIndex

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike

logger = logging.getLogger(__name__)

Positions: TypeAlias = npt.NDArray[np.float64]
"""``(F, 2)`` image-space ``(x, y)`` per frame, NaN where the point is invalid."""

HULL_CENTROID = "hull-centroid"


def hull_centroids(pose: PoseLike, identity: int) -> Positions:
    """Return the centroid of an identity's convex hull on every frame.

    Uses the pose's own convex hulls, the ones the GUI places an identity's label at
    when the pose file has no segmentation, so the two agree there.

    Args:
        pose: Pose to read the hulls from.
        identity: Identity whose hull centroids to return.

    Returns:
        ``(F, 2)`` centroids, NaN on frames with no hull.
    """
    hulls = np.empty(pose.num_frames, dtype=object)
    # filled element by element: np.asarray on a list of geometries can try to
    # unpack them into a ragged array
    hulls[:] = pose.get_identity_convex_hulls(identity)
    centroids = shapely.centroid(hulls)
    # get_x/get_y return NaN for a missing (None) or empty geometry
    return np.column_stack([shapely.get_x(centroids), shapely.get_y(centroids)]).astype(np.float64)


_DERIVED_POINTS: dict[str, Callable[[PoseLike, int], Positions]] = {
    HULL_CENTROID: hull_centroids,
}


def point_choices() -> list[str]:
    """Return the names a path can trace: the derived points, then every keypoint.

    Keypoints are named by their lowercase ``KeypointIndex`` name, e.g. ``base_neck``.
    """
    return [*_DERIVED_POINTS, *(k.name.lower() for k in KeypointIndex)]


def tracked_positions(pose: PoseLike, identity: int, point: str) -> Positions:
    """Return the per-frame position of the traced point for one identity.

    A frame where the identity is absent, or the point itself is invalid, is NaN.

    Args:
        pose: Pose to read from.
        identity: Identity to trace.
        point: One of :func:`point_choices`, matched case-insensitively.

    Returns:
        ``(F, 2)`` image-space ``(x, y)`` positions, NaN where invalid.

    Raises:
        ValueError: If ``point`` is not one of :func:`point_choices`.
    """
    name = point.lower()
    if name in _DERIVED_POINTS:
        positions = _DERIVED_POINTS[name](pose, identity)
    else:
        try:
            keypoint = KeypointIndex[name.upper()]
        except KeyError:
            raise ValueError(
                f"unknown point {point!r}; expected one of {', '.join(point_choices())}"
            ) from None
        points, point_mask = pose.get_identity_poses(identity)
        positions = points[:, keypoint, :].astype(np.float64)
        positions[~point_mask[:, keypoint]] = np.nan

    positions[~np.asarray(pose.identity_mask(identity), dtype=bool)] = np.nan
    logger.debug(
        "identity %d: %s valid on %d of %d frames",
        identity,
        name,
        int(np.isfinite(positions).all(axis=1).sum()),
        len(positions),
    )
    return positions
