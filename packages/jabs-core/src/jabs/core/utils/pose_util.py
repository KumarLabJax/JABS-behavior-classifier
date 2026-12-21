"""Helpers deriving identity presence and simple geometry from pose estimation data."""

import logging
from collections.abc import Generator, Iterable

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from jabs.core.pose_protocol import PoseLike
from jabs.core.pose_skeleton import KeypointIndex

logger = logging.getLogger(__name__)

# set once a failed segmentation read has been logged, so a repainting view does not
# log the same failure on every frame
_segmentation_read_failure_logged = False


def build_identity_mask(
    point_mask: npt.NDArray[np.integer] | npt.NDArray[np.bool_],
    min_valid_keypoints: int,
) -> npt.NDArray[np.uint8]:
    """Build a per-frame identity presence mask from a keypoint validity mask.

    An identity counts as present in a frame when at least ``min_valid_keypoints`` of
    its body keypoints are valid. The last two keypoints (``MID_TAIL`` and
    ``TIP_TAIL``) are dropped before counting, matching the body-only keypoint set
    :meth:`PoseLike.get_identity_convex_hulls` builds its hulls from.

    The threshold is the caller's because it differs by pose version: v2 and v4
    require the three keypoints a convex hull needs, while v3 requires only one, so
    a v3 frame can be masked present and still have no hull.

    Args:
        point_mask: Per-keypoint validity mask with the keypoints on the last axis,
            shape ``(..., #keypoints)``. Single-identity readers pass
            ``(#frames, #keypoints)``; identity-indexed readers pass
            ``(#identities, #frames, #keypoints)``. Any dtype that sums as 0/1 per
            keypoint is accepted.
        min_valid_keypoints: Number of valid body keypoints a frame needs for the
            identity to count as present.

    Returns:
        ``uint8`` array of 0/1 values with shape ``point_mask.shape[:-1]``.
    """
    valid_body_keypoints = np.sum(point_mask[..., :-2], axis=-1)
    return (valid_body_keypoints >= min_valid_keypoints).astype(np.uint8)


def gen_line_fragments(
    connected_segments: Iterable[Iterable[KeypointIndex]],
    exclude_points: np.ndarray,
) -> Generator[list[int], None, None]:
    """generate line fragments from the connected segments.

    This will break up segments if a point within the segment is excluded,
    or will remove the segment completely if it does not have at least two points

    Args:
        connected_segments: Iterable of Iterables of KeypointIndex, where each inner
            Iterable represents a segment of connected keypoints
        exclude_points: numpy array of points to exclude when generating segments

    Yields:
        yields lists of Keypoint indexes that make up the segments to draw
    """
    curr_fragment = []
    for curr_pt_indexes in connected_segments:
        for curr_pt_index in curr_pt_indexes:
            if curr_pt_index.value in exclude_points:
                if len(curr_fragment) >= 2:
                    yield curr_fragment
                curr_fragment = []
            else:
                curr_fragment.append(curr_pt_index.value)
        if len(curr_fragment) >= 2:
            yield curr_fragment
        curr_fragment = []


def identity_centroids(poses: PoseLike, identity: int) -> npt.NDArray[np.float32]:
    """Compute the per-frame centroid of an identity's convex hull, in pixel units.

    The convex hull omits the tail keypoints, so its center is robust to dropout of any
    single keypoint. That is why features prefer it to a single keypoint as a position
    for the animal.

    A frame is NaN both when the identity is absent and when it is present but has no
    convex hull. Those are distinct cases: ``get_identity_convex_hulls()`` needs three
    valid body keypoints to build a hull, while ``identity_mask()`` requires only one for
    some pose versions (v3), so a frame can be masked present and still have no hull.

    Args:
        poses: Pose estimation object to read the identity mask and convex hulls from.
        identity: Identity to compute centroids for.

    Returns:
        Array of shape ``(#frames, 2)`` of ``(x, y)`` centroid coordinates in pixel
        units. Rows are NaN for frames with no centroid.
    """
    centroids = np.full((poses.num_frames, 2), np.nan, dtype=np.float32)
    # an object array of hulls; filled by assignment so numpy does not try to unpack
    # the geometries
    hulls = np.empty(poses.num_frames, dtype=object)
    hulls[:] = poses.get_identity_convex_hulls(identity)
    present = np.asarray(poses.identity_mask(identity)) == 1
    frames = np.flatnonzero(present & ~shapely.is_missing(hulls))
    hull_centroids = shapely.centroid(hulls[frames])
    centroids[frames, 0] = shapely.get_x(hull_centroids)
    centroids[frames, 1] = shapely.get_y(hull_centroids)
    return centroids


def identity_hull_at(poses: PoseLike, identity: int, frame_index: int) -> BaseGeometry | None:
    """Return an identity's convex hull on one frame, or None when there is none.

    A frame index outside the video returns None rather than raising ``IndexError`` or,
    for a negative index, wrapping around to a frame at the end. The video player can
    report a frame just past the end of the video, so callers that draw or hit-test the
    current frame need this.

    Args:
        poses: Pose estimation object to read the convex hulls from.
        identity: Identity whose hull to return.
        frame_index: Frame to look up.

    Returns:
        The identity's convex hull on ``frame_index``, or None if the frame is outside the
        video or the identity has no hull on it.
    """
    if frame_index < 0:
        return None
    hulls = poses.get_identity_convex_hulls(identity)
    if frame_index >= len(hulls):
        return None
    return hulls[frame_index]


def identity_contours_at(
    poses: PoseLike, identity: int, frame_index: int
) -> tuple[list[npt.NDArray[np.int32]], npt.NDArray[np.bool_]]:
    """Return an identity's segmentation contours and external flags on one frame.

    Reads the one-frame window ``[frame_index, frame_index + 1)``, whose valid contours
    are packed first, and keeps only each contour's real points.

    Args:
        poses: Pose estimation object to read the segmentation from.
        identity: Identity whose contours to return.
        frame_index: Frame to look up.

    Returns:
        A list of ``(n_points, 2)`` int32 arrays of ``(x, y)`` image coordinates, and a
        bool array aligned with it: True where the contour is an external boundary,
        False where it is a hole. Every contour is external when the source has no
        flags. Both are empty when the pose file has no segmentation, the frame is
        outside the video, or the identity has no contours on the frame.
    """
    if not poses.has_segmentation or frame_index < 0 or frame_index >= poses.num_frames:
        return [], np.zeros(0, dtype=bool)

    window = poses.segmentation_window(identity, frame_index, frame_index + 1)
    count = int(window.contour_count[0])
    lengths = window.contour_length[0, :count]
    valid = lengths > 0
    contours = [
        window.contours[0, c, : int(lengths[c])].astype(np.int32, copy=False)
        for c in np.flatnonzero(valid)
    ]
    if window.external_flag is None:
        flags = np.ones(len(contours), dtype=bool)
    else:
        flags = np.asarray(window.external_flag[0, :count], dtype=bool)[valid]
    return contours, flags


def contours_center_of_mass(
    contours: list[npt.NDArray[np.integer]], external: npt.NDArray[np.bool_]
) -> tuple[float, float] | None:
    """Return the area-weighted center of mass of a set of contour polygons.

    Each contour is treated as a polygon. External contours add their area, and holes
    subtract theirs, so a blob with a hole is weighted by the area actually covered and
    several blobs are weighted by their sizes. Contours with fewer than three points
    have no area and are ignored.

    Args:
        contours: ``(n_points, 2)`` arrays of ``(x, y)`` polygon vertices.
        external: True where the matching contour is an external boundary, False where
            it is a hole.

    Returns:
        The ``(x, y)`` center of mass, or None when the contours enclose no area.
    """
    total_area = 0.0
    moment_x = 0.0
    moment_y = 0.0
    for contour, is_external in zip(contours, external, strict=True):
        if len(contour) < 3:
            continue
        x = contour[:, 0].astype(np.float64)
        y = contour[:, 1].astype(np.float64)
        x_next = np.roll(x, -1)
        y_next = np.roll(y, -1)
        cross = x * y_next - x_next * y
        signed_area = cross.sum() / 2.0
        if signed_area == 0.0:
            continue
        # first moments divided by the signed area give the centroid whatever the
        # winding order; weight it by the unsigned area, negated for a hole
        centroid_x = ((x + x_next) * cross).sum() / (6.0 * signed_area)
        centroid_y = ((y + y_next) * cross).sum() / (6.0 * signed_area)
        weight = abs(signed_area) if is_external else -abs(signed_area)
        total_area += weight
        moment_x += weight * centroid_x
        moment_y += weight * centroid_y

    if total_area <= 0.0:
        return None
    return moment_x / total_area, moment_y / total_area


def _largest_blob_anchor(
    contours: list[npt.NDArray[np.int32]], external: npt.NDArray[np.bool_]
) -> Point | None:
    """Return a point on the largest segmentation blob: its center, kept inside it.

    An identity's mask often has more than one blob (a stray detection beside the
    animal), and a curled animal's mask can be C-shaped, so the center of mass of
    everything can fall in empty space. This uses the blob that covers the most area,
    with its own holes, and when that blob's center still falls outside it, a point
    inside the blob instead. None when no external contour encloses any area.
    """
    shells = [
        (contour, Polygon(contour))
        for contour, is_external in zip(contours, external, strict=True)
        if is_external and len(contour) >= 3
    ]
    shells = [(contour, polygon) for contour, polygon in shells if polygon.area > 0]
    if not shells:
        return None

    # A hole belongs to the innermost outline around it. The pose file does not say
    # which outline that is, but outlines never cross, so it is the smallest outline
    # that covers the hole. covers, not contains: a hole behind a 1-pixel wall starts
    # on the outline.
    own_holes: list[list[npt.NDArray[np.int32]]] = [[] for _ in shells]
    for contour, is_external in zip(contours, external, strict=True):
        if is_external or len(contour) < 3:
            continue
        start = Point(contour[0])
        owners = [i for i, (_, polygon) in enumerate(shells) if polygon.covers(start)]
        if owners:
            own_holes[min(owners, key=lambda i: shells[i][1].area)].append(contour)

    # Rank blobs by the area they cover, outline less holes: a thin ring-shaped stray
    # detection encloses more than a solid animal but covers less.
    covered = [
        polygon.area - sum(Polygon(hole).area for hole in holes)
        for (_, polygon), holes in zip(shells, own_holes, strict=True)
    ]
    largest = int(np.argmax(covered))
    shell, holes = shells[largest][0], own_holes[largest]
    center = contours_center_of_mass(
        [shell, *holes], np.array([True] + [False] * len(holes), dtype=bool)
    )
    mask = Polygon(shell, holes=holes)
    if center is None or not mask.contains(Point(center)):
        return mask.representative_point()
    return Point(center)


def identity_anchor_at(poses: PoseLike, identity: int, frame_index: int) -> Point | None:
    """Return the point an identity's on-screen labels attach to on one frame.

    The center of mass of the identity's largest segmentation blob when it has any on
    the frame (or a point inside that blob when its center falls outside it, as for a
    curled animal), otherwise the centroid of its keypoint convex hull. A frame with
    segmentation but no hull (fewer than three valid body keypoints) still gets an
    anchor. A segmentation read that fails also falls back to the hull, with a warning
    logged once.

    Args:
        poses: Pose estimation object to read the segmentation and convex hulls from.
        identity: Identity to anchor.
        frame_index: Frame to look up.

    Returns:
        The anchor point in image pixel coordinates, or None if the frame is outside
        the video or the identity has neither segmentation nor a hull on it.
    """
    # Memory tradeoff, accepted on purpose: anchoring on the segmentation means every
    # label, annotation and marker reads it, so a pose file with segmentation has its
    # segmentation loaded even when the segmentation overlay is off. The unified Pose
    # keeps up to 8 decompressed 300-frame blocks covering every identity, and their
    # size follows the file's contour and vertex capacities, which have no upper
    # limit, so this can cost hundreds of MB and the occasional stall while a block
    # loads. If that becomes a problem, add a user preference to anchor on the convex
    # hull centroid instead, which reads no segmentation.
    global _segmentation_read_failure_logged
    try:
        contours, external = identity_contours_at(poses, identity, frame_index)
    except Exception:
        # labels must still draw when the segmentation cannot be read; broad because
        # readers raise their own error types (jabs-io's PoseFileError, KeyError, ...)
        if not _segmentation_read_failure_logged:
            _segmentation_read_failure_logged = True
            logger.warning(
                "Could not read segmentation; anchoring labels on the convex hull",
                exc_info=True,
            )
        contours, external = [], np.zeros(0, dtype=bool)
    anchor = _largest_blob_anchor(contours, external)
    if anchor is not None:
        return anchor

    hull = identity_hull_at(poses, identity, frame_index)
    if hull is None:
        return None
    return hull.centroid
