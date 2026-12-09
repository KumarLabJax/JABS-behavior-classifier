"""Helper computations for social distance, field-of-view, and huddle topology features."""

from __future__ import annotations

import logging
import math
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import shapely
from scipy.ndimage import median_filter
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from jabs.core.enums import PoseCapability
from jabs.core.pose_protocol import PoseLike
from jabs.core.pose_skeleton import KeypointIndex
from jabs.core.types import SegmentationWindow
from jabs.core.utils import contiguous_true_runs, signed_angle_degrees
from jabs.core.utils.pose_util import identity_centroids
from jabs.feature_extraction.segmentation_features.moment_cache import MomentInfo

# yields an identity's segmentation windows covering every frame
SegmentationWindows = Callable[[int], Iterator[SegmentationWindow]]

logger = logging.getLogger(__name__)

# Fraction of an animal's characteristic body convex-hull size (sqrt(area))
# representing the soft flank/fur margin outside the internal skeletal keypoints.
_CONTACT_AREA_SCALE = 0.35
_CONTACT_PERIMETER_SCALE = 0.08

# For any elongated body shape (e.g. a 2:1 rectangle gives 1.5s vs sqrt(area) = 1.41s),
# 0.25 * perimeter is the larger term and serves as the usual body-length estimate;
# it also remains stable (~0.5 * spine_length) when only 3 nearly-collinear spine
# keypoints are visible and polygon area approaches 0. sqrt(area) bounds compact/curled
# postures, while 1.0 px guards against division by zero on degenerate geometries.
_BODY_LENGTH_PERIMETER_SCALE = 0.25
_MIN_BODY_CHAR_LEN_PX = 1.0

# Resolution-invariant segmentation contour contact tolerance: scales with the
# mean characteristic body size of the two animals (~4% of body width) while
# enforcing a 2.0 px floor because non-overlapping integer-pixel instance masks
# of two touching animals are separated by a 1.0 to sqrt(2) (~1.41 px) raster
# grid gap even when their coats are pressed directly together.
_SEG_CONTACT_BODY_SCALE = 0.04
_SEG_CONTACT_MIN_RASTER_PX = 2.0


def _characteristic_body_lengths(
    area: npt.NDArray[np.float64], length: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compute the characteristic pixel-space body length of each convex hull.

    Uses ``0.25 * perimeter`` as the usual body-length estimate for elongated animal
    hulls (which also remains stable when only 3 nearly-collinear keypoints are visible
    and polygon area collapses toward zero), ``sqrt(area)`` for compact/curled
    postures, and a ``1.0 px`` floor to prevent division by zero.

    Args:
        area: Hull areas (clamped to be non-negative), NaN where there is no hull.
        length: Hull perimeters (clamped to be non-negative), NaN where there is no hull.

    Returns:
        Characteristic body length per hull, NaN where there is no hull.
    """
    return np.maximum(
        np.maximum(_BODY_LENGTH_PERIMETER_SCALE * length, np.sqrt(area)), _MIN_BODY_CHAR_LEN_PX
    )


def _hull_contact_margins(
    area: npt.NDArray[np.float64],
    length: npt.NDArray[np.float64],
    is_segmentation_fallback: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Compute the pixel-space body contact margin of each convex hull.

    Because a skeletal convex hull spans internal keypoints rather than the outer
    fur coat, two huddling mice whose coats are in physical contact have a nonzero
    hull-to-hull gap proportional to their body width. Scaling this margin by the
    square root of hull area (and perimeter for elongated/collinear poses) makes the
    contact criterion resolution-invariant.

    Where ``is_segmentation_fallback`` is True, the hull was built from the outer
    segmentation contour and already wraps the coat, so the margin is ``0.0`` to
    avoid double-counting the fur allowance.

    Args:
        area: Hull areas (clamped to be non-negative), NaN where there is no hull.
        length: Hull perimeters (clamped to be non-negative), NaN where there is no hull.
        is_segmentation_fallback: Whether each hull was constructed from segmentation
            contour vertices rather than skeletal keypoints.

    Returns:
        Pixel-space contact margin per hull.
    """
    margin = np.maximum(_CONTACT_AREA_SCALE * np.sqrt(area), _CONTACT_PERIMETER_SCALE * length)
    return np.where(is_segmentation_fallback, 0.0, margin)


def _seg_contact_tolerances(
    body_len_a: npt.NDArray[np.float64], body_len_b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compute the resolution-invariant fur contour contact tolerance in pixels.

    Scales with the mean characteristic body size of the two animals so the fur
    contact criterion generalizes across camera resolutions and zoom levels, while
    enforcing a ``2.0 px`` floor for integer-pixel raster mask quantization.
    """
    mean_body_len = 0.5 * (body_len_a + body_len_b)
    return np.maximum(_SEG_CONTACT_MIN_RASTER_PX, _SEG_CONTACT_BODY_SCALE * mean_body_len)


def _frame_contours(window: SegmentationWindow, index: int) -> list[npt.NDArray[np.int32]]:
    """Return the valid contours of one frame of a segmentation window, each ``(L, 2)``."""
    return MomentInfo.frame_contours(window, index)[0]


def _extract_contour_geometry(
    contours: Sequence[npt.NDArray[np.integer]],
) -> BaseGeometry | None:
    """Build a closed Shapely contour geometry from one frame's segmentation contours.

    Constructs closed ``LineString`` rings (or a ``MultiLineString`` when an animal's
    mask has multiple contour components) over all vertices of ``contours``
    without subsampling, so ``geom_a.distance(geom_b)`` measures exact Euclidean
    distance between contour line segments rather than strided vertices.

    Args:
        contours: The frame's valid contours, each of shape ``(num_vertices, 2)``.

    Returns:
        Shapely ``LineString``, ``MultiLineString``, or ``Point`` representing the
        closed outer contour boundary, or ``None`` if no valid vertices exist.
    """
    rings: list[npt.NDArray[np.float32]] = []
    single_pt: npt.NDArray[np.float32] | None = None
    for contour in contours:
        pts = contour.astype(np.float32, copy=False)
        if len(pts) >= 2:
            closed = np.empty((len(pts) + 1, 2), dtype=np.float32)
            closed[:-1] = pts
            closed[-1] = pts[0]
            rings.append(closed)
        elif len(pts) == 1 and single_pt is None:
            single_pt = pts[0]
    if len(rings) == 1:
        return LineString(rings[0])
    if len(rings) > 1:
        return MultiLineString(rings)
    if single_pt is not None:
        return Point(float(single_pt[0]), float(single_pt[1]))
    return None


def _populate_segmentation_fallback_hulls(
    hulls: list[BaseGeometry | None],
    seg_windows: Iterable[SegmentationWindow] | None,
) -> tuple[list[BaseGeometry | None], npt.NDArray[np.bool_]]:
    """Fill missing skeletal convex hulls from segmentation contours when ``< 3`` keypoints are valid.

    During deep multi-animal huddling, a buried animal may have fewer than 3 skeletal
    keypoints above the confidence threshold even though its segmentation mask remains
    visible. Constructing a fallback convex hull from the contour geometry preserves
    social distance and group topology features on those frames.

    Args:
        hulls: Skeletal convex hull of each frame, None where there is none.
        seg_windows: The identity's segmentation windows, or None without segmentation.

    Returns:
        Tuple of ``(updated_hulls, is_fallback_mask)`` where ``is_fallback_mask[frame]``
        is True on frames populated from segmentation so hull-margin contact tests do not
        double-count the fur coat.
    """
    num_frames = len(hulls)
    is_fallback = np.zeros(num_frames, dtype=bool)
    updated = list(hulls)
    if seg_windows is None:
        return updated, is_fallback

    for window in seg_windows:
        for index in range(len(window.contour_count)):
            frame_idx = window.start + index
            if frame_idx >= num_frames or updated[frame_idx] is not None:
                continue
            contour_geom = _extract_contour_geometry(_frame_contours(window, index))
            if contour_geom is not None:
                cand_hull = contour_geom.convex_hull
                if cand_hull.area > 0.0:
                    updated[frame_idx] = cand_hull
                    is_fallback[frame_idx] = True
    return updated, is_fallback


def _compute_identity_centroid_speeds(
    poses: PoseLike,
    identity: int,
) -> npt.NDArray[np.float32]:
    """Compute per-frame convex-hull centroid speed for one identity, in pixels per second.

    Matches ``CentroidVelocityMag`` in ``base_features`` by delegating centroid
    computation to ``identity_centroids(poses, identity)``, ensuring identical
    ``identity_mask`` handling and avoiding centroid jumps on frames that use a
    segmentation fallback hull. Speeds are left unscaled so the cache holding them
    does not depend on ``pixel_scale``.

    Args:
        poses: Pose estimation object for the video.
        identity: Identity index to compute speeds for.

    Returns:
        1-D ``float32`` array of centroid speeds of length ``poses.num_frames``.
    """
    num_frames = poses.num_frames
    if num_frames < 2:
        return np.full(num_frames, np.nan, dtype=np.float32)

    centroid_centers = identity_centroids(poses, identity)
    velocity = np.gradient(centroid_centers, axis=0)
    speed = np.linalg.norm(velocity, axis=-1) * float(poses.fps)
    return speed.astype(np.float32, copy=False)


# Contour geometries hold every vertex of every frame, so they are built and released
# in chunks of frames rather than all at once, bounding peak memory on long videos.
_CONTOUR_CHUNK_FRAMES = 4096


def _contour_geometries(
    window: SegmentationWindow | None,
    present: npt.NDArray[np.bool_],
    start: int,
    stop: int,
) -> npt.NDArray[np.object_]:
    """Build closed contour geometries for one identity over a range of frames.

    Args:
        window: The identity's segmentation window for frames ``[start, stop)``, or
            None without segmentation.
        present: Whether the identity has a hull on each frame of the whole video.
        start: First frame of the range.
        stop: End of the range (exclusive).

    Returns:
        Object array of length ``stop - start`` holding a geometry, or None for frames
        where the identity has no hull or no valid contour vertices.
    """
    geoms = np.full(stop - start, None, dtype=object)
    if window is None:
        return geoms
    for index in np.flatnonzero(present[start:stop]):
        geoms[index] = _extract_contour_geometry(_frame_contours(window, int(index)))
    return geoms


def _connected_group_sizes(
    adjacency: npt.NDArray[np.bool_], present: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float32]:
    """Return the size of the connected contact component containing each identity.

    Args:
        adjacency: Symmetric contact adjacency, shape ``(num_frames, k, k)``, only True
            between identities that are both present.
        present: Whether each identity is present, shape ``(num_frames, k)``.

    Returns:
        Component sizes, shape ``(num_frames, k)``; 1 for a present identity with no
        contacts, NaN for an absent identity.
    """
    k = adjacency.shape[-1]
    reach = adjacency.copy()
    diagonal = np.arange(k)
    reach[:, diagonal, diagonal] = present
    # transitive closure by repeated squaring; paths are at most k - 1 edges long
    steps = 1
    while steps < k:
        reach = np.matmul(reach.astype(np.uint8), reach.astype(np.uint8)) > 0
        steps *= 2
    return np.where(present, reach.sum(axis=2), np.nan).astype(np.float32)


# Resolution-invariant morphological opening parameters for torso-blob segmentation features,
# expressed relative to each video's characteristic body length L (~50 px at standard
# open-field resolution, ~200 px at 4K home-cage resolution):
# - r_open = max(1.5 px, 0.075 * L) strips mouse tails while preserving torso blobs;
# - simp_tol = max(1.0 px, 0.01 * L) collapses 1-px raster contour staircases (> 1/sqrt(2) px)
#   before negative-buffer erosion on small-mouse videos without affecting 4K contours;
# - min_area = max(9.0 px^2, 0.02 * L^2) retains bisected torso halves while dropping
#   tiny tail-knot islands;
# - solo_area_ref = 1.40 * L^2 approximates one opened torso's footprint for occluded/buried
#   cagemate attribution across videos with arbitrary camera height and cage group size.
_TORSO_OPENING_BODY_SCALE = 0.075
_TORSO_OPENING_MIN_PX = 1.5
_TORSO_SIMPLIFY_BODY_SCALE = 0.01
_TORSO_SIMPLIFY_MIN_PX = 1.0
_TORSO_MIN_FRAG_AREA_SCALE = 0.02
_TORSO_MIN_FRAG_AREA_MIN_PX2 = 9.0
_TORSO_TOUCH_BODY_SCALE = 0.0125
_TORSO_TOUCH_MIN_PX = 2.0
_TORSO_SOLO_AREA_BODY_SCALE = 1.40
_TORSO_SEG_LEN_FROM_AREA_SCALE = 0.80
_TORSO_FULL_MASK_SOLO_FRAC = 0.50
_TORSO_SLIVER_MERGE_BODY_SCALE = 0.50
_TORSO_BURIED_PAIR_SOLO_MULT = 1.80
_TORSO_BURIED_MULTI_SOLO_OFFSET = 0.77
_TORSO_BURIED_HULL_INFLATION = 1.08
_TORSO_DESPIKE_KERNEL_FRAMES = 5
_DEFAULT_CHAR_BODY_LEN_PX = 50.0


def _extract_raw_seg_polygon(contours: Sequence[npt.NDArray[np.integer]]) -> BaseGeometry:
    """Build a closed Shapely Polygon/MultiPolygon from one frame's segmentation contours."""
    mp = [Polygon(contour) for contour in contours if len(contour) >= 3]
    if len(mp) == 1:
        return mp[0]
    if len(mp) > 1:
        return MultiPolygon(mp)
    return Polygon()


def _filter_small_torso_fragments_vec(
    geom_arr: npt.NDArray[np.object_],
    min_area: float,
) -> npt.NDArray[np.object_]:
    """Keep eroded torso pieces ``>= min_area``, falling back uniformly to the largest piece."""
    out = np.empty_like(geom_arr, dtype=object)
    flat = geom_arr.ravel()
    out_flat = out.ravel()
    for i, g in enumerate(flat):
        if g is None or g.is_empty:
            out_flat[i] = Polygon()
            continue
        if isinstance(g, Polygon):
            polys = [g]
        else:
            polys = [
                p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and not p.is_empty
            ]
        if not polys:
            out_flat[i] = Polygon()
            continue
        kept = [p for p in polys if p.area >= min_area]
        if not kept:
            kept = [max(polys, key=lambda p: p.area)]
        out_flat[i] = unary_union(kept) if len(kept) > 1 else kept[0]
    return out


def _despike_contiguous_segments(
    arr: npt.NDArray[np.float32],
    kernel_size: int = _TORSO_DESPIKE_KERNEL_FRAMES,
) -> None:
    """Apply a median filter independently inside each contiguous finite run of ``arr``.

    Filtering each run on its own keeps values from before a tracking gap out of the
    window used for values after it. ``arr`` is modified in place; a run shorter than
    ``kernel_size`` is left alone, since the filter would have nothing to smooth
    against within it.

    Args:
        arr: Per-frame values for one identity, with NaN where there is no value.
        kernel_size: Width (in frames) of the median filter applied inside each run.
    """
    for start, end in contiguous_true_runs(np.isfinite(arr)):
        if end - start + 1 >= kernel_size:
            stop = end + 1
            arr[start:stop] = median_filter(arr[start:stop], size=kernel_size, mode="nearest")


def _extract_seg_polys_and_body_scale(
    identities: list[int],
    num_frames: int,
    seg_windows: SegmentationWindows | None,
    body_lengths_px_by_id: dict[int, npt.NDArray[np.float64]],
) -> tuple[float, npt.NDArray[np.object_], npt.NDArray[np.bool_]]:
    """Extract segmentation polygons and estimate the video's characteristic body length.

    ``seg_windows`` gives an identity's segmentation windows, or is None without
    segmentation.
    """
    n_ids = len(identities)
    pose_chunks = [
        vals[np.isfinite(vals)]
        for vals in body_lengths_px_by_id.values()
        if np.any(np.isfinite(vals))
    ]
    l_pose = (
        float(np.median(np.concatenate(pose_chunks))) if pose_chunks else _DEFAULT_CHAR_BODY_LEN_PX
    )

    seg_polys = np.full((num_frames, n_ids), Polygon(), dtype=object)
    has_seg_poly = np.zeros((num_frames, n_ids), dtype=bool)
    id_seg_medians: list[float] = []
    for m_idx, curr_id in enumerate(identities):
        if seg_windows is None:
            break
        for window in seg_windows(curr_id):
            for index in range(len(window.contour_count)):
                fr = window.start + index
                if fr >= num_frames:
                    break
                poly = _extract_raw_seg_polygon(_frame_contours(window, index))
                if not poly.is_empty and poly.area > 0.0:
                    seg_polys[fr, m_idx] = poly
                    has_seg_poly[fr, m_idx] = True
        if np.any(has_seg_poly[:, m_idx]):
            id_seg_medians.append(
                float(np.median(shapely.area(seg_polys[has_seg_poly[:, m_idx], m_idx])))
            )

    l_seg = (
        _TORSO_SEG_LEN_FROM_AREA_SCALE * math.sqrt(float(np.median(id_seg_medians)))
        if id_seg_medians
        else 0.0
    )
    l_ref = max(l_pose, l_seg, _MIN_BODY_CHAR_LEN_PX)
    return l_ref, seg_polys, has_seg_poly


def _compute_video_torso_blob_features(
    identities: list[int],
    num_frames: int,
    seg_windows: SegmentationWindows | None,
    hulls_by_id: dict[int, list[BaseGeometry | None] | npt.NDArray[np.object_]],
    is_fallback_by_id: dict[int, npt.NDArray[np.bool_]],
    body_lengths_px_by_id: dict[int, npt.NDArray[np.float64]],
) -> tuple[
    dict[int, npt.NDArray[np.float32]],
    dict[int, npt.NDArray[np.float32]],
    dict[int, npt.NDArray[np.float32]],
    dict[int, npt.NDArray[np.float32]],
    dict[int, npt.NDArray[np.float32]],
]:
    """Compute resolution-invariant tail-stripped torso-blob features across all identities."""
    n_ids = len(identities)
    torso_blob_dists_px = {
        curr_id: np.full(num_frames, np.nan, dtype=np.float32) for curr_id in identities
    }
    torso_centroid_dists_px = {
        curr_id: np.full(num_frames, np.nan, dtype=np.float32) for curr_id in identities
    }
    torso_group_sizes = {
        curr_id: np.full(num_frames, np.nan, dtype=np.float32) for curr_id in identities
    }
    torso_group_hull_areas_px2 = {
        curr_id: np.full(num_frames, np.nan, dtype=np.float32) for curr_id in identities
    }
    torso_group_solidities = {
        curr_id: np.full(num_frames, np.nan, dtype=np.float32) for curr_id in identities
    }
    if n_ids == 0 or num_frames == 0:
        return (
            torso_blob_dists_px,
            torso_centroid_dists_px,
            torso_group_sizes,
            torso_group_hull_areas_px2,
            torso_group_solidities,
        )

    l_ref, seg_polys, has_seg_poly = _extract_seg_polys_and_body_scale(
        identities, num_frames, seg_windows, body_lengths_px_by_id
    )
    r_open = max(_TORSO_OPENING_MIN_PX, _TORSO_OPENING_BODY_SCALE * l_ref)
    simp_tol = max(_TORSO_SIMPLIFY_MIN_PX, _TORSO_SIMPLIFY_BODY_SCALE * l_ref)
    min_frag = max(_TORSO_MIN_FRAG_AREA_MIN_PX2, _TORSO_MIN_FRAG_AREA_SCALE * l_ref * l_ref)
    touch_tol = max(_TORSO_TOUCH_MIN_PX, _TORSO_TOUCH_BODY_SCALE * l_ref)
    solo_area_ref = _TORSO_SOLO_AREA_BODY_SCALE * l_ref * l_ref
    full_mask_min = _TORSO_FULL_MASK_SOLO_FRAC * solo_area_ref
    sliver_merge_dist = _TORSO_SLIVER_MERGE_BODY_SCALE * l_ref

    # Skeletal hulls already omit MID_TAIL and TIP_TAIL, so buffering them once by
    # r_open (and 0.0 for contour-derived fallback hulls) approximates the torso coat
    # without morphological opening or double-buffering convex polygons.
    fallback_polys = np.full((num_frames, n_ids), Polygon(), dtype=object)
    for m_idx, curr_id in enumerate(identities):
        h_arr = np.asarray(hulls_by_id[curr_id], dtype=object)
        is_fb = is_fallback_by_id[curr_id]
        has_hull = np.flatnonzero(~shapely.is_missing(h_arr))
        if len(has_hull) > 0:
            buf_dist = np.where(is_fb[has_hull], 0.0, r_open)
            buffered = shapely.buffer(h_arr[has_hull], buf_dist, quad_segs=2)
            valid_buf = ~shapely.is_empty(buffered) & (shapely.area(buffered) > 0.0)
            fallback_polys[has_hull[valid_buf], m_idx] = buffered[valid_buf]

    opened = fallback_polys.copy()
    if np.any(has_seg_poly):
        seg_sub = seg_polys[has_seg_poly]
        simp = shapely.simplify(seg_sub, tolerance=simp_tol, preserve_topology=False)
        eroded = shapely.buffer(simp, -r_open, quad_segs=2)
        eroded_kept = _filter_small_torso_fragments_vec(eroded, min_area=min_frag)
        seg_opened = shapely.buffer(eroded_kept, r_open, quad_segs=2)
        empty_mask = shapely.is_empty(seg_opened)
        if np.any(empty_mask):
            fb_sub = fallback_polys[has_seg_poly][empty_mask]
            seg_opened[empty_mask] = np.where(~shapely.is_empty(fb_sub), fb_sub, simp[empty_mask])
        opened[has_seg_poly] = seg_opened

    is_present = ~shapely.is_empty(opened)
    cents = shapely.centroid(opened)
    single_areas = shapely.area(opened)

    pair_b_dist: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
    pair_c_dist: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
    for a_idx in range(n_ids):
        for b_idx in range(a_idx + 1, n_ids):
            both_present = is_present[:, a_idx] & is_present[:, b_idx]
            pair_b_dist[(a_idx, b_idx)] = np.where(
                both_present,
                shapely.distance(opened[:, a_idx], opened[:, b_idx]),
                np.inf,
            )
            pair_c_dist[(a_idx, b_idx)] = np.where(
                both_present,
                shapely.distance(cents[:, a_idx], cents[:, b_idx]),
                np.inf,
            )

    for a_idx, curr_id in enumerate(identities):
        other_b = [
            pair_b_dist[(min(a_idx, b_idx), max(a_idx, b_idx))]
            for b_idx in range(n_ids)
            if b_idx != a_idx
        ]
        other_c = [
            pair_c_dist[(min(a_idx, b_idx), max(a_idx, b_idx))]
            for b_idx in range(n_ids)
            if b_idx != a_idx
        ]
        if other_b:
            min_b = np.min(other_b, axis=0)
            min_c = np.min(other_c, axis=0)
            valid_b = is_present[:, a_idx] & np.isfinite(min_b)
            valid_c = is_present[:, a_idx] & np.isfinite(min_c)
            torso_blob_dists_px[curr_id][valid_b] = min_b[valid_b].astype(np.float32)
            torso_centroid_dists_px[curr_id][valid_c] = min_c[valid_c].astype(np.float32)

    # Ignore unused or single-frame noise identity slots when counting absent resident cagemates.
    min_resident_frames = 1 if num_frames < 20 else max(2, int(0.01 * num_frames))
    resident_set = {
        m_idx for m_idx in range(n_ids) if int(np.sum(is_present[:, m_idx])) >= min_resident_frames
    }

    for fr in range(num_frames):
        present_indices = [m_idx for m_idx in range(n_ids) if is_present[fr, m_idx]]
        if not present_indices:
            continue
        adj: dict[int, set[int]] = {m_idx: {m_idx} for m_idx in present_indices}
        for i_pos, a_idx in enumerate(present_indices):
            for b_idx in present_indices[i_pos + 1 :]:
                d_ab = pair_b_dist[(a_idx, b_idx)][fr]
                area_a = float(single_areas[fr, a_idx])
                area_b = float(single_areas[fr, b_idx])
                is_adjacent_sliver = (
                    min(area_a, area_b) < full_mask_min
                    and max(area_a, area_b) >= full_mask_min
                    and d_ab <= sliver_merge_dist
                )
                if d_ab <= touch_tol or is_adjacent_sliver:
                    adj[a_idx].add(b_idx)
                    adj[b_idx].add(a_idx)
        for k_idx in present_indices:
            for i_idx in present_indices:
                if k_idx in adj[i_idx]:
                    adj[i_idx] |= adj[k_idx]

        # Attribute absent resident cagemates to oversized merged piles in descending area order
        # so total effective headcount never exceeds the cage's active resident animal count.
        remaining_absent = sum(1 for m_idx in resident_set if not is_present[fr, m_idx])
        comps = sorted(
            {frozenset(adj[m_idx]) for m_idx in present_indices},
            key=lambda c: sum(single_areas[fr, idx] for idx in c),
            reverse=True,
        )
        computed_comp: dict[frozenset[int], tuple[float, float, float]] = {}
        for comp in comps:
            geoms = [opened[fr, idx] for idx in comp]
            comp_union = geoms[0] if len(geoms) == 1 else unary_union(geoms)
            u_area = float(comp_union.area)
            h_area = max(float(comp_union.convex_hull.area), 1.0)
            eff_n = len(comp)
            if remaining_absent > 0:
                eff_area_mice = max(
                    u_area / solo_area_ref,
                    h_area / (_TORSO_BURIED_HULL_INFLATION * solo_area_ref),
                )
                for cand_n in range(eff_n + remaining_absent, eff_n, -1):
                    req = (
                        _TORSO_BURIED_PAIR_SOLO_MULT
                        if cand_n == 2
                        else (cand_n - _TORSO_BURIED_MULTI_SOLO_OFFSET)
                    )
                    if eff_area_mice >= req:
                        remaining_absent -= cand_n - eff_n
                        eff_n = cand_n
                        break
                if len(comp) == 1 and eff_n > 1:
                    only_cid = identities[next(iter(comp))]
                    torso_blob_dists_px[only_cid][fr] = 0.0
                    torso_centroid_dists_px[only_cid][fr] = 0.0
            computed_comp[comp] = (
                float(eff_n),
                float(h_area / eff_n),
                min(float(u_area / h_area), 1.0),
            )
        for m_idx in present_indices:
            gs, hapm, sol = computed_comp[frozenset(adj[m_idx])]
            curr_id = identities[m_idx]
            torso_group_sizes[curr_id][fr] = gs
            torso_group_hull_areas_px2[curr_id][fr] = hapm
            torso_group_solidities[curr_id][fr] = sol

    # Suppress isolated 1-2 frame (<= 67 ms) segmentation flickers within each contiguous
    # finite run without mixing pre-gap and post-gap values across tracking absences.
    if num_frames >= _TORSO_DESPIKE_KERNEL_FRAMES:
        for curr_id in identities:
            for feat_dict in (
                torso_blob_dists_px,
                torso_centroid_dists_px,
                torso_group_sizes,
                torso_group_hull_areas_px2,
                torso_group_solidities,
            ):
                _despike_contiguous_segments(
                    feat_dict[curr_id], kernel_size=_TORSO_DESPIKE_KERNEL_FRAMES
                )

    return (
        torso_blob_dists_px,
        torso_centroid_dists_px,
        torso_group_sizes,
        torso_group_hull_areas_px2,
        torso_group_solidities,
    )


@dataclass
class _VideoSocialCache:
    """Video-level pre-computed hulls, distances, and contact topology for all identities.

    ``IdentityFeatures`` builds a new ``SocialFeatureGroup`` (and ``ClosestIdentityInfo``)
    for each identity, but callers reuse the same ``PoseLike`` object across
    identities. ``for_pose()`` keys the cache on that object so the per-video work is
    done once rather than once per subject animal.

    Per-identity arrays have one element per frame. Pair arrays are keyed by the sorted
    identity pair and are NaN on frames where either identity has no hull.
    """

    has_seg: bool
    present_by_id: dict[int, npt.NDArray[np.bool_]]
    centroids_px_by_id: dict[int, npt.NDArray[np.float64]]
    body_lengths_px_by_id: dict[int, npt.NDArray[np.float64]]
    speeds_px_by_id: dict[int, npt.NDArray[np.float32]]
    contact_counts_by_id: dict[int, npt.NDArray[np.float32]]
    group_sizes_by_id: dict[int, npt.NDArray[np.float32]]
    hull_dists_px_by_pair: dict[tuple[int, int], npt.NDArray[np.float64]]
    seg_dists_px_by_pair: dict[tuple[int, int], npt.NDArray[np.float32]]
    torso_blob_dists_px_by_id: dict[int, npt.NDArray[np.float32]]
    torso_centroid_dists_px_by_id: dict[int, npt.NDArray[np.float32]]
    torso_group_sizes_by_id: dict[int, npt.NDArray[np.float32]]
    torso_group_hull_areas_px2_by_id: dict[int, npt.NDArray[np.float32]]
    torso_group_solidities_by_id: dict[int, npt.NDArray[np.float32]]

    def hull_distances_px(self, id_a: int, id_b: int) -> npt.NDArray[np.float64]:
        """Return the per-frame hull distance between two identities."""
        return self.hull_dists_px_by_pair[(id_a, id_b) if id_a < id_b else (id_b, id_a)]

    def seg_distances_px(
        self,
        id_a: npt.NDArray[np.integer],
        id_b: npt.NDArray[np.integer],
        frames: npt.NDArray[np.intp],
        hull_dists_px: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return contour distances for identity pairs, falling back to hull distances.

        Args:
            id_a: First identity for each element.
            id_b: Second identity for each element.
            frames: Frame for each element.
            hull_dists_px: Hull distance for each element, used when there is no
                contour distance.

        Returns:
            Contour distance (bounded by hull distance) for each element.
        """
        result = np.array(hull_dists_px, dtype=np.float64, copy=True)
        if not self.has_seg:
            return result
        for (pair_a, pair_b), pair_arr in self.seg_dists_px_by_pair.items():
            sel = ((id_a == pair_a) & (id_b == pair_b)) | ((id_a == pair_b) & (id_b == pair_a))
            vals = pair_arr[frames[sel]]
            result[sel] = np.where(np.isnan(vals), result[sel], vals)
        return result

    def pair_hull_distances_px(
        self,
        id_a: npt.NDArray[np.integer],
        id_b: npt.NDArray[np.integer],
        frames: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.float64]:
        """Return the hull distance for each (identity, identity, frame) element."""
        result = np.full(len(frames), np.nan, dtype=np.float64)
        for (pair_a, pair_b), pair_arr in self.hull_dists_px_by_pair.items():
            sel = ((id_a == pair_a) & (id_b == pair_b)) | ((id_a == pair_b) & (id_b == pair_a))
            result[sel] = pair_arr[frames[sel]]
        return result

    @classmethod
    def for_pose(cls, poses: PoseLike) -> _VideoSocialCache:
        """Return the shared cache for ``poses``, building it on first use."""
        cache = _VIDEO_SOCIAL_CACHES.get(poses)
        if cache is None:
            cache = cls.build(poses)
            _VIDEO_SOCIAL_CACHES[poses] = cache
        return cache

    @classmethod
    def build(cls, poses: PoseLike) -> _VideoSocialCache:
        """Build shared social geometry and contact caches for all identities in ``poses``."""
        num_frames = poses.num_frames
        identities = list(poses.identities)
        logger.debug(
            "Building social feature cache for %d identities, %d frames",
            len(identities),
            num_frames,
        )
        has_seg = PoseCapability.SEGMENTATION in poses.capabilities
        seg_windows: SegmentationWindows | None = poses.iter_segmentation if has_seg else None

        hulls_by_id: dict[int, npt.NDArray[np.object_]] = {}
        is_fallback_by_id: dict[int, npt.NDArray[np.bool_]] = {}
        present_by_id: dict[int, npt.NDArray[np.bool_]] = {}
        centroids_px_by_id: dict[int, npt.NDArray[np.float64]] = {}
        body_lengths_px_by_id: dict[int, npt.NDArray[np.float64]] = {}
        margins_px_by_id: dict[int, npt.NDArray[np.float64]] = {}
        for curr_id in identities:
            raw_hulls: list[BaseGeometry | None] = list(poses.get_identity_convex_hulls(curr_id))
            hull_list, is_fallback_by_id[curr_id] = _populate_segmentation_fallback_hulls(
                raw_hulls, None if seg_windows is None else seg_windows(curr_id)
            )
            hulls = np.array(hull_list, dtype=object)
            present = ~shapely.is_missing(hulls)
            hulls_by_id[curr_id] = hulls
            present_by_id[curr_id] = present

            centroids = np.full((num_frames, 2), np.nan, dtype=np.float64)
            centroids[present] = shapely.get_coordinates(shapely.centroid(hulls[present]))
            centroids_px_by_id[curr_id] = centroids

            area = np.maximum(shapely.area(hulls), 0.0)
            length = np.maximum(shapely.length(hulls), 0.0)
            body_lengths_px_by_id[curr_id] = _characteristic_body_lengths(area, length)
            margins_px_by_id[curr_id] = _hull_contact_margins(
                area, length, is_fallback_by_id[curr_id]
            )

        speeds_px_by_id: dict[int, npt.NDArray[np.float32]] = {
            curr_id: _compute_identity_centroid_speeds(poses, curr_id) for curr_id in identities
        }

        k = len(identities)
        pairs = [(a_idx, b_idx) for a_idx in range(k) for b_idx in range(a_idx + 1, k)]
        hull_gaps: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        for a_idx, b_idx in pairs:
            id_a, id_b = identities[a_idx], identities[b_idx]
            both = np.flatnonzero(present_by_id[id_a] & present_by_id[id_b])
            hull_gap = np.full(num_frames, np.nan, dtype=np.float64)
            hull_gap[both] = shapely.distance(hulls_by_id[id_a][both], hulls_by_id[id_b][both])
            hull_gaps[(a_idx, b_idx)] = hull_gap

        # exact contour distance, bounded by the hull distance, where both animals have
        # contours and their hulls do not already touch
        seg_gaps = {pair: gap.copy() for pair, gap in hull_gaps.items()}
        if has_seg:
            for start in range(0, num_frames, _CONTOUR_CHUNK_FRAMES):
                stop = min(start + _CONTOUR_CHUNK_FRAMES, num_frames)
                chunk_contours = [
                    _contour_geometries(
                        poses.segmentation_window(curr_id, start, stop),
                        present_by_id[curr_id],
                        start,
                        stop,
                    )
                    for curr_id in identities
                ]
                for (a_idx, b_idx), seg_gap in seg_gaps.items():
                    contour_a, contour_b = chunk_contours[a_idx], chunk_contours[b_idx]
                    hull_gap = hull_gaps[(a_idx, b_idx)][start:stop]
                    with np.errstate(invalid="ignore"):
                        need = (
                            (hull_gap > 0.0)
                            & ~shapely.is_missing(contour_a)
                            & ~shapely.is_missing(contour_b)
                        )
                    seg_gap[start:stop][need] = np.minimum(
                        shapely.distance(contour_a[need], contour_b[need]), hull_gap[need]
                    )

        adjacency = np.zeros((num_frames, k, k), dtype=bool)
        hull_dists_px_by_pair: dict[tuple[int, int], npt.NDArray[np.float64]] = {}
        seg_dists_px_by_pair: dict[tuple[int, int], npt.NDArray[np.float32]] = {}
        for a_idx, b_idx in pairs:
            id_a, id_b = identities[a_idx], identities[b_idx]
            pair_key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
            both = np.flatnonzero(present_by_id[id_a] & present_by_id[id_b])
            hull_gap = hull_gaps[(a_idx, b_idx)]
            seg_gap = seg_gaps[(a_idx, b_idx)]

            margin_touch = ~(is_fallback_by_id[id_a][both] & is_fallback_by_id[id_b][both]) & (
                hull_gap[both] <= margins_px_by_id[id_a][both] + margins_px_by_id[id_b][both]
            )
            tolerance = _seg_contact_tolerances(
                body_lengths_px_by_id[id_a][both], body_lengths_px_by_id[id_b][both]
            )
            touching = margin_touch | (seg_gap[both] <= tolerance)
            adjacency[both, a_idx, b_idx] = touching
            adjacency[both, b_idx, a_idx] = touching

            hull_dists_px_by_pair[pair_key] = hull_gap
            # contact is decided on the float64 distance above; the stored copy is
            # float32, as features built from it always have been
            seg_dists_px_by_pair[pair_key] = seg_gap.astype(np.float32)

        present_matrix = np.stack([present_by_id[i] for i in identities], axis=1)
        counts = np.where(present_matrix, adjacency.sum(axis=2), np.nan).astype(np.float32)
        group_sizes = _connected_group_sizes(adjacency, present_matrix)

        (
            torso_blob_dists_px_by_id,
            torso_centroid_dists_px_by_id,
            torso_group_sizes_by_id,
            torso_group_hull_areas_px2_by_id,
            torso_group_solidities_by_id,
        ) = _compute_video_torso_blob_features(
            identities,
            num_frames,
            seg_windows,
            hulls_by_id,
            is_fallback_by_id,
            body_lengths_px_by_id,
        )

        return cls(
            has_seg=has_seg,
            present_by_id=present_by_id,
            centroids_px_by_id=centroids_px_by_id,
            body_lengths_px_by_id=body_lengths_px_by_id,
            speeds_px_by_id=speeds_px_by_id,
            contact_counts_by_id={i: counts[:, n] for n, i in enumerate(identities)},
            group_sizes_by_id={i: group_sizes[:, n] for n, i in enumerate(identities)},
            hull_dists_px_by_pair=hull_dists_px_by_pair,
            seg_dists_px_by_pair=seg_dists_px_by_pair,
            torso_blob_dists_px_by_id=torso_blob_dists_px_by_id,
            torso_centroid_dists_px_by_id=torso_centroid_dists_px_by_id,
            torso_group_sizes_by_id=torso_group_sizes_by_id,
            torso_group_hull_areas_px2_by_id=torso_group_hull_areas_px2_by_id,
            torso_group_solidities_by_id=torso_group_solidities_by_id,
        )


def _scale_like_python_float(
    values_px: npt.NDArray[np.float64], pixel_scale: float
) -> npt.NDArray[np.floating]:
    """Scale pixel distances that were previously Python floats, one frame at a time.

    ``python_float * pixel_scale`` takes the precision of ``pixel_scale``: float32
    arithmetic for ``np.float32`` (as read from pose files), float64 for a Python float
    or ``np.float64``. This reproduces that so vectorized values are unchanged.

    Args:
        values_px: Distances in pixels.
        pixel_scale: Scale factor to convert pixel distances to real-world units.

    Returns:
        Scaled distances.
    """
    # same type as the original ``python_float * pixel_scale``; it is a float even when
    # pixel_scale is an integer
    return values_px.astype(np.result_type(1.0 * pixel_scale)) * pixel_scale


def _gather_by_identity(
    values_by_id: dict[int, npt.NDArray[np.float32]],
    ids: npt.NDArray[np.integer],
    frames: npt.NDArray[np.intp],
) -> npt.NDArray[np.float32]:
    """Return ``values_by_id[ids[i]][frames[i]]`` for each element."""
    result = np.full(len(frames), np.nan, dtype=np.float32)
    for curr_id, values in values_by_id.items():
        sel = ids == curr_id
        result[sel] = values[frames[sel]]
    return result


# Shared caches keyed weakly on the PoseLike object, so a cache is released
# together with the pose data it was built from.
_VIDEO_SOCIAL_CACHES: weakref.WeakKeyDictionary[PoseLike, _VideoSocialCache] = (
    weakref.WeakKeyDictionary()
)


class ClosestIdentityInfo:
    """Pre-computed social proximity, field-of-view, and group topology data for one identity.

    This helper computes nearest-neighbor identities, hull and segmentation distances,
    field-of-view angles, multi-animal contact counts, transitive connected group sizes,
    and nearest-neighbor speeds once for a given subject identity, then shares the cached
    arrays across all social feature classes in ``SocialFeatureGroup``.

    Args:
        poses: Pose estimation data for the video.
        identity: Subject identity index.
        pixel_scale: Scale factor to convert pixel distances to real-world units (cm).
    """

    # Taken from the ICY paper where the full field of view is 240 degrees.
    HALF_FOV_DEGREE = 120

    def __init__(self, poses: PoseLike, identity: int, pixel_scale: float) -> None:
        idx = KeypointIndex

        self._poses = poses
        self._identity = identity
        self._pixel_scale = pixel_scale

        num_frames = poses.num_frames
        identities = list(poses.identities)
        other_identities = [curr_id for curr_id in identities if curr_id != identity]

        self._closest_identities = np.full(num_frames, -1, dtype=np.int16)
        self._second_closest_identities = np.full(num_frames, -1, dtype=np.int16)
        self._closest_fov_identities = np.full(num_frames, -1, dtype=np.int16)
        self._fov_angles = np.full(num_frames, np.nan, dtype=np.float32)

        self._closest_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._closest_fov_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._second_closest_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._closest_segmentation_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._second_closest_segmentation_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._closest_segmentation_distances_body_units = np.full(
            num_frames, np.nan, dtype=np.float32
        )
        self._social_chain_bottleneck_distances = np.full(num_frames, np.nan, dtype=np.float32)
        self._closest_neighbor_speeds = np.full(num_frames, np.nan, dtype=np.float32)
        self._second_closest_neighbor_speeds = np.full(num_frames, np.nan, dtype=np.float32)

        cache = _VideoSocialCache.for_pose(poses)

        # Contact count and connected group size come from the video's symmetric
        # per-frame contact graph, so all animals in a huddle cluster agree.
        self._social_contact_counts = cache.contact_counts_by_id[identity].copy()
        self._social_connected_group_sizes = cache.group_sizes_by_id[identity].copy()

        # Resolution-invariant morphologically opened tail-stripped torso-blob features
        self._torso_blob_distances = (
            cache.torso_blob_dists_px_by_id[identity] * float(self._pixel_scale)
        ).astype(np.float32)
        self._torso_blob_centroid_distances = (
            cache.torso_centroid_dists_px_by_id[identity] * float(self._pixel_scale)
        ).astype(np.float32)
        self._torso_connected_group_sizes = cache.torso_group_sizes_by_id[identity].copy()
        self._torso_group_blob_hull_areas = (
            cache.torso_group_hull_areas_px2_by_id[identity]
            * float(self._pixel_scale * self._pixel_scale)
        ).astype(np.float32)
        self._torso_group_blob_solidities = cache.torso_group_solidities_by_id[identity].copy()

        if not other_identities:
            return

        others = np.array(other_identities, dtype=np.int16)
        # hull distance to each other identity, shape (num_frames, num_others); NaN where
        # either animal has no hull (valid keypoints or a segmentation fallback)
        hull_dists = np.stack(
            [cache.hull_distances_px(identity, curr_id) for curr_id in other_identities], axis=1
        )
        has_dist = ~np.isnan(hull_dists)
        num_valid = has_dist.sum(axis=1)

        # rank the other identities by hull distance; a stable sort keeps the earliest
        # identity first on ties
        order = np.argsort(np.where(has_dist, hull_dists, np.inf), axis=1, kind="stable")
        frames_1 = np.flatnonzero(num_valid >= 1)
        frames_2 = np.flatnonzero(num_valid >= 2)
        col_1 = order[frames_1, 0]
        closest_ids = others[col_1]
        closest_dists = hull_dists[frames_1, col_1]
        self._closest_identities[frames_1] = closest_ids
        self._closest_distances[frames_1] = _scale_like_python_float(closest_dists, pixel_scale)
        self._closest_neighbor_speeds[frames_1] = (
            _gather_by_identity(cache.speeds_px_by_id, closest_ids, frames_1) * pixel_scale
        )

        identity_1 = np.full(len(frames_1), identity)
        seg_dist_px = cache.seg_distances_px(identity_1, closest_ids, frames_1, closest_dists)
        self._closest_segmentation_distances[frames_1] = _scale_like_python_float(
            seg_dist_px, pixel_scale
        )
        self._closest_segmentation_distances_body_units[frames_1] = (
            seg_dist_px / cache.body_lengths_px_by_id[identity][frames_1]
        )

        if len(other_identities) >= 2:
            col_2 = order[frames_2, 1]
            second_ids = others[col_2]
            second_dists = hull_dists[frames_2, col_2]
            first_ids = others[order[frames_2, 0]]
            self._second_closest_identities[frames_2] = second_ids
            self._second_closest_distances[frames_2] = _scale_like_python_float(
                second_dists, pixel_scale
            )
            self._second_closest_neighbor_speeds[frames_2] = (
                _gather_by_identity(cache.speeds_px_by_id, second_ids, frames_2) * pixel_scale
            )

            identity_2 = np.full(len(frames_2), identity)
            seg_dist_2_px = cache.seg_distances_px(identity_2, second_ids, frames_2, second_dists)
            self._second_closest_segmentation_distances[frames_2] = _scale_like_python_float(
                seg_dist_2_px, pixel_scale
            )

            # Continuous single-linkage bottleneck distance connecting the triad
            # (identity, closest_id, second_id): the second-smallest edge of the
            # 3-animal triangle is the maximum edge of its minimum spanning tree,
            # independent of whether hull ranking and contour ranking agree.
            hull_12 = cache.pair_hull_distances_px(first_ids, second_ids, frames_2)
            dist_12_px = cache.seg_distances_px(first_ids, second_ids, frames_2, hull_12)
            seg_dist_1_px = seg_dist_px[np.searchsorted(frames_1, frames_2)]
            bottleneck_px = np.sort(np.stack([seg_dist_1_px, seg_dist_2_px, dist_12_px]), axis=0)[
                1
            ]
            self._social_chain_bottleneck_distances[frames_2] = _scale_like_python_float(
                bottleneck_px, pixel_scale
            )

        # Nose and base-neck keypoints define the subject's facing direction for
        # field-of-view (FoV) features, whereas body-hull proximity depends only
        # on valid convex hulls so nose occlusion during huddling does not drop
        # closest-neighbor identity or distance measurements.
        points, mask = poses.get_identity_poses(identity, pixel_scale)
        has_fov_keypoints = (
            np.asarray(poses.identity_mask(identity), dtype=bool)
            & (mask[:, idx.NOSE] == 1)
            & (mask[:, idx.BASE_NECK] == 1)
        )
        view_angles = np.stack(
            [
                signed_angle_degrees(
                    points[:, idx.NOSE, :],
                    points[:, idx.BASE_NECK, :],
                    cache.centroids_px_by_id[curr_id] * self._pixel_scale,
                )
                for curr_id in other_identities
            ],
            axis=1,
        )
        with np.errstate(invalid="ignore"):
            in_fov = (
                has_fov_keypoints[:, np.newaxis]
                & has_dist
                & (np.abs(view_angles) <= self.HALF_FOV_DEGREE)
            )
        fov_frames = np.flatnonzero(in_fov.any(axis=1))
        # first identity on ties, matching the closest-identity ranking
        fov_col = np.argmin(np.where(in_fov, hull_dists, np.inf), axis=1)[fov_frames]
        self._closest_fov_identities[fov_frames] = others[fov_col]
        self._fov_angles[fov_frames] = view_angles[fov_frames, fov_col]
        self._closest_fov_distances[fov_frames] = _scale_like_python_float(
            hull_dists[fov_frames, fov_col], pixel_scale
        )

    @property
    def closest_identities(self) -> npt.NDArray[np.int16]:
        """Return the closest identities for each frame."""
        return self._closest_identities

    @property
    def closest_fov_identities(self) -> npt.NDArray[np.int16]:
        """Return the closest identities in the field of view for each frame."""
        return self._closest_fov_identities

    @property
    def closest_fov_angles(self) -> npt.NDArray[np.float32]:
        """Return the angles of the closest animals in the field of view."""
        return self._fov_angles

    @property
    def closest_distances(self) -> npt.NDArray[np.float32]:
        """Return the pre-computed hull distances to the closest identity per frame."""
        return self._closest_distances

    @property
    def closest_fov_distances(self) -> npt.NDArray[np.float32]:
        """Return the pre-computed hull distances to the closest FoV identity per frame."""
        return self._closest_fov_distances

    @property
    def second_closest_distances(self) -> npt.NDArray[np.float32]:
        """Return the hull distances to the second-closest identity per frame."""
        return self._second_closest_distances

    @property
    def closest_segmentation_distances(self) -> npt.NDArray[np.float32]:
        """Return the segmentation contour distances to the closest identity per frame."""
        return self._closest_segmentation_distances

    @property
    def second_closest_segmentation_distances(self) -> npt.NDArray[np.float32]:
        """Return the segmentation contour distances to the second-closest identity per frame."""
        return self._second_closest_segmentation_distances

    @property
    def closest_segmentation_distances_body_units(self) -> npt.NDArray[np.float32]:
        """Return the closest segmentation distance normalized by characteristic body size."""
        return self._closest_segmentation_distances_body_units

    @property
    def social_contact_counts(self) -> npt.NDArray[np.float32]:
        """Return the number of other identities directly in body contact per frame."""
        return self._social_contact_counts

    @property
    def social_connected_group_sizes(self) -> npt.NDArray[np.float32]:
        """Return the size of the subject's connected social contact cluster per frame."""
        return self._social_connected_group_sizes

    @property
    def social_chain_bottleneck_distances(self) -> npt.NDArray[np.float32]:
        """Return the single-linkage minimax distance connecting the 3 nearest animals per frame."""
        return self._social_chain_bottleneck_distances

    @property
    def closest_neighbor_speeds(self) -> npt.NDArray[np.float32]:
        """Return the centroid speed of the closest identity per frame."""
        return self._closest_neighbor_speeds

    @property
    def second_closest_neighbor_speeds(self) -> npt.NDArray[np.float32]:
        """Return the centroid speed of the second-closest identity per frame."""
        return self._second_closest_neighbor_speeds

    @property
    def torso_blob_distances(self) -> npt.NDArray[np.float32]:
        """Return the minimum boundary distance between morphologically opened torso blobs per frame."""
        return self._torso_blob_distances

    @property
    def torso_blob_centroid_distances(self) -> npt.NDArray[np.float32]:
        """Return the minimum centroid distance between morphologically opened torso blobs per frame."""
        return self._torso_blob_centroid_distances

    @property
    def torso_connected_group_sizes(self) -> npt.NDArray[np.float32]:
        """Return the connected component size of touching morphologically opened torso blobs per frame."""
        return self._torso_connected_group_sizes

    @property
    def torso_group_blob_hull_areas(self) -> npt.NDArray[np.float32]:
        """Return the convex-hull area per mouse of the connected torso-blob component per frame."""
        return self._torso_group_blob_hull_areas

    @property
    def torso_group_blob_solidities(self) -> npt.NDArray[np.float32]:
        """Return the compactness solidity (union_area / convex_hull_area) of the connected torso blob per frame."""
        return self._torso_group_blob_solidities

    def compute_distances(
        self, closest_identities: npt.NDArray[np.integer]
    ) -> npt.NDArray[np.float32]:
        """Compute frame-wise distances between the subject's hull and the specified identity's hull.

        Args:
            closest_identities: Array of closest identity indices for each frame.

        Returns:
            Array of distances for each frame, with NaN where distance cannot be computed.
        """
        values = np.full(self._poses.num_frames, np.nan, dtype=np.float32)
        self_convex_hulls = self._poses.get_identity_convex_hulls(self._identity)

        for frame in range(self._poses.num_frames):
            points, _ = self._poses.get_points(frame, self._identity, self._pixel_scale)
            if points is None:
                continue

            closest_id = int(closest_identities[frame])
            if closest_id != -1:
                self_shape = self_convex_hulls[frame]
                other_shape = self._poses.get_identity_convex_hulls(closest_id)[frame]
                if self_shape is not None and other_shape is not None:
                    values[frame] = float(self_shape.distance(other_shape)) * self._pixel_scale

        return values

    def compute_pairwise_social_distances(
        self,
        social_points: list[KeypointIndex],
        closest_identities: npt.NDArray[np.integer],
    ) -> dict[str, npt.NDArray[np.float32]]:
        """Compute pairwise distances between specified keypoints of the subject and closest identity.

        Args:
            social_points: List of keypoint indices to use for pairwise distance calculation.
            closest_identities: Array of closest identity indices for each frame.

        Returns:
            Dictionary mapping keypoint pair names to arrays of distances for each frame,
            NaN where there is no closest identity or either animal is absent.
        """
        num_frames = self._poses.num_frames
        closest_identities = np.asarray(closest_identities)
        self_points, _ = self._poses.get_identity_poses(self._identity, self._pixel_scale)

        # keypoints of each frame's closest identity, gathered from every identity
        closest_points = np.full_like(self_points, np.nan)
        closest_present = np.zeros(num_frames, dtype=bool)
        for curr_id in self._poses.identities:
            frames = closest_identities == curr_id
            if not frames.any():
                continue
            points, _ = self._poses.get_identity_poses(curr_id, self._pixel_scale)
            closest_points[frames] = points[frames]
            closest_present[frames] = np.asarray(self._poses.identity_mask(curr_id), dtype=bool)[
                frames
            ]

        valid = np.asarray(self._poses.identity_mask(self._identity), dtype=bool) & closest_present

        return_dict: dict[str, npt.NDArray[np.float32]] = {}
        for p1 in social_points:
            subject_xy = self_points[valid, p1.value].astype(np.float64)
            for p2 in social_points:
                other_xy = closest_points[valid, p2.value].astype(np.float64)
                values = np.full(num_frames, np.nan, dtype=np.float32)
                values[valid] = np.hypot(
                    subject_xy[:, 0] - other_xy[:, 0], subject_xy[:, 1] - other_xy[:, 1]
                )
                return_dict[f"social dist. {p1.name}-{p2.name}"] = values

        return return_dict
