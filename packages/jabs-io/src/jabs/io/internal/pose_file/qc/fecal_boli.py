"""QC checks on a pose file's fecal-boli detections.

The fecal-boli step (KumarLabJax/jabs2-object-detector) detects boli on the last
frame of every ``frame_interval`` frames, 1799, 3599, ... at the default 1800, so
sample *k* is the count at the end of minute *k* of 30 fps video. Boli build up
over a session, and they lie on the arena floor. The checks follow from that:

- ``fecal_boli_complete``: every expected sample is present.
- ``fecal_boli_in_arena``: detections lie inside the arena the corners outline.
- ``fecal_boli_count_drops``: the count rarely goes down from one sample to the
  next. A mouse can hide or move a bolus, so some decrease is normal; a lot of it
  means the detector is unstable.

A file without fecal-boli components is treated as having no samples, so only
``fecal_boli_complete`` flags it.
"""

import dataclasses
import logging

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file.qc.inputs import QCInput

logger = logging.getLogger(__name__)

FECAL_BOLI_COMPLETE = "fecal_boli_complete"
FECAL_BOLI_IN_ARENA = "fecal_boli_in_arena"
FECAL_BOLI_COUNT_DROPS = "fecal_boli_count_drops"

DEFAULT_FRAME_INTERVAL = 1800
# Provisional, until they are set from stage-1 runs.
DEFAULT_MAX_OUTSIDE_FRACTION = 0.05
DEFAULT_MAX_COUNT_DECREASE = 10

# A detection is outside the arena when it is farther outside the corners'
# outline than this share of the arena's side (the square root of its area).
ARENA_MARGIN_FRACTION = 0.05
ARENA_CORNERS = 4


@dataclasses.dataclass(frozen=True)
class FecalBoliLimits:
    """The settings of the fecal-boli checks.

    Attributes:
        frame_interval: Frames between samples; the fecal-boli step's
            ``--frame-interval``.
        max_outside_fraction: ``fecal_boli_in_arena`` fails when more than this
            share of detections are outside the arena.
        max_count_decrease: ``fecal_boli_count_drops`` fails when the counts
            decrease by more than this in total, summed over consecutive samples.
    """

    frame_interval: int = DEFAULT_FRAME_INTERVAL
    max_outside_fraction: float = DEFAULT_MAX_OUTSIDE_FRACTION
    max_count_decrease: int = DEFAULT_MAX_COUNT_DECREASE


def _check(name: str, passed: bool, value: float | None, threshold: float) -> dict[str, object]:
    """Build one ``checks`` entry."""
    return {"name": name, "passed": passed, "value": value, "threshold": threshold}


def expected_sample_frames(frame_count: int, frame_interval: int) -> npt.NDArray[np.int64]:
    """Return the frames the fecal-boli step samples: the last of each whole interval."""
    return np.arange(1, frame_count // frame_interval + 1, dtype=np.int64) * frame_interval - 1


def count_decrease(counts: npt.NDArray[np.int64]) -> int:
    """Return the total decrease in count, summed over consecutive samples."""
    return int(np.clip(-np.diff(counts), 0, None).sum())


def convex_hull(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the convex hull of 2-D points, counterclockwise, without repeating the first.

    Args:
        points: Points as ``(x, y)``, shape ``(n, 2)``.

    Returns:
        The hull's vertices, shape ``(m, 2)``; fewer than 3 when the points are
        collinear.
    """
    ordered = sorted({(float(x), float(y)) for x, y in points})
    if len(ordered) < 3:
        return np.array(ordered, dtype=np.float64).reshape(-1, 2)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        """Return the z component of (a - o) x (b - o): positive for a left turn."""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Return one half of the hull (Andrew's monotone chain), keeping left turns."""
        chain: list[tuple[float, float]] = []
        for point in sequence:
            while len(chain) >= 2 and cross(chain[-2], chain[-1], point) <= 0:
                chain.pop()
            chain.append(point)
        return chain

    lower, upper = half(ordered), half(ordered[::-1])
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _area(hull: npt.NDArray[np.float64]) -> float:
    """Return the area of a counterclockwise polygon (shoelace formula)."""
    x, y = hull[:, 0], hull[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2


def outside_arena(
    points: npt.NDArray[np.float64], hull: npt.NDArray[np.float64], margin: float
) -> npt.NDArray[np.bool_]:
    """Mark the points farther than ``margin`` outside a convex, counterclockwise polygon.

    Args:
        points: Points as ``(x, y)``, shape ``(n, 2)``.
        hull: The polygon's vertices, counterclockwise.
        margin: How far outside an edge a point may be, in pixels.

    Returns:
        One flag per point.
    """
    edge = np.roll(hull, -1, axis=0) - hull
    length = np.hypot(edge[:, 0], edge[:, 1])
    offset = points[:, None, :] - hull[None, :, :]
    # Positive on the inside (left) of each counterclockwise edge.
    inside = (edge[None, :, 0] * offset[..., 1] - edge[None, :, 1] * offset[..., 0]) / length
    return inside.min(axis=1) < -margin


def _arena(corners: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float] | None:
    """Return the arena outline and its margin, or None when the corners do not make one."""
    if len(corners) != ARENA_CORNERS:
        return None
    hull = convex_hull(corners)
    if len(hull) < 3:
        return None
    area = _area(hull)
    if area <= 0:
        return None
    return hull, ARENA_MARGIN_FRACTION * float(np.sqrt(area))


def fecal_boli_checks(
    qc_input: QCInput, limits: FecalBoliLimits
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Check a file's fecal-boli detections.

    Args:
        qc_input: The file's QC input.
        limits: The checks' settings.

    Returns:
        The three checks, and the ``fecal_boli`` metrics: the frame interval,
        the expected and present sample counts, the frames of missing samples,
        the count per sample in frame order, the final count, the total count
        decrease, the number of detections and of those outside the arena, and
        the arena margin in pixels (null when the corners do not outline an
        arena).
    """
    boli = qc_input.fecal_boli
    if boli is None:
        frame_index = counts = np.zeros(0, dtype=np.int64)
        points = np.zeros((0, 0, 2))
    else:
        order = np.argsort(boli.frame_index, kind="stable")
        frame_index, counts, points = (
            boli.frame_index[order],
            boli.counts[order],
            boli.points[order],
        )
    counts = np.minimum(counts, points.shape[1])

    expected = expected_sample_frames(qc_input.frame_count, limits.frame_interval)
    missing = np.setdiff1d(expected, frame_index)
    decrease = count_decrease(counts)
    detections = np.concatenate(
        [points[i, : counts[i]] for i in range(len(counts))] or [np.zeros((0, 2))]
    )
    detections = detections[np.isfinite(detections).all(axis=1)]

    arena = _arena(qc_input.corners)
    outside: int | None = None
    if arena is not None:
        outside = int(outside_arena(detections, *arena).sum())
    if len(detections) == 0:
        fraction: float | None = 0.0
    elif outside is None:
        fraction = None
    else:
        fraction = outside / len(detections)

    checks = [
        _check(FECAL_BOLI_COMPLETE, len(missing) == 0, len(missing), 0),
        _check(
            FECAL_BOLI_IN_ARENA,
            fraction is not None and fraction <= limits.max_outside_fraction,
            fraction,
            limits.max_outside_fraction,
        ),
        _check(
            FECAL_BOLI_COUNT_DROPS,
            decrease <= limits.max_count_decrease,
            decrease,
            limits.max_count_decrease,
        ),
    ]
    metrics = {
        "frame_interval": limits.frame_interval,
        "expected_samples": len(expected),
        "samples": len(frame_index),
        "missing_sample_frames": missing.tolist(),
        "counts": counts.tolist(),
        "final_count": int(counts[-1]) if len(counts) else None,
        "count_decrease": decrease,
        "detections": len(detections),
        "detections_outside_arena": outside,
        "arena_margin_pixels": round(arena[1], 2) if arena is not None else None,
    }
    logger.info(
        "Fecal boli: %d of %d samples, decrease %d, %s of %d detections outside the arena",
        len(frame_index),
        len(expected),
        decrease,
        outside,
        len(detections),
    )
    return checks, metrics
