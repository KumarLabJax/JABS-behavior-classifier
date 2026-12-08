"""QC checks on a pose file's arena corners, and the arena outline they give.

An open-field arena floor is square and filmed from above, so its four corners
should form a square in the image. ``corners_present`` checks that four were
found; ``corners_square`` checks that they form a square, which catches a corner
placed on the wall top or on another feature. The square is fitted to the
corners by position, rotation and size, so a tilted or off-center arena is not
penalized; the check's value is the largest distance from a corner to the
fitted square's corner, as a share of its side.
"""

import dataclasses
import logging

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file.qc.checks import make_check
from jabs.io.internal.pose_file.qc.inputs import QCInput

logger = logging.getLogger(__name__)

CORNERS_PRESENT = "corners_present"
CORNERS_SQUARE = "corners_square"

ARENA_CORNERS = 4
# Provisional, until it is set from stage-1 runs: stage-1 corners measured so
# far are within 0.6% of a square.
DEFAULT_MAX_SQUARE_DEVIATION = 0.05

# A unit square's corners in order of increasing angle about its center.
_UNIT_SQUARE = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j]) / 2


@dataclasses.dataclass(frozen=True)
class CornerLimits:
    """The settings of the corner checks.

    Attributes:
        max_square_deviation: ``corners_square`` fails when a corner is farther
            than this share of the side from the best-fitting square.
    """

    max_square_deviation: float = DEFAULT_MAX_SQUARE_DEVIATION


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


def polygon_area(polygon: npt.NDArray[np.float64]) -> float:
    """Return the area of a counterclockwise polygon (shoelace formula)."""
    x, y = polygon[:, 0], polygon[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2


def fit_square(corners: npt.NDArray[np.float64]) -> tuple[float, float] | None:
    """Fit a square to four corners by position, rotation and size.

    The corners are matched to the square's in order of their angle about their
    centroid, so their stored order does not matter, and four corners that do
    not make a convex shape fit badly rather than not at all.

    Args:
        corners: Four ``(x, y)`` points, shape ``(4, 2)``.

    Returns:
        The fitted square's side and the largest distance from a corner to its
        fitted corner, both in pixels; None when there are not four corners or
        they all coincide.
    """
    if len(corners) != ARENA_CORNERS:
        return None
    centered = corners - corners.mean(axis=0)
    order = np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))
    z = centered[order, 0] + 1j * centered[order, 1]
    # The least-squares rotation and scale, as one complex factor (Procrustes).
    factor = (z * _UNIT_SQUARE.conj()).sum() / (np.abs(_UNIT_SQUARE) ** 2).sum()
    side = float(abs(factor))
    if side == 0:
        return None
    return side, float(np.abs(z - factor * _UNIT_SQUARE).max())


def corner_checks(
    qc_input: QCInput, limits: CornerLimits
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Check a file's arena corners.

    Args:
        qc_input: The file's QC input.
        limits: The checks' settings.

    Returns:
        ``corners_present`` and ``corners_square``, and the ``corners``
        metrics: the corner points, and the fitted square's side and the
        largest corner deviation in pixels (null when there are not four
        corners). ``corners_square`` fails with a null value when there are not
        four corners to fit.
    """
    count = qc_input.corner_count
    fit = fit_square(qc_input.corners)
    deviation = None if fit is None else fit[1] / fit[0]
    checks = [
        make_check(CORNERS_PRESENT, count >= ARENA_CORNERS, count, ARENA_CORNERS),
        make_check(
            CORNERS_SQUARE,
            deviation is not None and deviation <= limits.max_square_deviation,
            deviation,
            limits.max_square_deviation,
        ),
    ]
    metrics = {
        "points": qc_input.corners.tolist(),
        "square_side_pixels": None if fit is None else round(fit[0], 2),
        "square_max_deviation_pixels": None if fit is None else round(fit[1], 2),
    }
    logger.info("Corners: %d found, square deviation %s", count, deviation)
    return checks, metrics
