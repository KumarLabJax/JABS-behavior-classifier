"""QC checks on a pose file's arena corners, and the arena outline they give.

An arena floor is a rectangle filmed from above, so its four corners should
form a rectangle of the arena's aspect ratio in the image. ``corners_present``
checks that exactly four were found. ``corners_shape``, when the expected aspect ratio
is given, checks that they form that rectangle, which catches a corner placed
on the wall top or on another feature. The rectangle is fitted to the corners by
position, rotation and size, in either orientation, so a tilted or off-center
arena is not penalized; the check's value is the largest distance from a corner
to the fitted rectangle's corner, as a share of the arena's size (the square
root of its area; the side, for a square).
"""

import dataclasses
import logging

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file.qc.checks import make_check
from jabs.io.internal.pose_file.qc.inputs import QCInput

logger = logging.getLogger(__name__)

CORNERS_PRESENT = "corners_present"
CORNERS_SHAPE = "corners_shape"

ARENA_CORNERS = 4
# Provisional, until it is set from stage-1 runs: stage-1 corners measured so
# far are within 0.6% of a square.
DEFAULT_MAX_SHAPE_DEVIATION = 0.05


@dataclasses.dataclass(frozen=True)
class CornerLimits:
    """The settings of the corner checks.

    Attributes:
        aspect_ratio: The arena floor's width over its length, in either order;
            1 for a square. None leaves out ``corners_shape``.
        max_shape_deviation: ``corners_shape`` fails when a corner is farther
            than this share of the arena's size from the best-fitting rectangle.
    """

    aspect_ratio: float | None = None
    max_shape_deviation: float = DEFAULT_MAX_SHAPE_DEVIATION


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


def _unit_rectangle(aspect_ratio: float) -> npt.NDArray[np.complex128]:
    """Return a rectangle of unit area, its corners in order of increasing angle about its center."""
    half_width, half_length = np.sqrt(aspect_ratio) / 2, 1 / np.sqrt(aspect_ratio) / 2
    return np.array(
        [
            -half_width - 1j * half_length,
            half_width - 1j * half_length,
            half_width + 1j * half_length,
            -half_width + 1j * half_length,
        ]
    )


def fit_rectangle(
    corners: npt.NDArray[np.float64], aspect_ratio: float
) -> tuple[float, float] | None:
    """Fit a rectangle of a given aspect ratio to four corners by position, rotation and size.

    The corners are matched to the rectangle's in order of their angle about
    their centroid, so their stored order does not matter, and four corners
    that do not make a convex shape fit badly rather than not at all. Both
    orientations are tried, so ``aspect_ratio`` and its reciprocal fit alike.

    Args:
        corners: Four ``(x, y)`` points, shape ``(4, 2)``.
        aspect_ratio: The rectangle's width over its length.

    Returns:
        The fitted rectangle's size (the square root of its area) and the
        largest distance from a corner to its fitted corner, both in pixels;
        None when there are not four corners or they all coincide.
    """
    if len(corners) != ARENA_CORNERS:
        return None
    centered = corners - corners.mean(axis=0)
    order = np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))
    z = centered[order, 0] + 1j * centered[order, 1]
    best: tuple[float, float, float] | None = None
    for shift in (0, 1):
        # Matching the corners one place round turns the rectangle a quarter turn.
        template = np.roll(_unit_rectangle(aspect_ratio), shift)
        # The least-squares rotation and scale, as one complex factor (Procrustes).
        factor = (z * template.conj()).sum() / (np.abs(template) ** 2).sum()
        residual = np.abs(z - factor * template)
        fit = (float((residual**2).sum()), float(abs(factor)), float(residual.max()))
        if best is None or fit[0] < best[0]:
            best = fit
    _, size, deviation = best
    if size == 0:
        return None
    return size, deviation


def corner_checks(
    qc_input: QCInput, limits: CornerLimits
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Check a file's arena corners.

    Args:
        qc_input: The file's QC input.
        limits: The checks' settings.

    Returns:
        ``corners_present``, then ``corners_shape`` when ``limits`` gives an
        aspect ratio; and the ``corners`` metrics: the corner points and, with
        an aspect ratio, that ratio and the fitted rectangle's size and largest
        corner deviation in pixels (null when there are not four corners).
        ``corners_shape`` fails with a null value when there are not four
        corners to fit.
    """
    count = qc_input.corner_count
    # Exactly four: the arena's corners. More points than that are not an arena outline.
    checks = [make_check(CORNERS_PRESENT, count == ARENA_CORNERS, count, ARENA_CORNERS)]
    metrics: dict[str, object] = {"points": qc_input.corners.tolist()}
    if limits.aspect_ratio is None:
        logger.info("Corners: %d found", count)
        return checks, metrics
    fit = fit_rectangle(qc_input.corners, limits.aspect_ratio)
    deviation = None if fit is None else fit[1] / fit[0]
    checks.append(
        make_check(
            CORNERS_SHAPE,
            deviation is not None and deviation <= limits.max_shape_deviation,
            deviation,
            limits.max_shape_deviation,
        )
    )
    metrics.update(
        {
            "expected_aspect_ratio": limits.aspect_ratio,
            "fitted_size_pixels": None if fit is None else round(fit[0], 2),
            "max_deviation_pixels": None if fit is None else round(fit[1], 2),
        }
    )
    logger.info("Corners: %d found, shape deviation %s", count, deviation)
    return checks, metrics
