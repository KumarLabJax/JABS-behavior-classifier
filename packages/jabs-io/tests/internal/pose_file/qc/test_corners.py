"""The corner checks: four corners present and, optionally, forming the arena's rectangle."""

import math

import numpy as np
import numpy.typing as npt
import pytest

from jabs.io.internal.pose_file.qc import CornerLimits
from jabs.io.internal.pose_file.qc.corners import (
    convex_hull,
    corner_checks,
    fit_rectangle,
    polygon_area,
)

from .conftest import ARENA, qc_input

# Corners from a real stage-1 run (ofa-single-mouse 0.7.2, video 9a4b3a5d).
STAGE1_CORNERS = np.array([[76, 57], [736, 64], [723, 717], [76, 710]], dtype=np.float64)
# An 800 by 400 rectangle, its corners out of order.
RECTANGLE = np.array([[0, 0], [800, 400], [800, 0], [0, 400]], dtype=np.float64)


def _rotated(points: npt.NDArray[np.float64], degrees: float) -> npt.NDArray[np.float64]:
    """Rotate points about the origin."""
    angle = math.radians(degrees)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return points @ rotation.T


def _checks(corners: npt.NDArray[np.float64], **kwargs: float) -> dict[str, dict]:
    """Run the corner checks on these corners; return them by name."""
    checks, _ = corner_checks(qc_input(None, corners=corners), CornerLimits(**kwargs))
    return {check["name"]: check for check in checks}


def test_convex_hull_orders_corners() -> None:
    """Unordered corners make a counterclockwise square."""
    hull = convex_hull(ARENA)

    assert hull.tolist() == [[100, 100], [500, 100], [500, 500], [100, 500]]
    assert polygon_area(hull) == 400 * 400


def test_convex_hull_collinear() -> None:
    """Collinear points have no area, so no hull of three or more vertices."""
    assert len(convex_hull(np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float))) < 3


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]])
def test_fit_square_exact(order: list[int]) -> None:
    """A square fits a unit aspect ratio exactly, in any stored order; its size is its side."""
    size, deviation = fit_rectangle(ARENA[order], 1.0)

    assert size == pytest.approx(400)
    assert deviation == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("aspect_ratio", [2.0, 0.5], ids=["wide", "tall"])
@pytest.mark.parametrize("degrees", [0, 30, 90])
def test_fit_rectangle_either_orientation(aspect_ratio: float, degrees: float) -> None:
    """A 2:1 rectangle fits 2 and 1/2 alike, however it is turned; its size is sqrt(area)."""
    size, deviation = fit_rectangle(_rotated(RECTANGLE, degrees) + 50, aspect_ratio)

    assert size == pytest.approx(math.sqrt(800 * 400))
    assert deviation == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize(
    "corners",
    [ARENA[:3], np.zeros((4, 2)), np.zeros((0, 2))],
    ids=["three", "coincident", "none"],
)
def test_fit_rectangle_needs_four_distinct(corners: npt.NDArray[np.float64]) -> None:
    """Fewer than four corners, or four at one point, fit no rectangle."""
    assert fit_rectangle(corners, 1.0) is None


@pytest.mark.parametrize(
    ("count", "passed"),
    [(4, True), (3, False), (0, False), (5, False)],
    ids=["four", "three", "none", "five"],
)
def test_corners_present_boundary(count: int, passed: bool) -> None:
    """``corners_present`` passes with exactly 4 corners: fewer or more is not an arena."""
    corners = np.vstack([ARENA, [[300.0, 300.0]]])[:count]
    assert _checks(corners)["corners_present"] == {
        "name": "corners_present",
        "passed": passed,
        "value": count,
        "threshold": 4,
    }


def test_shape_check_is_opt_in() -> None:
    """Without an aspect ratio there is no shape check and no fit in the metrics."""
    checks, metrics = corner_checks(qc_input(None, corners=RECTANGLE), CornerLimits())

    assert [check["name"] for check in checks] == ["corners_present"]
    assert metrics == {"points": RECTANGLE.tolist()}


def test_stage1_corners_are_square() -> None:
    """Real stage-1 corners are within 1% of a square."""
    check = _checks(STAGE1_CORNERS, aspect_ratio=1.0)["corners_shape"]

    assert check["passed"] is True
    assert check["value"] < 0.01
    assert check["threshold"] == 0.05


@pytest.mark.parametrize(("offset", "passed"), [(25, True), (30, False)], ids=["25px", "30px"])
def test_corners_shape_boundary(offset: float, passed: bool) -> None:
    """A corner far enough off the square fails ``corners_shape``."""
    moved = ARENA.copy()
    moved[1] += (offset, offset)

    check = _checks(moved, aspect_ratio=1.0)["corners_shape"]

    # Moving one corner of a 400-pixel square d pixels out along its diagonal
    # grows the fitted square by d / 2 and leaves that corner d * sqrt(2) / 2 off it.
    expected = (offset * math.sqrt(2) / 2) / (400 + offset / 2)
    assert check["value"] == pytest.approx(expected)
    assert check["passed"] is passed


@pytest.mark.parametrize(("aspect_ratio", "passed"), [(2.0, True), (0.5, True), (1.0, False)])
def test_corners_shape_aspect_ratio(aspect_ratio: float, passed: bool) -> None:
    """A 2:1 rectangle passes for its own aspect ratio, in either order, and fails for a square."""
    assert _checks(RECTANGLE, aspect_ratio=aspect_ratio)["corners_shape"]["passed"] is passed


def test_square_fails_a_rectangle() -> None:
    """A square fails when the arena is expected to be 2:1."""
    assert _checks(ARENA, aspect_ratio=2.0)["corners_shape"]["passed"] is False


def test_corners_shape_non_convex() -> None:
    """Four corners with one inside the others' triangle fit badly, not at all."""
    dented = ARENA.copy()
    dented[1] = (300, 300)

    check = _checks(dented, aspect_ratio=1.0)["corners_shape"]

    assert check["passed"] is False
    assert check["value"] > 0.2


def test_corners_shape_without_four() -> None:
    """Without four corners, ``corners_shape`` fails with a null value."""
    checks, metrics = corner_checks(qc_input(None, corner_count=3), CornerLimits(aspect_ratio=1.0))

    assert (checks[1]["passed"], checks[1]["value"]) == (False, None)
    assert metrics["fitted_size_pixels"] is None


def test_corner_metrics() -> None:
    """With an aspect ratio, the metrics hold the corners, the ratio and the fit."""
    _, metrics = corner_checks(qc_input(None, corners=RECTANGLE), CornerLimits(aspect_ratio=2.0))

    assert metrics == {
        "points": RECTANGLE.tolist(),
        "expected_aspect_ratio": 2.0,
        "fitted_size_pixels": round(math.sqrt(800 * 400), 2),
        "max_deviation_pixels": 0.0,
    }
