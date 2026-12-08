"""The corner checks: four corners present, and forming a square."""

import math

import numpy as np
import pytest

from jabs.io.internal.pose_file.qc import CornerLimits
from jabs.io.internal.pose_file.qc.corners import (
    convex_hull,
    corner_checks,
    fit_square,
    polygon_area,
)

from .conftest import ARENA, qc_input

# Corners from a real stage-1 run (ofa-single-mouse 0.7.2, video 9a4b3a5d).
STAGE1_CORNERS = np.array([[76, 57], [736, 64], [723, 717], [76, 710]], dtype=np.float64)


def _checks(corners: np.ndarray, **kwargs: float) -> dict[str, dict]:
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
    """A square fits itself exactly, in any stored order."""
    side, deviation = fit_square(ARENA[order])

    assert side == pytest.approx(400)
    assert deviation == pytest.approx(0, abs=1e-9)


def test_fit_square_rotated() -> None:
    """A tilted square is still a square."""
    angle = math.radians(30)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])

    side, deviation = fit_square(ARENA @ rotation.T + 50)

    assert (side, deviation) == (pytest.approx(400), pytest.approx(0, abs=1e-9))


def test_fit_square_one_corner_off() -> None:
    """One corner moved 40 pixels leaves it off the fitted square by most of that."""
    moved = ARENA.copy()
    moved[1] += (40, 0)

    side, deviation = fit_square(moved)

    assert 400 < side < 420
    assert 20 < deviation < 40


@pytest.mark.parametrize(
    "corners",
    [ARENA[:3], np.zeros((4, 2)), np.zeros((0, 2))],
    ids=["three", "coincident", "none"],
)
def test_fit_square_needs_four_distinct(corners: np.ndarray) -> None:
    """Fewer than four corners, or four at one point, fit no square."""
    assert fit_square(corners) is None


@pytest.mark.parametrize(
    ("count", "passed"), [(4, True), (3, False), (0, False)], ids=["four", "three", "none"]
)
def test_corners_present_boundary(count: int, passed: bool) -> None:
    """``corners_present`` passes with 4 corners and fails with fewer."""
    assert _checks(ARENA[:count])["corners_present"] == {
        "name": "corners_present",
        "passed": passed,
        "value": count,
        "threshold": 4,
    }


def test_stage1_corners_are_square() -> None:
    """Real stage-1 corners are within 1% of a square."""
    check = _checks(STAGE1_CORNERS)["corners_square"]

    assert check["passed"] is True
    assert check["value"] < 0.01
    assert check["threshold"] == 0.05


@pytest.mark.parametrize(("offset", "passed"), [(25, True), (30, False)], ids=["25px", "30px"])
def test_corners_square_boundary(offset: float, passed: bool) -> None:
    """A corner far enough off the square fails ``corners_square``."""
    moved = ARENA.copy()
    moved[1] += (offset, offset)

    check = _checks(moved)["corners_square"]

    # Moving one corner of a 400-pixel square d pixels out along its diagonal
    # grows the fitted square by d / 2 and leaves that corner d * sqrt(2) / 2 off it.
    expected = (offset * math.sqrt(2) / 2) / (400 + offset / 2)
    assert check["value"] == pytest.approx(expected)
    assert check["passed"] is passed


def test_corners_square_rectangle() -> None:
    """A 2:1 rectangle is not square."""
    rectangle = np.array([[0, 0], [800, 0], [800, 400], [0, 400]], dtype=np.float64)

    assert _checks(rectangle)["corners_square"]["passed"] is False


def test_corners_square_non_convex() -> None:
    """Four corners with one inside the others' triangle fit badly, not at all."""
    dented = ARENA.copy()
    dented[1] = (300, 300)

    check = _checks(dented)["corners_square"]

    assert check["passed"] is False
    assert check["value"] > 0.2


def test_corners_square_without_four() -> None:
    """Without four corners, ``corners_square`` fails with a null value."""
    checks, metrics = corner_checks(qc_input(None, corner_count=3), CornerLimits())

    assert (checks[1]["passed"], checks[1]["value"]) == (False, None)
    assert metrics["square_side_pixels"] is None


def test_corner_metrics() -> None:
    """The metrics hold the corners and the fitted square."""
    _, metrics = corner_checks(qc_input(None, corners=ARENA), CornerLimits())

    assert metrics == {
        "points": ARENA.tolist(),
        "square_side_pixels": 400.0,
        "square_max_deviation_pixels": 0.0,
    }
