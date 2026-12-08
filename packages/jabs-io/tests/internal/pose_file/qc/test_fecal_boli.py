"""The fecal-boli checks: every sample present, detections in the arena, few count drops."""

import numpy as np
import pytest

from jabs.io.internal.pose_file.qc import CornerLimits, FecalBoli, FecalBoliLimits, build_verdict
from jabs.io.internal.pose_file.qc.corners import convex_hull
from jabs.io.internal.pose_file.qc.fecal_boli import (
    count_decrease,
    expected_sample_frames,
    fecal_boli_checks,
    outside_arena,
)

from .conftest import ARENA, confidence_with_losses, fecal_boli, qc_input

INSIDE = (300.0, 300.0)
# The arena is 400 pixels a side, so the margin is 20 pixels.
WITHIN_MARGIN = (515.0, 300.0)
BEYOND_MARGIN = (525.0, 300.0)


def _checks(boli: FecalBoli | None, frame_count: int, **kwargs: object) -> dict[str, dict]:
    """Run the fecal-boli checks on a QC input with no confidence; return them by name."""
    limits = FecalBoliLimits(**kwargs)
    checks, _ = fecal_boli_checks(qc_input(None, fecal_boli=boli, frame_count=frame_count), limits)
    return {check["name"]: check for check in checks}


@pytest.mark.parametrize(
    ("frame_count", "interval", "expected"),
    [
        (108000, 1800, list(range(1799, 108000, 1800))),
        (1799, 1800, []),
        (3600, 1800, [1799, 3599]),
        (3599, 1800, [1799]),
        (2000, 900, [899, 1799]),
    ],
    ids=["hour", "short", "two-whole", "one-frame-short", "interval"],
)
def test_expected_sample_frames(frame_count: int, interval: int, expected: list[int]) -> None:
    """The step samples the last frame of each whole interval."""
    assert expected_sample_frames(frame_count, interval).tolist() == expected


def test_complete() -> None:
    """Every expected sample present passes, with value 0."""
    checks = _checks(fecal_boli([[INSIDE]] * 3), frame_count=3 * 1800)

    assert checks["fecal_boli_complete"] == {
        "name": "fecal_boli_complete",
        "passed": True,
        "value": 0,
        "threshold": 0,
    }


def test_missing_sample() -> None:
    """A missing sample fails ``fecal_boli_complete`` and is listed in the metrics."""
    boli = fecal_boli([[INSIDE]] * 3)
    dropped = FecalBoli(boli.frame_index[[0, 2]], boli.counts[[0, 2]], boli.points[[0, 2]])

    checks, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=dropped, frame_count=3 * 1800), FecalBoliLimits()
    )

    assert (checks[0]["passed"], checks[0]["value"]) == (False, 1)
    assert metrics["missing_sample_frames"] == [3599]


@pytest.mark.parametrize(
    ("frame_count", "passed", "value"),
    [(2 * 1800, False, 2), (1799, True, 0)],
    ids=["expected-samples", "shorter-than-an-interval"],
)
def test_no_fecal_boli(frame_count: int, passed: bool, value: int) -> None:
    """No fecal-boli components: only completeness can fail, and only if samples were due."""
    checks = _checks(None, frame_count)

    assert (checks["fecal_boli_complete"]["passed"], checks["fecal_boli_complete"]["value"]) == (
        passed,
        value,
    )
    assert checks["fecal_boli_in_arena"]["passed"]
    assert checks["fecal_boli_count_drops"]["passed"]


def test_wrong_interval_is_incomplete() -> None:
    """Samples on another interval's frames do not count as the expected ones."""
    checks = _checks(fecal_boli([[INSIDE]] * 3, interval=1000), frame_count=3600)

    assert checks["fecal_boli_complete"]["value"] == 2


def test_count_decrease() -> None:
    """The decrease is summed over consecutive samples; increases do not offset it."""
    assert count_decrease(np.array([0, 1, 1, 3, 2, 4, 1])) == 4
    assert count_decrease(np.array([5])) == 0
    assert count_decrease(np.array([], dtype=np.int64)) == 0


@pytest.mark.parametrize(
    ("last", "passed"), [(0, True), (-1, False)], ids=["at-limit", "over-limit"]
)
def test_count_drops_boundary(last: int, passed: bool) -> None:
    """``fecal_boli_count_drops`` fails only when the decrease exceeds the limit."""
    # Counts 4, 4, 2: a decrease of 2, then of 1 more when ``last`` is -1.
    counts = [4, 4, 2 + last]
    samples = [[INSIDE] * count for count in counts]

    check = _checks(fecal_boli(samples), 3 * 1800, max_count_decrease=2)["fecal_boli_count_drops"]

    assert check == {
        "name": "fecal_boli_count_drops",
        "passed": passed,
        "value": 2 - last,
        "threshold": 2,
    }


def test_samples_are_put_in_frame_order() -> None:
    """Counts are compared in frame order, whatever order the samples are stored in."""
    boli = fecal_boli([[INSIDE], [INSIDE] * 2, [INSIDE] * 3])
    order = [2, 0, 1]
    shuffled = FecalBoli(boli.frame_index[order], boli.counts[order], boli.points[order])

    checks, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=shuffled, frame_count=3 * 1800), FecalBoliLimits()
    )

    assert metrics["counts"] == [1, 2, 3]
    assert checks[2]["value"] == 0


def test_outside_arena() -> None:
    """Points inside, or outside by no more than the margin, are not outside."""
    points = np.array([INSIDE, WITHIN_MARGIN, BEYOND_MARGIN, (300.0, 50.0)])

    assert outside_arena(points, convex_hull(ARENA), 20.0).tolist() == [
        False,
        False,
        True,
        True,
    ]


@pytest.mark.parametrize(
    ("outside", "passed"), [(1, True), (2, False)], ids=["at-limit", "over-limit"]
)
def test_in_arena_boundary(outside: int, passed: bool) -> None:
    """``fecal_boli_in_arena`` fails only when more than the limit share is outside."""
    sample = [BEYOND_MARGIN] * outside + [WITHIN_MARGIN] * (20 - outside)

    check = _checks(fecal_boli([sample]), 1800)["fecal_boli_in_arena"]

    assert check == {
        "name": "fecal_boli_in_arena",
        "passed": passed,
        "value": outside / 20,
        "threshold": 0.05,
    }


def test_in_arena_without_corners() -> None:
    """With detections but no four corners, the arena check cannot pass: its value is null."""
    checks, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=fecal_boli([[INSIDE]]), frame_count=1800, corner_count=3),
        FecalBoliLimits(),
    )

    assert (checks[1]["passed"], checks[1]["value"]) == (False, None)
    assert metrics["detections_outside_arena"] is None
    assert metrics["arena_margin_pixels"] is None


def test_in_arena_with_degenerate_corners() -> None:
    """Four collinear corners outline no arena."""
    line = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64)

    checks, _ = fecal_boli_checks(
        qc_input(None, fecal_boli=fecal_boli([[INSIDE]]), frame_count=1800, corners=line),
        FecalBoliLimits(),
    )

    assert checks[1]["value"] is None


def test_in_arena_no_detections() -> None:
    """No detections at all: nothing is outside, even without corners."""
    checks, _ = fecal_boli_checks(
        qc_input(None, fecal_boli=fecal_boli([[], []]), frame_count=3600, corner_count=0),
        FecalBoliLimits(),
    )

    assert (checks[1]["passed"], checks[1]["value"]) == (True, 0.0)


def test_padding_past_counts_is_ignored() -> None:
    """Points past a sample's count are padding, not detections."""
    boli = fecal_boli([[INSIDE, BEYOND_MARGIN]])
    one = FecalBoli(boli.frame_index, np.array([1]), boli.points)

    _, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=one, frame_count=1800), FecalBoliLimits()
    )

    assert (metrics["detections"], metrics["detections_outside_arena"]) == (1, 0)


def test_metrics() -> None:
    """The metrics summarize the samples, counts and detections."""
    boli = fecal_boli([[INSIDE], [INSIDE, BEYOND_MARGIN], [INSIDE]])

    _, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=boli, frame_count=4 * 1800), FecalBoliLimits()
    )

    assert metrics == {
        "frame_interval": 1800,
        "expected_samples": 4,
        "samples": 3,
        "missing_sample_frames": [7199],
        "counts": [1, 2, 1],
        "final_count": 1,
        "count_decrease": 1,
        "detections": 4,
        "detections_outside_arena": 1,
        "arena_margin_pixels": 20.0,
    }


def test_verdict_adds_fecal_boli() -> None:
    """With fecal-boli limits, the verdict carries the three checks and their metrics."""
    verdict = build_verdict(
        qc_input(confidence_with_losses(1800, {}), fecal_boli=fecal_boli([[INSIDE]])),
        corners=CornerLimits(),
        fecal_boli=FecalBoliLimits(),
    )

    assert [check["name"] for check in verdict["checks"]] == [
        "frames_major_loss",
        "unreliable_keypoints",
        "corners_present",
        "fecal_boli_complete",
        "fecal_boli_in_arena",
        "fecal_boli_count_drops",
    ]
    assert verdict["pass"] is True
    assert verdict["metrics"]["fecal_boli"]["final_count"] == 1


def test_verdict_without_fecal_boli() -> None:
    """Without fecal-boli limits there are no fecal-boli checks or metrics."""
    verdict = build_verdict(qc_input(confidence_with_losses(10, {})))

    assert "fecal_boli" not in verdict["metrics"]
    assert not any(check["name"].startswith("fecal_boli") for check in verdict["checks"])


def test_detection_without_coordinates_is_outside() -> None:
    """A counted detection with non-finite coordinates counts, and counts as outside."""
    boli = fecal_boli([[INSIDE, (np.nan, np.nan)]])

    checks, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=boli, frame_count=1800), FecalBoliLimits()
    )

    assert (metrics["detections"], metrics["detections_outside_arena"]) == (2, 1)
    assert (checks[1]["passed"], checks[1]["value"]) == (False, 0.5)


def test_negative_count_is_zero() -> None:
    """A negative count reads as no detections, not as a slice of the padding."""
    boli = fecal_boli([[INSIDE, INSIDE], [INSIDE, INSIDE]])
    negative = FecalBoli(boli.frame_index, np.array([2, -1]), boli.points)

    _, metrics = fecal_boli_checks(
        qc_input(None, fecal_boli=negative, frame_count=3600), FecalBoliLimits()
    )

    assert metrics["counts"] == [2, 0]
    assert metrics["detections"] == 2
