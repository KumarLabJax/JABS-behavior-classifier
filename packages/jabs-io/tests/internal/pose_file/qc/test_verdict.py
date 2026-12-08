"""``build_verdict`` grades keypoints as the dashboard does and fails only on Poor."""

import json

import numpy as np
import pytest

from jabs.io.internal.pose_file.qc import build_verdict
from jabs.io.internal.pose_file.qc.metrics import THRESHOLDS, threshold_key

from .conftest import KEYPOINTS, confidence_with_losses, qc_input


def _check(verdict: dict, name: str) -> dict:
    """Return one named check from a verdict."""
    (check,) = [check for check in verdict["checks"] if check["name"] == name]
    return check


@pytest.mark.parametrize(
    ("major_frames", "passed"), [(30, True), (31, False)], ids=["exactly-30%", "over-30%"]
)
def test_frames_major_loss_boundary(major_frames: int, passed: bool) -> None:
    """A file fails ``frames_major_loss`` only when more than 30% of frames lose 6 keypoints."""
    confidence = confidence_with_losses(100, dict.fromkeys(range(6), major_frames))

    check = _check(build_verdict(qc_input(confidence)), "frames_major_loss")

    assert check == {
        "name": "frames_major_loss",
        "passed": passed,
        "value": major_frames / 100,
        "threshold": 0.30,
    }


def test_five_lost_keypoints_is_not_major_loss() -> None:
    """A frame with 5 keypoints lost is not a major-loss frame."""
    confidence = confidence_with_losses(100, dict.fromkeys(range(5), 100))

    assert _check(build_verdict(qc_input(confidence)), "frames_major_loss")["value"] == 0.0


@pytest.mark.parametrize(("keypoints", "passed"), [(5, True), (6, False)], ids=["five", "six"])
def test_unreliable_keypoints_boundary(keypoints: int, passed: bool) -> None:
    """A file fails ``unreliable_keypoints`` when 6 or more keypoints are each lost in >10%."""
    # Lost in 11 frames of 100 each, spread out so no frame loses more than one.
    confidence = np.full((100, KEYPOINTS), 0.9, dtype=np.float32)
    for keypoint in range(keypoints):
        confidence[keypoint * 11 : (keypoint + 1) * 11, keypoint] = 0.1

    verdict = build_verdict(qc_input(confidence))

    assert _check(verdict, "unreliable_keypoints") == {
        "name": "unreliable_keypoints",
        "passed": passed,
        "value": keypoints,
        "threshold": 6,
    }
    assert _check(verdict, "frames_major_loss")["passed"]


def test_lost_in_exactly_ten_percent_is_reliable() -> None:
    """A keypoint lost in exactly 10% of frames is not unreliable."""
    confidence = confidence_with_losses(100, {0: 10})

    assert _check(build_verdict(qc_input(confidence)), "unreliable_keypoints")["value"] == 0


@pytest.mark.parametrize(
    ("lost", "grade"),
    [
        ({}, "Good"),
        ({0: 11}, "Okay"),
        (dict.fromkeys(range(6), 3), "Okay"),
        (dict.fromkeys(range(6), 2), "Good"),
        (dict.fromkeys(range(6), 31), "Poor"),
    ],
    ids=["clean", "one-unreliable", "major-over-2%", "major-at-2%", "poor"],
)
def test_grade(lost: dict[int, int], grade: str) -> None:
    """The grade is Good, Okay or Poor by the dashboard's rule."""
    verdict = build_verdict(qc_input(confidence_with_losses(100, lost)))

    assert verdict["metrics"]["grade"] == grade


def test_okay_passes() -> None:
    """Okay is not a failure: only Poor fails a check."""
    verdict = build_verdict(qc_input(confidence_with_losses(100, {0: 11})))

    assert verdict["metrics"]["grade"] == "Okay"
    assert verdict["pass"] is True


def test_point_valid_counts_as_lost() -> None:
    """High-confidence points that are not valid count toward the grade."""
    confidence = confidence_with_losses(100, {})
    point_valid = np.ones_like(confidence, dtype=bool)
    point_valid[:31, :6] = False

    verdict = build_verdict(qc_input(confidence, point_valid=point_valid))

    assert verdict["metrics"]["grade"] == "Poor"
    assert verdict["pass"] is False


def test_threshold_changes_the_grade() -> None:
    """The checks use the threshold given; the per-threshold metrics do not change."""
    confidence = np.full((100, KEYPOINTS), 0.75, dtype=np.float32)

    strict = build_verdict(qc_input(confidence))
    lenient = build_verdict(qc_input(confidence), threshold=0.7)

    assert strict["metrics"]["grade"] == "Poor"
    assert lenient["metrics"]["grade"] == "Good"
    assert lenient["metrics"]["threshold"] == 0.7
    assert strict["metrics"]["thresholds"] == lenient["metrics"]["thresholds"]


@pytest.mark.parametrize(
    ("count", "passed"), [(4, True), (3, False), (0, False)], ids=["four", "three", "none"]
)
def test_corners_present_boundary(count: int, passed: bool) -> None:
    """``corners_present`` passes with 4 corners and fails with fewer."""
    verdict = build_verdict(
        qc_input(confidence_with_losses(10, {}), corner_count=count), corners=True
    )

    assert _check(verdict, "corners_present") == {
        "name": "corners_present",
        "passed": passed,
        "value": count,
        "threshold": 4,
    }
    assert verdict["pass"] is passed


def test_corners_check_is_opt_in() -> None:
    """Without ``corners``, there is no corners check, even when the file has none."""
    verdict = build_verdict(qc_input(confidence_with_losses(10, {}), corner_count=0))

    assert [check["name"] for check in verdict["checks"]] == [
        "frames_major_loss",
        "unreliable_keypoints",
    ]
    assert verdict["pass"] is True


@pytest.mark.parametrize(
    "confidence",
    [None, np.zeros((0, KEYPOINTS), dtype=np.float32)],
    ids=["no-confidence", "no-frames"],
)
def test_no_data_is_never_good(confidence: np.ndarray | None) -> None:
    """No frames or no confidence fails both keypoint checks with a null value."""
    verdict = build_verdict(qc_input(confidence))

    assert verdict["pass"] is False
    assert [(check["passed"], check["value"]) for check in verdict["checks"]] == [
        (False, None),
        (False, None),
    ]
    assert verdict["metrics"]["grade"] == "Poor"
    assert "thresholds" not in verdict["metrics"]


def test_unknown_fps_bins_by_frames() -> None:
    """With no frame rate, bins are 600 frames, ``fps`` and ``bin_seconds`` are null."""
    verdict = build_verdict(qc_input(confidence_with_losses(1300, {}), fps=None))

    metrics = verdict["metrics"]
    assert metrics["fps"] is None
    assert metrics["bin_seconds"] is None
    assert metrics["bin_frames"] == 600
    assert len(metrics["keypoint_confidence_bins"][0]) == 3


def test_fps_sets_bin_size() -> None:
    """A known frame rate makes each bin 20 seconds of frames."""
    verdict = build_verdict(qc_input(confidence_with_losses(100, {}), fps=2.5))

    metrics = verdict["metrics"]
    assert (metrics["fps"], metrics["bin_seconds"], metrics["bin_frames"]) == (2.5, 20.0, 50)
    assert len(metrics["thresholds"]["0.80"]["mean_lost_keypoints_bins"]) == 2


def test_metrics_shape_and_strict_json() -> None:
    """The verdict is strict JSON and carries every threshold's loss metrics."""
    confidence = confidence_with_losses(50, {0: 5})
    confidence[:, 1] = np.nan

    verdict = build_verdict(qc_input(confidence))

    json.dumps(verdict, allow_nan=False)
    metrics = verdict["metrics"]
    assert metrics["frame_count"] == 50
    assert len(metrics["keypoints"]) == KEYPOINTS
    assert list(metrics["thresholds"]) == [threshold_key(t) for t in THRESHOLDS]
    assert len(metrics["thresholds"]["0.50"]["lost_keypoints_histogram"]) == KEYPOINTS + 1
    assert "input_error" not in verdict
