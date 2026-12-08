"""The QC metrics match pose-qc-dashboard's, with point_valid and null-for-no-data added."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jabs.io.internal.pose_file.qc.metrics import (
    THRESHOLDS,
    bin_starts,
    confidence_metrics,
    loss_metrics,
    lost_mask,
    threshold_key,
)


def _dashboard(confidence: npt.NDArray[np.float32], frames_per_bin: int) -> dict[str, Any]:
    """pose-qc-dashboard's per-file metrics at ``02278cbc`` (``metrics.py``), loop for loop."""

    def nanmean(
        values: npt.NDArray[np.float32], axis: int | None = None
    ) -> npt.NDArray[np.float64]:
        with np.errstate(invalid="ignore"):
            out = np.nanmean(values, axis=axis)
        return np.where(np.isfinite(out), out, 0.0)

    n_frames, n_kps = confidence.shape
    temporal = [
        [
            round(float(nanmean(confidence[start : start + frames_per_bin, kp])), 2)
            for start in range(0, n_frames, frames_per_bin)
        ]
        for kp in range(n_kps)
    ]
    thresholds = {}
    for threshold in THRESHOLDS:
        lost = (~np.isfinite(confidence)) | (confidence < threshold)
        counts = lost.sum(axis=1)
        thresholds[threshold_key(threshold)] = {
            "klf": np.round(lost.mean(axis=0), 4).tolist(),
            "dh": np.round(np.bincount(counts, minlength=n_kps + 1) / n_frames, 4).tolist(),
            "tp": [
                round(float(counts[start : start + frames_per_bin].mean()), 2)
                for start in range(0, n_frames, frames_per_bin)
            ],
        }
    return {
        "mean_conf": round(float(nanmean(confidence)), 4),
        "kp_mean": np.round(nanmean(confidence, axis=0), 4).tolist(),
        "kp_median": np.round(np.nanmedian(confidence, axis=0), 4).tolist(),
        "kp_temporal": temporal,
        "thr": thresholds,
    }


def test_thresholds() -> None:
    """The thresholds are the dashboard slider's 0.50 to 0.95 in steps of 0.05."""
    assert [threshold_key(t) for t in THRESHOLDS] == [
        "0.50", "0.55", "0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95"
    ]  # fmt: skip


def test_matches_dashboard() -> None:
    """On data with NaNs and a short last bin, every metric matches the dashboard's."""
    rng = np.random.default_rng(3)
    confidence = rng.uniform(0, 1, (1234, 12)).astype(np.float32)
    confidence[rng.uniform(size=confidence.shape) < 0.05] = np.nan
    frames_per_bin = 100
    starts = bin_starts(len(confidence), frames_per_bin)
    expected = _dashboard(confidence, frames_per_bin)

    summary = confidence_metrics(confidence, starts)

    assert summary["mean_confidence"] == pytest.approx(expected["mean_conf"], abs=1e-4)
    assert summary["keypoint_mean_confidence"] == pytest.approx(expected["kp_mean"], abs=1e-4)
    assert summary["keypoint_median_confidence"] == pytest.approx(expected["kp_median"], abs=1e-4)
    assert np.allclose(summary["keypoint_confidence_bins"], expected["kp_temporal"], atol=0.01)
    for threshold in THRESHOLDS:
        loss = loss_metrics(lost_mask(confidence, None, threshold), starts)
        dashboard = expected["thr"][threshold_key(threshold)]
        assert loss["keypoint_loss_fraction"] == dashboard["klf"]
        assert loss["lost_keypoints_histogram"] == dashboard["dh"]
        assert loss["mean_lost_keypoints_bins"] == dashboard["tp"]


def test_point_valid_false_is_lost() -> None:
    """A high-confidence point that is not valid is lost; a valid one is not."""
    confidence = np.full((2, 3), 0.95, dtype=np.float32)
    point_valid = np.array([[True, False, True], [True, True, True]])

    lost = lost_mask(confidence, point_valid, 0.8)

    np.testing.assert_array_equal(lost, ~point_valid)


def test_lost_mask_threshold_is_exclusive() -> None:
    """Confidence equal to the threshold is kept; below it, or non-finite, is lost."""
    confidence = np.array([[0.8, 0.79, np.nan, np.inf]], dtype=np.float64)

    np.testing.assert_array_equal(lost_mask(confidence, None, 0.8), [[False, True, True, True]])


def test_all_nan_keypoint_is_null() -> None:
    """A keypoint with no finite confidence has null statistics, not 0."""
    confidence = np.full((4, 2), 0.5, dtype=np.float32)
    confidence[:, 1] = np.nan

    summary = confidence_metrics(confidence, bin_starts(4, 2))

    assert summary["keypoint_mean_confidence"] == [0.5, None]
    assert summary["keypoint_median_confidence"] == [0.5, None]
    assert summary["keypoint_confidence_bins"] == [[0.5, 0.5], [None, None]]


def test_infinite_confidence_is_skipped() -> None:
    """Infinite confidence is left out of the statistics, as NaN is."""
    confidence = np.array([[0.5], [np.inf], [0.7], [-np.inf]], dtype=np.float32)

    summary = confidence_metrics(confidence, bin_starts(4, 4))

    assert summary["keypoint_mean_confidence"] == [0.6]
    assert summary["keypoint_median_confidence"] == [0.6]
    assert summary["mean_confidence"] == 0.6
    assert summary["keypoint_confidence_bins"] == [[0.6]]
