"""Per-file keypoint confidence and loss metrics for single-pose QC.

A port of the per-file part of pose-qc-dashboard's ``qc_dashboard_gen/metrics.py``
(KumarLabJax/pose-qc-dashboard at ``02278cbc``), with two differences: a
keypoint is also lost where ``jabs.pose.point_valid`` is false, and a statistic
with no finite input is None (JSON null) rather than 0.
"""

import logging
import warnings
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

# The dashboard's threshold slider: 0.50, 0.55, ..., 0.95.
THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * step, 2) for step in range(10))


def threshold_key(threshold: float) -> str:
    """Format a confidence threshold as a metrics key, e.g. ``"0.80"``."""
    return f"{threshold:.2f}"


def lost_mask(
    confidence: npt.NDArray[np.float32],
    point_valid: npt.NDArray[np.bool_] | None,
    threshold: float,
) -> npt.NDArray[np.bool_]:
    """Mark the keypoints lost in each frame.

    Args:
        confidence: Keypoint confidence, shape ``(frame, keypoint)``.
        point_valid: Keypoint validity of the same shape, or None.
        threshold: A keypoint whose confidence is below this is lost.

    Returns:
        A ``(frame, keypoint)`` mask: true where the confidence is below the
        threshold or not finite, or the point is not valid.
    """
    lost = ~np.isfinite(confidence) | (confidence < threshold)
    if point_valid is not None:
        lost |= ~point_valid
    return lost


def bin_starts(frame_count: int, frames_per_bin: int) -> npt.NDArray[np.intp]:
    """Return the first frame of each time bin; the last bin may be short."""
    return np.arange(0, frame_count, frames_per_bin)


def _rounded(values: npt.ArrayLike, digits: int) -> list[float | None]:
    """Round values for JSON, mapping a non-finite value to None."""
    array = np.asarray(values, dtype=np.float64).ravel()
    return [round(float(v), digits) if np.isfinite(v) else None for v in array]


def _quiet(
    statistic: Callable[..., npt.NDArray[np.float64]],
    values: npt.NDArray[np.floating],
    axis: int | None = None,
) -> npt.NDArray[np.float64]:
    """Apply a NaN-skipping statistic, leaving NaN without a warning where nothing is finite."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(statistic(values, axis=axis), dtype=np.float64)


def _binned_nanmean(
    values: npt.NDArray[np.floating], starts: npt.NDArray[np.intp]
) -> npt.NDArray[np.float64]:
    """Mean of the finite values in each time bin, along axis 0; NaN for a bin with none."""
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0.0).astype(np.float64), starts, axis=0)
    counts = np.add.reduceat(finite.astype(np.int64), starts, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def confidence_metrics(
    confidence: npt.NDArray[np.float32], starts: npt.NDArray[np.intp]
) -> dict[str, object]:
    """Summarize keypoint confidence, overall, per keypoint and per time bin.

    Args:
        confidence: Keypoint confidence, shape ``(frame, keypoint)``, with at
            least one frame.
        starts: The first frame of each time bin, from :func:`bin_starts`.

    Returns:
        ``mean_confidence``, ``keypoint_mean_confidence`` and
        ``keypoint_median_confidence`` (one per keypoint), and
        ``keypoint_confidence_bins`` (keypoint by time bin), each a mean over
        finite values only.
    """
    # nanmean and nanmedian skip NaN but not infinity.
    confidence = np.where(np.isfinite(confidence), confidence, np.nan)
    return {
        "mean_confidence": _rounded(_quiet(np.nanmean, confidence), 4)[0],
        "keypoint_mean_confidence": _rounded(_quiet(np.nanmean, confidence, axis=0), 4),
        "keypoint_median_confidence": _rounded(_quiet(np.nanmedian, confidence, axis=0), 4),
        "keypoint_confidence_bins": [
            _rounded(row, 2) for row in _binned_nanmean(confidence, starts).T
        ],
    }


def loss_metrics(lost: npt.NDArray[np.bool_], starts: npt.NDArray[np.intp]) -> dict[str, object]:
    """Summarize keypoint loss at one threshold.

    Args:
        lost: The ``(frame, keypoint)`` mask from :func:`lost_mask`, with at
            least one frame.
        starts: The first frame of each time bin, from :func:`bin_starts`.

    Returns:
        ``keypoint_loss_fraction`` (per keypoint, the share of frames it is
        lost in), ``lost_keypoints_histogram`` (entry *n* is the share of
        frames with exactly *n* keypoints lost) and ``mean_lost_keypoints_bins``
        (per time bin, the mean number of keypoints lost per frame).
    """
    frame_count, keypoint_count = lost.shape
    lost_counts = lost.sum(axis=1)
    histogram = np.bincount(lost_counts, minlength=keypoint_count + 1) / frame_count
    return {
        "keypoint_loss_fraction": _rounded(lost.mean(axis=0), 4),
        "lost_keypoints_histogram": _rounded(histogram, 4),
        "mean_lost_keypoints_bins": _rounded(_binned_nanmean(lost_counts, starts), 2),
    }
