"""Build a single-pose QC verdict in the shape of jabs-hub ADR-0010 Appendix A.

The keypoint checks are pose-qc-dashboard's ``quality()`` grade
(``qc_dashboard_template.html`` at ``02278cbc``): a file is Poor when more than
30% of its frames have 6 or more keypoints lost, or 6 or more keypoints are
each lost in more than 10% of frames. Only Poor fails a check. Unlike the
dashboard, a file with no frames, no confidence or no identity (pose found no
mouse) is never Good: both keypoint checks fail with a null value.
"""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt

from jabs.io.internal.pose_file.qc.checks import make_check
from jabs.io.internal.pose_file.qc.corners import CornerLimits, corner_checks
from jabs.io.internal.pose_file.qc.fecal_boli import FecalBoliLimits, fecal_boli_checks
from jabs.io.internal.pose_file.qc.inputs import QCInput, load_qc_input
from jabs.io.internal.pose_file.qc.label_candidates import LabelCandidateLimits, label_candidates
from jabs.io.internal.pose_file.qc.metrics import (
    THRESHOLDS,
    bin_starts,
    confidence_metrics,
    loss_metrics,
    lost_mask,
    threshold_key,
)

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.80
BIN_SECONDS = 20.0
# Frames per second assumed for binning when the file does not record its
# frame rate: the dashboard's default.
FALLBACK_FPS = 30.0

# A frame with at least this many keypoints lost is a major-loss frame.
MAJOR_LOSS_KEYPOINTS = 6
# A keypoint lost in more than this share of frames is unreliable.
UNRELIABLE_LOSS_FRACTION = 0.10

POOR_MAJOR_LOSS = 0.30
POOR_UNRELIABLE_KEYPOINTS = 6
OKAY_MAJOR_LOSS = 0.02
OKAY_UNRELIABLE_KEYPOINTS = 1

FRAMES_MAJOR_LOSS = "frames_major_loss"
UNRELIABLE_KEYPOINTS = "unreliable_keypoints"


def _loss_summary(lost: npt.NDArray[np.bool_]) -> tuple[float, int]:
    """Return the share of major-loss frames and the number of unreliable keypoints."""
    major = float((lost.sum(axis=1) >= MAJOR_LOSS_KEYPOINTS).mean())
    unreliable = int((lost.mean(axis=0) > UNRELIABLE_LOSS_FRACTION).sum())
    return major, unreliable


def _grade(major: float, unreliable: int) -> str:
    """Grade a file as the dashboard does: ``Poor``, ``Okay`` or ``Good``."""
    if major > POOR_MAJOR_LOSS or unreliable >= POOR_UNRELIABLE_KEYPOINTS:
        return "Poor"
    if major > OKAY_MAJOR_LOSS or unreliable >= OKAY_UNRELIABLE_KEYPOINTS:
        return "Okay"
    return "Good"


def _frames_per_bin(fps: float | None) -> int:
    """Return the number of frames in one time bin."""
    return max(1, round((fps or FALLBACK_FPS) * BIN_SECONDS))


def build_verdict(
    qc_input: QCInput,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    corners: CornerLimits | None = None,
    fecal_boli: FecalBoliLimits | None = None,
    candidates: LabelCandidateLimits | None = None,
) -> dict[str, object]:
    """Grade one pose file's keypoints and, optionally, its corners and fecal boli.

    Args:
        qc_input: The file's QC input.
        threshold: The confidence threshold the checks and grade use.
        corners: When given, add the corner checks with these settings.
        fecal_boli: When given, add the fecal-boli checks with these settings.
        candidates: When given, add ``label_candidates`` to the metrics, chosen
            with these settings. ``qc_input`` must then hold the points.

    Returns:
        The verdict: ``pass``, ``checks`` and ``metrics``. ``pass`` is true
        only when every check passed. ``metrics`` always holds ``grade``,
        ``threshold``, ``fps``, ``frame_count``, ``keypoints``, ``bin_seconds``
        (null when the frame rate is unknown) and ``bin_frames``; when the file
        has frames and confidence it also holds the confidence metrics, and
        ``thresholds``, the loss metrics at each of 0.50, 0.55, ..., 0.95.
        With ``corners`` it also holds ``corners``, and with ``fecal_boli``
        ``fecal_boli``: those checks' metrics. With ``candidates`` it also
        holds ``label_candidates``, a list that is empty when no frame
        qualifies; it adds no check.
    """
    frames_per_bin = _frames_per_bin(qc_input.fps)
    metrics: dict[str, object] = {
        "grade": "Poor",
        "threshold": threshold,
        "fps": qc_input.fps,
        "frame_count": qc_input.frame_count,
        "keypoints": list(qc_input.keypoints),
        "bin_seconds": BIN_SECONDS if qc_input.fps is not None else None,
        "bin_frames": frames_per_bin,
    }
    confidence = qc_input.confidence
    if confidence is None or qc_input.frame_count == 0:
        major, unreliable = None, None
        checks = [
            make_check(FRAMES_MAJOR_LOSS, False, None, POOR_MAJOR_LOSS),
            make_check(UNRELIABLE_KEYPOINTS, False, None, POOR_UNRELIABLE_KEYPOINTS),
        ]
    else:
        starts = bin_starts(qc_input.frame_count, frames_per_bin)
        major, unreliable = _loss_summary(lost_mask(confidence, qc_input.point_valid, threshold))
        metrics["grade"] = _grade(major, unreliable)
        metrics.update(confidence_metrics(confidence, starts))
        metrics["thresholds"] = {
            threshold_key(level): loss_metrics(
                lost_mask(confidence, qc_input.point_valid, level), starts
            )
            for level in THRESHOLDS
        }
        checks = [
            make_check(FRAMES_MAJOR_LOSS, major <= POOR_MAJOR_LOSS, major, POOR_MAJOR_LOSS),
            make_check(
                UNRELIABLE_KEYPOINTS,
                unreliable < POOR_UNRELIABLE_KEYPOINTS,
                unreliable,
                POOR_UNRELIABLE_KEYPOINTS,
            ),
        ]
    if corners is not None:
        corner_results, metrics["corners"] = corner_checks(qc_input, corners)
        checks.extend(corner_results)
    if fecal_boli is not None:
        boli_checks, metrics["fecal_boli"] = fecal_boli_checks(qc_input, fecal_boli)
        checks.extend(boli_checks)
    if candidates is not None:
        metrics["label_candidates"] = label_candidates(
            qc_input,
            threshold=threshold,
            fps=qc_input.fps or FALLBACK_FPS,
            limits=candidates,
        )
    logger.info(
        "QC grade %s (major loss %s, unreliable keypoints %s)",
        metrics["grade"],
        major,
        unreliable,
    )
    return {
        "pass": all(check["passed"] for check in checks),
        "checks": checks,
        "metrics": metrics,
    }


def qc_pose_file(
    path: str | Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    corners: CornerLimits | None = None,
    fecal_boli: FecalBoliLimits | None = None,
    candidates: LabelCandidateLimits | None = None,
) -> dict[str, object]:
    """Read a single-identity pose file and build its QC verdict.

    Args:
        path: The pose file.
        threshold: The confidence threshold the checks and grade use.
        corners: When given, add the corner checks with these settings.
        fecal_boli: When given, add the fecal-boli checks with these settings.
        candidates: When given, also read the points and add the label
            candidates, chosen with these settings.

    Returns:
        The verdict, as :func:`build_verdict` returns it.

    Raises:
        PoseQCError: If the file holds more than one identity.
        PoseFileError: If the file is not a readable ``jabs.pose-file``.
        OSError: If the file cannot be opened.
        NotImplementedError: If a component's encoding cannot be decoded.
    """
    return build_verdict(
        load_qc_input(path, with_points=candidates is not None),
        threshold=threshold,
        corners=corners,
        fecal_boli=fecal_boli,
        candidates=candidates,
    )
