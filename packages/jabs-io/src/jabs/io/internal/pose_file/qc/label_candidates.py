"""Pick frames worth labeling from a single-pose file, each with the pose's prediction.

The JABS Hub fills a labeling project for pose-model improvement from these
(jabs-hub ADR-0038). A good candidate shows a visible mouse that pose got
partly wrong, so the selection works like this:

- A frame's score is the mean confidence of its kept keypoints times
  ``4 * loss * kept / keypoints**2``, where ``loss`` sums how badly each lost
  keypoint is lost: ``1 - confidence / threshold``, so a keypoint just under the
  threshold (pose unsure, but often right) counts for little, and 1 for one
  that is invalid or has no finite confidence. The score is zero when nothing or
  everything is lost, so an empty frame (every keypoint lost, e.g. before the
  mouse is placed) is never a candidate. It is highest when about half the
  keypoints are clearly lost and the rest are confident.
- Frames in the first ``skip_seconds`` are never candidates, so the minutes
  when the mouse is being placed and settles in can be left out.
- Frames with a nonzero score form events. Runs of them separated by no more
  than ``event_gap_seconds`` belong to one event, so a sustained dropout, or a
  keypoint flickering on and off on a stationary mouse, is one event. Merging
  stops once an event would span more than ``max_event_seconds``, so near-constant
  flicker in a poor file still yields candidates across the video; a single
  unbroken run is never split. Each event is represented by its best-scoring
  frame.
- Events are chosen greedily, best first. Once a frame is chosen, events within
  ``min_separation_seconds`` of it are dropped, and events losing similar
  keypoints score lower (by up to :data:`REPEAT_PENALTY`, scaled by the Jaccard
  similarity of their lost keypoints). The list is spread out in time and varies
  in what was lost. The selection order is the ranking.
"""

import dataclasses
import logging
import math

import numpy as np
import numpy.typing as npt

from jabs.core.utils import contiguous_true_runs
from jabs.io.internal.pose_file.qc.inputs import QCInput
from jabs.io.internal.pose_file.qc.metrics import lost_mask
from jabs.io.internal.pose_file.skeletons import JABS_MOUSE12

logger = logging.getLogger(__name__)

DEFAULT_MAX_CANDIDATES = 50
DEFAULT_EVENT_GAP_SECONDS = 1.0
DEFAULT_MAX_EVENT_SECONDS = 10.0
DEFAULT_MIN_SEPARATION_SECONDS = 10.0
DEFAULT_SKIP_SECONDS = 0.0

# How much a candidate's score drops when its lost keypoints match an already
# chosen candidate's exactly; less for a partial match.
REPEAT_PENALTY = 0.5

# Decimal places kept in the predictions.
POINT_DIGITS = 2
CONFIDENCE_DIGITS = 4


@dataclasses.dataclass(frozen=True)
class LabelCandidateLimits:
    """The settings of the label-candidate selection.

    Attributes:
        max_candidates: The most candidates to return.
        event_gap_seconds: Candidate frames this close together belong to one event.
        max_event_seconds: Merging nearby runs stops once an event would span
            more than this; a single unbroken run may be longer.
        min_separation_seconds: No two candidates are closer together than this.
        skip_seconds: No candidate comes from the first this many seconds of
            the video, e.g. while the mouse is placed in the arena.
    """

    max_candidates: int = DEFAULT_MAX_CANDIDATES
    event_gap_seconds: float = DEFAULT_EVENT_GAP_SECONDS
    max_event_seconds: float = DEFAULT_MAX_EVENT_SECONDS
    min_separation_seconds: float = DEFAULT_MIN_SEPARATION_SECONDS
    skip_seconds: float = DEFAULT_SKIP_SECONDS

    def __post_init__(self) -> None:
        """Reject settings that cannot select anything sensible.

        Raises:
            ValueError: If ``max_candidates`` is not a positive integer, or a
                number of seconds is negative or not finite.
        """
        if isinstance(self.max_candidates, bool) or not isinstance(self.max_candidates, int):
            raise ValueError(f"max_candidates must be an integer, not {self.max_candidates!r}")
        if self.max_candidates <= 0:
            raise ValueError(f"max_candidates must be positive, not {self.max_candidates}")
        for name in (
            "event_gap_seconds",
            "max_event_seconds",
            "min_separation_seconds",
            "skip_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative, finite number, not {value!r}")


def _to_frames(seconds: float, fps: float, frame_count: int) -> int:
    """Convert seconds to a whole number of frames, at most ``frame_count``."""
    # Capping first keeps a huge setting from overflowing to infinity.
    return round(min(seconds * fps, frame_count))


def frame_scores(
    confidence: npt.NDArray[np.float32],
    point_valid: npt.NDArray[np.bool_] | None,
    threshold: float,
) -> npt.NDArray[np.float64]:
    """Score each frame as a labeling candidate.

    Args:
        confidence: Keypoint confidence, shape ``(frame, keypoint)``.
        point_valid: Keypoint validity of the same shape, or None.
        threshold: A keypoint below this confidence is lost.

    Returns:
        One score per frame in ``[0, 1]``: the mean confidence of the kept
        keypoints times ``4 * loss * kept / keypoints**2``. ``loss`` sums
        ``1 - confidence / threshold`` over the lost keypoints, counting 1 for one
        that is invalid or has no finite confidence. Zero when no keypoint or
        every keypoint is lost.
    """
    lost = lost_mask(confidence, point_valid, threshold)
    certain = ~np.isfinite(confidence)
    if point_valid is not None:
        certain |= ~point_valid
    with np.errstate(invalid="ignore"):
        shortfall = np.clip(1.0 - confidence.astype(np.float64) / threshold, 0.0, 1.0)
    loss = np.where(lost, np.where(certain, 1.0, shortfall), 0.0).sum(axis=1)
    keypoints = lost.shape[1]
    kept_count = keypoints - lost.sum(axis=1)
    # A kept keypoint's confidence is finite: a non-finite one is lost.
    kept_sum = np.where(lost, 0.0, confidence).sum(axis=1, dtype=np.float64)
    kept_mean = kept_sum / np.maximum(kept_count, 1)
    return kept_mean * 4.0 * loss * kept_count / keypoints**2


def events(candidate: npt.NDArray[np.bool_], max_gap: int, max_span: int) -> list[tuple[int, int]]:
    """Group candidate frames into events.

    Args:
        candidate: Per-frame mask of frames that could be candidates.
        max_gap: Runs separated by at most this many non-candidate frames are
            one event.
        max_span: A run is not merged into an event if the event would then
            span more than this many frames. A single run is never split.

    Returns:
        Each event's first and last frame, inclusive, in order.
    """
    merged: list[tuple[int, int]] = []
    for start, end in contiguous_true_runs(candidate):
        if merged and start - merged[-1][1] - 1 <= max_gap and end - merged[-1][0] + 1 <= max_span:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def select(
    frames: npt.NDArray[np.int64],
    scores: npt.NDArray[np.float64],
    lost_sets: npt.NDArray[np.bool_],
    *,
    limit: int,
    min_separation: int,
) -> list[int]:
    """Choose the best events, spread out in time and in which keypoints they lose.

    Args:
        frames: Each event's representative frame, in increasing order.
        scores: Each event's score.
        lost_sets: Each event's lost keypoints, shape ``(event, keypoint)``.
        limit: The most events to choose.
        min_separation: No chosen frame is closer than this to another.

    Returns:
        Indexes into ``frames``, best first. Ties go to the earlier frame.
    """
    available = np.ones(len(frames), dtype=bool)
    similarity = np.zeros(len(frames), dtype=np.float64)
    lost_counts = lost_sets.sum(axis=1)
    chosen: list[int] = []
    while len(chosen) < limit and available.any():
        adjusted = np.where(available, scores * (1.0 - REPEAT_PENALTY * similarity), -np.inf)
        best = int(np.argmax(adjusted))
        chosen.append(best)
        available[best] = False
        available &= np.abs(frames - frames[best]) >= min_separation
        shared = (lost_sets & lost_sets[best]).sum(axis=1)
        union = lost_counts + lost_counts[best] - shared
        similarity = np.maximum(similarity, shared / np.maximum(union, 1))
    return chosen


def prediction(
    points: npt.NDArray[np.float32],
    point_valid: npt.NDArray[np.bool_] | None,
    confidence: npt.NDArray[np.float32],
    skeleton: str,
) -> dict[str, object]:
    """Format one frame's pose in the Hub's ``KeypointsPayload`` shape.

    Args:
        points: The frame's keypoints as ``(x, y)`` pixels, shape ``(keypoint, 2)``.
        point_valid: The frame's keypoint validity, shape ``(keypoint,)``, or None.
        confidence: The frame's keypoint confidence, shape ``(keypoint,)``.
        skeleton: The skeleton id.

    Returns:
        ``skeleton``, ``points``, ``point_valid`` and ``confidence``. Every point
        is a finite pair: an invalid or non-finite point is ``[0, 0]`` and not
        valid. A negative or non-finite confidence is 0, since the Hub refuses
        both.
    """
    xy = points.astype(np.float64)
    valid = np.isfinite(xy).all(axis=1)
    if point_valid is not None:
        valid &= point_valid
    xy = np.where(valid[:, None], xy, 0.0)
    scores = confidence.astype(np.float64)
    scores = np.where(np.isfinite(scores), np.maximum(scores, 0.0), 0.0)
    return {
        "skeleton": skeleton,
        "points": [[round(float(x), POINT_DIGITS), round(float(y), POINT_DIGITS)] for x, y in xy],
        "point_valid": [bool(v) for v in valid],
        "confidence": [round(float(c), CONFIDENCE_DIGITS) for c in scores],
    }


def label_candidates(
    qc_input: QCInput,
    *,
    threshold: float,
    fps: float,
    limits: LabelCandidateLimits,
) -> list[dict[str, object]]:
    """Pick the frames most worth labeling, each with identity 0's prediction.

    Args:
        qc_input: The file's QC input, read with ``with_points=True``.
        threshold: A keypoint below this confidence is lost.
        fps: The frame rate used to turn seconds into frames.
        limits: The selection settings.

    Returns:
        Up to ``limits.max_candidates`` candidates, best first, each with
        ``frame`` (0-based), ``lost`` (the names of the keypoints lost at
        ``threshold``) and ``predictions`` (identity ``"0"``'s ``skeleton``,
        ``points`` as ``(x, y)`` pixels, ``point_valid`` and ``confidence``).
        A keypoint whose point is not finite counts as invalid, so it is lost.
        No candidate is from the first ``limits.skip_seconds``. Empty when no
        frame qualifies, and when the file has no confidence, no points, or a
        confidence or points skeleton other than ``jabs.mouse12``.
    """
    confidence, points = qc_input.confidence, qc_input.points
    frame_count = qc_input.frame_count
    if confidence is None or frame_count == 0:
        return []
    if (
        points is None
        or qc_input.skeleton != JABS_MOUSE12
        or qc_input.points_skeleton != JABS_MOUSE12
    ):
        logger.warning(
            "No label candidates: they need jabs.pose.points and confidence on the %s "
            "skeleton (points %s, confidence skeleton %s, points skeleton %s)",
            JABS_MOUSE12,
            "present" if points is not None else "absent",
            qc_input.skeleton,
            qc_input.points_skeleton,
        )
        return []
    # A point that is not finite cannot be labeled, so it is invalid, and lost.
    point_valid = np.isfinite(points).all(axis=2)
    if qc_input.point_valid is not None:
        point_valid &= qc_input.point_valid
    lost = lost_mask(confidence, point_valid, threshold)
    scores = frame_scores(confidence, point_valid, threshold)
    scores[: _to_frames(limits.skip_seconds, fps, frame_count)] = 0.0
    spans = events(
        scores > 0,
        max_gap=_to_frames(limits.event_gap_seconds, fps, frame_count),
        max_span=_to_frames(limits.max_event_seconds, fps, frame_count),
    )
    if not spans:
        logger.info("No label candidates: no frame has a partly lost pose")
        return []
    frames = np.array(
        [start + int(np.argmax(scores[start : end + 1])) for start, end in spans], dtype=np.int64
    )
    chosen = select(
        frames,
        scores[frames],
        lost[frames],
        limit=limits.max_candidates,
        min_separation=_to_frames(limits.min_separation_seconds, fps, frame_count),
    )
    logger.info("Chose %d label candidates from %d events", len(chosen), len(spans))
    candidates = []
    for index in chosen:
        frame = int(frames[index])
        candidates.append(
            {
                "frame": frame,
                "lost": [
                    name
                    for name, is_lost in zip(qc_input.keypoints, lost[frame], strict=True)
                    if is_lost
                ],
                "predictions": {
                    "0": prediction(
                        points[frame], point_valid[frame], confidence[frame], JABS_MOUSE12
                    )
                },
            }
        )
    return candidates
