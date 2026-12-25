"""Postprocessed evaluation of a cross-validation fold.

Cross-validation normally scores a fold using only the labeled frames of the
held-out group, in the order they happen to be stacked in the feature matrix.
That is fine for raw per-frame metrics, but it cannot be used to evaluate the
prediction postprocessing pipeline: stitching, duration filtering, and gap
interpolation all reason about *contiguous* frames, and the labeled rows are a
sparse, gap-collapsed subset of the video (two labeled bouts thousands of
frames apart end up as adjacent rows).

So this module re-predicts the held-out group's full tracks the way the
classify path does, applies the pipeline to those full-length prediction
vectors, and only then restricts to the labeled frames where ground truth
exists. That makes the reported numbers reflect what postprocessing actually
does at inference time, including the runs of frames with no prediction that
:class:`~jabs.behavior.postprocessing.stages.GapInterpolationStage` fills.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from jabs.feature_extraction import IdentityFeatures
from jabs.project.parallel_workers import collect_postprocessing_video_features
from jabs.project.track_labels import TrackLabels

from .inference import predict_identity

_default_identity_features = IdentityFeatures
_default_predict_identity = predict_identity

if TYPE_CHECKING:
    from jabs.behavior.postprocessing import PostprocessingPipeline
    from jabs.pose_estimation import PoseEstimation
    from jabs.project import Project
    from jabs.project.video_labels import VideoLabels

    from .protocols import ClassifierProtocol

logger = logging.getLogger(__name__)


def enabled_stage_configs(config: list[dict]) -> list[dict]:
    """Return the stage configurations that are enabled.

    Mirrors the filter :class:`~jabs.behavior.postprocessing.PostprocessingPipeline`
    applies when it builds its stages, so callers can tell whether a pipeline
    would do anything at all before paying for a full-sequence evaluation.

    Args:
        config: Ordered list of stage configuration dicts.

    Returns:
        The subset of ``config`` whose stages are enabled, in order.
    """
    return [stage for stage in config if stage.get("enabled", True)]


@dataclass(frozen=True)
class FoldPostprocessingEvaluation:
    """Ground truth and predictions for one fold, restricted to labeled frames.

    All three arrays are the same length and aligned element-wise: they are the
    concatenation, over every ``(video, identity)`` in the held-out group, of
    that identity's labeled frames.

    Attributes:
        truth: Ground-truth labels.
        raw: Predictions before postprocessing.
        postprocessed: Predictions after the postprocessing pipeline.
    """

    truth: npt.NDArray[np.int8]
    raw: npt.NDArray[np.int8]
    postprocessed: npt.NDArray[np.int8]


def _identity_labels(
    labels_obj: VideoLabels,
    identity: int,
    behavior: str,
    pose_est: PoseEstimation,
) -> npt.NDArray[np.int8]:
    """Extract one identity's ground-truth label vector for a behavior.

    Frames where the identity does not exist are forced to
    ``TrackLabels.Label.NONE`` by
    :meth:`~jabs.project.track_labels.TrackLabels.labels_masked_to_identity`,
    the same call
    :func:`~jabs.project.parallel_workers.collect_binary_labeled_features`
    makes, so the frames scored here are exactly the fold's test rows and the
    two cannot drift apart.

    Args:
        labels_obj: The video's already-loaded annotations.
        identity: Identity to extract labels for.
        behavior: Behavior being evaluated.
        pose_est: Pose estimation for the video, used for the identity mask.

    Returns:
        A new per-frame label vector. ``labels_obj`` is left untouched - masking
        the array :meth:`~jabs.project.track_labels.TrackLabels.get_labels`
        returns would edit the stored labels in place, since it hands out the
        underlying array by reference.
    """
    return labels_obj.get_track_labels(str(identity), behavior).labels_masked_to_identity(
        pose_est.identity_mask(identity)
    )


def evaluate_group_with_postprocessing(
    classifier: ClassifierProtocol,
    project: Project,
    behavior: str,
    members: list[tuple[str, int]],
    pipeline: PostprocessingPipeline,
    behavior_settings: dict,
    window_size: int,
    status_callback: Callable[[str], None] | None = None,
    terminate_callback: Callable[[], None] | None = None,
) -> FoldPostprocessingEvaluation | None:
    """Re-predict a held-out group's full tracks and apply the postprocessing pipeline.

    Members are processed grouped by video so each pose file is opened once, and
    one identity's features are released before the next is loaded - a full-video
    feature matrix for a long video is large enough that holding a whole group's
    worth at once is not viable.

    Args:
        classifier: Classifier trained on this fold's training split.
        project: Project providing videos, poses, annotations, and features.
        behavior: Behavior being evaluated.
        members: ``(video, identity)`` pairs making up the held-out group.
        pipeline: Postprocessing pipeline to evaluate.
        behavior_settings: Behavior-scoped settings used for feature extraction.
        window_size: Window size to use for window features.
        status_callback: Optional callback for status updates.
        terminate_callback: Optional callback that raises if the caller has
            requested early termination.

    Returns:
        Ground truth and predictions restricted to labeled frames, or ``None``
        when the group yielded no labeled frames (nothing to score).
    """
    truth_parts: list[npt.NDArray[np.int8]] = []
    raw_parts: list[npt.NDArray[np.int8]] = []
    postprocessed_parts: list[npt.NDArray[np.int8]] = []

    by_video: dict[str, list[int]] = defaultdict(list)
    for video, identity in members:
        by_video[video].append(identity)

    pool = getattr(project, "_process_pool", None)
    can_parallel_prefetch = (
        pool is not None
        and threading.current_thread() is threading.main_thread()
        and len(by_video) > 1
        and IdentityFeatures is _default_identity_features
        and predict_identity is _default_predict_identity
        and hasattr(project, "_annotation_store")
        and hasattr(project.video_manager, "get_cached_pose_path")
        and hasattr(project, "project_paths")
    )

    if can_parallel_prefetch:
        video_items = list(by_video.items())
        chunk_size = min(4, max(2, pool.max_workers))
        for start in range(0, len(video_items), chunk_size):
            chunk = video_items[start : start + chunk_size]
            futures: dict[str, Any] = {}
            chunk_videos: list[str] = []
            for video, identities in chunk:
                if terminate_callback:
                    terminate_callback()
                if not project._annotation_store.has_document(video):
                    logger.warning("No annotations found for %s while evaluating postprocessing", video)
                    continue
                job = {
                    "video": video,
                    "pose_path": project.video_manager.get_cached_pose_path(video),
                    "cache_dir": project.project_paths.cache_dir,
                    "annotations_path": project._annotation_store.ensure_local(video),
                    "feature_dir": project.feature_dir,
                    "behavior": behavior,
                    "identities": list(identities),
                    "behavior_settings": behavior_settings,
                    "window_size": int(window_size),
                    "cache_format": getattr(project.cache_format, "value", project.cache_format),
                }
                futures[video] = pool.submit(collect_postprocessing_video_features, job)
                chunk_videos.append(video)

            for video in chunk_videos:
                if terminate_callback:
                    terminate_callback()
                res = futures.pop(video).result()
                if res.get("missing_annotations"):
                    logger.warning("No annotations found for %s while evaluating postprocessing", video)
                    del res
                    continue
                for identity, labels, labeled, frame_indexes, data in res["items"]:
                    if terminate_callback:
                        terminate_callback()
                    if status_callback:
                        status_callback(f"Postprocessing evaluation: {video} [{identity}]")
                    if data is None or data.shape[0] == 0:
                        del data
                        logger.warning(
                            "No features for %s identity %d while evaluating postprocessing",
                            video,
                            identity,
                        )
                        continue
                    probabilities = classifier.predict_proba(data, frame_indexes)
                    del data
                    predictions, confidence = classifier.derive_predictions(probabilities)
                    postprocessed = pipeline.run(predictions, confidence)
                    truth_parts.append(labels[labeled])
                    raw_parts.append(predictions[labeled])
                    postprocessed_parts.append(postprocessed[labeled])
                del res
    else:
        for video, identities in by_video.items():
            if terminate_callback:
                terminate_callback()
            pose_est = project.load_pose_est(project.video_manager.video_path(video))

            labels_obj = project.video_manager.load_video_labels(video, pose_est)
            if labels_obj is None:
                logger.warning("No annotations found for %s while evaluating postprocessing", video)
                continue

            for identity in identities:
                if terminate_callback:
                    terminate_callback()
                if status_callback:
                    status_callback(f"Postprocessing evaluation: {video} [{identity}]")

                labels = _identity_labels(labels_obj, identity, behavior, pose_est)
                labeled = labels != TrackLabels.Label.NONE
                if not labeled.any():
                    continue

                features = IdentityFeatures(
                    video,
                    identity,
                    project.feature_dir,
                    pose_est,
                    fps=pose_est.fps,
                    op_settings=behavior_settings,
                    cache_format=project.cache_format,
                )
                prediction = predict_identity(classifier, features, window_size)
                del features  # release before the next identity's features are built
                if prediction is None:
                    logger.warning(
                        "No features for %s identity %d while evaluating postprocessing",
                        video,
                        identity,
                    )
                    continue

                postprocessed = pipeline.run(prediction.predictions, prediction.confidence)

                truth_parts.append(labels[labeled])
                raw_parts.append(prediction.predictions[labeled])
                postprocessed_parts.append(postprocessed[labeled])

    if not truth_parts:
        return None

    return FoldPostprocessingEvaluation(
        truth=np.concatenate(truth_parts),
        raw=np.concatenate(raw_parts),
        postprocessed=np.concatenate(postprocessed_parts),
    )
