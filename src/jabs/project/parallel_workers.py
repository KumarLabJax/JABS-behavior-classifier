"""parallel_workers.py

Provides stateless, picklable worker functions for parallel feature extraction
and per-video metadata scanning. These functions are designed to
be executed by ProcessPoolExecutor workers, managed by Project.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import pandas as pd

import jabs.feature_extraction as fe
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import CacheFormat
from jabs.core.utils import hash_file
from jabs.io.labels import LabelDocument, LabelFilter, read_labels
from jabs.io.pose_estimation import PoseOpenError, open_pose_file
from jabs.io.pose_estimation.conversion_cache import (
    ensure_converted,
    is_converted,
    strict_conversion,
)
from jabs.io.pose_estimation.metadata import scan_pose_metadata
from jabs.video_reader import VideoReader
from jabs.video_reader.utilities import get_fps_and_nframes

from .track_labels import TrackLabels

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike


def preload_worker_modules() -> None:
    """Process-pool initializer that warms each worker's import cache.

    Intended to be passed as the ``initializer`` for the application
    ``ProcessPoolManager``. A worker must import this module to resolve this
    reference, and importing it (with its transitive dependencies) pulls in the
    heavy stack workers need: numpy and pandas directly, plus
    ``jabs.feature_extraction`` (which brings in scipy) and the pose/video
    readers (which bring in OpenCV). Doing that once at pool warm-up means the
    first project-load scan and the first training run don't pay the import
    cost. The function body is intentionally empty; the import triggered by
    resolving it is the whole point.
    """


class _BaseFeatureLoadJobSpec(TypedDict):
    """Shared fields for binary and multi-class feature-load jobs."""

    video: str
    video_path: Path
    pose_path: Path
    annotations_path: Path
    feature_dir: Path
    cache_dir: Path | None
    behavior_settings: dict[str, object]
    cache_format: str
    # the LabelFilter training uses, as LabelFilter.to_dict() gives it
    label_filter: dict[str, object]
    # whether the project is multi-class
    exclusive: bool


class BinaryFeatureLoadJobSpec(_BaseFeatureLoadJobSpec):
    """Single-video feature-load job for binary classification."""

    behavior_name: str | None


class MulticlassFeatureLoadJobSpec(_BaseFeatureLoadJobSpec):
    """Single-video feature-load job for multi-class classification."""

    behavior_names: list[str]


class BinaryFeatureResult(TypedDict):
    """Result of collecting binary-labeled features from a single video."""

    per_frame: list[pd.DataFrame]
    window: list[pd.DataFrame]
    labels: list[np.ndarray]
    group_keys: list[tuple[str, int]]
    # why the video's labels were not used, or None
    skipped: str | None


class MulticlassFeatureResult(TypedDict):
    """Result of collecting multi-class-labeled features from a single video."""

    per_frame: list[pd.DataFrame]
    window: list[pd.DataFrame]
    labels_by_behavior: list[dict[str, np.ndarray]]
    group_keys: list[tuple[str, int]]
    # why the video's labels were not used, or None
    skipped: str | None


class VideoScanJobSpec(TypedDict):
    """Specification for a single-video metadata scan job.

    All fields needed by :func:`scan_video_metadata` to scan one pose file
    and collect everything :class:`~jabs.project.video_manager.VideoManager`
    and :class:`~jabs.project.feature_manager.FeatureManager` require at
    project-load time.
    """

    video: str
    video_path: Path
    pose_path: Path
    scan_frame_counts: bool


class VideoScanResult(TypedDict):
    """Per-video metadata collected by :func:`scan_video_metadata`.

    When the pose file cannot be scanned, ``error`` holds the reason and the
    other pose fields are zero or empty.
    """

    video: str
    hdf5_frame_count: int
    video_frame_count: int | None
    identity_count: int
    static_objects: list[str]
    lixit_keypoints: int
    has_cm_per_pixel: bool
    capabilities: list[str]
    error: str | None


def scan_video_metadata(job: VideoScanJobSpec) -> VideoScanResult:
    """Collect per-video metadata without reading any keypoint data.

    Reads everything :class:`~jabs.project.video_manager.VideoManager` and
    :class:`~jabs.project.feature_manager.FeatureManager` need at project-load
    time - frame count, identity count, static objects, lixit keypoints,
    distance-unit availability and capabilities - through
    :func:`~jabs.io.pose_estimation.metadata.scan_pose_metadata`, for unified and
    legacy pose files alike.

    A pose file that cannot be scanned does not raise: the result carries the
    reason in ``error`` so the project can open and mark the video unusable.

    This function is stateless and picklable so it can be dispatched to
    :class:`~jabs.core.utils.process_pool_manager.ProcessPoolManager` workers.

    Args:
        job: Scan job specification, including paths and options.

    Returns:
        Per-video metadata collected from the pose file (and optionally the
        video file when ``scan_frame_counts`` is ``True``).
    """
    video = job["video"]
    try:
        metadata = scan_pose_metadata(job["pose_path"])
    except PoseOpenError as error:
        return VideoScanResult(
            video=video,
            hdf5_frame_count=0,
            video_frame_count=None,
            identity_count=0,
            static_objects=[],
            lixit_keypoints=0,
            has_cm_per_pixel=False,
            capabilities=[],
            error=error.reason,
        )

    video_frame_count: int | None = None
    if job["scan_frame_counts"]:
        video_frame_count = VideoReader.get_nframes_from_file(job["video_path"])

    return VideoScanResult(
        video=video,
        hdf5_frame_count=metadata.frames,
        video_frame_count=video_frame_count,
        identity_count=metadata.num_identities,
        static_objects=list(metadata.static_objects),
        lixit_keypoints=metadata.lixit_keypoints,
        has_cm_per_pixel=metadata.cm_per_pixel is not None,
        capabilities=sorted(c.value for c in metadata.capabilities),
        error=None,
    )


class PoseConversionJobSpec(TypedDict):
    """A legacy pose file to convert into the conversion cache ahead of use.

    ``known_hash`` is the file's hash recorded when its ``stat`` token was the
    same as now, or None; when given and its conversion exists, the file is not
    hashed.
    """

    video: str
    pose_path: Path
    cache_dir: Path | None
    known_hash: str | None


# (video, reason it cannot be converted or None, the pose file's hash or None)
PoseConversionOutcome = tuple[str, str | None, str | None]


def convert_pose(job: PoseConversionJobSpec) -> PoseConversionOutcome:
    """Convert one legacy pose file into the conversion cache, unless it is there.

    A file whose ``known_hash`` names an existing conversion is not read at
    all: hashing every legacy file in full on every project open would undo
    the metadata-only scan. Otherwise the file is hashed and converted if its
    conversion is missing.

    A refusal does not raise, so one bad file does not abort the batch: the
    reason is returned for the project to mark the video unusable.

    This function is stateless and picklable so it can be dispatched to
    process-pool workers.

    Args:
        job: The video, its legacy pose file and the project's cache directory.

    Returns:
        ``(video, None, hash)`` when the conversion is cached, else
        ``(video, reason, None)``.
    """
    pose_path = job["pose_path"]
    known_hash = job["known_hash"]
    # read once: the check and the conversion must agree on the mode's copy
    strict = strict_conversion()
    if known_hash is not None and is_converted(
        pose_path, known_hash, job["cache_dir"], strict=strict
    ):
        return job["video"], None, known_hash
    try:
        try:
            source_hash = hash_file(pose_path)
        except OSError as error:
            raise PoseOpenError(pose_path, f"cannot read: {error}") from error
        ensure_converted(pose_path, source_hash, job["cache_dir"], strict=strict)
    except PoseOpenError as error:
        return job["video"], error.reason, None
    return job["video"], None, source_hash


def _load_label_document(annotations_path: Path, exclusive: bool) -> LabelDocument | None:
    """Load a video's labels from a label file in either format; else None.

    Workers are handed a path rather than the project's annotation store, so
    that this runs in a child process with no access to whatever backs that
    store. The job builder hydrates the document before dispatch.
    """
    try:
        return read_labels(annotations_path, exclusive=exclusive)
    except FileNotFoundError:
        return None


def pose_mismatch(
    document: LabelDocument, pose_hash: str | None, num_pose_frames: int
) -> str | None:
    """Return why labels can't be used with a pose, or None if they can.

    Args:
        document: The labels.
        pose_hash: The pose's ``data_hash``.
        num_pose_frames: The number of frames in the pose.
    """
    if document.pose is not None and document.pose != pose_hash:
        return (
            "its labels were made against a different pose file; put that pose file back. To "
            "use another one, then move the labels to it with jabs-cli update-pose"
        )
    if document.num_frames != num_pose_frames:
        return (
            f"its labels cover {document.num_frames} frames but its pose file has "
            f"{num_pose_frames}; put back the pose file the labels were made with"
        )
    return None


def _warn_on_frame_count_mismatch(
    video: str, video_frame_count: int, pose_frame_count: int
) -> None:
    """Log a warning when a video and its pose file disagree on frame count.

    The video/pose frame-count check is deferred from project load. Feature
    extraction and predictions are indexed to pose frames, so a mismatch does
    not corrupt them; this surfaces the discrepancy for headless/batch runs
    where no video is opened interactively.

    Args:
        video: Video filename, used in the log message.
        video_frame_count: Frame count read from the video file.
        pose_frame_count: Frame count from the pose file.
    """
    if video_frame_count != pose_frame_count:
        logger.warning(
            "%s: video frame count (%d) does not match pose file frame count (%d); "
            "features and predictions are pose-indexed and unaffected",
            video,
            video_frame_count,
            pose_frame_count,
        )


def _open_pose_and_labels(
    job: _BaseFeatureLoadJobSpec,
) -> "tuple[PoseLike, LabelDocument | None, LabelFilter, str | None]":
    """Open the pose and labels for a job.

    Returns:
        The pose, the labels (None if the video has none), the label filter, and why
        the labels can't be used (None if they can).
    """
    pose_est = open_pose_file(job["pose_path"], job["cache_dir"])
    _, video_frame_count = get_fps_and_nframes(str(job["video_path"]))
    _warn_on_frame_count_mismatch(job["video"], video_frame_count, pose_est.num_frames)
    document = _load_label_document(job["annotations_path"], job["exclusive"])
    skipped = None
    if document is not None:
        # hashing the pose reads all of it, so only for labels that name one
        pose_hash = None if document.pose is None else pose_est.data_hash
        skipped = pose_mismatch(document, pose_hash, pose_est.num_frames)
    return pose_est, document, LabelFilter.from_dict(job["label_filter"]), skipped


def _extract_identity_features(
    video: str,
    identity: int,
    pose_est: "PoseLike",
    feature_dir: Path,
    behavior_settings: dict,
    cache_format: str,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-frame and window features for one identity's labeled frames.

    Args:
        video: Video filename (used to locate cached features).
        identity: Identity index within the video.
        pose_est: Open pose estimation object.
        feature_dir: Project feature directory.
        behavior_settings: Behavior-scoped settings dict (must include ``window_size``).
        cache_format: Cache format string from project settings.
        labels: Per-frame label vector for this identity; rows with
            ``TrackLabels.Label.NONE`` are dropped from the output features.

    Returns:
        Tuple ``(per_frame_df, window_df)`` containing only the labeled rows, with
        columns sorted by feature name.
    """
    cache_format_enum = CacheFormat(cache_format)
    features = fe.IdentityFeatures(
        video,
        identity,
        feature_dir,
        pose_est,
        op_settings=behavior_settings,
        cache_format=cache_format_enum,
    )
    per_frame = features.get_per_frame_flat(labels)
    window_size: int = behavior_settings["window_size"]
    window_features = features.get_window_features(window_size, labels)
    window_features = fe.IdentityFeatures.merge_window_features(window_features)
    # Cached features come back sorted by name and freshly computed ones do not. Column
    # order affects what some classifiers learn from the same data and seed, so sort here
    # to make the tables the same whether or not the features were cached.
    return (
        pd.DataFrame(dict(sorted(per_frame.items()))),
        pd.DataFrame(dict(sorted(window_features.items()))),
    )


def collect_binary_labeled_features(job: BinaryFeatureLoadJobSpec) -> BinaryFeatureResult:
    """Extract per-frame and window features for one video, binary mode.

    For every identity in the video, label arrays are loaded from the requested
    behavior track. Frames where the identity does not exist are forced to
    ``TrackLabels.Label.NONE``, and only ``NONE`` frames are dropped before
    feature extraction - both ``BEHAVIOR`` and ``NOT_BEHAVIOR`` frames for the
    requested behavior are retained as training rows. Identities with no
    labeled frames after that filter are skipped entirely.

    This function is stateless and picklable so it can be dispatched to
    process-pool workers from :class:`~jabs.project.Project`.

    Args:
        job: Video and feature-extraction settings.

    Returns:
        Collected per-frame/window features, label arrays, and per-identity
        group keys for the video.
    """
    pose_est, document, label_filter, skipped = _open_pose_and_labels(job)
    if document is None or skipped is not None:
        return {"per_frame": [], "window": [], "labels": [], "group_keys": [], "skipped": skipped}

    video = job["video"]
    behavior_name = job["behavior_name"]
    behavior_settings: dict = job["behavior_settings"]
    feature_dir = job["feature_dir"]
    cache_format = job["cache_format"]

    per_frame_list: list[pd.DataFrame] = []
    window_list: list[pd.DataFrame] = []
    labels_list: list[np.ndarray] = []
    group_keys: list[tuple[str, int]] = []

    for identity in pose_est.identities:
        labels = document.labels(
            behavior_name,
            identity,
            label_filter=label_filter,
            mask=pose_est.identity_mask(identity).astype(bool),
        )

        if (labels != TrackLabels.Label.NONE).sum() == 0:
            continue

        per_frame_df, window_df = _extract_identity_features(
            video, identity, pose_est, feature_dir, behavior_settings, cache_format, labels
        )
        per_frame_list.append(per_frame_df)
        window_list.append(window_df)
        labels_list.append(labels[labels != TrackLabels.Label.NONE])
        group_keys.append((video, int(identity)))

    return {
        "per_frame": per_frame_list,
        "window": window_list,
        "labels": labels_list,
        "group_keys": group_keys,
        "skipped": None,
    }


def collect_multiclass_labeled_features(
    job: MulticlassFeatureLoadJobSpec,
) -> MulticlassFeatureResult:
    """Extract per-frame and window features for one video, multi-class mode.

    Frames are included only when they have an explicit
    ``TrackLabels.Label.BEHAVIOR`` label in at least one class track (including
    the reserved ``MULTICLASS_NONE_BEHAVIOR`` background track). Identities
    with no labeled frames are skipped entirely.

    This function is stateless and picklable so it can be dispatched to
    process-pool workers from :class:`~jabs.project.Project`.

    Args:
        job: Video and feature-extraction settings (must include
            ``behavior_names``).

    Returns:
        Collected per-frame/window features, per-behavior label arrays, and
        per-identity group keys for the video.
    """
    pose_est, document, label_filter, skipped = _open_pose_and_labels(job)
    if document is None or skipped is not None:
        return {
            "per_frame": [],
            "window": [],
            "labels_by_behavior": [],
            "group_keys": [],
            "skipped": skipped,
        }

    behavior_names = job["behavior_names"]
    if not behavior_names:
        raise ValueError("behavior_names is required for multiclass feature collection")

    video = job["video"]
    behavior_settings: dict = job["behavior_settings"]
    feature_dir = job["feature_dir"]
    cache_format = job["cache_format"]
    behavior_tracks = [MULTICLASS_NONE_BEHAVIOR, *behavior_names]

    per_frame_list: list[pd.DataFrame] = []
    window_list: list[pd.DataFrame] = []
    labels_by_behavior_list: list[dict[str, np.ndarray]] = []
    group_keys: list[tuple[str, int]] = []

    for identity in pose_est.identities:
        identity_mask = pose_est.identity_mask(identity).astype(bool)

        labels_by_behavior: dict[str, np.ndarray] = {}
        include_mask = np.zeros(identity_mask.shape, dtype=bool)
        for behavior_key in behavior_tracks:
            behavior_labels = document.labels(
                behavior_key, identity, label_filter=label_filter, mask=identity_mask
            )
            labels_by_behavior[behavior_key] = behavior_labels
            include_mask |= behavior_labels == TrackLabels.Label.BEHAVIOR

        # Include only frames with explicit BEHAVIOR labels in any class.
        labels = np.full(identity_mask.shape, TrackLabels.Label.NONE, dtype=np.int8)
        labels[include_mask] = TrackLabels.Label.BEHAVIOR

        if (labels != TrackLabels.Label.NONE).sum() == 0:
            continue

        per_frame_df, window_df = _extract_identity_features(
            video, identity, pose_est, feature_dir, behavior_settings, cache_format, labels
        )
        per_frame_list.append(per_frame_df)
        window_list.append(window_df)
        labels_by_behavior_list.append(
            {key: arr[labels != TrackLabels.Label.NONE] for key, arr in labels_by_behavior.items()}
        )
        group_keys.append((video, int(identity)))

    return {
        "per_frame": per_frame_list,
        "window": window_list,
        "labels_by_behavior": labels_by_behavior_list,
        "group_keys": group_keys,
        "skipped": None,
    }
