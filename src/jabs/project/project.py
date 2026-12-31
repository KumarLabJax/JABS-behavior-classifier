import copy
import errno
import glob
import gzip
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd

import jabs.feature_extraction as fe
from jabs.core.constants import (
    CACHE_FORMAT_KEY,
    LABEL_FORMAT_KEY,
    LEGACY_CLASSIFIER_SUFFIX,
    MULTICLASS_CLASSIFIER_FILENAME,
    MULTICLASS_NONE_BEHAVIOR,
)
from jabs.core.enums import (
    CacheFormat,
    ClassifierMode,
    CrossValidationGroupingStrategy,
    PoseCapability,
    ProjectDistanceUnit,
    compile_grouping_regex,
    filename_group_key,
)
from jabs.core.exceptions import ProjectReadOnlyError
from jabs.core.pose_protocol import PoseLike
from jabs.core.utils import hash_file, is_legacy_pose_file
from jabs.io.annotations import (
    AnnotationConflict,
    AnnotationStore,
    LocalAnnotationStore,
    PoseConflictError,
    ProjectMigratedError,
    ReadOnlyAnnotationStore,
    edit_labels,
    visible_files,
)
from jabs.io.annotations.edit import BUSY_TIMEOUT
from jabs.io.internal.pose_file import convert as pose_convert
from jabs.io.labels import (
    ABSENT,
    TRAINING_FILTER,
    AnnotationMergeConflict,
    Editor,
    EditorMergeConflict,
    LabelDocument,
    LabelFilter,
    LabelFormatError,
    LabelProvenance,
    LabelRun,
    LabelValue,
    MergeConflict,
    count_document,
    count_v1_document,
    encode_jsonl,
    is_valid_behavior_name,
    merge3,
    pop_behavior_v1,
    rename_behavior_v1,
    resolve_editor_name,
    v1_labeler,
)
from jabs.io.pose_estimation import (
    PoseOpenError,
    get_pose_path,
    open_pose_file,
)
from jabs.io.project import (
    LabelFormatStatus,
    ProjectPaths,
    label_format_status,
    pose_attribute_cache,
    recover_migration,
    saved_classifier_files,
    write_format_2_markers,
)
from jabs.io.trained_classifier import TrainedClassifierInfo, read_classifier_info

from .feature_cache_status import (
    VideoFeatureCacheStatus,
    scan_project_video_feature_cache,
)
from .feature_manager import FeatureManager
from .label_counts_cache import CountsByBehavior, LabelCountsCache
from .parallel_workers import (
    BinaryFeatureLoadJobSpec,
    MulticlassFeatureLoadJobSpec,
    PoseConversionJobSpec,
    VideoScanJobSpec,
    VideoScanResult,
    collect_binary_labeled_features,
    collect_multiclass_labeled_features,
    convert_pose,
    pose_mismatch,
    scan_video_metadata,
)
from .prediction_manager import MULTICLASS_PREDICTION_KEY, PredictionManager
from .project_utils import to_safe_name
from .session_tracker import SessionTracker
from .settings_manager import SettingsManager
from .track_labels import TrackLabels
from .unusable_report import (
    UnusableNotice,
    mismatched_labels_notice,
    skipped_training_notice,
    unsupported_behaviors_notice,
    unusable_videos_notice,
)
from .video_labels import VideoLabels
from .video_manager import VideoManager

logger = logging.getLogger(__name__)

# how many times a format 2 save merges with labels saved meanwhile before giving up
_SAVE_ATTEMPTS = 5


@dataclass(frozen=True)
class SavedLabels:
    """What :meth:`Project.save_annotations` saved.

    Attributes:
        document: The labels as saved, in label format 2; None in format 1.
        merged: Whether they were merged with labels someone else saved meanwhile.
        conflicts: The conflicts that merge resolved.
        merged_with: The labels someone else saved, that they were merged with, or None.
    """

    document: LabelDocument | None
    merged: bool
    conflicts: list[MergeConflict | AnnotationMergeConflict | EditorMergeConflict]
    merged_with: LabelDocument | None = None


def _run_state(run: LabelRun | None) -> tuple[LabelValue, Editor] | None:
    """Return a run's value and editor, or None for frames never labeled."""
    return None if run is None else (run.value, run.editor)


def _losing_sides(
    merged: LabelDocument,
    conflicts: Sequence[MergeConflict | AnnotationMergeConflict | EditorMergeConflict],
) -> tuple[bool, bool]:
    """Return whether this session's side, and the side saved meanwhile, lost any conflict.

    Args:
        merged: The merged document.
        conflicts: The genuine conflicts the merge resolved.

    Returns:
        ``(ours lost, theirs lost)``.
    """
    ours_lost = theirs_lost = False
    for conflict in conflicts:
        if isinstance(conflict, EditorMergeConflict):
            # the merge keeps our side's user ID
            theirs_lost = True
            continue
        if isinstance(conflict, AnnotationMergeConflict):
            if conflict.ours is None:
                ours_lost = True
            else:
                theirs_lost = True
            continue
        if conflict.other_track is not None:
            # a clash between behaviors: which side each label came from is not recorded
            ours_lost = theirs_lost = True
            continue
        kept = merged.blame(conflict.track.behavior, conflict.track.identity, conflict.start)
        if _run_state(kept) == _run_state(conflict.ours):
            theirs_lost = True
        else:
            ours_lost = True
    return ours_lost, theirs_lost


# the longest file name common file systems allow
_MAX_FILE_NAME_BYTES = 255

_T = TypeVar("_T")

# a cached conversion of a video's legacy pose file, under <cache_dir>/converted:
# <video stem>.<40 hex digit legacy hash>-r<converter revision>.h5 (or, from earlier
# JABS, -<jabs-io version>.h5)
_CONVERTED_DIR = "converted"
_CONVERTED_NAME = r"\.[0-9a-f]{40}-[^/\\]+\.h5"

if TYPE_CHECKING:
    from jabs.classifier import Classifier, ClassifierProtocol, MultiClassClassifier
    from jabs.core.utils.process_pool_manager import ProcessPoolManager


def _scan_result_from_pose_cache(video: str, entry: dict) -> VideoScanResult:
    """Reconstruct a VideoScanResult from a cached entry.

    ``video_frame_count`` is left ``None``: video frame counts are validated on
    demand rather than at load, so they are never cached.
    """
    return VideoScanResult(
        video=video,
        hdf5_frame_count=entry["hdf5_frame_count"],
        video_frame_count=None,
        identity_count=entry["identity_count"],
        static_objects=list(entry["static_objects"]),
        lixit_keypoints=entry["lixit_keypoints"],
        has_cm_per_pixel=entry["has_cm_per_pixel"],
        capabilities=list(entry["capabilities"]),
        error=None,
    )


def _pose_cache_entry(
    result: VideoScanResult, pose_file: str, token: str, source_hash: str | None = None
) -> dict:
    """Build a cache entry from a scan result, with a legacy file's hash when known."""
    entry = {
        "token": token,
        "pose_file": pose_file,
        "hdf5_frame_count": result["hdf5_frame_count"],
        "identity_count": result["identity_count"],
        "static_objects": list(result["static_objects"]),
        "lixit_keypoints": result["lixit_keypoints"],
        "has_cm_per_pixel": result["has_cm_per_pixel"],
        "capabilities": list(result["capabilities"]),
    }
    if source_hash is not None:
        entry["source_hash"] = source_hash
    return entry


def _cached_source_hash(entry: object, token: str, pose_file: str) -> str | None:
    """Return the legacy file hash recorded in a pose cache entry, if still current.

    The hash is current only while the entry's ``stat`` token and pose file
    name match the file now; a replaced or touched file is hashed again.
    """
    if (
        isinstance(entry, dict)
        and entry.get("token") == token
        and entry.get("pose_file") == pose_file
        and isinstance(entry.get("source_hash"), str)
    ):
        return entry["source_hash"]
    return None


def _record_source_hashes(
    cache_path: Path | None,
    entries: dict[str, dict],
    tokens: Mapping[str, str],
    hashes: Mapping[str, str],
) -> None:
    """Record legacy file hashes in the pose attribute cache beside their stat tokens.

    Only entries whose token is the one the file had before it was hashed are
    updated, and the cache is written only when something changed.
    """
    changed = False
    for video, source_hash in hashes.items():
        entry = entries.get(video)
        if not isinstance(entry, dict) or entry.get("token") != tokens.get(video):
            continue
        if entry.get("source_hash") != source_hash:
            entry["source_hash"] = source_hash
            changed = True
    if changed:
        pose_attribute_cache.save(cache_path, entries)


def has_labels(counts: Mapping[int, Mapping[str, tuple[int, int]]]) -> bool:
    """Return whether a video holds any label for the behavior its counts describe.

    This is the one definition of "is this video labeled for this behavior", shared
    by everything that asks it of a :meth:`Project.load_counts` result.

    Only the unfragmented frame counts are inspected. Those are the labels the user
    actually made: the fragmented counts are the same labels with the frames an
    identity is absent from removed, and both bout counts are derived from the same
    blocks. A video with no unfragmented labeled frames therefore has nothing in the
    other three counts either, so this single check answers the question for all of
    them.

    Args:
        counts: Per-identity label counts for one video and one behavior, keyed by
            identity index, as returned by :meth:`Project.load_counts`.

    Returns:
        True when at least one identity has at least one labeled frame.
    """
    return any(sum(identity["unfragmented_frame_counts"]) > 0 for identity in counts.values())


def _safe_name_or_none(behavior: str) -> str | None:
    """Return a behavior's safe name, or None if it can't have files named after it.

    That is if none of its characters can be used in a file name, or if it is too long.
    """
    try:
        safe_name = to_safe_name(behavior)
    except ValueError:
        return None
    longest = os.fsencode(f"{safe_name}{LEGACY_CLASSIFIER_SUFFIX}")
    return safe_name if len(longest) <= _MAX_FILE_NAME_BYTES else None


def _write_label_archive(path: Path, videos: Mapping[str, dict]) -> None:
    """Write a format 2 behavior archive, replacing any earlier version of it whole.

    Args:
        path: The archive, ``<behavior>_<time>.json.gz``.
        videos: Each video's removed tracks, in the Hub document form.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(tmp, "wt") as f:
            json.dump({"label_format": 2, "videos": dict(videos)}, f, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class _CountedPose:
    """What counting a video's labels needs from its pose.

    Attributes:
        num_frames: The number of frames in the pose.
        data_hash: The hash labels made against the pose record, or None if it was not needed.
        identity_masks: Each identity's per-frame mask.
    """

    num_frames: int
    data_hash: str | None
    identity_masks: dict[int, npt.NDArray[np.bool_]]


class Project:
    """Represents a JABS project, managing data, settings, and operations for a project directory.

    A project consists of video files, pose files, metadata, annotations, classifier data, and
    optionally predictions. This class provides methods to access and manage those resources,
    including loading/saving annotations, managing features/predictions, archiving behaviors,
    and retrieving project settings.

    Executor pool:
        The Project can optionally use a shared application-level `ProcessPoolManager` for CPU-bound
        feature extraction (parallelized per video). If not provided (None), operations run single-threaded.

        - When pool is provided, it's managed at the application level
        - Submissions are thread-safe; the pool can be used from worker/QThreads
        - The GUI passes a shared pool; CLI scripts typically run single-threaded (pool=None)

    Args:
        project_path: Path to the project directory.
        process_pool: Optional shared ProcessPoolManager for feature extraction. If None, runs single-threaded.
        use_cache: Whether to use cached data.
        enable_video_check: Opt-in up-front validation that every video's frame
            count matches its pose file. When True, opens every video file at
            load time (expensive). When False (the default), this check is
            deferred to when a video is opened (GUI) and to the feature-extraction
            workers (headless), which warn on a mismatch.
        enable_session_tracker: Whether to enable session tracking for this project.
        validate_project_dir: Whether to validate the project directory structure on creation.
        video_dir: Optional directory containing video files. Defaults to `project_path`.
        pose_dir: Optional directory containing pose files. Defaults to `project_path`.
        read_only: Open the project without writing to the project folder. Opening it
            creates no directory, saves no settings, starts no session and does not
            update the pose attribute cache, and every method that would save raises
            :class:`~jabs.core.exceptions.ProjectReadOnlyError`. A legacy pose file
            opens from the project's conversion cache when it holds a conversion, and
            is otherwise converted into the per-user cache. Code that writes to the
            project's paths itself is not stopped.
        editor: Who label edits made through the project are attributed to. By default the
            current user, resolved as ``jabs.io.labels.resolve_editor_name`` describes. A
            project is always edited by a person: the GUI ignores ``JABS_AGENT``.
        new_label_format: The label format, 1 or 2, for a project that has no
            ``project.json`` and no format 1 labels yet. Format 2 by default; pass 1 only
            for a project that an earlier JABS version must open.

    A writable open first recovers a label migration that was interrupted (see
    :mod:`jabs.io.project.migration`), before anything else is written.

    Raises:
        ValueError: If ``new_label_format`` is not 1 or 2, or ``validate_project_dir`` is
            True and the directory has no ``jabs`` directory, videos or pose files.
        jabs.io.project.UnsupportedLabelFormatError: If the labels are in a format this
            release cannot read, or, on a read-only open, a migration that moved them into
            ``jabs/labels/`` was interrupted. Nothing is written.
        jabs.io.project.ProjectBeingMigratedError: If another session is migrating the
            project's labels.

    Properties:
        dir: Project directory path.
        feature_dir: Directory for feature files.
        annotation_dir: Directory for annotation files.
        classifier_dir: Directory for classifier files.
        settings: Project metadata and preferences.
        settings_manager: SettingsManager instance for this project.
        total_project_identities: Total number of identities across all videos.
        prediction_manager: PredictionManager instance for this project.
        feature_manager: FeatureManager instance for this project.
        video_manager: VideoManager instance for this project.
        project_paths: ProjectPaths instance for this project.
    """

    def __init__(
        self,
        project_path,
        process_pool: "ProcessPoolManager | None" = None,
        use_cache=True,
        enable_video_check=False,
        enable_session_tracker=True,
        validate_project_dir=True,
        video_dir: Path | None = None,
        pose_dir: Path | None = None,
        *,
        read_only: bool = False,
        editor: Editor | None = None,
        new_label_format: int = 2,
    ):
        if new_label_format not in (1, 2):
            raise ValueError(f"new_label_format must be 1 or 2, not {new_label_format!r}")
        self._read_only = read_only
        self._editor = editor if editor is not None else Editor(resolve_editor_name())
        self._training_label_filter: LabelFilter = TRAINING_FILTER
        self._training_skipped: dict[str, str] = {}
        self._paths = ProjectPaths(
            Path(project_path),
            use_cache=use_cache,
            video_dir=Path(video_dir) if video_dir is not None else None,
            pose_dir=Path(pose_dir) if pose_dir is not None else None,
        )
        if validate_project_dir:
            self._paths.validate()
        self._total_project_identities = 0
        self._enabled_extended_features = {}

        # In-memory feature cache status, keyed by video filename. Populated by
        # whoever scans the cache (the GUI does so in the background when a
        # project is opened) and refreshed per video on demand. Not persisted:
        # the on-disk cache can change outside JABS.
        self._feature_cache_status: dict[str, VideoFeatureCacheStatus] = {}

        # Capture whether project.json exists before SettingsManager loads it.
        # Used below to choose the cache_format default: Parquet for brand-new projects,
        # HDF5 for existing projects that predate the setting (conservative back-compat).
        is_new_project = not self._paths.project_file.exists()
        if not read_only and not is_new_project:
            # before anything reads project.json or creates a directory
            recover_migration(self._paths)

        self._settings_manager = SettingsManager(self._paths, read_only=read_only)
        self._label_format_status = label_format_status(
            self._paths, self._settings_manager.settings
        )
        if (
            is_new_project
            and not read_only
            and new_label_format == 2
            and not visible_files(self._paths.annotations_dir, ".json")
        ):
            self._paths.create_directories(validate=False, label_format=2)
            self._settings_manager.save_project_file({LABEL_FORMAT_KEY: 2})
            write_format_2_markers(self._paths)
            self._label_format_status = label_format_status(
                self._paths, self._settings_manager.settings
            )
        # checked before anything is written: this release can neither read labels in
        # another format nor finish or discard an interrupted migration
        self._label_format_status.raise_if_unreadable()
        if (problem := self._label_format_status.describe()) is not None:
            logger.warning("%s: %s", self._paths.project_dir, problem)
        label_format = self._label_format_status.label_format
        if not read_only:
            self._paths.create_directories(validate=False, label_format=label_format)
        # Every read and write of this project's behavior labels goes through this
        # store, so that where those documents live is decided in one place.
        self._annotation_store: AnnotationStore = LocalAnnotationStore(
            self._paths.annotations_dir if label_format == 1 else self._paths.labels_dir,
            label_format=label_format,
            exclusive=self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS,
        )
        if read_only:
            self._annotation_store = ReadOnlyAnnotationStore(self._annotation_store)
        # each video's identity masks, keyed by its pose file's stat token
        self._counted_pose_cache: dict[str, tuple[str, _CountedPose]] = {}
        # why training leaves out the labels of a video, as last found by counting them
        self._label_mismatches: dict[str, str] = {}
        self._label_counts_cache = LabelCountsCache(
            self._paths.cache_dir / "label_counts.json" if self._paths.cache_dir else None,
            read_only=read_only,
        )
        # Retained so the FeatureManager can be rebuilt when the project's video set
        # changes, without re-reading every pose file (see refresh_feature_manager()).
        self._scan_results: dict[str, VideoScanResult] = self._run_video_scan(
            enable_video_check, process_pool
        )
        # Videos whose pose file could not be scanned, mapped to the reason.
        self._unusable_videos: dict[str, str] = {}
        for video, result in sorted(self._scan_results.items()):
            if result["error"] is not None:
                self._unusable_videos[video] = result["error"]
                logger.warning("%s is unusable: %s", video, result["error"])
        self._video_manager = VideoManager(
            self._paths,
            self._settings_manager,
            enable_video_check,
            scan_results=self._scan_results,
            annotation_store=self._annotation_store,
            read_only=read_only,
            editor=self._editor,
        )
        self._feature_manager = FeatureManager(
            self._paths,
            self._video_manager.videos,
            self._video_manager,
            scan_results=self._scan_results,
        )
        self._prediction_manager = PredictionManager(self)
        self._session_tracker = SessionTracker(
            self, tracking_enabled=enable_session_tracker and not read_only, read_only=read_only
        )

        if not read_only:
            # write out the defaults to the project file
            self._save_project_defaults()

            # Persist cache_format. New projects default to Parquet; existing projects that
            # predate this setting default to HDF5 to preserve backward compatibility.
            existing_settings = dict(self._settings_manager.project_settings.get("settings", {}))
            if CACHE_FORMAT_KEY not in existing_settings:
                default_format = CacheFormat.PARQUET if is_new_project else CacheFormat.HDF5
                existing_settings[CACHE_FORMAT_KEY] = default_format.value
                self._settings_manager.save_project_file({"settings": existing_settings})

        # Shared application-level process pool for feature extraction
        self._process_pool = process_pool

        # Start a session tracker for this project.
        # Since the session has a reference to the Project, the Project should be fully initialized before starting
        # the session tracker.
        self._session_tracker.start_session()

    def _run_video_scan(
        self,
        enable_video_check: bool,
        process_pool: "ProcessPoolManager | None",
    ) -> dict[str, VideoScanResult]:
        """Collect per-video metadata via a parallel scan of all pose HDF5 files.

        Discovers videos and their pose files, then dispatches one
        :func:`~jabs.project.parallel_workers.scan_video_metadata` worker per
        video. Workers read pose metadata only (no keypoint data) and return
        everything :class:`VideoManager` and :class:`FeatureManager` need at
        load time. A pose file that cannot be scanned gives a result whose
        ``error`` holds the reason instead of aborting the scan.

        When ``process_pool`` is ``None`` (e.g. CLI scripts), workers run
        sequentially — still reduces HDF5 opens compared to the legacy path.

        Videos whose pose file cannot be located are skipped here;
        :class:`VideoManager` will raise the appropriate error during its own
        ``_validate_pose_files`` check.

        Args:
            enable_video_check: When ``True``, workers also read video frame
                counts (mirrors the ``enable_video_check`` flag).
            process_pool: Optional shared process pool for parallel execution.

        Returns:
            Mapping from video filename to scan result.
        """
        videos = sorted(VideoManager.get_videos(self._paths.video_dir))
        jobs: list[VideoScanJobSpec] = []
        for video in videos:
            video_path = self._paths.video_dir / video
            try:
                pose_path = get_pose_path(video_path, self._paths.pose_dir)
            except ValueError:
                # Missing pose file — VideoManager._validate_pose_files will report it.
                continue
            jobs.append(
                VideoScanJobSpec(
                    video=video,
                    video_path=video_path,
                    pose_path=pose_path,
                    scan_frame_counts=enable_video_check,
                )
            )

        if not jobs:
            return {}

        # The opt-in up-front check reads video frame counts, which are not
        # cached, so it always performs a full scan.
        if enable_video_check:
            return self._scan_jobs(jobs, process_pool)

        return self._run_cached_video_scan(jobs, process_pool)

    @staticmethod
    def _scan_jobs(
        jobs: list[VideoScanJobSpec],
        process_pool: "ProcessPoolManager | None",
    ) -> dict[str, VideoScanResult]:
        """Run scan jobs in parallel when a pool is available, else sequentially.

        Args:
            jobs: Scan jobs to execute.
            process_pool: Optional shared pool; when ``None`` the jobs run
                sequentially in the calling process.

        Returns:
            Mapping from video filename to its scan result.
        """
        if process_pool is not None:
            future_to_video = {
                process_pool.submit(scan_video_metadata, job): job["video"] for job in jobs
            }
            results: dict[str, VideoScanResult] = {}
            for future in as_completed(future_to_video):
                try:
                    result: VideoScanResult = future.result()
                except Exception:
                    logger.error(
                        "Failed to scan pose metadata for %s",
                        future_to_video[future],
                        exc_info=True,
                    )
                    raise
                results[result["video"]] = result
            return results

        return {job["video"]: scan_video_metadata(job) for job in jobs}

    def _run_cached_video_scan(
        self,
        jobs: list[VideoScanJobSpec],
        process_pool: "ProcessPoolManager | None",
    ) -> dict[str, VideoScanResult]:
        """Scan only new/changed pose files, reusing cached attributes otherwise.

        Pose attributes are intrinsic to the pose file, so an entry whose cached
        ``stat`` token still matches is reused without opening the file. Only
        videos with a missing or stale entry are scanned; the cache is then
        rewritten when anything changed (a rescan happened, or the set of videos
        differs from what was cached).

        Args:
            jobs: Scan jobs for every video with a locatable pose file.
            process_pool: Optional shared pool for parallelizing the scan of the
                uncached videos.

        Returns:
            Mapping from video filename to its scan result.
        """
        cache_path = self._paths.pose_attribute_cache_file
        cached = pose_attribute_cache.load(cache_path)

        results: dict[str, VideoScanResult] = {}
        tokens: dict[str, str] = {}
        to_scan: list[VideoScanJobSpec] = []
        for job in jobs:
            video = job["video"]
            token = pose_attribute_cache.pose_token(job["pose_path"])
            tokens[video] = token
            entry = cached.get(video)
            if pose_attribute_cache.entry_matches(entry, token, job["pose_path"].name):
                results[video] = _scan_result_from_pose_cache(video, entry)
            else:
                to_scan.append(job)

        if to_scan:
            results.update(self._scan_jobs(to_scan, process_pool))

        # A video whose scan failed is not cached, so it is rescanned next time.
        # A recorded legacy file hash (see prepare_poses) is kept while the
        # file's stat token is unchanged.
        updated = {
            job["video"]: _pose_cache_entry(
                results[job["video"]],
                job["pose_path"].name,
                tokens[job["video"]],
                _cached_source_hash(
                    cached.get(job["video"]), tokens[job["video"]], job["pose_path"].name
                ),
            )
            for job in jobs
            if results[job["video"]]["error"] is None
        }
        if not self._read_only and (to_scan or set(updated) != set(cached)):
            pose_attribute_cache.save(cache_path, updated)

        return results

    @property
    def dir(self) -> Path:
        """get the project directory"""
        return self._paths.project_dir

    @property
    def feature_dir(self) -> Path:
        """get the feature directory"""
        return self._paths.feature_dir

    @property
    def annotation_dir(self) -> Path:
        """The directory holding the project's label files.

        ``jabs/annotations`` in label format 1, and ``jabs/labels`` in format 2.
        """
        return self._paths.annotations_dir if self.label_format == 1 else self._paths.labels_dir

    @property
    def annotation_store(self) -> AnnotationStore:
        """get the store holding this project's behavior label documents"""
        return self._annotation_store

    @property
    def classifier_dir(self):
        """get the classifier directory"""
        return self._paths.classifier_dir

    @property
    def settings(self):
        """get the project metadata and preferences."""
        return self._settings_manager.project_settings

    @property
    def settings_manager(self) -> SettingsManager:
        """get the project settings manager"""
        return self._settings_manager

    @property
    def total_project_identities(self):
        """sum the number of instances across all videos in the project

        Returns:
            integer sum
        """
        return self._video_manager.total_project_identities

    @property
    def prediction_manager(self) -> PredictionManager:
        """get the prediction manager for this project"""
        return self._prediction_manager

    @property
    def unusable_videos(self) -> dict[str, str]:
        """Videos whose pose file cannot be scanned or converted, mapped to the reason."""
        return self._unusable_videos

    def is_usable(self, video: str) -> bool:
        """Return whether a video's pose file can be used.

        An unusable video stays in the project (and is listed by the video
        manager) but is skipped by training, classification and prediction.

        Args:
            video: Video filename.

        Returns:
            False when the video's pose file could not be scanned or converted.
        """
        return video not in self._unusable_videos

    def _mark_unusable(self, video: str, reason: str) -> None:
        """Record a video whose pose file cannot be used, logging a WARNING."""
        self._unusable_videos[video] = reason
        logger.warning("%s is unusable: %s", video, reason)

    def _usable(self, videos: Iterable[str]) -> list[str]:
        """Return the usable videos among ``videos``, logging a WARNING for each one skipped."""
        usable = []
        for video in videos:
            if self.is_usable(video):
                usable.append(video)
            else:
                logger.warning(
                    "Skipping %s: its pose file is unusable: %s",
                    video,
                    self._unusable_videos[video],
                )
        return usable

    def is_trainable(self, video: str) -> bool:
        """Return whether a video's labels are used for training.

        A video is trained on when its pose file is usable and it is not
        excluded from training. Label counts that decide whether training can
        run, or that report what was trained on, count only these videos.

        Args:
            video: Video filename.
        """
        return self.is_usable(video) and not self._settings_manager.is_video_excluded(video)

    def unusable_videos_notice(self) -> UnusableNotice | None:
        """Summarize the unusable videos for the user, flagging those with annotations.

        Returns:
            The notice, or None when every video is usable.
        """
        annotated = {
            video for video in self._unusable_videos if self._annotation_store.has_document(video)
        }
        return unusable_videos_notice(self._unusable_videos, annotated)

    def warn_unusable_videos(self) -> None:
        """Log one WARNING summarizing the unusable videos, for command-line tools.

        Does nothing when every video is usable.
        """
        notice = self.unusable_videos_notice()
        if notice is not None:
            logger.warning("%s", notice.as_text())

    def mismatched_labels_notice(self) -> UnusableNotice | None:
        """Summarize the videos whose labels can't be read or don't fit their pose file.

        Knows the videos whose labels were counted, as :meth:`counts` does for all of them.

        Returns:
            The notice, or None when there is none that isn't excluded from training.
        """
        return mismatched_labels_notice(
            {
                video: reason
                # a copy: BALE's workers count labels too
                for video, reason in dict(self._label_mismatches).items()
                if self.is_trainable(video)
            }
        )

    def prepare_label_counts(self, progress: Callable[[int, int], None] | None = None) -> None:
        """Count the labels of every video of a format 2 project, and cache the counts.

        The counts leave out frames where the animal is missing from the pose, so the first
        time each labeled video's pose file is read. The project loader does this in its
        thread; otherwise the first behavior shown would do it in the GUI's.

        Args:
            progress: Called with (videos counted, videos in all).
        """
        if self.label_format == 1:
            return
        videos = self._video_manager.videos
        with self._label_counts_cache:
            for done, video in enumerate(videos, start=1):
                self._label_counts_v2(video, self.training_label_filter)
                if progress is not None:
                    progress(done, len(videos))

    def label_mismatch(self, video: str) -> str | None:
        """Return why a video's labels can't be used, or None if they can.

        Labels that name another pose file than the one in the project belong to other
        animals or frames, so nothing may learn from them. Cheap once the labels are counted.

        Args:
            video: Video filename.
        """
        if self.label_format == 1 or video not in self._video_manager.videos:
            return None
        self._label_counts_v2(video, self.training_label_filter)
        return self._label_mismatches.get(video)

    def unsupported_behaviors_notice(self) -> UnusableNotice | None:
        """Summarize the behaviors whose names label files can't hold, for the user.

        Returns:
            The notice, or None when there is none.
        """
        return unsupported_behaviors_notice(
            [b for b in self._settings_manager.behavior_names if not is_valid_behavior_name(b)]
        )

    def skipped_training_notice(self, behaviors: Iterable[str]) -> UnusableNotice | None:
        """Summarize the labeled videos a training run left out.

        Args:
            behaviors: The behaviors (or classes) trained.

        Returns:
            The notice, or None when every video that has labels for any of ``behaviors``,
            and is not excluded from training, has a usable pose file its labels fit.
        """
        behaviors = list(behaviors)
        reasons = {**self._training_skipped, **self._unusable_videos}
        skipped = [
            video
            for video in self._video_manager.videos
            if video in reasons
            and not self._settings_manager.is_video_excluded(video)
            and any(has_labels(self.load_counts(video, b)) for b in behaviors)
        ]
        return skipped_training_notice(skipped, reasons)

    def prepare_poses(self, progress: Callable[[int, int], None]) -> None:
        """Convert every usable legacy pose file that is not yet in the conversion cache.

        Conversion otherwise happens the first time a video's pose is opened;
        running this first moves that cost into the process pool (when the
        project has one) ahead of use. A video whose pose cannot be converted
        is marked unusable. Unified pose files need no conversion, so a project
        of unified files does nothing here.

        When a video is refused, its identities stop counting toward the project
        and the FeatureManager is rebuilt over the videos still usable, so the
        refused video no longer restricts the project's features.

        Args:
            progress: Called with ``(completed, total)`` after each legacy video.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("convert legacy pose files into the project")
        # A legacy file's hash keys its conversion. It is recorded in the pose
        # attribute cache beside the file's stat token, so an unchanged file
        # whose conversion exists is not read in full again on every open.
        cache_path = self._paths.pose_attribute_cache_file
        attribute_cache = pose_attribute_cache.load(cache_path)
        tokens: dict[str, str] = {}
        jobs: list[PoseConversionJobSpec] = []
        for video in self._video_manager.videos:
            if not self.is_usable(video):
                continue
            pose_path = self._video_manager.get_cached_pose_path(video)
            if is_legacy_pose_file(pose_path):
                known_hash = None
                try:
                    tokens[video] = pose_attribute_cache.pose_token(pose_path)
                except OSError:
                    # gone or unreadable since the scan: the job reports why
                    pass
                else:
                    known_hash = _cached_source_hash(
                        attribute_cache.get(video), tokens[video], pose_path.name
                    )
                jobs.append(
                    PoseConversionJobSpec(
                        video=video,
                        pose_path=pose_path,
                        cache_dir=self._paths.cache_dir,
                        known_hash=known_hash,
                    )
                )
        if not jobs:
            return

        logger.info("Preparing %d legacy pose files", len(jobs))
        if self._process_pool is not None:
            futures = [self._process_pool.submit(convert_pose, job) for job in jobs]
            outcomes = (future.result() for future in as_completed(futures))
        else:
            outcomes = (convert_pose(job) for job in jobs)
        refused: list[str] = []
        hashes: dict[str, str] = {}
        try:
            for completed, (video, reason, source_hash) in enumerate(outcomes, start=1):
                if reason is not None:
                    self._mark_unusable(video, reason)
                    refused.append(video)
                elif source_hash is not None:
                    hashes[video] = source_hash
                progress(completed, len(jobs))
        finally:
            # also when a job raises part way, so the videos already refused
            # stop counting identities and restricting features
            if refused:
                self._drop_refused_videos(refused)
            _record_source_hashes(cache_path, attribute_cache, tokens, hashes)

    def _drop_refused_videos(self, videos: list[str]) -> None:
        """Recompute identity counts and features after videos became unusable mid-session.

        Args:
            videos: Videos just marked unusable.
        """
        for video in videos:
            self._scan_results[video]["error"] = self._unusable_videos[video]
            self._scan_results[video]["identity_count"] = 0
            self._video_manager.mark_unusable(video)
        self.refresh_feature_manager()

    @property
    def feature_manager(self) -> FeatureManager:
        """get the feature manager for this project"""
        return self._feature_manager

    @property
    def video_manager(self) -> VideoManager:
        """get the video manager for this project"""
        return self._video_manager

    @property
    def project_paths(self) -> ProjectPaths:
        """get the project paths object for this project"""
        return self._paths

    @property
    def cache_format(self) -> CacheFormat:
        """Get the feature cache format for this project.

        Returns:
            The configured ``CacheFormat``. The setting is written to
            ``project.json`` on first open, so only a project opened read-only
            before it was ever opened for writing reads an absent value. Falls
            back to ``CacheFormat.HDF5`` for absent and unrecognized values.
        """
        raw = self._settings_manager.project_settings.get("settings", {}).get(
            CACHE_FORMAT_KEY, CacheFormat.HDF5.value
        )
        try:
            return CacheFormat(raw)
        except ValueError:
            logger.error(
                "Unrecognized cache_format value %r in project.json; falling back to HDF5", raw
            )
            return CacheFormat.HDF5

    def clear_feature_cache(self) -> None:
        """Delete all feature cache files for every identity in the project.

        Removes HDF5 and Parquet cache files from each per-identity directory
        under the features directory. The directories themselves are preserved.
        The new format will be written on the next cache miss.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("clear the feature cache")
        from jabs.io.feature_cache import clear_cache

        feature_dir = self._paths.feature_dir
        if not feature_dir.exists():
            return
        for video_dir in feature_dir.iterdir():
            if not video_dir.is_dir():
                continue
            for sub in video_dir.iterdir():
                if not sub.is_dir():
                    continue
                try:
                    int(sub.name)
                    # sub is an identity directory (flat layout: features/<video>/<id>)
                    clear_cache(sub)
                except ValueError:
                    # sub is a pose-hash directory (hash layout: features/<video>/<hash>/<id>)
                    for identity_dir in sub.iterdir():
                        if identity_dir.is_dir():
                            clear_cache(identity_dir)

        self.invalidate_feature_cache_status()

    @property
    def feature_cache_status(self) -> Mapping[str, VideoFeatureCacheStatus]:
        """Feature cache status per video, as far as it is currently known.

        Videos that have not been scanned are absent. Use
        :meth:`refresh_feature_cache_status` to scan one video, or
        :func:`~jabs.project.scan_project_feature_cache` (off the main thread in
        the GUI) followed by :meth:`set_feature_cache_status` for the whole
        project.
        """
        return self._feature_cache_status

    def set_feature_cache_status(self, statuses: Mapping[str, VideoFeatureCacheStatus]) -> None:
        """Replace the stored feature cache status.

        Args:
            statuses: Per-video status, keyed by video filename, as returned by
                :func:`~jabs.project.scan_project_feature_cache`.
        """
        self._feature_cache_status = dict(statuses)

    def refresh_feature_cache_status(self, video: str) -> VideoFeatureCacheStatus:
        """Re-scan one video's feature cache and store the result.

        Args:
            video: Video filename.

        Returns:
            The video's current cache status.
        """
        status = scan_project_video_feature_cache(self, video)
        self._feature_cache_status[video] = status
        return status

    def invalidate_feature_cache_status(self, videos: Iterable[str] | None = None) -> None:
        """Discard stored cache status so it is re-scanned when next needed.

        Call this after anything writes to or removes from the feature cache
        (feature extraction during training or classification, clearing the
        cache) so later queries do not act on stale information.

        Args:
            videos: Videos to forget, or ``None`` to forget every video.
        """
        if videos is None:
            self._feature_cache_status.clear()
            return
        for video in videos:
            self._feature_cache_status.pop(video, None)

    def videos_missing_window_features(
        self,
        window_size: int,
        *,
        videos: Iterable[str] | None = None,
        identities: Mapping[str, Collection[int]] | None = None,
        cm_units: bool | None = None,
    ) -> list[str]:
        """Return videos whose cached features do not cover a window size.

        Features for these videos would be computed on demand (and cached) the
        next time they are needed. Videos with no stored status are scanned
        here, so the answer does not depend on a project-wide scan having run.

        Args:
            window_size: Window size the features are needed for.
            videos: Videos to check; defaults to every video in the project.
                Ignored when ``identities`` is given.
            identities: Per-video identities that need features, which also
                selects the videos to check. Use this when only some identities
                matter (training only reads features for labeled identities).
                When omitted, every identity of each video must have the window
                size cached.
            cm_units: Whether the run will request cm units. A cache built in the
                other unit is discarded and recomputed, so it does not count as
                cached. ``None`` skips the unit check.

        Returns:
            The subset of checked videos needing feature computation, in the
            order they were checked.
        """
        if identities is not None:
            to_check: list[str] = list(identities)
        elif videos is not None:
            to_check = list(videos)
        else:
            to_check = list(self._video_manager.videos)

        missing: list[str] = []
        # an unusable video is never trained or classified, so needs no features
        for video in filter(self.is_usable, to_check):
            status = self._feature_cache_status.get(video)
            if status is None:
                status = self.refresh_feature_cache_status(video)
            required = identities.get(video) if identities is not None else None
            # cm units are only used for a video whose pose file provides the
            # scale factor; without one, features are computed in pixels whatever
            # the setting says
            expects_cm = (
                cm_units and self._video_manager.video_has_cm_per_pixel(video)
                if cm_units is not None
                else None
            )
            if not status.has_window_features(window_size, required, expects_cm=expects_cm):
                missing.append(video)
        return missing

    def labeled_identities(self, behaviors: Collection[str]) -> dict[str, set[int]]:
        """Map each annotated video to the identities labeled for any behavior.

        Mirrors what the training feature collectors actually read: an identity
        with no labels for the requested behaviors that :attr:`training_label_filter`
        accepts contributes no training rows, so its features are never extracted.

        Args:
            behaviors: Behavior names to consider.

        Returns:
            Mapping of video filename to labeled identity indexes. Videos with no
            labels for any of ``behaviors`` are omitted.
        """
        wanted = set(behaviors)
        labeled: dict[str, set[int]] = {}
        for video in self._video_manager.videos:
            document = self.load_label_document(video)
            if document is None:
                continue
            identities = {
                run.identity
                for run in document.runs(label_filter=self._training_label_filter)
                if run.behavior in wanted
            }
            if identities:
                labeled[video] = identities
        return labeled

    def get_derived_file_paths(self, video_name: str) -> list[Path]:
        """Return a list of paths for files derived from a given video.

        Includes:
          - all files under features/<video base name>/** (recursive)
          - all files under cache/convex_hulls/<video base name>/** (recursive; written
            by older JABS versions)
          - cache/<video base name>_pose_est_v*_cache.h5 (old pose reader caches)
          - cache/converted/<video base name>.<hash>-<version>.h5 (converted
            legacy pose files in the project cache; the per-user cache is not
            touched)
          - predictions/<video base name>.h5
          - annotations/<video base name>.json

        Excludes:
          - video file
          - pose file

        Args:
            video_name: File name (or key) of the video in this project.

        Returns:
            List of pathlib.Path objects for all related files.
        """
        paths: list[Path] = []
        base = Path(video_name).with_suffix("").name

        # Feature files (recursive under features/<base>/)
        feature_root = self._paths.feature_dir / base
        if feature_root.exists():
            for p in feature_root.rglob("*"):
                if p.is_file():
                    paths.append(p)

        # Convex hulls cached by older JABS versions (recursive under
        # cache/convex_hulls/<base>/)
        if self._paths.cache_dir is not None:
            ch_root = self._paths.cache_dir / "convex_hulls" / base
            if ch_root.exists():
                for p in ch_root.rglob("*"):
                    if p.is_file():
                        paths.append(p)

            # Caches of the old pose readers: cache/<base>_pose_est_v*_cache.h5
            for p in self._paths.cache_dir.glob(f"{base}_pose_est_v*_cache.h5"):
                paths.append(p)

            # Converted legacy pose files: cache/converted/<base>.<hash>-<version>.h5,
            # matched exactly so video "a" does not claim video "a.2"'s copies
            converted_name = re.compile(re.escape(base) + _CONVERTED_NAME)
            converted_dir = self._paths.cache_dir / _CONVERTED_DIR
            if converted_dir.is_dir():
                for p in converted_dir.iterdir():
                    if converted_name.fullmatch(p.name):
                        paths.append(p)

        # Predictions file: predictions/<base>.h5
        prediction = self._paths.prediction_file(video_name)
        if prediction.exists():
            paths.append(prediction)

        # Annotation file
        if self._annotation_store.has_document(video_name):
            paths.append(self._annotation_store.document_path(video_name))

        return paths

    @property
    def labeler(self) -> str:
        """The name of the person labeling: :attr:`editor`'s user.

        Format 1 files record it as ``labeler`` on every save.
        """
        return self._editor.user

    @property
    def editor(self) -> Editor:
        """Who label edits made through the project are attributed to."""
        return self._editor

    @editor.setter
    def editor(self, editor: Editor) -> None:
        self._editor = editor
        self._video_manager.editor = editor

    @property
    def label_format(self) -> int:
        """The project's label format: 1 (``jabs/annotations``) or 2 (``jabs/labels``)."""
        return self._annotation_store.label_format

    @property
    def training_label_filter(self) -> LabelFilter:
        """Which labels training uses, and the label counts that enable it.

        By default AI labels no person has confirmed are left out.
        """
        return self._training_label_filter

    @training_label_filter.setter
    def training_label_filter(self, label_filter: LabelFilter) -> None:
        self._training_label_filter = label_filter

    def _sync_label_mode(self) -> None:
        """Tell the label store whether the project is multi-class now."""
        self._annotation_store.exclusive = (
            self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        )

    def load_label_document(self, video: str) -> LabelDocument | None:
        """Load a video's labels as a document, in either label format.

        A format 1 document is converted through ``from_v1``, so its labels are legacy.

        Args:
            video: The video filename.

        Returns:
            The document, or None if the video has no labels.

        Raises:
            ValueError: If the video is not in the project.
            jabs.io.labels.LabelFormatError: If the stored labels are invalid.
        """
        video = Path(video).name
        self._video_manager.check_video_name(video)
        self._sync_label_mode()
        return self._annotation_store.load_labels(video)

    @property
    def session_tracker(self) -> SessionTracker | None:
        """get the session tracker for this project"""
        return self._session_tracker

    @property
    def read_only(self) -> bool:
        """Whether the project was opened read-only."""
        return self._read_only

    @property
    def label_format_status(self) -> LabelFormatStatus:
        """The project's label format, and any label migration left unfinished, at open."""
        return self._label_format_status

    def _check_writable(self, action: str) -> None:
        """Raise if the project was opened read-only.

        Args:
            action: What the caller was about to do, completing "Cannot ...".

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        if self._read_only:
            raise ProjectReadOnlyError(f"Cannot {action}: the project was opened read-only.")

    @staticmethod
    def is_valid_project_directory(directory: Path) -> bool:
        """Check if a directory is a valid JABS project directory.

        Currently just checks for the existence of the jabs directory and project.json file. This can be
        called before initializing a Project object, which will create these files if they do not exist which
        might not be desired behavior for tools that expect to operate on an existing JABS project directory.

        Args:
            directory: Path to the directory to check.

        Returns:
            True if the directory is a valid JABS project directory, False otherwise.
        """
        try:
            paths = ProjectPaths(directory)
            if not paths.jabs_dir.exists() or not paths.project_file.exists():
                return False
        except (ValueError, FileNotFoundError):
            return False

        return True

    def load_pose_est(self, video_path: Path) -> PoseLike:
        """return a PoseLike object for a given video path

        Args:
            video_path: pathlib.Path containing location of video file

        Returns:
            PoseLike object for the video's pose file

        Raises:
            ValueError: if video no in project or it does not have post
                file
        """
        # ensure this video path is for a valid project video
        video_filename = Path(video_path).name
        self._video_manager.check_video_name(video_filename)

        return open_pose_file(
            self._video_manager.get_cached_pose_path(video_filename),
            self._paths.cache_dir,
            read_only_cache=self._read_only,
        )

    def save_annotations(
        self, annotations: VideoLabels, pose: PoseLike | None, *, lock_timeout: float | None = None
    ) -> SavedLabels:
        """Save a video's labels.

        In label format 1 the format 1 document is written as it always has been, with the
        blocks fragmented by the pose's identity mask.

        In label format 2 the save is a compare-and-swap. If someone else saved the video
        since its labels were loaded, the two are merged frame by frame against the labels
        as last loaded or saved: a person's label is kept over an agent's, and otherwise
        these labels. The other version of anything that genuinely conflicted is written to
        ``jabs/label-conflicts/`` for review, and ``annotations`` continues from the merged
        labels.

        Args:
            annotations: The video's labels.
            pose: The video's pose. In format 1 its identity mask fragments the saved
                blocks; in format 2 the labels record its pose hash. None only when the pose
                cannot be opened, as for a rename in a video whose pose is unusable; a pose
                whose ``data_hash`` is None keeps the hash the labels have.
            lock_timeout: Seconds to wait for a program that is saving the video, or None
                for the usual time. 0 tries once. Not used in format 1, which has no locks.

        Returns:
            What was saved, and whether it was merged with someone else's labels.

        Raises:
            OSError: If the labels can't be written, or if the project folder is gone.
            ProjectReadOnlyError: If the project was opened read-only.
            PoseConflictError: If the labels name a pose other than ``pose``, or labels
                saved meanwhile were made against another pose. Nothing is saved; in the
                second case these labels are written to ``jabs/label-conflicts/``.
            LabelStoreBusy: If another program holds the video's lock for too long.
        """
        self._check_writable("save labels")
        self._check_project_folder()
        if self.label_format == 1:
            document = self._annotation_document(annotations, pose)
            self._save_annotation_documents({annotations.filename: document})
            annotations.version = self._annotation_store.label_version(annotations.filename)
            self._settings_manager.keep_labeled_behaviors(annotations.labeled_behaviors())
            return SavedLabels(None, merged=False, conflicts=[])
        saved = self._save_label_document(annotations.document, pose, lock_timeout)
        if saved.document is not annotations.document:
            annotations.replace_document(
                saved.document, pose.identity_index_to_display if pose is not None else None
            )
        self._settings_manager.keep_labeled_behaviors(saved.document.behaviors())
        return saved

    def save_label_document(
        self, document: LabelDocument, pose: PoseLike | None = None
    ) -> SavedLabels:
        """Save a format 2 document, merging it with labels saved since it was loaded.

        For code that changes a document directly, such as a project merge. The rules are
        those of :meth:`save_annotations`.

        Args:
            document: The labels. Its ``version`` and ``base`` say what it was loaded
                from; a new document has neither.
            pose: The video's pose, whose hash the labels record, or None to keep the hash
                they have.

        Returns:
            What was saved.

        Raises:
            ValueError: In a format 1 project.
            PoseConflictError: As for :meth:`save_annotations`.
        """
        self._check_writable("save labels")
        self._check_project_folder()
        if self.label_format == 1:
            raise ValueError("save_label_document needs a project in label format 2")
        saved = self._save_label_document(document, pose)
        self._settings_manager.keep_labeled_behaviors(saved.document.behaviors())
        return saved

    def _check_project_folder(self) -> None:
        """Raise if the project folder is gone: saving would create it again elsewhere."""
        if not self._paths.jabs_dir.is_dir():
            raise FileNotFoundError(
                errno.ENOENT, "The project was moved or deleted", str(self._paths.jabs_dir)
            )

    def _save_label_document(
        self, document: LabelDocument, pose: PoseLike | None, lock_timeout: float | None = None
    ) -> SavedLabels:
        """Save a format 2 document, merging with labels someone else saved meanwhile."""
        self._sync_label_mode()
        document.exclusive = self._annotation_store.exclusive
        pose_hash = None if pose is None else pose.data_hash
        if pose_hash is not None:
            self._stamp_pose(document, pose_hash)
        merged_with: LabelDocument | None = None
        conflicts: list[MergeConflict | AnnotationMergeConflict | EditorMergeConflict] = []
        for _attempt in range(_SAVE_ATTEMPTS):
            try:
                self._annotation_store.save_labels(document, lock_timeout=lock_timeout)
            except AnnotationConflict as conflict:
                if conflict.current is None:
                    # there is nothing to merge with, so all of these labels are saved again
                    logger.warning(
                        "The label file of %s was deleted while its labels were open; saving "
                        "it again",
                        document.video,
                    )
                    document.version = ABSENT
                    document.base = None
                    continue
                document, found = self._merge_after_conflict(document, conflict.current, pose)
                document.version = conflict.version
                merged_with = conflict.current
                conflicts.extend(found)
                continue
            self._settings_manager.update_version()
            return SavedLabels(
                document,
                merged=merged_with is not None,
                conflicts=conflicts,
                merged_with=merged_with,
            )
        raise AnnotationConflict(
            document.video, None, self._annotation_store.label_version(document.video)
        )

    def _stamp_pose(self, document: LabelDocument, pose_hash: str) -> None:
        """Record the pose hash in labels that have none, and refuse labels of another pose.

        Raises:
            PoseConflictError: If the labels name a different pose.
        """
        if document.pose is None:
            document.pose = pose_hash
        elif document.pose != pose_hash:
            raise PoseConflictError(document.video, document.pose, pose_hash)

    def _merge_after_conflict(
        self, ours: LabelDocument, theirs: LabelDocument, pose: PoseLike | None
    ) -> tuple[LabelDocument, list[MergeConflict | AnnotationMergeConflict | EditorMergeConflict]]:
        """Merge an open document with the labels saved since it was loaded.

        Args:
            ours: The open document.
            theirs: The stored labels.
            pose: The video's pose, or None if it can't be opened.

        Returns:
            The merged document, based on the stored labels, and the conflicts the merge
            resolved.

        Raises:
            PoseConflictError: If the stored labels were made against another pose. The
                open document is written to ``jabs/label-conflicts/`` first.
        """
        if theirs.pose is None and pose is not None and pose.data_hash is not None:
            # a hash JABS would have written must not stop the merge
            theirs.pose = pose.data_hash
        result = merge3(ours.base, ours, theirs)
        if result.pose_conflict is not None:
            path = self._write_label_conflict(ours)
            raise PoseConflictError(
                ours.video,
                ours.pose,
                theirs.pose,
                message=(
                    f"The labels of {ours.video} were saved meanwhile against a different pose, "
                    f"so these labels were not saved. They are in {path}."
                ),
            )
        found = [
            c
            for c in result.conflicts
            if isinstance(c, MergeConflict | AnnotationMergeConflict | EditorMergeConflict)
        ]
        if found:
            ours_lost, theirs_lost = _losing_sides(result.document, found)
            kept_aside = []
            if ours_lost:
                kept_aside.append(self._write_label_conflict(ours, "this-session"))
            if theirs_lost:
                kept_aside.append(self._write_label_conflict(theirs, "saved-meanwhile"))
            logger.warning(
                "%d label conflict(s) in %s with labels saved meanwhile; kept a person's over an "
                "agent's and otherwise this session's. The version that lost is in %s",
                len(found),
                ours.video,
                ", ".join(str(path) for path in kept_aside),
            )
        merged = result.document
        merged.base = theirs.snapshot()
        return merged, found

    def format_1_labels_replaced(self, annotations: VideoLabels) -> bool:
        """Return whether another program saved a video's labels in a format 1 project.

        A format 1 save writes the whole file without checking that, so it would replace the
        other program's labels. In format 2 a save merges them, and this is always False.

        Args:
            annotations: The video's labels, as loaded or last saved in this session.

        Raises:
            OSError: If the label file can't be read.
        """
        return self.label_format == 1 and annotations.version != (
            self._annotation_store.label_version(annotations.filename)
        )

    def set_aside_labels(self, annotations: VideoLabels) -> Path:
        """Write labels that can't be saved to ``jabs/label-conflicts/``, so they aren't lost.

        Args:
            annotations: The video's labels.

        Returns:
            The file written, in label format 2 whatever the project's format.

        Raises:
            OSError: If it can't be written, or if the project folder is gone.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("save labels")
        self._check_project_folder()
        return self._write_label_conflict(annotations.document, "not-saved")

    def _write_label_conflict(self, document: LabelDocument, side: str = "this-session") -> Path:
        """Write a version of a video's labels to ``jabs/label-conflicts/`` for review.

        A save that is tried again can end here with the same labels each time, which are
        then written once.

        Args:
            document: The version to keep for review.
            side: Which version it is, for the file name.

        Returns:
            The file, which can be one written before.
        """
        directory = self._paths.label_conflicts_dir
        directory.mkdir(parents=True, exist_ok=True)
        stem = Path(document.video).stem
        text = encode_jsonl(document)
        for written in directory.glob(f"{glob.escape(stem)}-*-{side}.jsonl"):
            if written.read_text(encoding="utf-8") == text:
                return written
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / f"{stem}-{stamp}-{side}.jsonl"
        path.write_text(text, encoding="utf-8")
        return path

    def _annotation_document(self, annotations: VideoLabels, pose: PoseLike | None) -> dict:
        """Serialize a video's labels as they are saved, with the project metadata and labeler."""
        video_filename = annotations.filename
        document = annotations.as_dict(
            pose,
            project_metadata=self.settings_manager.project_metadata,
            video_metadata=self.settings_manager.video_metadata(video_filename),
        )
        document["labeler"] = self.labeler
        return document

    def check_not_migrated(self) -> None:
        """Raise if another session migrated the project's labels since this one opened it.

        This session then no longer sees the labels, and must not change them, or anything
        that goes with them.

        Raises:
            ProjectMigratedError: If the project was opened in label format 1 and is now in
                format 2.
        """
        if self.label_format == 1 and self._paths.labels_dir.exists():
            raise ProjectMigratedError(
                "The project's labels were migrated to label format 2 by another session, so "
                "this change was not saved. Open the project again to keep labeling."
            )

    def _save_annotation_documents(self, documents: Mapping[str, dict]) -> None:
        """Save serialized format 1 documents, keyed by video filename.

        Raises:
            ProjectMigratedError: If another session migrated the project to label
                format 2 while this one had it open. Nothing is saved.
        """
        if documents:
            self.check_not_migrated()
        for video, document in documents.items():
            self._annotation_store.save_document(video, document)
        if documents:
            # update app version saved in project metadata if necessary
            self._settings_manager.update_version()

    def get_project_defaults(self):
        """obtain the default per-behavior settings

        Returns:
            dictionary of project settings
        """
        return self.settings_by_capabilities(
            self._feature_manager.capabilities,
            self._feature_manager.static_objects,
            self._feature_manager.distance_unit,
            single_mouse=self._feature_manager.single_mouse,
        )

    def _save_project_defaults(self) -> None:
        """Write the per-behavior defaults to project.json if they have changed."""
        defaults = self.get_project_defaults()
        if self._settings_manager.project_settings.get("defaults") != defaults:
            self._settings_manager.save_project_file({"defaults": defaults})

    def refresh_feature_manager(self) -> None:
        """Rebuild the FeatureManager from the project's current set of videos.

        The FeatureManager derives the project's capabilities -- the pose
        capabilities every usable video provides, the static objects common to
        every video, whether cm units are available, and the enabled extended
        features -- once, from the videos
        present when the project was opened. Removing a video (the GUI's
        "Prune Project" action) leaves those values describing a video set that
        no longer exists, so callers that change the video set must call this
        afterwards.

        The rebuild reuses the metadata collected by the project scan, so it
        re-reads no pose files. Because pruning can only remove constraints, a
        capability can be gained here but never lost. A default can still change
        either way: pruning the last multi-mouse video makes the project
        single-mouse, which turns the social default off. The refreshed defaults
        are written to project.json when they change, which is what reopening the
        project would do anyway.

        Only removals are supported: the current videos must be a subset of the
        ones scanned when the project was opened. Videos added to the directory
        after that are picked up by reopening the project.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("save the project's default settings")
        self._feature_manager = FeatureManager(
            self._paths,
            self._video_manager.videos,
            self._video_manager,
            scan_results=self._scan_results,
        )
        self._save_project_defaults()

    @staticmethod
    def settings_by_capabilities(
        capabilities: AbstractSet[PoseCapability],
        static_objects: AbstractSet[str] | None = None,
        distance_unit: ProjectDistanceUnit = ProjectDistanceUnit.PIXEL,
        *,
        single_mouse: bool = False,
    ) -> dict:
        """Obtain default per-behavior settings for a set of pose capabilities.

        Args:
            capabilities: Pose capabilities available (for a project, the
                intersection over its usable videos).
            static_objects: Names of the static objects available; each landmark
                object is enabled when it is among them.
            distance_unit: Distance unit for the settings.
            single_mouse: True when every video holds at most one mouse. Social
                features then default to off even if the pose format supports
                them: with one mouse they are constant (no other animal to
                measure), so they add columns without adding information. In
                binary mode they can still be turned on per behavior; multi-class
                mode always uses these defaults.

        Returns:
            Dictionary of default per-behavior settings.
        """
        if static_objects is None:
            static_objects = set()

        return {
            "cm_units": distance_unit == ProjectDistanceUnit.CM,
            "window_size": fe.DEFAULT_WINDOW_SIZE,
            "social": PoseCapability.SOCIAL in capabilities and not single_mouse,
            "static_objects": {
                obj: obj in static_objects
                for obj in fe.landmark_features.LandmarkFeatureGroup.feature_map
            },
            "segmentation": PoseCapability.SEGMENTATION in capabilities,
            "window": True,
            "fft": True,
            "balance_labels": False,
            "symmetric_behavior": False,
        }

    def _classifier_path(self, behavior: str | None = None) -> Path:
        """Return the path the current classifier mode saves its classifier to.

        Args:
            behavior: Behavior name for binary classifiers. Ignored in multi-class mode.

        Returns:
            Path to the classifier file.

        Raises:
            ValueError: If binary mode is active and no behavior name is provided.
        """
        return self._paths.classifier_file(behavior, self.settings_manager.classifier_mode)

    def saved_classifier_info(self, behavior: str | None = None) -> TrainedClassifierInfo | None:
        """Describe the classifier saved for a behavior, without loading its model.

        The description includes the classifier type, the settings and ``FEATURE_VERSION``
        it was trained with, and the JABS version that saved it. If a newer pickle from an
        earlier release is saved beside the classifier, the pickle is loaded, because
        :meth:`load_classifier` uses the classifier only if the pickle can't be loaded.

        Args:
            behavior: Behavior name for binary classifiers. Ignored in multi-class mode,
                where the project has one classifier.

        Returns:
            The description, or None if no classifier is saved, or if the one in use is a
            pickle from an earlier release (``jabs-cli export-classifier`` converts it),
            or if the file cannot be read.

        Raises:
            ValueError: If binary mode is active and no behavior name is provided.
        """
        # Imported here rather than at module scope because jabs.classifier
        # imports jabs.project, so a top-level import would be circular.
        from jabs.classifier import Classifier, MultiClassClassifier

        # newest first, which is the order load_classifier tries them in
        files = saved_classifier_files(self._classifier_path(behavior))
        if len(files) == 2 and files[0].suffix == LEGACY_CLASSIFIER_SUFFIX:
            multiclass = self.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
            load = MultiClassClassifier.from_file if multiclass else Classifier.from_file
            try:
                load(files[0])
            except Exception as e:
                logger.warning("Unable to load classifier %s: %s", files[0], e)
                files = files[1:]
        if not files or files[0].suffix == LEGACY_CLASSIFIER_SUFFIX:
            return None
        try:
            return read_classifier_info(files[0])
        except Exception as e:
            # reading a damaged file raises other errors too, e.g. KeyError
            logger.warning("Unable to read classifier %s: %s", files[0], e)
            return None

    @staticmethod
    def _load_saved_classifier(
        path: Path, load: Callable[[Path], _T]
    ) -> tuple[Path, _T, Exception | None] | None:
        """Load a saved classifier from ``path`` or from an older pickle of it.

        Both files exist when an earlier JABS release trained the classifier again after
        this one saved it, or when ``jabs-cli export-classifier`` converted the pickle in
        place. The newer one is tried first, and the other if it cannot be loaded, since
        a copy can reorder their modification times.

        Args:
            path: Path the classifier is saved to.
            load: Loads the classifier from a file.

        Returns:
            The file loaded, what ``load`` returned, and the error if a newer file could
            not be loaded, or None if neither file exists.

        Raises:
            Exception: Whatever ``load`` raised for the newer file, if neither loads.
        """
        errors: list[Exception] = []
        for file in saved_classifier_files(path):
            try:
                return file, load(file), errors[0] if errors else None
            except Exception as e:
                logger.warning("Unable to load classifier %s: %s", file, e)
                errors.append(e)
        if errors:
            raise errors[0]
        return None

    def save_classifier(
        self,
        classifier: "ClassifierProtocol",
        behavior: str | None = None,
    ) -> None:
        """Save the classifier for the current classifier mode.

        Replaces a pickle of the classifier left by an earlier release.

        Args:
            classifier: Classifier to save.
            behavior: Behavior name for binary classifiers. Ignored in multi-class mode.

        Raises:
            ValueError: If binary mode is active and no behavior name is provided.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("save a classifier")
        classifier_path = self._classifier_path(behavior)
        classifier.save(classifier_path)
        classifier_path.with_suffix(LEGACY_CLASSIFIER_SUFFIX).unlink(missing_ok=True)

        # update app version saved in project metadata if necessary
        self._settings_manager.update_version()

    def load_classifier(
        self,
        classifier: "ClassifierProtocol",
        behavior: str | None = None,
        on_outdated: Callable[[], None] | None = None,
    ) -> bool:
        """Load cached classifier for the current classifier mode.

        Args:
            classifier: Classifier to load into.
            behavior: Behavior name for binary classifiers. Ignored in multi-class mode.
            on_outdated: Called when an older file was loaded because the newest one
                could not be.

        Returns:
            True if load is successful; False if there is no saved classifier.

        Raises:
            ClassifierFeatureVersionError: If the saved classifier was trained on
                another feature version, so the caller can tell the user to retrain.
            ValueError: If binary mode is active and no behavior name is provided.
            Exception: Whatever else made the saved classifier fail to load, such as
                a damaged file.
        """
        loaded = self._load_saved_classifier(self._classifier_path(behavior), classifier.load)
        if loaded is None:
            return False
        if loaded[2] is not None and on_outdated is not None:
            on_outdated()
        return True

    def save_predictions(
        self,
        pose_est: PoseLike,
        video_name: str,
        predictions: dict[int, np.ndarray],
        probabilities: dict[int, np.ndarray],
        behavior: str,
        classifier: "ClassifierProtocol",
        postprocessed_predictions: dict[int, np.ndarray] | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        """Save predictions for a video in the project folder.

        Args:
            pose_est: PoseLike object for the video.
            video_name: name of the video these predictions correspond to.
            predictions: dict mapping identity to a 1D numpy array of predicted labels.
            probabilities: same structure as `predictions` but with floating-point values.
            behavior: string behavior name.
            classifier: Classifier object used to generate the predictions.
            postprocessed_predictions: dict mapping identity to a 1D numpy array of predicted labels after
                post-processing has been applied. If provided, these will be saved alongside the
                raw predictions.
            class_names: Optional ordered class names for multiclass predictions.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("save predictions")
        output_path = self._paths.prediction_file(video_name)

        # allocate numpy arrays to write to h5 file
        prediction_labels = np.full(
            (pose_est.num_identities, pose_est.num_frames), -1, dtype=np.int8
        )
        # Probability shape is determined by mode, not by sniffing a sample
        # array: multi-class predictions (class_names provided) store one column
        # per class, binary predictions store a scalar per frame. Deciding from
        # class_names keeps the shape correct even when `probabilities` is empty
        # (e.g. a video with no identities to classify).
        prediction_prob: np.ndarray
        if class_names is not None:
            prediction_prob = np.zeros(
                (pose_est.num_identities, pose_est.num_frames, len(class_names)),
                dtype=np.float32,
            )
        else:
            prediction_prob = np.zeros_like(prediction_labels, dtype=np.float32)

        # Expected per-identity probability shape; checked explicitly before
        # assignment because allocating from class_names (rather than from the
        # array itself) means a mis-shaped input could otherwise broadcast
        # silently (e.g. (n_frames, 1) duplicated across classes).
        expected_prob_shape = prediction_prob.shape[1:]

        if postprocessed_predictions:
            postprocessed_labels = np.full(
                (pose_est.num_identities, pose_est.num_frames), -1, dtype=np.int8
            )
        else:
            postprocessed_labels = None

        # stack the numpy arrays
        for identity in predictions:
            identity_prob = probabilities[identity]
            if identity_prob.shape != expected_prob_shape:
                raise ValueError(
                    f"probability array for identity {identity} has shape "
                    f"{identity_prob.shape}, expected {expected_prob_shape}"
                )
            prediction_labels[identity] = predictions[identity]
            prediction_prob[identity] = identity_prob
            if postprocessed_predictions:
                postprocessed_labels[identity] = postprocessed_predictions[identity]

        # write to h5 file
        self._prediction_manager.write_predictions(
            behavior,
            output_path,
            prediction_labels,
            prediction_prob,
            pose_est,
            classifier,
            postprocessed_predictions=postprocessed_labels,
            class_names=class_names,
        )

        # update app version saved in project metadata if necessary
        self._settings_manager.update_version()

    def get_overlapping_behavior_label_videos(self) -> list[str]:
        """Return filenames of videos containing frames labeled with multiple behaviors.

        Scans every video in the project for annotation conflicts where a single
        identity has the same frame labeled BEHAVIOR for two or more behaviors
        simultaneously. Includes the reserved "None" behavior track, consistent
        with how classifier_utils.merge_labels() detects conflicts at training time.

        Returns:
            Sorted list of video filenames containing at least one overlap.
            An empty list means no conflicts exist.
        """
        conflicting: list[str] = []
        for video in self._video_manager.videos:
            # behavior labels need no pose, so an unusable video is checked too
            if (document := self.load_label_document(video)) is None:
                continue
            document.exclusive = True
            if document.validate():
                conflicting.append(video)
        return sorted(conflicting)

    def _other_behaviors_with_file_name(self, behavior: str, safe_name: str) -> list[str]:
        """Return the project's other behaviors whose files are named with a safe name.

        Case is ignored, because names that differ only in case are the same file on some
        file systems.

        Args:
            behavior: Behavior to leave out.
            safe_name: Safe name to look for.
        """
        return [
            other
            for other in self._settings_manager.behavior_names
            if other != behavior
            and (_safe_name_or_none(other) or "").casefold() == safe_name.casefold()
        ]

    def _other_behaviors_sharing_files(self, behavior: str) -> list[str]:
        """Return the project's other behaviors that use the same classifier files as one.

        Names that differ only in case share a file only on some file systems.

        Args:
            behavior: Behavior to leave out.
        """
        safe_name = _safe_name_or_none(behavior)
        if safe_name is None:
            return []

        def same_file(other_name: str, suffix: str) -> bool:
            """Return whether both names lead to one existing classifier file."""
            paths = [
                self._paths.classifier_dir / f"{name}{suffix}" for name in (safe_name, other_name)
            ]
            return all(path.exists() for path in paths) and paths[0].samefile(paths[1])

        return [
            other
            for other in self._other_behaviors_with_file_name(behavior, safe_name)
            if (other_name := to_safe_name(other)) == safe_name
            or any(same_file(other_name, suffix) for suffix in (".h5", LEGACY_CLASSIFIER_SUFFIX))
        ]

    def archive_behavior(self, behavior: str, *, busy_timeout: float = BUSY_TIMEOUT) -> None:
        """Archive a behavior.

        Moves every video's labels for this behavior into
        ``archive/<behavior>_<timestamp>.json.gz`` and deletes the behavior's
        classifier and predictions, unless another behavior's are stored under
        the same name. A multi-class classifier with a class for the behavior is
        moved to the archive too, and that class gets another name in the saved
        multi-class predictions, so that neither is taken for a later behavior with
        the same name. Every annotation document is read and edited in memory
        first, and the archive is written before any document is saved, so a
        failure part way cannot lose labels.

        A video whose pose file is unusable (or cannot be opened now) has its
        saved annotation document edited directly: labels do not need a pose.

        Args:
            behavior: behavior name
            busy_timeout: Seconds to keep trying while another program saves a video's labels
                in a format 2 project. 0 when called in the GUI's thread.

        Raises:
            AnnotationConflict: If a video's labels keep changing.
            LabelStoreBusy: If another program holds a video's lock for too long. As after a
                conflict, some videos may have lost the behavior's labels to the archive.
                Archiving the behavior again finishes it.
            jabs.io.labels.LabelFormatError: If a label file is damaged; nothing is changed.
            ProjectMigratedError: If another session migrated the project's labels.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("archive a behavior")
        self.check_not_migrated()
        safe_behavior = to_safe_name(behavior)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = self._paths.archive_dir / f"{safe_behavior}_{ts}.json.gz"
        # a rerun in the same second must not overwrite the first archive
        n = 1
        while archive_path.exists():
            n += 1
            archive_path = self._paths.archive_dir / f"{safe_behavior}_{ts}_{n}.json.gz"
        if self.label_format == 1:
            self._archive_labels_v1(behavior, archive_path)
        else:
            self._archive_labels_v2(behavior, archive_path, busy_timeout)

        # different names can share a classifier file and predictions, which are then kept
        # for the behavior that stays
        sharing = self._other_behaviors_sharing_files(behavior)
        if sharing:
            logger.warning(
                "Keeping the files saved as %r when archiving %r, because %r uses them too",
                safe_behavior,
                behavior,
                sharing[0],
            )

        # remove predictions, but never the shared multi-class group, which a behavior
        # named like it would point at. Unlike file names, group names always differ if
        # their case does.
        has_own_group = safe_behavior != to_safe_name(
            MULTICLASS_PREDICTION_KEY
        ) and safe_behavior not in map(_safe_name_or_none, sharing)
        # in multi-class mode "None" is the background class and not a behavior
        has_multiclass_class = behavior != MULTICLASS_NONE_BEHAVIOR
        for video in self._video_manager.videos:
            pred_file = self._paths.prediction_file(video)
            if not pred_file.exists():
                continue
            try:
                with h5py.File(pred_file, "r+") as hf:
                    if has_own_group and f"predictions/{safe_behavior}" in hf:
                        del hf[f"predictions/{safe_behavior}"]
                    if has_multiclass_class:
                        self._rename_prediction_class(hf, behavior, f"{behavior} (archived {ts})")
            except Exception as e:
                # The labels are archived by now, so finish removing the behavior. Reading a
                # damaged file raises other errors too, e.g. KeyError.
                logger.warning(
                    "Unable to remove the predictions for %r from %s: %s", behavior, pred_file, e
                )

        # remove classifier
        if not sharing:
            for suffix in (".h5", LEGACY_CLASSIFIER_SUFFIX):
                (self._paths.classifier_dir / f"{safe_behavior}{suffix}").unlink(missing_ok=True)
        if has_multiclass_class:
            self._archive_multiclass_classifier(behavior, ts)

        # save project file
        self._settings_manager.remove_behavior(behavior)

    def _archive_multiclass_classifier(self, behavior: str, timestamp: str) -> None:
        """Move the saved multi-class classifier to the archive if it has a behavior's class.

        It can't be used once the behavior is gone. Left in place, it would be used again as
        soon as another behavior got the same name, and predict the archived one. An older
        file beside it is moved too, so that it doesn't take its place.

        Args:
            behavior: Behavior that is being archived.
            timestamp: Text that makes the archived file's name unique.
        """
        # Imported here rather than at module scope because jabs.classifier
        # imports jabs.project, so a top-level import would be circular.
        from jabs.classifier import MultiClassClassifier

        files = saved_classifier_files(self._paths.classifier_dir / MULTICLASS_CLASSIFIER_FILENAME)
        newest_moved = False
        for path in files:
            try:
                if newest_moved:
                    behavior_names = [behavior]
                elif h5py.is_hdf5(path):
                    # reads the class names without the model, so it works for a classifier
                    # that can't be loaded here
                    behavior_names = read_classifier_info(path).behavior_names
                else:
                    behavior_names = MultiClassClassifier.from_file(path).behavior_names
                if behavior in behavior_names:
                    archived = self._paths.archive_dir / f"{path.stem}_{timestamp}{path.suffix}"
                    path.replace(archived)
                    newest_moved = newest_moved or path == files[0]
                    logger.info(
                        "Moved %s to %s, because %r was archived",
                        path,
                        archived,
                        behavior,
                    )
            except Exception as e:
                # the labels are archived by now, so finish removing the behavior
                logger.warning(
                    "Unable to archive %s, which may have a class for %r. Train it again before "
                    "giving another behavior that name: %s",
                    path,
                    behavior,
                    e,
                )

    def _renamed_v1_documents(self, old_name: str, new_name: str) -> dict[str, dict]:
        """Rename a behavior in every format 1 document in memory, and return the documents.

        Raises:
            KeyError: If a video has labels under both names.
        """
        to_save: dict[str, dict] = {}
        for video in self._video_manager.videos:
            if (stored := self._annotation_store.load_document(video)) is None:
                continue
            # one pose open at a time: each is closed before the next video's opens
            pose = self._open_pose_for_annotations(video)
            try:
                if pose is None:
                    edited = copy.deepcopy(stored.content)
                    rename_behavior_v1(edited, old_name, new_name)
                    edited["labeler"] = self.labeler
                    to_save[video] = edited
                else:
                    content = stored.content
                    if not is_valid_behavior_name(old_name):
                        # loaded labels can't hold the old name, so it is changed first
                        content = copy.deepcopy(content)
                        rename_behavior_v1(content, old_name, new_name)
                    labels = VideoLabels.load(content, pose)
                    labels.rename_behavior(old_name, new_name)
                    to_save[video] = self._annotation_document(labels, pose)
            finally:
                if pose is not None:
                    pose.close()
        return to_save

    def _rename_labels_v2(self, old_name: str, new_name: str) -> None:
        """Rename a behavior in every format 2 document, keeping every frame's editor.

        Every video is checked before any is saved, so a refusal changes nothing.

        Raises:
            KeyError: If a video has labels under both names.
        """
        to_rename: list[str] = []
        for video in self._video_manager.videos:
            document = self.load_label_document(video)
            if document is None or old_name not in document.behaviors(include_cleared=True):
                continue
            document.rename_behavior(old_name, new_name)  # raises before anything is saved
            to_rename.append(video)
        for video in to_rename:
            self.edit_label_document(video, lambda d: d.rename_behavior(old_name, new_name))
        if to_rename:
            self._settings_manager.update_version()

    def _archive_labels_v1(self, behavior: str, archive_path: Path) -> None:
        """Move a behavior's labels into an archive, in a format 1 project.

        Every document is edited in memory first, and the archive is written before any
        document is saved, so a failure part way cannot lose labels.
        """
        archived_labels: dict[str, dict] = {}
        to_save: dict[str, dict] = {}
        for video in self._video_manager.videos:
            if (stored := self._annotation_store.load_document(video)) is None:
                continue
            # one pose open at a time: each is closed before the next video's opens
            pose = self._open_pose_for_annotations(video)
            try:
                if pose is None:
                    annotations = copy.deepcopy(stored.content)
                else:
                    annotations = VideoLabels.load(stored.content, pose).as_dict(pose)
                # the behavior is keyed by its name as provided (not to_safe_name()) in
                # the archive. Both label sections are archived: the blocks masked to
                # frames where the identity has pose data, and the blocks unmasked.
                archived_labels[video] = pop_behavior_v1(annotations, behavior)
                if pose is None:
                    annotations["labeler"] = self.labeler
                    to_save[video] = annotations
                else:
                    to_save[video] = self._annotation_document(
                        VideoLabels.load(annotations, pose), pose
                    )
            finally:
                if pose is not None:
                    pose.close()

        # write the archive before any annotation document loses the behavior
        with gzip.open(archive_path, "wt") as f:
            json.dump(archived_labels, f, indent=2)
        self._save_annotation_documents(to_save)

    def _archive_labels_v2(self, behavior: str, archive_path: Path, busy_timeout: float) -> None:
        """Move a behavior's labels into an archive, in a format 2 project.

        The archive holds each video's removed tracks in the Hub document form, so it
        keeps who labeled every frame. It is written before any video's labels change.
        Each video is then changed and saved on its own, applying the removal again if
        someone saved the video meanwhile, so an archive that stopped part way can be run
        again: the second archive holds the videos that still had the behavior. If a
        removal took labels saved meanwhile, the archive is written again at once with what
        it took, so that the archive holds every label that was removed even if a later
        video can't be saved.
        """
        archived: dict[str, dict] = {}
        for video in self._video_manager.videos:
            document = self.load_label_document(video)
            if document is None or behavior not in document.behaviors(include_cleared=True):
                continue
            archived[video] = document.delete_behavior(behavior).to_dict()
        _write_label_archive(archive_path, archived)
        videos = list(archived)
        for video in videos:
            taken = self.edit_label_document(
                video, lambda d: d.delete_behavior(behavior), busy_timeout=busy_timeout
            )
            removed = None if taken.is_empty() else taken.to_dict()
            if removed == archived[video]:
                continue
            if removed is None:
                del archived[video]
            else:
                archived[video] = removed
            _write_label_archive(archive_path, archived)
        if videos:
            self._settings_manager.update_version()

    def edit_label_document(
        self,
        video: str,
        edit: Callable[[LabelDocument], _T],
        *,
        num_frames: int | None = None,
        busy_timeout: float = BUSY_TIMEOUT,
    ) -> _T:
        """Change a format 2 video's labels, applying the change again after a conflict.

        Unlike :meth:`save_annotations` this never merges. It is for a change that has to see
        what someone else saved meanwhile: an undo, which must not replace later work, or a
        mechanical transform such as a rename.

        Args:
            video: The video.
            edit: Changes the document it is given, and can refuse by raising. Called again
                on the stored labels if someone saved them meanwhile.
            num_frames: The number of frames, to start with no labels for a video that has
                none. Without it such a video raises ``FileNotFoundError``.
            busy_timeout: Seconds to keep trying while another program holds the video's
                lock. 0 for a change made in the GUI's thread.

        Returns:
            What ``edit`` returned on the attempt that was saved.

        Raises:
            AnnotationConflict: If the labels keep changing.
            LabelStoreBusy: If another program holds the video's lock for too long.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("save labels")
        self._check_project_folder()
        self._sync_label_mode()
        exclusive = self._annotation_store.exclusive
        new_document = (
            None
            if num_frames is None
            else lambda: LabelDocument.new(video, num_frames, exclusive=exclusive)
        )
        return edit_labels(
            self._annotation_store,
            video,
            edit,
            new_document=new_document,
            busy_timeout=busy_timeout,
        )

    def _open_pose_for_annotations(self, video: str) -> PoseLike | None:
        """Open a video's pose to edit its annotations, or return None when it cannot be opened.

        Editing annotations needs no pose; with one, the edited document is
        re-fragmented by the identity mask as a normal save does. Without one
        (an unusable video, or a pose that fails to open now), the caller edits
        the saved document directly.
        """
        if not self.is_usable(video):
            return None
        try:
            return self.load_pose_est(self._video_manager.video_path(video))
        except PoseOpenError as error:
            logger.warning(
                "Editing the annotations of %s without its pose file: %s", video, error.reason
            )
            return None

    def counts(
        self, behavior: str, label_filter: LabelFilter | None = None
    ) -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
        """get the labeled frame counts and bout counts for each video in the project

        Args:
            behavior: behavior to get label counts for
            label_filter: Only count labels whose editor the filter accepts; None counts
                every label.

        Returns:
            dict keyed by video name, where each value is the per-identity count
            mapping returned by :meth:`load_counts` for that video.
        """
        counts = {}
        with self._label_counts_cache:
            for video in self._video_manager.videos:
                counts[video] = self.load_counts(video, behavior, label_filter)
        return counts

    def _training_documents(self) -> Iterator[LabelDocument]:
        """Yield the labels of every video the last feature collection used for training."""
        for video in self._video_manager.videos:
            if video in self._training_skipped or not self.is_trainable(video):
                continue
            document = self.load_label_document(video)
            if document is not None:
                yield document

    def _used_labels(self, behaviors: Collection[str]) -> dict[str, Any]:
        """Describe the labels training uses, for its features payload.

        Called right after features are collected, so that a report made after training
        does not count labels saved meanwhile.

        Args:
            behaviors: The behaviors (or classes) trained.

        Returns:
            ``label_provenance``, which labels were used by source, as ``LabelProvenance``
            JSON, and ``bout_counts``, each behavior's number of behavior and not-behavior
            bouts.
        """
        record = LabelProvenance(self._training_label_filter)
        bout_counts = dict.fromkeys(behaviors, (0, 0))
        for document in self._training_documents():
            record.add(document, behaviors)
            for bout in document.bouts(label_filter=self._training_label_filter):
                if bout.behavior in bout_counts:
                    present, absent = bout_counts[bout.behavior]
                    is_behavior = bout.value is LabelValue.BEHAVIOR
                    bout_counts[bout.behavior] = (
                        present + is_behavior,
                        absent + (not is_behavior),
                    )
        for line in record.describe():
            logger.info("%s", line)
        return {"label_provenance": record.to_json(), "bout_counts": bout_counts}

    def label_provenance(
        self, behaviors: Collection[str], label_filter: LabelFilter | None = None
    ) -> LabelProvenance:
        """Count the labels training would see, by where they came from.

        Counts the labels of the usable videos not excluded from training, or in
        :attr:`training_skipped` since the last feature collection: frames and bouts
        labeled by people, confirmed from AI proposals, unconfirmed AI labels and legacy
        labels, in all and as the filter lets them through.

        Args:
            behaviors: The behaviors (or classes) trained.
            label_filter: The filter training uses; by default
                :attr:`training_label_filter`.
        """
        record = LabelProvenance(
            self._training_label_filter if label_filter is None else label_filter
        )
        for document in self._training_documents():
            record.add(document, behaviors)
        for line in record.describe():
            logger.info("%s", line)
        return record

    def _build_feature_load_job_base(self, video: str, behavior_settings: dict) -> dict:
        """Construct the per-video fields shared by every feature-load job spec.

        The annotation document is hydrated before the job is dispatched: worker
        processes read it by path and must not have to reach the store (which
        may be backed by the network) themselves.
        """
        return {
            "video": video,
            "video_path": self._video_manager.video_path(video),
            "pose_path": self._video_manager.get_cached_pose_path(video),
            "annotations_path": self._annotation_store.ensure_local(video),
            "feature_dir": self.feature_dir,
            "cache_dir": self._paths.cache_dir,
            "behavior_settings": behavior_settings,
            "cache_format": self.cache_format.value,
            "label_filter": self._training_label_filter.to_dict(),
            "exclusive": self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS,
        }

    def _collect_features_parallel(
        self,
        jobs: list[dict],
        worker_fn: Callable[[dict], dict],
        progress_callable: Callable[[], None] | None,
        should_terminate_callable: Callable[[], None] | None,
    ) -> dict[str, dict]:
        """Run feature-collection jobs in parallel (or single-threaded fallback).

        Args:
            jobs: One job spec per video.
            worker_fn: Worker function to apply to each job spec.
            progress_callable: Called once per completed video, if provided.
            should_terminate_callable: Called between submissions and completions,
                if provided; should raise on user-requested cancellation.

        A video whose pose file cannot be opened (``PoseOpenError``) is marked
        unusable and left out of the results instead of failing the run.

        Returns:
            Dict keyed by video name. Callers reorder by their canonical
            ``videos`` list for deterministic concatenation.
        """
        executor = self._process_pool
        results_by_video: dict[str, dict] = {}
        self._training_skipped = {}

        if executor is not None:
            future_to_video = {executor.submit(worker_fn, job): job["video"] for job in jobs}
            for future in as_completed(future_to_video):
                if should_terminate_callable:
                    should_terminate_callable()
                video_name = future_to_video[future]
                try:
                    res = future.result()
                except PoseOpenError as e:
                    self._mark_unusable(video_name, e.reason)
                    res = None
                except Exception as e:
                    raise RuntimeError(f"Feature collection failed for video: {video_name}") from e
                if res is not None:
                    self._note_skipped(video_name, res)
                    results_by_video[video_name] = res
                if progress_callable:
                    progress_callable()
        else:
            for job in jobs:
                if should_terminate_callable:
                    should_terminate_callable()
                try:
                    res = worker_fn(job)
                except PoseOpenError as e:
                    self._mark_unusable(job["video"], e.reason)
                    res = None
                except Exception as e:
                    raise RuntimeError(
                        f"Feature collection failed for video: {job['video']}"
                    ) from e
                if res is not None:
                    self._note_skipped(job["video"], res)
                    results_by_video[job["video"]] = res
                if progress_callable:
                    progress_callable()

        return results_by_video

    def _note_skipped(self, video: str, result: dict) -> None:
        """Record and log a video whose labels a feature-collection job could not use."""
        reason = result.get("skipped")
        if reason:
            self._training_skipped[video] = reason
            logger.warning("Not training on the labels of %s: %s", video, reason)

    @property
    def training_skipped(self) -> dict[str, str]:
        """Videos whose labels the last feature collection left out, with the reason.

        Labels are left out when they were made against a different pose than the
        video's pose file.
        """
        return dict(self._training_skipped)

    @staticmethod
    def _assign_cv_group_ids(
        all_group_keys: list[tuple[str, int]],
        videos: list[str],
        grouping_strategy: CrossValidationGroupingStrategy,
        regex: str | None = None,
    ) -> tuple[dict[tuple[str, int], int], dict[int, dict]]:
        """Assign deterministic cross-validation group ids.

        Args:
            all_group_keys: ``(video, identity)`` tuples in row order.
            videos: Canonical list of project videos; ids are assigned in this order.
            grouping_strategy: ``INDIVIDUAL`` groups one (video, identity) pair per
                gid; ``VIDEO`` groups all identities of a video together;
                ``FILENAME_PATTERN`` groups all videos (and their identities) whose
                filename yields the same key under ``regex``.
            regex: Regular expression used to extract a grouping key from each
                video filename. Required for ``FILENAME_PATTERN`` grouping; ignored
                otherwise.

        Returns:
            Tuple of ``(key_to_gid, group_mapping)`` where ``key_to_gid`` maps each
            ``(video, identity)`` pair to its group id and ``group_mapping`` maps
            each group id back to its source. ``INDIVIDUAL``/``VIDEO`` entries are
            ``{"video": ..., "identity": ...}``; ``FILENAME_PATTERN`` entries are
            ``{"video": None, "identity": None, "label": <key>, "videos": [...]}``
            where ``videos`` lists the labeled videos in the group. Every entry
            also carries ``"members"``: the ``(video, identity)`` pairs with
            labeled data in that group, which callers need to re-predict a
            held-out group's full tracks. A ``VIDEO`` group for a video with no
            labeled identities has an empty ``members`` list.

        Raises:
            ValueError: If ``grouping_strategy`` is ``FILENAME_PATTERN`` and
                ``regex`` is empty or not a valid regular expression, or if the
                strategy is unknown.
        """
        key_to_gid: dict[tuple[str, int], int] = {}
        group_mapping: dict[int, dict] = {}
        gid = 0
        if grouping_strategy == CrossValidationGroupingStrategy.INDIVIDUAL:
            for v in videos:
                seen: list[int] = []
                for video_name, ident in all_group_keys:
                    if video_name == v and ident not in seen:
                        seen.append(ident)
                for ident in seen:
                    key = (v, ident)
                    if key not in key_to_gid:
                        key_to_gid[key] = gid
                        group_mapping[gid] = {
                            "video": v,
                            "identity": ident,
                            "members": [(v, ident)],
                        }
                        gid += 1
        elif grouping_strategy == CrossValidationGroupingStrategy.VIDEO:
            video_to_gid: dict[str, int] = {}
            for v in videos:
                if v not in video_to_gid:
                    video_to_gid[v] = gid
                    group_mapping[gid] = {"video": v, "identity": None, "members": []}
                    gid += 1
                for video_name, ident in all_group_keys:
                    if video_name == v:
                        key_to_gid[(v, ident)] = video_to_gid[v]
                        group_mapping[video_to_gid[v]]["members"].append((v, ident))
        elif grouping_strategy == CrossValidationGroupingStrategy.FILENAME_PATTERN:
            pattern = compile_grouping_regex(regex or "")
            label_to_gid: dict[str, int] = {}
            # Group ids are created lazily in row order (which follows canonical
            # video order). Videos whose filename does not match the pattern fall
            # back to their own group, since filename_group_key returns the
            # (unique) filename as the key.
            for video_name, ident in all_group_keys:
                label = filename_group_key(video_name, pattern)
                if label not in label_to_gid:
                    label_to_gid[label] = gid
                    group_mapping[gid] = {
                        "video": None,
                        "identity": None,
                        "label": label,
                        "videos": [],
                        "members": [],
                    }
                    gid += 1
                group_gid = label_to_gid[label]
                key_to_gid[(video_name, ident)] = group_gid
                group_mapping[group_gid]["members"].append((video_name, ident))
                videos_in_group = group_mapping[group_gid]["videos"]
                if video_name not in videos_in_group:
                    videos_in_group.append(video_name)
        else:
            raise ValueError(f"Unknown grouping strategy: {grouping_strategy}")
        return key_to_gid, group_mapping

    @staticmethod
    def _build_groups_array(
        all_group_keys: list[tuple[str, int]],
        all_per_frame: list[pd.DataFrame],
        key_to_gid: dict[tuple[str, int], int],
    ) -> np.ndarray:
        """Build the per-row group id array aligned to concatenated feature matrices."""
        groups_list: list[np.ndarray] = [
            np.full(df.shape[0], key_to_gid[key], dtype=np.int32)
            for key, df in zip(all_group_keys, all_per_frame, strict=True)
        ]
        return np.concatenate(groups_list) if groups_list else np.array([], dtype=np.int32)

    def _build_excluded_rows_array(
        self,
        all_group_keys: list[tuple[str, int]],
        all_per_frame: list[pd.DataFrame],
    ) -> npt.NDArray[np.bool_]:
        """Build the per-row mask of the rows whose video is excluded from training.

        Exclusion is a property of the video, not of its cross-validation group: a
        ``FILENAME_PATTERN`` group can hold excluded videos alongside ones that are
        trained on.
        """
        return np.concatenate(
            [
                np.full(df.shape[0], self._settings_manager.is_video_excluded(video))
                for (video, _identity), df in zip(all_group_keys, all_per_frame, strict=True)
            ]
        )

    def get_labeled_features(
        self,
        behavior: str | None = None,
        progress_callable: Callable[[], None] | None = None,
        should_terminate_callable: Callable[[], None] | None = None,
        grouping_strategy: CrossValidationGroupingStrategy | None = None,
        grouping_regex: str | None = None,
    ) -> tuple[dict, dict]:
        """Get labeled features for training (parallel per-video).

        This collects per-frame and window-based features and corresponding labels for all
        videos in the project that have annotations. Processing is parallelized at the
        **video** level using separate processes. Progress increments **once per video**.

        Note:
            This can still take a long time if features have not yet been computed.

        Args:
            behavior: Behavior name to select behavior-specific settings. If None, uses
                project defaults (all available features).
            progress_callable: If provided, it is called **once per video** when that video's
                features are collected (useful for progress bars).
            should_terminate_callable: If provided, it may be called between job submissions
                and as results complete; it should raise a `ThreadTerminatedError` if the user
                has requested early termination.
            grouping_strategy: Optional override for cross-validation grouping strategy. If None, uses project settings.
            grouping_regex: Optional override for the filename-pattern grouping regex
                (only used when the strategy is ``FILENAME_PATTERN``). If None, uses project settings.

        Returns:
            tuple[dict, dict]: A tuple of (features, group_mapping).

                The first dict contains features for all labeled frames and has the keys:
                    - 'window':    pd.DataFrame of window-based features (labeled frames only)
                    - 'per_frame': pd.DataFrame of per-frame features (labeled frames only)
                    - 'labels':    np.ndarray of integer labels
                    - 'groups':    np.ndarray of group ids aligned to rows in the feature matrices
                    - 'excluded_rows': np.ndarray of bool, True for the rows whose video
                      is marked excluded from training
                    - 'label_provenance': which labels were used, by source, as
                      ``LabelProvenance`` JSON (see :meth:`label_provenance`)
                    - 'bout_counts': {<behavior>: (behavior bouts, not-behavior bouts)} in
                      the labels that were used

                The values in the first dict are suitable for `Classifier.leave_one_group_out()`.
                'excluded_rows' has to be passed along to it (and to
                `Classifier.get_leave_one_group_out_max()`): those rows remain eligible for
                the held-out test group but must never be part of a training fold, so
                dropping the key trains on videos the user excluded without any error.

                The second dict maps group ids to their source (the exact shape
                depends on the grouping strategy; see ``_assign_cv_group_ids``):
                    { <group id>: {'video': <video filename>, 'identity': <identity>}, ... }

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("compute and cache features")
        behavior_settings = self._settings_manager.get_behavior(behavior)
        trained_behaviors = [behavior] if behavior else []
        videos = list(self._video_manager.videos)
        if grouping_strategy is None:
            grouping_strategy = self.settings_manager.cv_grouping_strategy
        if grouping_regex is None:
            grouping_regex = self.settings_manager.cv_grouping_regex

        if not videos:
            return {
                "window": pd.DataFrame(),
                "per_frame": pd.DataFrame(),
                "labels": np.array([], dtype=np.int8),
                "groups": np.array([], dtype=np.int32),
                "excluded_rows": np.array([], dtype=bool),
                **self._used_labels(trained_behaviors),
            }, {}

        usable_videos = self._usable(videos)
        if progress_callable:
            # progress counts every video; a skipped one is done already
            for _ in range(len(videos) - len(usable_videos)):
                progress_callable()

        jobs: list[BinaryFeatureLoadJobSpec] = []
        for video in usable_videos:
            if should_terminate_callable:
                should_terminate_callable()
            # a damaged label file is reported now, by name and line, and not by a worker
            # after hours of feature extraction
            self.load_label_document(video)
            job: BinaryFeatureLoadJobSpec = {
                **self._build_feature_load_job_base(video, behavior_settings),
                "behavior_name": behavior,
            }
            jobs.append(job)

        results_by_video = self._collect_features_parallel(
            jobs,
            collect_binary_labeled_features,
            progress_callable,
            should_terminate_callable,
        )
        # after collecting, which finds the videos whose labels can't be used
        used_labels = self._used_labels(trained_behaviors)

        all_per_frame: list[pd.DataFrame] = []
        all_window: list[pd.DataFrame] = []
        all_labels: list[np.ndarray] = []
        all_group_keys: list[tuple[str, int]] = []
        for video in videos:
            if video not in results_by_video:
                continue
            res = results_by_video[video]
            all_per_frame.extend(res["per_frame"])
            all_window.extend(res["window"])
            all_labels.extend(res["labels"])
            all_group_keys.extend(res["group_keys"])

        if not (all_per_frame and all_window and all_labels):
            return {
                "window": pd.DataFrame(),
                "per_frame": pd.DataFrame(),
                "labels": np.array([], dtype=np.int8),
                "groups": np.array([], dtype=np.int32),
                "excluded_rows": np.array([], dtype=bool),
                **used_labels,
            }, {}

        key_to_gid, group_mapping = self._assign_cv_group_ids(
            all_group_keys, videos, grouping_strategy, grouping_regex
        )
        groups = self._build_groups_array(all_group_keys, all_per_frame, key_to_gid)
        excluded_rows = self._build_excluded_rows_array(all_group_keys, all_per_frame)
        window_df = pd.concat(all_window, join="inner")
        per_frame_df = pd.concat(all_per_frame, join="inner")
        labels_arr = np.concatenate(all_labels)

        if not (
            len(labels_arr)
            == per_frame_df.shape[0]
            == window_df.shape[0]
            == groups.shape[0]
            == excluded_rows.shape[0]
        ):
            raise RuntimeError(
                "Mismatch among labels/per_frame/window/groups/excluded_rows lengths: "
                f"labels={len(labels_arr)}, per_frame={per_frame_df.shape[0]}, "
                f"window={window_df.shape[0]}, groups={groups.shape[0]}, "
                f"excluded_rows={excluded_rows.shape[0]}"
            )

        return {
            "window": window_df,
            "per_frame": per_frame_df,
            "labels": labels_arr,
            "groups": groups,
            "excluded_rows": excluded_rows,
            **used_labels,
        }, group_mapping

    def get_multiclass_labeled_features(
        self,
        progress_callable: Callable[[], None] | None = None,
        should_terminate_callable: Callable[[], None] | None = None,
        grouping_strategy: CrossValidationGroupingStrategy | None = None,
        behavior_settings: dict[str, object] | None = None,
        grouping_regex: str | None = None,
    ) -> tuple[dict, dict]:
        """Get multiclass-labeled features for training (parallel per-video).

        In multiclass mode, frames are included only when they have an explicit
        ``TrackLabels.Label.BEHAVIOR`` label in at least one class track (including
        ``MULTICLASS_NONE_BEHAVIOR``).

        Args:
            progress_callable: Called once per completed video; used to drive progress bars.
            should_terminate_callable: If provided, called between jobs; should raise
                ``ThreadTerminatedError`` on user cancellation.
            grouping_strategy: Optional override for cross-validation grouping strategy.
                If None, uses project settings.
            behavior_settings: Feature-extraction settings (must include ``window_size``).
                If None, falls back to ``get_project_defaults()``.
            grouping_regex: Optional override for the filename-pattern grouping regex
                (only used when the strategy is ``FILENAME_PATTERN``). If None, uses project settings.

        Returns:
            tuple[dict, dict]: A tuple of ``(features, group_mapping)``.
                ``features`` has keys:
                - ``window``: pd.DataFrame of window-based features
                - ``per_frame``: pd.DataFrame of per-frame features
                - ``labels_by_behavior``: dict[str, np.ndarray] of aligned labels
                - ``groups``: np.ndarray of group ids
                - ``excluded_rows``: np.ndarray of bool, True for the rows whose video
                  is marked excluded from training

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("compute and cache features")
        behavior_names = list(self.settings_manager.behavior_names)
        trained_behaviors = [MULTICLASS_NONE_BEHAVIOR, *behavior_names]
        if behavior_settings is None:
            behavior_settings = self.get_project_defaults()
        videos = list(self._video_manager.videos)
        if grouping_strategy is None:
            grouping_strategy = self.settings_manager.cv_grouping_strategy
        if grouping_regex is None:
            grouping_regex = self.settings_manager.cv_grouping_regex

        if not videos:
            return {
                "window": pd.DataFrame(),
                "per_frame": pd.DataFrame(),
                "labels_by_behavior": {},
                "groups": np.array([], dtype=np.int32),
                "excluded_rows": np.array([], dtype=bool),
                **self._used_labels(trained_behaviors),
            }, {}

        usable_videos = self._usable(videos)
        if progress_callable:
            # progress counts every video; a skipped one is done already
            for _ in range(len(videos) - len(usable_videos)):
                progress_callable()

        jobs: list[MulticlassFeatureLoadJobSpec] = []
        for video in usable_videos:
            if should_terminate_callable:
                should_terminate_callable()
            # a damaged label file is reported now, by name and line, and not by a worker
            # after hours of feature extraction
            self.load_label_document(video)
            job: MulticlassFeatureLoadJobSpec = {
                **self._build_feature_load_job_base(video, behavior_settings),
                "behavior_names": behavior_names,
            }
            jobs.append(job)

        results_by_video = self._collect_features_parallel(
            jobs,
            collect_multiclass_labeled_features,
            progress_callable,
            should_terminate_callable,
        )
        # after collecting, which finds the videos whose labels can't be used
        used_labels = self._used_labels(trained_behaviors)

        all_per_frame: list[pd.DataFrame] = []
        all_window: list[pd.DataFrame] = []
        all_labels_by_behavior: dict[str, list[np.ndarray]] = {}
        all_group_keys: list[tuple[str, int]] = []
        for video in videos:
            if video not in results_by_video:
                continue
            res = results_by_video[video]
            per_frame_items = res["per_frame"]
            window_items = res["window"]
            labels_by_behavior_items = res["labels_by_behavior"]
            group_keys_items = res["group_keys"]

            if not (
                len(per_frame_items)
                == len(window_items)
                == len(labels_by_behavior_items)
                == len(group_keys_items)
            ):
                raise RuntimeError(
                    "Mismatch in multiclass worker result lengths: "
                    f"per_frame={len(per_frame_items)}, "
                    f"window={len(window_items)}, "
                    f"labels_by_behavior={len(labels_by_behavior_items)}, "
                    f"group_keys={len(group_keys_items)}"
                )

            all_per_frame.extend(per_frame_items)
            all_window.extend(window_items)
            all_group_keys.extend(group_keys_items)
            # Append per-identity label slices in the same order as per_frame/window
            # entries so they stay row-aligned after concatenation.
            for labels_by_behavior in labels_by_behavior_items:
                for name, arr in labels_by_behavior.items():
                    all_labels_by_behavior.setdefault(name, []).append(arr)

        if not (all_per_frame and all_window and all_group_keys):
            return {
                "window": pd.DataFrame(),
                "per_frame": pd.DataFrame(),
                "labels_by_behavior": {},
                "groups": np.array([], dtype=np.int32),
                "excluded_rows": np.array([], dtype=bool),
                **used_labels,
            }, {}

        key_to_gid, group_mapping = self._assign_cv_group_ids(
            all_group_keys, videos, grouping_strategy, grouping_regex
        )
        groups = self._build_groups_array(all_group_keys, all_per_frame, key_to_gid)
        excluded_rows = self._build_excluded_rows_array(all_group_keys, all_per_frame)
        window_df = pd.concat(all_window, join="inner")
        per_frame_df = pd.concat(all_per_frame, join="inner")
        n_rows = per_frame_df.shape[0]
        labels_by_behavior_arr = {
            name: np.concatenate(arrays) if arrays else np.array([], dtype=np.int8)
            for name, arrays in all_labels_by_behavior.items()
        }

        # Ensure every expected behavior key is present so downstream consumers
        # can rely on a stable key set even if a behavior had no labels anywhere.
        expected_labels = {MULTICLASS_NONE_BEHAVIOR, *behavior_names}
        for missing in expected_labels.difference(labels_by_behavior_arr.keys()):
            labels_by_behavior_arr[missing] = np.full(
                n_rows, TrackLabels.Label.NONE, dtype=np.int8
            )

        if not (n_rows == window_df.shape[0] == groups.shape[0] == excluded_rows.shape[0]):
            raise RuntimeError(
                "Mismatch among per_frame/window/groups/excluded_rows lengths in multiclass "
                f"features: per_frame={n_rows}, window={window_df.shape[0]}, "
                f"groups={groups.shape[0]}, excluded_rows={excluded_rows.shape[0]}"
            )
        for name, arr in labels_by_behavior_arr.items():
            if arr.shape[0] != n_rows:
                raise RuntimeError(
                    "Mismatch between multiclass label rows and features: "
                    f"{name} has {arr.shape[0]} rows, features have {n_rows}"
                )

        return {
            "window": window_df,
            "per_frame": per_frame_df,
            "labels_by_behavior": labels_by_behavior_arr,
            "groups": groups,
            "excluded_rows": excluded_rows,
            **used_labels,
        }, group_mapping

    def clear_cache(self):
        """Clear the project's derived pose cache.

        The converted copies of legacy pose files (``cache/converted``) are kept: they
        are not derived pose data, and reconverting them on the next load can take
        about a minute per hour of video. A converter revision change replaces them
        on its own.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("clear the pose cache")
        if self._paths.cache_dir is not None:
            for f in self._paths.cache_dir.glob("*"):
                if f.name == _CONVERTED_DIR:
                    continue
                try:
                    if f.is_dir():
                        shutil.rmtree(f)
                    else:
                        f.unlink()
                except OSError:
                    pass

    def load_counts(
        self, video: str, behavior: str, label_filter: LabelFilter | None = None
    ) -> dict[int, dict[str, tuple[int, int]]]:
        """Return one video's labeled frame and bout counts for a behavior, per identity.

        Args:
            video: The video.
            behavior: The behavior to count.
            label_filter: Only count labels whose editor the filter accepts, such as
                :attr:`training_label_filter` for the counts that enable training. None
                counts every label.

        Returns:
            For each identity with labels for the behavior, a dict with
            ``fragmented_frame_counts``, ``fragmented_bout_counts``,
            ``unfragmented_frame_counts`` and ``unfragmented_bout_counts``, each a
            (behavior, not behavior) pair. "Unfragmented" counts the labels as made;
            "fragmented" leaves out frames where the identity is missing from the pose,
            so a bout the identity drops out of is split. A format 2 video whose pose is
            unusable, or is not the one the labels were made against, has fragmented
            counts of zero, since training leaves the video out. One whose label file can't
            be read has no counts.
        """
        video = Path(video).name
        if self.label_format == 1:
            stored = self._annotation_store.load_document(video)
            if stored is None:
                return {}
            if label_filter is not None and not label_filter.accepts(v1_labeler(stored.content)):
                return {}
            counts = count_v1_document(stored.content, behavior)
        else:
            counts = self._label_counts_v2(video, label_filter).get(behavior, {})
        return {identity: c.as_dict() for identity, c in counts.items()}

    def _label_counts_v2(self, video: str, label_filter: LabelFilter | None) -> CountsByBehavior:
        """Return a format 2 video's counts for every behavior, from the cache when current.

        The window asks for the counts of every video and behavior after each edit, so the
        labels are only read when the cache doesn't have the counts of the file as it is now.
        """
        version = self._annotation_store.label_version(video)
        if version == ABSENT:
            return {}
        pose_path = (
            self._video_manager.get_cached_pose_path(video) if self.is_usable(video) else None
        )
        token = None
        if pose_path is not None:
            try:
                token = pose_attribute_cache.pose_token(pose_path)
            except OSError:
                token = None
        if token is not None and is_legacy_pose_file(pose_path):
            # its identity mask and pose hash come from the converter
            token = f"{token}:{pose_convert.CONVERTER_REVISION}"
        if token is not None:
            cached = self._label_counts_cache.get(video, version, token, label_filter)
            if cached is not None:
                self._note_mismatch(video, self._label_counts_cache.mismatch(video))
                return cached
        try:
            document = self.load_label_document(video)
        except LabelFormatError as e:
            # the other videos' counts don't depend on it; training refuses to start, naming it
            self._note_mismatch(video, f"its label file can't be read: {e}")
            return {}
        if document is None:
            return {}
        pose = (
            None
            if token is None
            else self._counted_pose(video, token, needs_hash=document.pose is not None)
        )
        mismatch = (
            None if pose is None else pose_mismatch(document, pose.data_hash, pose.num_frames)
        )
        self._note_mismatch(video, mismatch)
        masks = None if pose is None or mismatch is not None else pose.identity_masks
        counts = {
            behavior: count_document(
                document, behavior, identity_masks=masks, label_filter=label_filter
            )
            for behavior in document.behaviors()
        }
        if token is not None and pose is not None:
            self._label_counts_cache.put(
                video, document.version, token, label_filter, counts, mismatch
            )
        return counts

    def _note_mismatch(self, video: str, reason: str | None) -> None:
        """Remember, and log once, why a video's labels are not counted for training."""
        if reason is None:
            self._label_mismatches.pop(video, None)
        elif self._label_mismatches.get(video) != reason:
            self._label_mismatches[video] = reason
            logger.warning("The labels of %s are not used for training: %s", video, reason)

    def _counted_pose(self, video: str, token: str, *, needs_hash: bool) -> "_CountedPose | None":
        """Return what label counts need from a video's pose, kept in memory per pose token.

        Counting labels after every edit would otherwise open the pose file each time.

        Args:
            video: The video.
            token: What identifies the pose file as it is now.
            needs_hash: Whether ``data_hash`` is needed. Reading it takes all of the pose's
                coordinates, and migrated labels name no pose to compare it with.

        Returns:
            It, or None if the pose cannot be opened.
        """
        cached = self._counted_pose_cache.get(video)
        counted = cached[1] if cached is not None and cached[0] == token else None
        if counted is not None and (counted.data_hash is not None or not needs_hash):
            return counted
        pose = self._open_pose_for_annotations(video)
        if pose is None:
            return None
        try:
            counted = _CountedPose(
                num_frames=pose.num_frames,
                data_hash=pose.data_hash if needs_hash else None,
                identity_masks={
                    i: pose.identity_mask(i).astype(bool) for i in range(pose.num_identities)
                }
                if counted is None
                else counted.identity_masks,
            )
        finally:
            pose.close()
        self._counted_pose_cache[video] = (token, counted)
        return counted

    def rename_behavior(self, old_name: str, new_name: str) -> None:
        """Rename a behavior throughout the project.

        This updates the project settings, and renames any files associated with the behavior.
        It also updates any labels for this behavior in all videos, including
        videos whose pose file is unusable (their saved documents are edited
        directly). Every video's labels are renamed in memory before anything is
        written, so a refused rename changes nothing.

        The behavior's name is also written into its saved classifier, which is saved as an
        HDF5 file: a classifier left as a pickle by an earlier release is converted, so that
        release can no longer read it.

        Args:
            old_name (str): current behavior name
            new_name (str): new behavior name

        Raises:
            ValueError: If ``new_name`` is already a behavior or a class of the saved
                multi-class classifier, is reserved or too long, has a character that label
                files can't hold, or would use the same
                classifier and prediction names as another behavior or the multi-class
                predictions. Also if a video's multi-class predictions have a class for each
                name, or if the classifier the project uses can't be loaded here, unless it
                is from an older feature version.
            KeyError: If any video already has labels named ``new_name``.
            OSError: If a file can't be read or written.
            ProjectMigratedError: If another session migrated the project's labels.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable("rename a behavior")
        self.check_not_migrated()
        if new_name in self._settings_manager.behavior_names:
            raise ValueError(f"Behavior {new_name} already exists in project")
        if not is_valid_behavior_name(new_name):
            raise ValueError(
                f"Behavior name {new_name!r} is blank or has a character that label files "
                "can't hold, such as a tab"
            )

        # Classifiers and predictions are stored under safe names, which different names
        # can share, as can names that differ only in case on some file systems. The
        # rename would replace the other behavior's classifier and predictions.
        safe_new_name = to_safe_name(new_name)
        if _safe_name_or_none(new_name) is None:
            raise ValueError(f"Behavior name {new_name} is too long to name files after")
        if safe_new_name == to_safe_name(MULTICLASS_PREDICTION_KEY):
            raise ValueError(
                f"Behavior {new_name} would use the same prediction names as the "
                "multi-class predictions"
            )
        if sharing := self._other_behaviors_with_file_name(old_name, safe_new_name):
            raise ValueError(
                f"Behavior {new_name} would use the same file names as the existing "
                f"behavior {sharing[0]}"
            )

        # In multi-class mode "None" is a reserved background class that must not
        # appear in the project's behavior list. Reject the rename here so it is
        # caught even when no multi-class classifier has been trained/saved yet.
        if (
            self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS
            and new_name == MULTICLASS_NONE_BEHAVIOR
        ):
            raise ValueError(
                f"Cannot rename a behavior to the reserved multi-class name "
                f"{MULTICLASS_NONE_BEHAVIOR!r}"
            )

        if MULTICLASS_NONE_BEHAVIOR not in (old_name, new_name):
            self._check_multiclass_predictions_can_be_renamed(old_name, new_name)

        # rename labels inside every video's annotation document in memory first
        # (mode-independent: labels are always keyed by behavior name on disk),
        # so a refusal for any video changes nothing. A video without a usable
        # pose has its saved document renamed directly.
        to_save: dict[str, dict] = {}
        if self.label_format == 1:
            to_save = self._renamed_v1_documents(old_name, new_name)

        # Imported here rather than at module scope because jabs.classifier
        # imports jabs.project, so a top-level import would be circular.
        from jabs.classifier import Classifier, MultiClassClassifier

        # Classifier and prediction storage differs between modes. The project can hold
        # both kinds, because its mode can be switched, so update both. Either classifier
        # can refuse the rename, so load both before anything is changed.
        multiclass_mode = self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        # a behavior without a safe name can't have binary files
        safe_old_name = _safe_name_or_none(old_name)
        # different names can share a classifier file and predictions, which then stay with
        # the other behavior
        sharing = self._other_behaviors_sharing_files(old_name)
        binary_classifier = None
        if sharing:
            logger.warning(
                "Keeping the files saved as %r when renaming %r, because %r uses them too",
                safe_old_name,
                old_name,
                sharing[0],
            )
        elif safe_old_name is not None:
            binary_classifier = self._load_classifier_to_rename(
                self._paths.classifier_dir / f"{safe_old_name}.h5",
                Classifier.from_file,
                in_use=not multiclass_mode,
            )
        # A binary project can use the name that is reserved in multi-class mode, where it
        # is the background class and not this behavior.
        rename_multiclass = MULTICLASS_NONE_BEHAVIOR not in (old_name, new_name)
        multiclass_classifier = None
        if rename_multiclass:
            multiclass_classifier = self._load_classifier_to_rename(
                self._paths.classifier_dir / MULTICLASS_CLASSIFIER_FILENAME,
                MultiClassClassifier.from_file,
                in_use=multiclass_mode,
            )
            self._check_multiclass_classifier_can_be_renamed(
                old_name, new_name, multiclass_classifier
            )

        if self.label_format != 1:
            # Nothing can refuse the rename after this. A format 2 save can still fail on a
            # busy lock or a conflict, so the labels are saved before the classifiers and
            # predictions change; a rename that stopped part way can be run again.
            self._rename_labels_v2(old_name, new_name)

        if rename_multiclass:
            self._rename_behavior_multiclass_artifacts(
                old_name, new_name, multiclass_classifier, in_use=multiclass_mode
            )
        if safe_old_name is not None:
            self._rename_behavior_binary_artifacts(old_name, new_name, binary_classifier, sharing)

        self._save_annotation_documents(to_save)

        # update project settings
        self._settings_manager.rename_behavior(old_name, new_name)

        # Keep the bouts and videos marked as reviewed in BALE. Imported here because
        # jabs.bale imports jabs.project, so a top-level import would be circular.
        from jabs.bale.examined_store import ExaminedBoutStore

        ExaminedBoutStore(self.dir).rename_behavior(old_name, new_name)

    @staticmethod
    def _multiclass_class_names(prediction_file: h5py.File) -> list[str] | None:
        """Return the class names of a video's multi-class predictions, or None if it has none."""
        group = prediction_file.get(f"predictions/{to_safe_name(MULTICLASS_PREDICTION_KEY)}")
        if group is None or "class_names" not in group:
            return None
        return [
            v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in group["class_names"][()]
        ]

    def _rename_prediction_class(
        self, prediction_file: h5py.File, old_name: str, new_name: str
    ) -> bool:
        """Rename a class of a video's multi-class predictions.

        Args:
            prediction_file: The video's prediction file, open for writing.
            old_name: Current name of the class.
            new_name: New name for it.

        Returns:
            True if the predictions had the class.
        """
        names = self._multiclass_class_names(prediction_file)
        if names is None or old_name not in names:
            return False
        names[names.index(old_name)] = new_name
        group = prediction_file[f"predictions/{to_safe_name(MULTICLASS_PREDICTION_KEY)}"]
        # written beside the old names first: without any, the predictions can't be read
        if "new_class_names" in group:
            del group["new_class_names"]
        group.create_dataset(
            "new_class_names",
            data=np.array(names, dtype=object),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        del group["class_names"]
        group.move("new_class_names", "class_names")
        return True

    def _check_multiclass_predictions_can_be_renamed(self, old_name: str, new_name: str) -> None:
        """Refuse a rename that would give two classes of a video's predictions one name.

        Predictions from an earlier classifier can still have a class for a behavior that was
        archived since. One that has only ``new_name`` is accepted, because a rename that was
        interrupted leaves such predictions behind and can then be run again.

        Raises:
            ValueError: If any video's multi-class predictions have a class for each name.
        """
        videos = []
        for video in self._video_manager.videos:
            pred_file = self._paths.prediction_file(video)
            if not pred_file.exists():
                continue
            with h5py.File(pred_file, "r") as hf:
                if {old_name, new_name} <= set(self._multiclass_class_names(hf) or ()):
                    videos.append(video)
        if videos:
            raise ValueError(
                f"The multi-class predictions of {len(videos)} video(s), such as {videos[0]}, "
                f"already have a class named {new_name!r}, probably from a behavior that was "
                "archived. Classify them again in multi-class mode, or delete their prediction "
                "files, before renaming."
            )

    def _check_multiclass_classifier_can_be_renamed(
        self, old_name: str, new_name: str, classifier: "MultiClassClassifier | None"
    ) -> None:
        """Refuse a rename that would give two classes of the multi-class classifier one name.

        Raises:
            ValueError: If the classifier has a class for each name.
        """
        if classifier is None or not {old_name, new_name} <= set(classifier.behavior_names):
            return
        path = self._paths.classifier_dir / MULTICLASS_CLASSIFIER_FILENAME
        raise ValueError(
            f"The saved multi-class classifier {saved_classifier_files(path)[0]} already has a "
            f"class named {new_name!r}, probably from a behavior that was archived. Move or "
            "delete the file, or train it again in multi-class mode, before renaming."
        )

    def _load_classifier_to_rename(
        self, path: Path, load: Callable[[Path], _T], *, in_use: bool
    ) -> _T | None:
        """Load a saved classifier so that a renamed behavior can be renamed in it too.

        Args:
            path: Path the classifier is saved to.
            load: Loads the classifier from a file.
            in_use: Whether it is a classifier of the project's current mode.

        Returns:
            The classifier, or None if there is none, or if the newest file can't be loaded
            here and is left as it is, which is logged.

        Raises:
            ValueError: If it is in use and the newest file can't be loaded here. It may
                load on another computer, where it would no longer match the project. One
                from an older feature version has to be retrained anyway, so it is only
                logged.
        """
        from jabs.classifier import ClassifierFeatureVersionError

        files = saved_classifier_files(path)
        try:
            loaded = self._load_saved_classifier(path, load)
            error = None if loaded is None else loaded[2]
        except Exception as e:
            loaded, error = None, e
        if error is None:
            return None if loaded is None else loaded[1]
        outdated = isinstance(error, ClassifierFeatureVersionError) and (
            error.found is None or error.found < error.expected
        )
        if in_use and not outdated:
            raise ValueError(
                f"The project's classifier {files[0]} can't be loaded here, so the behavior "
                f"can't be renamed in it ({error}). Rename the behavior on a computer that "
                "can load the classifier, or move or delete the file and train again after "
                "renaming."
            ) from error
        logger.warning(
            "The saved classifier %s still holds the old behavior name because it could not "
            "be loaded: %s",
            files[0],
            error,
        )
        return None

    def _rename_behavior_binary_artifacts(
        self, old_name: str, new_name: str, classifier: "Classifier | None", sharing: list[str]
    ) -> None:
        """Rename binary-mode classifier and prediction artifacts for a behavior.

        Binary mode stores one classifier file per behavior (keyed by safe
        name) and one prediction group per behavior inside each video's HDF5
        file. Both are renamed to track the behavior's new name, which is also
        written into the classifier file: ``jabs-classify`` and ``jabs-cli
        evaluate`` read the name from there.

        Args:
            old_name: current behavior name
            new_name: new behavior name
            classifier: the saved classifier, or None if there is none to rename it in
            sharing: other behaviors that use the same classifier files, which are then kept
        """
        safe_old_name = to_safe_name(old_name)
        safe_new_name = to_safe_name(new_name)

        # Rename the saved classifier. A file of the other type left at the new name
        # belongs to an earlier behavior and could be loaded instead, so remove it. Only
        # a type that was not renamed is removed: names that differ in case can be the
        # same file.
        renames = {
            self._paths.classifier_dir / f"{safe_old_name}{suffix}": (
                self._paths.classifier_dir / f"{safe_new_name}{suffix}"
            )
            for suffix in (".h5", LEGACY_CLASSIFIER_SUFFIX)
        }
        if sharing:
            renames = {}
        if any(old_path.exists() for old_path in renames):
            for old_path, new_path in renames.items():
                if old_path.exists():
                    old_path.replace(new_path)
                else:
                    new_path.unlink(missing_ok=True)
        old_hash = None if classifier is None else classifier.classifier_hash
        if classifier is not None and not self._rename_behavior_in_classifier(
            classifier, old_name, new_name
        ):
            classifier = None
        # the renamed classifier files as they are now, by content hash, for predictions
        # whose classifier file was renamed but not rewritten
        renamed_files = {
            hash_file(new_path): new_path.name
            for new_path in renames.values()
            if new_path.exists()
        }

        # unlike file names, the names of prediction groups always differ if their case does
        if safe_old_name in map(_safe_name_or_none, sharing):
            return

        for video in self._video_manager.videos:
            # Rename predictions dataset inside the per-video HDF5 file.
            pred_file = self._paths.prediction_file(video)
            if not pred_file.exists():
                continue
            with h5py.File(pred_file, "r+") as hf:
                if "predictions" in hf and safe_old_name in hf["predictions"]:
                    grp = hf["predictions"]
                    # A behavior named like the multi-class predictions points at them.
                    # Only they have class names.
                    if "class_names" in grp[safe_old_name]:
                        continue
                    # Different names can have the same safe name; the group then
                    # already has the right one.
                    if safe_new_name != safe_old_name:
                        # If dataset already exists at the destination, remove it first
                        if safe_new_name in grp:
                            del grp[safe_new_name]
                        grp.move(safe_old_name, safe_new_name)
                    # The classifier file has a new name, and a new content hash if the
                    # name inside was rewritten. Repoint the predictions it made, but not
                    # those of an earlier classifier.
                    attrs = grp[safe_new_name].attrs
                    made_by = attrs.get("classifier_hash")
                    if isinstance(made_by, bytes):
                        made_by = made_by.decode("utf-8")
                    if classifier is not None and made_by == old_hash:
                        attrs["classifier_file"] = classifier.classifier_file
                        attrs["classifier_hash"] = classifier.classifier_hash
                    elif made_by in renamed_files:
                        attrs["classifier_file"] = renamed_files[made_by]

    def _rename_behavior_in_classifier(
        self, classifier: "Classifier", old_name: str, new_name: str
    ) -> bool:
        """Write a behavior's new name into its saved binary classifier.

        The classifier is saved as an HDF5 file, so one left as a pickle by an earlier
        release is converted.

        Args:
            classifier: The saved classifier, whose file already has the name for
                ``new_name``.
            old_name: Current behavior name. A classifier trained for another behavior
                with the same file name is left alone.
            new_name: New behavior name.

        Returns:
            True if the classifier was saved with the new name. False if it was trained for
            another behavior or can't be saved. It then keeps its name inside, which is
            logged, rather than making the rename fail.
        """
        # not _classifier_path(), which depends on the mode the project is using now
        path = self._paths.classifier_dir / f"{to_safe_name(new_name)}.h5"
        if classifier.behavior_name not in (old_name, None):
            # different names can share a file name; don't relabel another behavior's model
            logger.warning(
                "Not writing %r into %s, which was trained for %r",
                new_name,
                path,
                classifier.behavior_name,
            )
            return False
        classifier.behavior_name = new_name
        classifier.reset_persistence_identity()
        try:
            classifier.save(path)
            path.with_suffix(LEGACY_CLASSIFIER_SUFFIX).unlink(missing_ok=True)
            self._settings_manager.update_version()
        except Exception as e:
            logger.warning(
                "The saved classifier for %r still holds the old behavior name because it "
                "could not be saved: %s",
                new_name,
                e,
            )
            return False
        return True

    def _rename_behavior_multiclass_artifacts(
        self,
        old_name: str,
        new_name: str,
        classifier: "MultiClassClassifier | None",
        *,
        in_use: bool,
    ) -> None:
        """Rename multi-class classifier and prediction artifacts for a behavior.

        Multi-class mode stores a single classifier file and a single
        prediction group shared across all behaviors; the behavior name is
        recorded inside each (``MultiClassClassifier._behavior_names`` and the
        per-video ``class_names`` dataset). These are updated in place so they
        do not desync from the project settings after a rename.

        Args:
            old_name: current behavior name
            new_name: new behavior name
            classifier: the saved classifier, or None if there is none to rename it in
            in_use: whether the project is in multi-class mode. One that isn't in use and
                can't be saved is left as it is, which is logged.

        Raises:
            OSError: If the classifier is in use and can't be saved. No classifier or
                prediction is changed then.
        """
        # update behavior name inside the saved multi-class classifier
        save_path = self._paths.classifier_dir / MULTICLASS_CLASSIFIER_FILENAME
        old_classifier_hash: str | None = None
        new_classifier_file: str | None = None
        new_classifier_hash: str | None = None
        if classifier is not None and old_name in classifier.behavior_names:
            old_classifier_hash = classifier.classifier_hash
            classifier.rename_behavior(old_name, new_name)
            # The file's contents change, so drop the stale file identity
            # and let save() record a hash matching the rewritten file.
            classifier.reset_persistence_identity()
            try:
                classifier.save(save_path)
            except Exception as e:
                if in_use:
                    raise
                logger.warning(
                    "The saved classifier %s still holds the old behavior name because it could "
                    "not be saved: %s",
                    save_path,
                    e,
                )
            else:
                save_path.with_suffix(LEGACY_CLASSIFIER_SUFFIX).unlink(missing_ok=True)
                # Capture the rewritten file's identity so per-video prediction
                # metadata can be repointed at the renamed classifier file.
                new_classifier_file = classifier.classifier_file
                new_classifier_hash = classifier.classifier_hash

        # update the class_names dataset inside each video's prediction group
        safe_multiclass_name = to_safe_name(MULTICLASS_PREDICTION_KEY)
        for video in self._video_manager.videos:
            pred_file = self._paths.prediction_file(video)
            if not pred_file.exists():
                continue
            with h5py.File(pred_file, "r+") as hf:
                if not self._rename_prediction_class(hf, old_name, new_name):
                    continue
                group = hf[f"predictions/{safe_multiclass_name}"]
                # The rename re-saved the classifier with a new content hash, so
                # repoint this group's classifier metadata at the rewritten file;
                # the predictions themselves remain valid (only a class name
                # changed). Skipped when no classifier was re-saved, or when
                # an earlier classifier made these predictions.
                if (
                    new_classifier_file is not None
                    and new_classifier_hash is not None
                    and group.attrs.get("classifier_hash") == old_classifier_hash
                ):
                    group.attrs["classifier_file"] = new_classifier_file
                    group.attrs["classifier_hash"] = new_classifier_hash
