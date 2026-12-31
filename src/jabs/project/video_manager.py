import logging
from pathlib import Path
from typing import TYPE_CHECKING

from jabs.core.enums import ClassifierMode
from jabs.core.exceptions import ProjectReadOnlyError
from jabs.core.pose_protocol import PoseLike
from jabs.core.utils import find_video_files
from jabs.io.annotations import AnnotationStore, PoseConflictError
from jabs.io.labels import Editor, LabelDocument
from jabs.io.pose_estimation import (
    PoseOpenError,
    get_pose_path,
    open_pose_file,
)
from jabs.io.project import ProjectPaths

from .settings_manager import SettingsManager
from .video_labels import VideoLabels

if TYPE_CHECKING:
    from .parallel_workers import VideoScanResult

logger = logging.getLogger(__name__)


class VideoManager:
    """Manages video files and their associated metadata within a project.

    Handles initialization, validation, and metadata management for videos,
    including checking for corresponding pose files, verifying frame counts,
    and tracking the number of identities per video. Provides methods to
    retrieve video lists, load video labels, and access video-related
    information required for project processing.

    Args:
        paths: Object containing project directory paths.
        settings_manager: Manages project settings and metadata.
        enable_video_check: Opt-in up-front validation that video and pose file
            frame counts match; when True, every video file is opened. Defaults
            to False, which defers the check to when a video is opened.
        scan_results: Per-video metadata collected by
            :func:`~jabs.project.parallel_workers.scan_video_metadata`, keyed
            by video filename. Every video in the project directory must have an
            entry. Required fields for all callers: ``identity_count``,
            ``hdf5_frame_count``, ``static_objects``, ``lixit_keypoints``,
            ``has_cm_per_pixel``. When ``enable_video_check=True``,
            ``video_frame_count`` must also be populated (i.e. the scan job
            must have been run with ``scan_frame_counts=True``).
        annotation_store: Store this manager reads label documents from.
            Required, and deliberately not defaulted: a project has exactly one
            annotation store, and silently constructing a second one here would
            let a future Hub-backed path that forgot to pass it read local JSON
            files while appearing to work. :class:`~jabs.project.Project` passes
            its own.
        read_only: Whether the project was opened read-only. A read-only manager
            never writes a pose conversion into the project's cache, and refuses to
            remove a video.
        editor: Who edits to the labels this manager loads are attributed to. By default
            the current user.

    Attributes:
        editor: Who edits to loaded labels are attributed to.
    """

    def __init__(
        self,
        paths: ProjectPaths,
        settings_manager: SettingsManager,
        enable_video_check: bool = False,
        *,
        scan_results: "dict[str, VideoScanResult]",
        annotation_store: AnnotationStore,
        read_only: bool = False,
        editor: Editor | None = None,
    ):
        self.editor = editor
        self._paths = paths
        self._read_only = read_only
        self._settings_manager = settings_manager
        self._annotation_store = annotation_store
        self._videos = []
        self._video_identity_count = {}
        # whether each video's pose file carries a cm_per_pixel scale, which decides
        # whether features for it can actually be computed in cm units
        self._video_has_cm_per_pixel: dict[str, bool] = {}
        self._total_project_identities = 0
        self._pose_path_cache = {}  # Cache mapping video names to their pose file paths to avoid repeated lookups

        self._initialize_videos(enable_video_check, scan_results)

    def _initialize_videos(
        self,
        enable_video_check: bool,
        scan_results: "dict[str, VideoScanResult]",
    ) -> None:
        """Initialize video-related data and perform checks."""
        self._videos = self.get_videos(self._paths.video_dir)
        self._videos.sort()

        self._validate_pose_files()
        if enable_video_check:
            self._validate_video_frame_counts(scan_results)

        self._load_video_metadata(scan_results)

    @property
    def annotation_store(self) -> AnnotationStore:
        """Store this manager reads label documents from."""
        return self._annotation_store

    @property
    def videos(self):
        """Get the list of video filenames in the project."""
        return self._videos

    @property
    def num_videos(self) -> int:
        """Get the number of videos in the project."""
        return len(self._videos)

    def remove_video(self, video_name: str):
        """Remove a video from the project.

        Drops every piece of per-video state this manager derived from the
        project scan, so ``total_project_identities``,
        :meth:`video_has_cm_per_pixel` and the pose path cache stay consistent
        with the remaining videos. The video's ``video_files`` entry is also
        removed from ``project.json`` so the persisted project matches the
        in-memory removal.

        Does nothing (other than logging a warning) if the video is not in the
        project.

        Args:
            video_name: Name of the video file to remove.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        if self._read_only:
            raise ProjectReadOnlyError(
                f"Cannot remove {video_name}: the project was opened read-only."
            )
        try:
            self.check_video_name(video_name)
        except ValueError as e:
            logger.warning("Error removing video %s: %s", video_name, e)
            return

        self._videos.remove(video_name)
        self._total_project_identities -= self._video_identity_count.pop(video_name, 0)
        self._video_has_cm_per_pixel.pop(video_name, None)
        self._pose_path_cache.pop(video_name, None)
        self._settings_manager.remove_video_from_project_file(video_name)

    def mark_unusable(self, video_name: str) -> None:
        """Stop counting the identities of a video whose pose file became unusable.

        The video stays in the project; its identity count becomes 0 and is
        removed from ``total_project_identities``.

        Args:
            video_name: Name of the video file.
        """
        self._total_project_identities -= self._video_identity_count.get(video_name, 0)
        self._video_identity_count[video_name] = 0

    @property
    def total_project_identities(self) -> int:
        """Get the total number of identities across all videos."""
        return self._total_project_identities

    def load_video_labels(
        self, video_name: Path | str, pose: PoseLike | None = None
    ) -> VideoLabels | None:
        """Load a video's labels, in either label format.

        Labels that record a pose hash are used only with that pose: if the hash differs
        from ``pose``'s, the pose file is opened again, since ``update-pose`` may have
        replaced both, and if it still differs the labels are refused.

        Args:
            video_name: Filename of the video: string or pathlib.Path.
            pose: The video's pose, used to check the labels' pose hash and to show
                annotation identities by display name. If None the pose file is opened;
                if it cannot be, the labels are loaded without it.

        Returns:
            The labels, attributed to :attr:`editor` as they are edited, or None if the
            video has none.

        Raises:
            PoseConflictError: If the labels were made against a different pose.
            jabs.io.labels.LabelFormatError: If the stored labels are invalid.
        """
        video_filename = Path(video_name).name
        document = self.load_label_document(video_filename)
        if document is None:
            return None

        if pose is None:
            pose = self._open_pose_or_none(video_filename)
        if pose is not None and document.pose is not None and document.pose != pose.data_hash:
            # update-pose may have replaced the pose file since this one was opened
            fresh = self._open_pose_or_none(video_filename)
            if fresh is None or document.pose != fresh.data_hash:
                raise PoseConflictError(
                    video_filename,
                    document.pose,
                    pose.data_hash,
                    message=(
                        f"The labels of {video_filename} were made against a different pose "
                        "file than the one in the project. Put back the pose file the labels "
                        "were made with. To use another one, then move the labels to it with "
                        "jabs-cli update-pose."
                    ),
                )
            pose = fresh
        return VideoLabels.from_document(document, pose, editor=self.editor)

    def load_label_document(self, video_name: Path | str) -> LabelDocument | None:
        """Load a video's labels as a document, in either label format, without its pose.

        Args:
            video_name: Filename of the video.

        Returns:
            The document, or None if the video has no labels.
        """
        video_filename = Path(video_name).name
        self.check_video_name(video_filename)
        # the mode can have changed since the store last loaded or saved labels
        self._annotation_store.exclusive = (
            self._settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        )
        return self._annotation_store.load_labels(video_filename)

    def _open_pose_or_none(self, video_filename: str) -> PoseLike | None:
        """Open a video's pose, or return None (with a warning) if it cannot be opened."""
        try:
            return open_pose_file(
                self.get_cached_pose_path(video_filename),
                self._paths.cache_dir,
                read_only_cache=self._read_only,
            )
        except PoseOpenError as e:
            logger.warning(
                "Loading the labels of %s without its pose file, which cannot be opened: %s",
                video_filename,
                e.reason,
            )
            return None

    def check_video_name(self, video_filename: str):
        """check that a video name matches one in the project

        Args:
            video_filename (str): name of the video file

        Returns:
            None

        Raises:
            ValueError: if the video is not in the project
        """
        if video_filename not in self._videos:
            raise ValueError(f"{video_filename} not in project")

    @staticmethod
    def get_videos(dir_path: Path) -> list[str]:
        """Get list of video filenames (without path) in a directory.

        Delegates to :func:`jabs.core.utils.find_video_files`, which holds the
        one definition of what counts as a project video - notably that dotfiles
        (including the macOS AppleDouble ``._*`` sidecars written on exFAT/NTFS
        volumes) are not videos.

        Args:
            dir_path: Directory to scan.

        Returns:
            Video filenames without their directory, sorted by name.
        """
        return find_video_files(dir_path)

    def get_video_identity_count(self, video_name: str) -> int:
        """Get the number of identity count for a specific video.

        Args:
            video_name: Name of the video file

        Returns:
            Number of identities in the video
        """
        return self._video_identity_count.get(video_name, 0)

    def video_has_cm_per_pixel(self, video_name: str) -> bool:
        """Whether a video's pose file carries a cm_per_pixel scale factor.

        Features for a video without one are always computed in pixels, whatever
        the project's distance unit setting says.

        Args:
            video_name: Name of the video file

        Returns:
            True if the pose file provides a cm_per_pixel scale. Unknown videos
            report False.
        """
        return self._video_has_cm_per_pixel.get(video_name, False)

    def get_cached_pose_path(self, video_name: str) -> Path:
        """Get pose path for a video, using cache to avoid repeated lookups.

        Args:
            video_name: Name of the video file

        Returns:
            Path to the pose file

        Raises:
            ValueError: If video does not have a pose file
        """
        if video_name not in self._pose_path_cache:
            video_path = self.video_path(video_name)
            self._pose_path_cache[video_name] = get_pose_path(video_path, self._paths.pose_dir)
        return self._pose_path_cache[video_name]

    def _load_video_metadata(self, scan_results: "dict[str, VideoScanResult]") -> None:
        """Load identity counts and cm scale availability from pre-scanned metadata.

        Args:
            scan_results: Per-video metadata from the project scan, keyed by
                video filename.
        """
        for video in self._videos:
            nidentities = scan_results[video]["identity_count"]
            self._video_identity_count[video] = nidentities
            self._total_project_identities += nidentities
            self._video_has_cm_per_pixel[video] = scan_results[video]["has_cm_per_pixel"]

    def _validate_video_frame_counts(self, scan_results: "dict[str, VideoScanResult]") -> None:
        """Ensure video and pose file frame counts match.

        Args:
            scan_results: Per-video metadata from the project scan, keyed by
                video filename. Must include ``hdf5_frame_count`` and
                ``video_frame_count`` (i.e. scanned with ``scan_frame_counts=True``).
        """
        err = False
        for v in self._videos:
            if scan_results[v]["error"] is not None:
                # unusable pose file: reported by Project.unusable_videos
                continue
            pose_frames = scan_results[v]["hdf5_frame_count"]
            vid_frames = scan_results[v]["video_frame_count"]
            if vid_frames is None:
                raise ValueError(
                    f"{v}: video_frame_count is missing from scan_results — "
                    "re-run the scan with scan_frame_counts=True"
                )
            if pose_frames != vid_frames:
                logger.error(
                    "%s: video and pose file have different number of frames (video=%s, pose=%s)",
                    v,
                    vid_frames,
                    pose_frames,
                )
                err = True
        if err:
            raise ValueError("Video and Pose File frame counts differ")

    def _validate_pose_files(self):
        """Ensure pose files exist for each video and populate pose path cache."""
        err = False
        for v in self.videos:
            try:
                # Populate cache during validation
                self._pose_path_cache[v] = get_pose_path(self.video_path(v), self._paths.pose_dir)
            except ValueError:
                logger.error("%s missing pose file", v)
                err = True
        if err:
            raise ValueError("Project missing pose file for one or more video")

    def video_path(self, video_file) -> Path:
        """take a video file name and generate the path used to open it"""
        return Path(self._paths.video_dir, video_file)

    def annotations_path(self, video_file) -> Path:
        """take a video file name and generate the path used to save associated annotations"""
        video_filename = Path(video_file).name
        self.check_video_name(video_filename)

        return self._annotation_store.document_path(video_filename)
