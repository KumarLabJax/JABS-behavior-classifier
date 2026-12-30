"""Read a JABS project's files without changing anything in the project folder.

Opening a project with the app's ``Project`` class creates directories, saves settings,
writes a session file and scans every pose file. :class:`ProjectReader` does none of
that, so it suits a tool that only answers questions about a project. It opens no pose
file: what it knows about a pose file comes from the project's pose attribute cache,
and only while that cache still describes the file.
"""

from __future__ import annotations

import logging
from pathlib import Path

from jabs.core.enums import ClassifierMode
from jabs.core.types import ProjectSettings
from jabs.core.utils import find_video_files, pose_file_stem
from jabs.io.annotations import LocalAnnotationStore, annotation_filename
from jabs.io.feature_cache import IdentityCacheInfo, inspect_video_cache
from jabs.io.labels import LabelDocument
from jabs.io.pose_estimation import get_pose_path

from . import pose_attribute_cache
from .label_format import LabelFormatStatus, label_format_status
from .paths import ProjectPaths, saved_classifier_files
from .pose_attribute_cache import PoseAttributes
from .settings_file import load_project_settings

logger = logging.getLogger(__name__)


class ProjectReader:
    """Lists and reads a project's files, and writes nothing.

    The settings are read once, when the reader is made. Every other method looks at
    the project folder when it is called.

    Labels are read from the project folder, in label format 1 (``jabs/annotations/``)
    or 2 (``jabs/labels/``); see :mod:`jabs.io.project.label_format`.

    Args:
        project_dir: The project directory.
        video_dir: Directory holding the project's videos. Defaults to ``project_dir``.
        pose_dir: Directory holding the project's pose files. Defaults to ``project_dir``.

    Raises:
        NotADirectoryError: If ``project_dir`` is not a directory.
        json.JSONDecodeError: If ``project.json`` is not valid JSON.
        OSError: If ``project.json`` exists but cannot be read.
    """

    def __init__(
        self,
        project_dir: Path,
        *,
        video_dir: Path | None = None,
        pose_dir: Path | None = None,
    ) -> None:
        project_dir = Path(project_dir)
        if not project_dir.is_dir():
            raise NotADirectoryError(f"{project_dir} is not a directory")
        self._paths = ProjectPaths(
            project_dir,
            video_dir=Path(video_dir) if video_dir is not None else None,
            pose_dir=Path(pose_dir) if pose_dir is not None else None,
        )
        self._settings = load_project_settings(self._paths.project_file)
        status = self.label_format_status()
        self._label_format = status.label_format if status.readable else 1
        self._annotation_store = LocalAnnotationStore(
            self._paths.annotations_dir if self._label_format == 1 else self._paths.labels_dir,
            label_format=self._label_format,
            exclusive=self._settings.classifier_mode == ClassifierMode.MULTICLASS,
        )
        logger.debug("Reading project %s", project_dir)

    @property
    def paths(self) -> ProjectPaths:
        """The project's paths."""
        return self._paths

    @property
    def settings(self) -> ProjectSettings:
        """The project's settings, as ``project.json`` held them when the reader was made.

        A project that has never been opened has no ``project.json``; its settings are
        all defaults.
        """
        return self._settings

    def videos(self) -> list[str]:
        """Return the file names of the project's videos, sorted."""
        return find_video_files(self._paths.video_dir)

    def pose_files(self) -> dict[str, Path | None]:
        """Return each video's pose file.

        Returns:
            The path of each video's pose file, or None for a video without one, keyed
            by video file name.
        """
        pose_files: dict[str, Path | None] = {}
        for video in self.videos():
            try:
                pose_files[video] = get_pose_path(
                    self._paths.video_dir / video, self._paths.pose_dir
                )
            except ValueError:
                pose_files[video] = None
        return pose_files

    def pose_attributes(self) -> dict[str, PoseAttributes]:
        """Return what the pose attribute cache records about each video's pose file.

        No pose file is opened. A video is left out when the cache has no entry for its
        pose file as it is now: the pose file is new or has changed since the project
        was last opened, or the video has no pose file.

        Returns:
            The attributes, keyed by video file name.
        """
        pose_files = {video: path for video, path in self.pose_files().items() if path}
        return pose_attribute_cache.current_attributes(
            self._paths.pose_attribute_cache_file, pose_files
        )

    def label_format_status(self) -> LabelFormatStatus:
        """Return the project's label format and any interrupted label migration."""
        return label_format_status(self._paths, self._settings)

    def labeled_videos(self) -> list[str]:
        """Return the project's videos that have a label document, sorted.

        Raises:
            UnsupportedLabelFormatError: If the labels are in a format this release
                cannot read.
        """
        self.label_format_status().raise_if_unreadable()
        documents = set(self._annotation_store.document_filenames())
        return [
            video
            for video in self.videos()
            if annotation_filename(video, self._label_format) in documents
        ]

    def load_labels(self, video: str) -> LabelDocument | None:
        """Read a video's labels, in either label format.

        Labels in format 1 are converted, so they are marked legacy.

        Args:
            video: Video file name.

        Returns:
            The labels, or None if the video has none.

        Raises:
            UnsupportedLabelFormatError: If the labels are in a format this release
                cannot read.
            LabelFormatError: If the stored labels are invalid.
            OSError: If the labels exist but cannot be read.
        """
        self.label_format_status().raise_if_unreadable()
        return self._annotation_store.load_labels(video)

    def classifier_file(self, behavior: str | None = None) -> Path | None:
        """Return the file of the classifier the project would load for a behavior.

        Args:
            behavior: Behavior name. Ignored in multi-class mode, where the project has
                one classifier.

        Returns:
            The newest saved file of the classifier, which may be a pickle saved by an
            earlier release, or None if none is saved.

        Raises:
            ValueError: If the project is in binary mode and ``behavior`` is None, or
                has no character that can be used in a file name.
        """
        path = self._paths.classifier_file(behavior, self._settings.classifier_mode)
        files = saved_classifier_files(path)
        return files[0] if files else None

    def classifier_files(self) -> dict[str, Path]:
        """Return the saved classifier of each behavior in the project's settings.

        In multi-class mode every behavior maps to the project's one classifier.

        Returns:
            The file :meth:`classifier_file` gives, keyed by behavior name, for each
            behavior with a saved classifier. A behavior whose name cannot be made
            into a file name has none.
        """
        if self._settings.classifier_mode == ClassifierMode.MULTICLASS:
            file = self.classifier_file()
            return dict.fromkeys(self._settings.behavior_names, file) if file else {}
        files: dict[str, Path] = {}
        for behavior in self._settings.behavior_names:
            try:
                file = self.classifier_file(behavior)
            except ValueError:
                continue
            if file is not None:
                files[behavior] = file
        return files

    def prediction_files(self) -> dict[str, Path]:
        """Return the prediction file of each video that has one.

        Returns:
            The paths, keyed by video file name.
        """
        return {
            video: path
            for video in self.videos()
            if (path := self._paths.prediction_file(video)).is_file()
        }

    def feature_caches(self, video: str) -> tuple[IdentityCacheInfo, ...]:
        """Describe a video's cached features, one entry per identity.

        Only each cache's metadata is read.

        Args:
            video: Video file name.

        Returns:
            One description per readable identity cache, sorted by identity. Empty if
            the video has no cached features.
        """
        return inspect_video_cache(self._paths.feature_dir / pose_file_stem(video))
