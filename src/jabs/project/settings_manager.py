"""Read and change a JABS project's settings, stored in ``jabs/project.json``."""

import copy
import logging
import typing
from typing import Any

from jabs.core.constants import (
    BEHAVIORS_KEY,
    DEFAULT_BEHAVIOR_SETTINGS_KEY,
    DEFAULT_WINDOW_SIZE,
    EXCLUDE_FROM_TRAINING_KEY,
    PROJECT_METADATA_KEY,
    PROJECT_SETTINGS_KEY,
    PROJECT_VERSION_KEY,
    SELECTED_BEHAVIOR_KEY,
    VIDEO_FILES_KEY,
    VIDEO_METADATA_KEY,
    WINDOW_SIZES_KEY,
)
from jabs.core.enums.classifier_mode import ClassifierMode
from jabs.core.enums.cv_grouping import CrossValidationGroupingStrategy
from jabs.core.exceptions import ProjectReadOnlyError
from jabs.core.types import (
    BehaviorSettings,
    ProjectSettings,
    ProjectSettingsError,
    ProjectVideo,
    behavior_settings_problems,
)
from jabs.io.project import read_project_file, save_project_file
from jabs.version import version_str

if typing.TYPE_CHECKING:
    from jabs.io.project import ProjectPaths

logger = logging.getLogger(__name__)


class SettingsManager:
    """Class to manage project properties/settings.

    The settings are held in memory as the dict stored in ``project.json``, and the dict
    methods here read and change it. :attr:`settings` and :meth:`behavior_settings` give
    typed views (see :mod:`jabs.core.types.project_settings`).

    Saving writes only this session's changes: other programs can save the file while
    the project is open, and :func:`jabs.io.project.save_project_file` merges their
    changes with this session's. A save that would store a value JABS cannot use raises
    :class:`~jabs.core.types.ProjectSettingsError` and writes nothing; values that were
    already in the file are only logged when it is read.

    A read-only manager reads the file the same way, and every method that would change
    the settings raises :class:`~jabs.core.exceptions.ProjectReadOnlyError` before it
    changes anything.
    """

    def __init__(self, project_paths: "ProjectPaths", *, read_only: bool = False):
        """Initialize the ProjectProperties.

        Args:
            project_paths: ProjectPaths object to manage file paths.
            read_only: Whether the project was opened read-only.
        """
        self._paths = project_paths
        self._read_only = read_only
        # the content as last read from or written to the file, which save_project_file
        # merges this session's changes against
        self._base: dict[str, Any] = {}
        self._base_problems: frozenset[str] = frozenset()
        self._project_info = self._load_project_file()

    def _load_project_file(self) -> dict:
        """Load project properties from the project file.

        Returns:
            Dictionary of project properties.
        """
        settings = read_project_file(self._paths.project_file)
        self._set_base(settings)
        for problem in sorted(self._base_problems):
            logger.warning("%s: %s", self._paths.project_file, problem)

        # Ensure default keys exist
        settings.setdefault(BEHAVIORS_KEY, {})
        settings.setdefault(WINDOW_SIZES_KEY, [DEFAULT_WINDOW_SIZE])

        return settings

    def _check_writable(self) -> None:
        """Raise if the project was opened read-only.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        if self._read_only:
            raise ProjectReadOnlyError(
                f"Cannot change {self._paths.project_file}: the project was opened read-only."
            )

    def _set_base(self, content: dict[str, Any]) -> None:
        """Record what the file holds now, and the problems already in it."""
        self._base = copy.deepcopy(content)
        self._base_problems = frozenset(ProjectSettings.from_dict(content).problems)

    def _raise_for_new_problems(self, content: dict[str, Any]) -> None:
        """Refuse content that holds a value JABS cannot use that the file does not.

        Args:
            content: The content about to be saved.

        Raises:
            ProjectSettingsError: If ``content`` adds such a value.
        """
        new_problems = set(ProjectSettings.from_dict(content).problems) - self._base_problems
        if new_problems:
            raise ProjectSettingsError(sorted(new_problems))

    def save_project_file(self, data: dict | None = None):
        """Save project properties & settings to the project file.

        Changes another program saved to the file since this session last read or wrote
        it are kept; see :func:`jabs.io.project.save_project_file`.

        Args:
            data: Top-level keys to set before saving. Each replaces the stored value
                whole.

        Raises:
            ProjectSettingsError: If the save would store a value JABS cannot use. Nothing
                is written and the in-memory settings are left as they were.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        updated = dict(self._project_info)
        if data is not None:
            updated.update(data)
        updated[PROJECT_VERSION_KEY] = version_str()
        self._raise_for_new_problems(updated)

        written = save_project_file(self._paths.project_file, updated, base=self._base)
        # update in place: callers can hold this dict, through project_settings' values
        self._project_info.clear()
        self._project_info.update(written)
        self._set_base(written)

    @property
    def project_settings(self) -> dict:
        """Get a copy of the current project properties and settings.

        Returns:
            dict
        """
        return dict(self._project_info)

    @property
    def settings(self) -> ProjectSettings:
        """Typed snapshot of the current settings, including changes not saved yet."""
        return ProjectSettings.from_dict(self._project_info)

    def behavior_settings(self, behavior: str) -> BehaviorSettings:
        """Get a behavior's settings, resolved over the project defaults.

        Unlike :meth:`get_behavior`, every value is filled in: a key the behavior does
        not store comes from the project defaults, then from the value feature extraction
        uses when it is missing.

        Args:
            behavior: Behavior name.

        Returns:
            The resolved settings.

        Raises:
            KeyError: If the project has no behavior with that name.
        """
        behaviors = self._project_info.get(BEHAVIORS_KEY, {})
        if behavior not in behaviors:
            raise KeyError(f"Behavior '{behavior}' not found in project.")
        return BehaviorSettings.from_dict(
            behaviors[behavior], defaults=self._project_info.get(DEFAULT_BEHAVIOR_SETTINGS_KEY)
        )

    def default_behavior_settings(self) -> BehaviorSettings:
        """Get the project's default behavior settings, resolved.

        Returns:
            The settings a new behavior starts with.
        """
        return BehaviorSettings.from_dict(self._project_info.get(DEFAULT_BEHAVIOR_SETTINGS_KEY))

    def _project_section(self) -> ProjectSettings:
        """Read only the ``settings`` section, which is quicker than reading every video."""
        return ProjectSettings.from_dict(
            {PROJECT_SETTINGS_KEY: self._project_info.get(PROJECT_SETTINGS_KEY, {})}
        )

    @property
    def behavior_names(self) -> list[str]:
        """Get a list of all behaviors defined in the project settings.

        Returns:
            List of behavior names.
        """
        return list(self._project_info.get(BEHAVIORS_KEY, {}).keys())

    @property
    def project_metadata(self) -> dict:
        """Get project-level metadata.

        Returns:
            Dictionary of project-level metadata, or empty dict if none exists.
        """
        return self._project_info.get(PROJECT_METADATA_KEY, {})

    @property
    def classifier_mode(self) -> ClassifierMode:
        """Get the classifier mode for the project.

        Returns:
            ClassifierMode: The configured classifier mode, defaulting to BINARY.
        """
        return self._project_section().classifier_mode

    @property
    def cv_grouping_strategy(self) -> CrossValidationGroupingStrategy:
        """Get the cross-validation grouping strategy for the project.

        Returns:
            CrossValidationGroupingStrategy: The CV grouping strategy.
        """
        return self._project_section().cv_grouping_strategy

    @property
    def cv_grouping_regex(self) -> str:
        """Get the filename-pattern regex used for cross-validation grouping.

        Only meaningful when :attr:`cv_grouping_strategy` is
        ``CrossValidationGroupingStrategy.FILENAME_PATTERN``.

        Returns:
            The configured regular expression, or an empty string if none is set.
        """
        return self._project_section().cv_grouping_regex

    def video_metadata(self, video: str) -> dict:
        """Get metadata for a specific video.

        Args:
            video: Name of the video file.

        Returns:
            Dictionary of metadata for the specified video, or empty dict if none exists.
        """
        return (
            self._project_info.get(VIDEO_FILES_KEY, {}).get(video, {}).get(VIDEO_METADATA_KEY, {})
        )

    def is_video_excluded(self, video: str) -> bool:
        """Return whether a video is excluded from classifier training.

        Args:
            video: Name of the video file.

        Returns:
            True if the video has been marked to be held out of training.
        """
        entry = self._project_info.get(VIDEO_FILES_KEY, {}).get(video, {})
        return ProjectVideo.from_dict(entry).excluded_from_training

    def set_video_excluded(self, video: str, excluded: bool) -> None:
        """Mark a video as excluded from (or included in) classifier training.

        The flag is stored in the video's per-video metadata and persisted to the
        project file. The video's ``video_files`` entry is created if it does not
        already exist.

        Args:
            video: Name of the video file.
            excluded: True to exclude the video from training, False to include it.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        video_files = self._project_info.setdefault(VIDEO_FILES_KEY, {})
        video_entry = video_files.setdefault(video, {})
        metadata = video_entry.setdefault(VIDEO_METADATA_KEY, {})
        metadata[EXCLUDE_FROM_TRAINING_KEY] = excluded
        self.save_project_file()

    def remove_video_from_project_file(self, video_name: str, sync=True) -> None:
        """Remove a video entry from the project if it exists.

        Note: does not remove any associated video or data files from disk, this only
         removes the entry from the project.json file.

        Args:
            video_name: Name of the video file to remove.
            sync: If True, save the project file after removal to sync the on-disk copy. Defaults to True.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        video_files = self._project_info.get(VIDEO_FILES_KEY, {})
        video_files.pop(video_name, None)

        if sync:
            self.save_project_file()

    def set_project_metadata(self, metadata: dict, replace: bool = False) -> None:
        """Set or merge project and per-video metadata.

        By default, existing metadata is merged: new fields are added and existing fields
        are updated. If clear_existing=True, all existing metadata is cleared first.

        Args:
            metadata (dict): Dictionary containing new project-level metadata under the
                "project" key, and per-video metadata under the "videos" key. Example:
                {
                    "project": {...},
                    "videos": {
                        "video1": {...},
                        ...
                    }
                }
            replace (bool): If true, replace existing metadata instead of merge.
                Defaults to False.

        Raises:
            KeyError: If metadata for a video is provided for a video not present in the project.

        Note:
            See src/jabs/schema/metadata.py for metadata schema.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        video_files = self._project_info.get(VIDEO_FILES_KEY, {})

        if replace:
            # Remove all existing metadata
            self._project_info.pop(PROJECT_METADATA_KEY, None)
            for video_entry in video_files.values():
                video_entry.pop(VIDEO_METADATA_KEY, None)

        # Merge or replace project-level metadata
        if "project" in metadata:
            existing_project_meta = (
                self._project_info.get(PROJECT_METADATA_KEY, {}) if not replace else {}
            )
            merged_project_meta = dict(existing_project_meta)
            merged_project_meta.update(metadata["project"])
            self._project_info[PROJECT_METADATA_KEY] = merged_project_meta

        # Merge or replace per-video metadata
        for video_name, video_metadata in metadata.get("videos", {}).items():
            if video_name not in video_files:
                raise KeyError(f"Video '{video_name}' not found in project.")

            video_entry = video_files[video_name]
            existing_video_meta = video_entry.get(VIDEO_METADATA_KEY, {}) if not replace else {}
            merged_video_meta = dict(existing_video_meta)
            merged_video_meta.update(video_metadata)
            video_entry[VIDEO_METADATA_KEY] = merged_video_meta

        self.save_project_file()

    def save_behavior(self, behavior: str, data: dict):
        """Save a behavior to project file.

        ``data`` is merged into the behavior's existing settings. A behavior
        that has no settings yet starts from a *copy* of the project defaults:
        merging into the stored ``defaults`` dict itself would overwrite the
        project defaults with this behavior's settings and leave the two
        aliased, so later edits to the behavior would keep rewriting the
        defaults and every behavior created afterwards would inherit them.

        Args:
            behavior: Behavior name.
            data: Dictionary of behavior settings.

        Raises:
            ProjectSettingsError: If ``data`` holds a value JABS cannot use. Nothing is
                saved and the behavior's settings are left as they were.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        all_behavior_data = self._project_info.setdefault(BEHAVIORS_KEY, {})
        existing = all_behavior_data.get(behavior)
        start = (
            existing
            if existing is not None
            else self._project_info.get(DEFAULT_BEHAVIOR_SETTINGS_KEY, {})
        )
        candidate = copy.deepcopy(start)
        candidate.update(data)
        new_problems = set(behavior_settings_problems(candidate)) - set(
            behavior_settings_problems(start)
        )
        if new_problems:
            raise ProjectSettingsError(
                [f"behavior {behavior!r}: {problem}" for problem in sorted(new_problems)]
            )

        if existing is not None:
            # update in place: callers can hold the behavior's dict from get_behavior()
            existing.update(data)
        else:
            all_behavior_data[behavior] = candidate
        self.save_project_file({BEHAVIORS_KEY: all_behavior_data})

    def get_behavior(self, behavior: str) -> dict:
        """Get metadata specific to a requested behavior.

        Args:
            behavior: Behavior key to read.

        Returns:
            Dictionary of behavior metadata.
        """
        return self._project_info.get(BEHAVIORS_KEY, {}).get(behavior, {})

    def postprocessing_config(self, behavior: str) -> list[dict]:
        """Get the prediction postprocessing stage configuration for a behavior.

        Args:
            behavior: Behavior key to read.

        Returns:
            Ordered list of stage configuration dicts, suitable for
            :class:`~jabs.behavior.postprocessing.PostprocessingPipeline`. Empty
            when the behavior has no postprocessing configured.
        """
        settings = BehaviorSettings.from_dict(
            self.get_behavior(behavior),
            defaults=self._project_info.get(DEFAULT_BEHAVIOR_SETTINGS_KEY),
        )
        return [dict(stage) for stage in settings.postprocessing]

    def evaluate_postprocessing_in_cv(self, behavior: str) -> bool:
        """Return whether cross-validation should also report postprocessed metrics.

        Args:
            behavior: Behavior key to read.

        Returns:
            True if the behavior is configured to evaluate its postprocessing
            pipeline during cross-validation. Defaults to False.
        """
        return BehaviorSettings.from_dict(
            self.get_behavior(behavior),
            defaults=self._project_info.get(DEFAULT_BEHAVIOR_SETTINGS_KEY),
        ).evaluate_postprocessing_in_cv

    def remove_behavior(self, behavior: str) -> None:
        """Remove a behavior from the project settings.

        Args:
            behavior: Name of the behavior. A name the project does not have is ignored.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        try:
            del self._project_info[BEHAVIORS_KEY][behavior]
            self.save_project_file()
        except KeyError:
            pass

    def update_version(self):
        """Update the version number in the metadata if it differs from the current version.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        current_version = self._project_info.get(PROJECT_VERSION_KEY)
        if current_version != version_str():
            self.save_project_file({PROJECT_VERSION_KEY: version_str()})

    def rename_behavior(self, old_name: str, new_name: str) -> None:
        """Rename a behavior in the project settings.

        Args:
            old_name: Current name of the behavior to rename.
            new_name: New name for the behavior.

        Raises:
            KeyError: If the old behavior name does not exist or
                the new behavior name already exists.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._check_writable()
        if old_name not in self._project_info.get(BEHAVIORS_KEY, {}):
            raise KeyError(f"Behavior '{old_name}' not found in project.")

        if new_name in self._project_info.get(BEHAVIORS_KEY, {}):
            raise KeyError(f"Behavior '{new_name}' already exists in project.")

        self._project_info[BEHAVIORS_KEY][new_name] = self._project_info[BEHAVIORS_KEY].pop(
            old_name
        )

        # if the old behavior was the selected behavior, update to new name
        if self._project_info.get(SELECTED_BEHAVIOR_KEY) == old_name:
            self._project_info[SELECTED_BEHAVIOR_KEY] = new_name

        self.save_project_file()
