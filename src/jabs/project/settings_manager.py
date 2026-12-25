import copy
import json
import logging
import os
import socket
import typing
import uuid

import jabs.feature_extraction as feature_extraction
from jabs.core.constants import (
    CLASSIFIER_MODE_KEY,
    CV_GROUPING_KEY,
    CV_GROUPING_REGEX_KEY,
    EVALUATE_POSTPROCESSING_IN_CV_KEY,
    POSTPROCESSING_KEY,
)
from jabs.core.enums.classifier_mode import DEFAULT_CLASSIFIER_MODE, ClassifierMode
from jabs.core.enums.cv_grouping import (
    DEFAULT_CV_GROUPING_STRATEGY,
    CrossValidationGroupingStrategy,
)
from jabs.version import version_str

if typing.TYPE_CHECKING:
    from .project_paths import ProjectPaths

logger = logging.getLogger(__name__)

# Per-video metadata key marking a video as held out of classifier training.
EXCLUDE_FROM_TRAINING_KEY = "exclude_from_training"


class SettingsManager:
    """Class to manage project properties/settings."""

    def __init__(self, project_paths: "ProjectPaths"):
        """Initialize the ProjectProperties.

        Args:
            project_paths: ProjectPaths object to manage file paths.
        """
        self._paths = project_paths
        self._project_info = self._load_project_file()

    def _load_project_file(self) -> dict:
        """Load project properties from the project file.

        Returns:
            Dictionary of project properties.
        """
        try:
            with self._paths.project_file.open(mode="r", newline="\n") as f:
                settings = json.load(f)
        except FileNotFoundError:
            settings = {}

        # Ensure default keys exist
        settings.setdefault("behavior", {})
        settings.setdefault("window_sizes", [feature_extraction.DEFAULT_WINDOW_SIZE])

        return settings

    def save_project_file(self, data: dict | None = None):
        """Save project properties & settings to the project file.

        Args:
            data: Dictionary with state information to save.
        """
        # Merge data with current metadata
        if data is not None:
            self._project_info.update(data)

        self._project_info["version"] = version_str()

        # atomically save combined info to file using a unique temp filename for NFS safety
        target = self._paths.project_file
        tmp = target.with_name(f"{target.name}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with tmp.open("w") as f:
                json.dump(self._project_info, f, indent=2, sort_keys=True)
            tmp.replace(target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @property
    def project_settings(self) -> dict:
        """Get a copy of the current project properties and settings.

        Returns:
            dict
        """
        return dict(self._project_info)

    @property
    def behavior_names(self) -> list[str]:
        """Get a list of all behaviors defined in the project settings.

        Returns:
            List of behavior names.
        """
        return list(self._project_info.get("behavior", {}).keys())

    @property
    def project_metadata(self) -> dict:
        """Get project-level metadata.

        Returns:
            Dictionary of project-level metadata, or empty dict if none exists.
        """
        return self._project_info.get("metadata", {})

    @property
    def classifier_mode(self) -> ClassifierMode:
        """Get the classifier mode for the project.

        Returns:
            ClassifierMode: The configured classifier mode, defaulting to BINARY.
        """
        mode_str = self._project_info.get("settings", {}).get(
            CLASSIFIER_MODE_KEY, DEFAULT_CLASSIFIER_MODE.value
        )
        try:
            return ClassifierMode(mode_str)
        except ValueError:
            logger.warning("Invalid classifier mode %r in project file, using default", mode_str)
            return DEFAULT_CLASSIFIER_MODE

    @property
    def cv_grouping_strategy(self) -> CrossValidationGroupingStrategy:
        """Get the cross-validation grouping strategy for the project.

        Returns:
            CrossValidationGroupingStrategy: The CV grouping strategy.
        """
        grouping_str = self._project_info.get("settings", {}).get(
            CV_GROUPING_KEY, DEFAULT_CV_GROUPING_STRATEGY.value
        )
        try:
            return CrossValidationGroupingStrategy(grouping_str)
        except ValueError:
            logger.warning(
                "Invalid CV grouping strategy %r in project file, using default", grouping_str
            )
            return DEFAULT_CV_GROUPING_STRATEGY

    @property
    def cv_grouping_regex(self) -> str:
        """Get the filename-pattern regex used for cross-validation grouping.

        Only meaningful when :attr:`cv_grouping_strategy` is
        ``CrossValidationGroupingStrategy.FILENAME_PATTERN``.

        Returns:
            The configured regular expression, or an empty string if none is set.
        """
        return self._project_info.get("settings", {}).get(CV_GROUPING_REGEX_KEY, "")

    def video_metadata(self, video: str) -> dict:
        """Get metadata for a specific video.

        Args:
            video: Name of the video file.

        Returns:
            Dictionary of metadata for the specified video, or empty dict if none exists.
        """
        return self._project_info.get("video_files", {}).get(video, {}).get("metadata", {})

    def is_video_excluded(self, video: str) -> bool:
        """Return whether a video is excluded from classifier training.

        Args:
            video: Name of the video file.

        Returns:
            True if the video has been marked to be held out of training.
        """
        return bool(self.video_metadata(video).get(EXCLUDE_FROM_TRAINING_KEY, False))

    def set_video_excluded(self, video: str, excluded: bool) -> None:
        """Mark a video as excluded from (or included in) classifier training.

        The flag is stored in the video's per-video metadata and persisted to the
        project file. The video's ``video_files`` entry is created if it does not
        already exist.

        Args:
            video: Name of the video file.
            excluded: True to exclude the video from training, False to include it.
        """
        video_files = self._project_info.setdefault("video_files", {})
        video_entry = video_files.setdefault(video, {})
        metadata = video_entry.setdefault("metadata", {})
        metadata[EXCLUDE_FROM_TRAINING_KEY] = excluded
        self.save_project_file()

    def remove_video_from_project_file(self, video_name: str, sync=True) -> None:
        """Remove a video entry from the project if it exists.

        Note: does not remove any associated video or data files from disk, this only
         removes the entry from the project.json file.

        Args:
            video_name: Name of the video file to remove.
            sync: If True, save the project file after removal to sync the on-disk copy. Defaults to True.
        """
        video_files = self._project_info.get("video_files", {})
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
        """
        video_files = self._project_info.get("video_files", {})

        if replace:
            # Remove all existing metadata
            self._project_info.pop("metadata", None)
            for video_entry in video_files.values():
                video_entry.pop("metadata", None)

        # Merge or replace project-level metadata
        if "project" in metadata:
            existing_project_meta = self._project_info.get("metadata", {}) if not replace else {}
            merged_project_meta = dict(existing_project_meta)
            merged_project_meta.update(metadata["project"])
            self._project_info["metadata"] = merged_project_meta

        # Merge or replace per-video metadata
        for video_name, video_metadata in metadata.get("videos", {}).items():
            if video_name not in video_files:
                raise KeyError(f"Video '{video_name}' not found in project.")

            video_entry = video_files[video_name]
            existing_video_meta = video_entry.get("metadata", {}) if not replace else {}
            merged_video_meta = dict(existing_video_meta)
            merged_video_meta.update(video_metadata)
            video_entry["metadata"] = merged_video_meta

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
        """
        all_behavior_data = self._project_info.get("behavior", {})
        if behavior in all_behavior_data:
            merged_data = all_behavior_data[behavior]
        else:
            merged_data = copy.deepcopy(self._project_info.get("defaults", {}))
        merged_data.update(data)

        all_behavior_data[behavior] = merged_data
        self.save_project_file({"behavior": all_behavior_data})

    def get_behavior(self, behavior: str) -> dict:
        """Get metadata specific to a requested behavior.

        Args:
            behavior: Behavior key to read.

        Returns:
            Dictionary of behavior metadata.
        """
        return self._project_info.get("behavior", {}).get(behavior, {})

    def postprocessing_config(self, behavior: str) -> list[dict]:
        """Get the prediction postprocessing stage configuration for a behavior.

        Args:
            behavior: Behavior key to read.

        Returns:
            Ordered list of stage configuration dicts, suitable for
            :class:`~jabs.behavior.postprocessing.PostprocessingPipeline`. Empty
            when the behavior has no postprocessing configured.
        """
        return self.get_behavior(behavior).get(POSTPROCESSING_KEY, [])

    def multiclass_postprocessing_config(self, fallback_behavior: str | None = None) -> list[dict]:
        """Get the shared prediction postprocessing stage configuration for multi-class mode.

        Args:
            fallback_behavior: Optional behavior key to check before falling back
                to the first configured behavior or project defaults.

        Returns:
            Copy of the ordered stage configuration list, or ``[]`` when none is
            configured.
        """
        candidates: list[str] = []
        if fallback_behavior and fallback_behavior in self.behavior_names:
            candidates.append(fallback_behavior)
        for beh in self.behavior_names:
            if beh not in candidates:
                candidates.append(beh)

        for beh in candidates:
            cfg = self.get_behavior(beh).get(POSTPROCESSING_KEY)
            if isinstance(cfg, list):
                return copy.deepcopy(cfg)

        default_cfg = self._project_info.get("defaults", {}).get(POSTPROCESSING_KEY, [])
        return copy.deepcopy(default_cfg) if isinstance(default_cfg, list) else []

    def evaluate_postprocessing_in_cv(self, behavior: str) -> bool:
        """Return whether cross-validation should also report postprocessed metrics.

        Args:
            behavior: Behavior key to read.

        Returns:
            True if the behavior is configured to evaluate its postprocessing
            pipeline during cross-validation. Defaults to False.
        """
        return bool(self.get_behavior(behavior).get(EVALUATE_POSTPROCESSING_IN_CV_KEY, False))

    def remove_behavior(self, behavior: str) -> None:
        """remove behavior from project settings"""
        try:
            del self._project_info["behavior"][behavior]
            self.save_project_file()
        except KeyError:
            pass

    def update_version(self):
        """Update the version number in the metadata if it differs from the current version."""
        current_version = self._project_info.get("version")
        if current_version != version_str():
            self.save_project_file({"version": version_str()})

    def rename_behavior(self, old_name: str, new_name: str) -> None:
        """Rename a behavior in the project settings.

        Args:
            old_name: Current name of the behavior to rename.
            new_name: New name for the behavior.

        Raises:
            KeyError: If the old behavior name does not exist or
                the new behavior name already exists.
        """
        if old_name not in self._project_info.get("behavior", {}):
            raise KeyError(f"Behavior '{old_name}' not found in project.")

        if new_name in self._project_info.get("behavior", {}):
            raise KeyError(f"Behavior '{new_name}' already exists in project.")

        self._project_info["behavior"][new_name] = self._project_info["behavior"].pop(old_name)

        # if the old behavior was the selected behavior, update to new name
        if self._project_info.get("selected_behavior") == old_name:
            self._project_info["selected_behavior"] = new_name

        self.save_project_file()
