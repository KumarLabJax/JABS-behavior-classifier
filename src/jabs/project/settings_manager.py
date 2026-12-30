"""Read and change a JABS project's settings, stored in ``jabs/project.json``."""

import copy
import functools
import json
import logging
import threading
import typing
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Concatenate, ParamSpec, TypeVar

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
    new_settings_problems,
)
from jabs.io.project import read_project_file, save_project_file
from jabs.version import version_str

if typing.TYPE_CHECKING:
    from jabs.io.project import ProjectPaths

logger = logging.getLogger(__name__)

# each session saves its own value of these, so another program changing one is not news
_PER_SESSION_KEYS = frozenset({SELECTED_BEHAVIOR_KEY, PROJECT_VERSION_KEY})


def _with_default_keys(content: Mapping[str, Any]) -> dict[str, Any]:
    """Return a file's content with the keys JABS expects to exist."""
    return {BEHAVIORS_KEY: {}, WINDOW_SIZES_KEY: [DEFAULT_WINDOW_SIZE], **content}


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _one_at_a_time(
    method: Callable[Concatenate["SettingsManager", _P], _R],
) -> Callable[Concatenate["SettingsManager", _P], _R]:
    """Let one thread at a time change a manager's settings.

    A change is made on a copy of the settings, which would undo a change that another
    thread saved after the copy was made.
    """

    @functools.wraps(method)
    def locked(self: "SettingsManager", *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with self._lock:
            return method(self, *args, **kwargs)

    return locked


def _changes_settings(
    method: Callable[Concatenate["SettingsManager", _P], _R],
) -> Callable[Concatenate["SettingsManager", _P], _R]:
    """Raise before a read-only manager's settings change, then change them one at a time."""
    locked = _one_at_a_time(method)

    @functools.wraps(method)
    def checked(self: "SettingsManager", *args: _P.args, **kwargs: _P.kwargs) -> _R:
        if self._read_only:
            raise ProjectReadOnlyError(
                f"Cannot change {self._paths.project_file}: the project was opened read-only."
            )
        return locked(self, *args, **kwargs)

    return checked


class SettingsManager:
    """Class to manage project properties/settings.

    The settings are held in memory as the dict stored in ``project.json``, and the dict
    methods here read and change it. :attr:`settings` and :meth:`behavior_settings` give
    typed views (see :mod:`jabs.core.types.project_settings`).

    Saving writes only this session's changes: other programs can save the file while
    the project is open, and :func:`jabs.io.project.save_project_file` merges their
    changes with this session's. A save that would store a value JABS cannot use raises
    :class:`~jabs.core.types.ProjectSettingsError` and writes nothing; values that were
    already in the file are only logged when it is read. A save that raises any error
    leaves the settings in memory as they were.

    The session keeps using its own settings, so that they don't change while it is in
    the middle of something. Open the project again to use another program's changes.

    A read-only manager reads the file the same way, and every method that would change
    the settings raises :class:`~jabs.core.exceptions.ProjectReadOnlyError` before it
    changes anything.

    Attributes:
        on_outside_change: Called when a save finds that the file has changes from another
            program, in the thread that saved.
    """

    def __init__(self, project_paths: "ProjectPaths", *, read_only: bool = False):
        """Initialize the ProjectProperties.

        Args:
            project_paths: ProjectPaths object to manage file paths.
            read_only: Whether the project was opened read-only.
        """
        self._paths = project_paths
        self._read_only = read_only
        self._lock = threading.RLock()
        # the settings as last read or saved, without other programs' changes, which
        # save_project_file merges this session's changes against
        self._base: dict[str, Any] = {}
        self._project_info: dict[str, Any] = {}
        # what the file held when this session last looked: its behaviors, and its
        # modification time and size, which tell whether it has changed since
        self._listed_behaviors: frozenset[str] = frozenset()
        self._file_state: tuple[int, int] | None = None
        self.on_outside_change: Callable[[], None] | None = None

        self._file_state = self._read_file_state()
        content = read_project_file(self._paths.project_file)
        for problem in sorted(ProjectSettings.from_dict(content).problems):
            logger.warning("%s: %s", self._paths.project_file, problem)
        self._use(content)
        self._found(content)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state to pickle, for a project that is sent to a worker process.

        The lock can't be pickled, and the listener belongs to this process.
        """
        return {**self.__dict__, "_lock": None, "on_outside_change": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled manager, with a lock of its own."""
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def _use(self, content: Mapping[str, Any]) -> None:
        """Make ``content`` this session's settings, as last read or saved."""
        self._base = copy.deepcopy(dict(content))
        # one assignment, because other threads read the settings
        self._project_info = _with_default_keys(content)

    def _refuse_new_problems(self, content: Mapping[str, Any], on_disk: Mapping[str, Any]) -> None:
        """Refuse to save a value JABS cannot use, unless the file already holds it.

        Args:
            content: The content about to be written.
            on_disk: The content of the file now.

        Raises:
            ProjectSettingsError: If ``content`` adds such a value.
        """
        if problems := new_settings_problems(content, self._base, on_disk):
            raise ProjectSettingsError(problems)

    def _read_file_state(self) -> tuple[int, int] | None:
        """Return the file's modification time and size, or None if there is no file."""
        try:
            status = self._paths.project_file.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size

    def _found(self, on_disk: Mapping[str, Any]) -> None:
        """Remember what the file holds, and report another program's changes in it.

        Args:
            on_disk: The file's content.
        """
        listed = on_disk.get(BEHAVIORS_KEY)
        self._listed_behaviors = frozenset(listed if isinstance(listed, Mapping) else ())
        own = self._project_info
        on_disk = _with_default_keys(on_disk)
        if self.on_outside_change is not None and any(
            on_disk.get(key) != own.get(key) for key in {*on_disk, *own} - _PER_SESSION_KEYS
        ):
            self.on_outside_change()

    @_changes_settings
    def keep_labeled_behaviors(self, labeled: Iterable[str]) -> None:
        """List a behavior again if another program renamed or removed it.

        Call this after saving labels. They are saved under the names this session has, and
        would otherwise belong to no behavior.

        Args:
            labeled: Names that labels were saved for. Any that aren't one of this
                session's behaviors are ignored.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        try:
            state = self._read_file_state()
            if state is None:
                return
            if state != self._file_state:
                on_disk = read_project_file(self._paths.project_file)
                self._file_state = state
                # a damaged file can hold something else, which the next save replaces
                self._found(on_disk if isinstance(on_disk, dict) else {})
            behaviors = self._project_info[BEHAVIORS_KEY]
            missing = {name for name in labeled if name in behaviors} - self._listed_behaviors
            if missing:
                logger.warning(
                    "Listing %s again, which another program renamed or removed, because "
                    "labels were saved for it",
                    ", ".join(sorted(missing)),
                )
                kept = {k: v for k, v in self._base[BEHAVIORS_KEY].items() if k not in missing}
                # without them in the base, they count as behaviors this session adds
                self._save(dict(self._project_info), base={**self._base, BEHAVIORS_KEY: kept})
        except (OSError, ValueError) as e:
            # the labels are saved, and the next save of the settings reports the problem
            logger.warning("Unable to check %s: %s", self._paths.project_file, e)

    def _save(self, content: dict[str, Any], base: Mapping[str, Any] | None = None) -> None:
        """Save the project's settings, and use them once they are saved.

        Args:
            content: All of the settings: a changed copy of the current ones, never the
                current ones themselves, so that a failed save changes nothing.
            base: Settings that the changes were made to, if not the ones last read or
                saved.

        Raises:
            ProjectSettingsError: If the save would store a value JABS cannot use.
            OSError: If the file cannot be read or written.
        """
        content[PROJECT_VERSION_KEY] = version_str()
        # plain JSON values, so that they can be compared with the file's
        content = json.loads(json.dumps(content))
        written = save_project_file(
            self._paths.project_file,
            content,
            base=self._base if base is None else base,
            check=self._refuse_new_problems,
        )
        self._file_state = self._read_file_state()
        self._use(content)
        self._found(written)

    @_changes_settings
    def save_project_file(self, data: dict | None = None):
        """Save project properties & settings to the project file.

        Changes another program saved to the file since this session last read or wrote
        it are kept; see :func:`jabs.io.project.save_project_file`.

        Args:
            data: Top-level keys to set before saving. Each replaces the stored value
                whole.

        Raises:
            ProjectSettingsError: If the save would store a value JABS cannot use, on its
                own or together with another program's changes. Nothing is written.
            ProjectReadOnlyError: If the project was opened read-only.
        """
        self._save({**self._project_info, **(data or {})})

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

    @_changes_settings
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
        content = copy.deepcopy(self._project_info)
        video_files = content.setdefault(VIDEO_FILES_KEY, {})
        video_entry = video_files.setdefault(video, {})
        metadata = video_entry.setdefault(VIDEO_METADATA_KEY, {})
        metadata[EXCLUDE_FROM_TRAINING_KEY] = excluded
        self._save(content)

    @_changes_settings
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
        content = copy.deepcopy(self._project_info)
        content.get(VIDEO_FILES_KEY, {}).pop(video_name, None)

        if sync:
            self._save(content)
        else:
            self._project_info = content

    @_changes_settings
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
            ProjectReadOnlyError: If the project was opened read-only.

        Note:
            See src/jabs/schema/metadata.py for metadata schema.
        """
        content = copy.deepcopy(self._project_info)
        video_files = content.get(VIDEO_FILES_KEY, {})

        if replace:
            # Remove all existing metadata
            content.pop(PROJECT_METADATA_KEY, None)
            for video_entry in video_files.values():
                video_entry.pop(VIDEO_METADATA_KEY, None)

        # Merge or replace project-level metadata
        if "project" in metadata:
            existing_project_meta = content.get(PROJECT_METADATA_KEY, {}) if not replace else {}
            merged_project_meta = dict(existing_project_meta)
            merged_project_meta.update(metadata["project"])
            content[PROJECT_METADATA_KEY] = merged_project_meta

        # Merge or replace per-video metadata
        for video_name, video_metadata in metadata.get("videos", {}).items():
            if video_name not in video_files:
                raise KeyError(f"Video '{video_name}' not found in project.")

            video_entry = video_files[video_name]
            existing_video_meta = video_entry.get(VIDEO_METADATA_KEY, {}) if not replace else {}
            merged_video_meta = dict(existing_video_meta)
            merged_video_meta.update(video_metadata)
            video_entry[VIDEO_METADATA_KEY] = merged_video_meta

        self._save(content)

    @_changes_settings
    def save_behavior(self, behavior: str, data: dict) -> None:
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
        content = copy.deepcopy(self._project_info)
        behaviors = content.setdefault(BEHAVIORS_KEY, {})
        if behavior not in behaviors:
            behaviors[behavior] = copy.deepcopy(content.get(DEFAULT_BEHAVIOR_SETTINGS_KEY, {}))
        behaviors[behavior].update(data)
        self._save(content)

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

    @_changes_settings
    def remove_behavior(self, behavior: str) -> None:
        """Remove a behavior from the project settings.

        Args:
            behavior: Name of the behavior. A name the project does not have is ignored.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        content = copy.deepcopy(self._project_info)
        behaviors = content.get(BEHAVIORS_KEY, {})
        if behavior in behaviors:
            del behaviors[behavior]
            self._save(content)

    @_changes_settings
    def update_version(self):
        """Update the version number in the metadata if it differs from the current version.

        Raises:
            ProjectReadOnlyError: If the project was opened read-only.
        """
        current_version = self._project_info.get(PROJECT_VERSION_KEY)
        if current_version != version_str():
            self.save_project_file({PROJECT_VERSION_KEY: version_str()})

    @_changes_settings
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
        if old_name not in self._project_info.get(BEHAVIORS_KEY, {}):
            raise KeyError(f"Behavior '{old_name}' not found in project.")

        if new_name in self._project_info.get(BEHAVIORS_KEY, {}):
            raise KeyError(f"Behavior '{new_name}' already exists in project.")

        content = copy.deepcopy(self._project_info)
        content[BEHAVIORS_KEY][new_name] = content[BEHAVIORS_KEY].pop(old_name)

        # if the old behavior was the selected behavior, update to new name
        if content.get(SELECTED_BEHAVIOR_KEY) == old_name:
            content[SELECTED_BEHAVIOR_KEY] = new_name

        self._save(content)
