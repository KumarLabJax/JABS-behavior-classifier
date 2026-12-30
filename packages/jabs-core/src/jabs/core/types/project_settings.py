"""Typed view of a JABS project's settings file, ``jabs/project.json``.

The settings file is plain JSON written by several JABS releases and tools, so a key
can be missing, stored in an older form (``cm_units`` as ``0`` or ``1``), or hold a
value JABS cannot use. :class:`ProjectSettings` reads the file's content into frozen
dataclasses with every fallback applied in one place. It lists the values it cannot use
in :attr:`ProjectSettings.problems` instead of raising, so a project with a bad value
still opens.

These types describe the file; they never write it. :mod:`jabs.io.project` reads and
writes the file and keeps every key and value it was not asked to change, so a file
round-trips unchanged even when it holds keys this release does not know.
"""

from __future__ import annotations

import copy
import json
import reprlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jabs.core.constants import (
    BEHAVIORS_KEY,
    CACHE_FORMAT_KEY,
    CLASSIFIER_MODE_KEY,
    CV_GROUPING_KEY,
    CV_GROUPING_REGEX_KEY,
    DEFAULT_BEHAVIOR_SETTINGS_KEY,
    DEFAULT_WINDOW_SIZE,
    EXCLUDE_FROM_TRAINING_KEY,
    PROJECT_METADATA_KEY,
    PROJECT_SETTINGS_KEY,
    PROJECT_VERSION_KEY,
    SELECTED_BEHAVIOR_KEY,
    VIDEO_FILES_KEY,
    VIDEO_IDENTITIES_KEY,
    VIDEO_METADATA_KEY,
    WINDOW_SIZES_KEY,
)
from jabs.core.enums.cache_format import CacheFormat
from jabs.core.enums.classifier_mode import DEFAULT_CLASSIFIER_MODE, ClassifierMode
from jabs.core.enums.cv_grouping import (
    DEFAULT_CV_GROUPING_STRATEGY,
    CrossValidationGroupingStrategy,
    compile_grouping_regex,
)

__all__ = [
    "BehaviorSettings",
    "ProjectSettings",
    "ProjectSettingsError",
    "ProjectVideo",
    "behavior_settings_problems",
    "new_settings_problems",
]

# keeps a problem message readable when the offending value is a large list or dict
_repr = reprlib.Repr()
_repr.maxstring = _repr.maxother = 60
_repr.maxlist = _repr.maxdict = 4
_describe = _repr.repr


class ProjectSettingsError(ValueError):
    """Settings that JABS cannot use.

    Attributes:
        problems: One description for each value JABS cannot use.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        """Create the error.

        Args:
            problems: One description for each value JABS cannot use.
        """
        self.problems: tuple[str, ...] = tuple(problems)
        super().__init__("; ".join(self.problems))


class _UnusableValueError(ValueError):
    """A stored value cannot be used.

    Attributes:
        values: The value, or only the parts of it that cannot be used.
    """

    def __init__(self, message: str, values: Iterable[Any]) -> None:
        """Create the error.

        Args:
            message: What the value must be, and what it is.
            values: The value, or only the parts of it that cannot be used.
        """
        self.values = tuple(values)
        super().__init__(message)


@dataclass(frozen=True)
class _Problem:
    """A stored value JABS cannot use.

    Attributes:
        message: Description that names where the value is stored.
        causes: The setting's name with each value at fault, as JSON text. They don't
            name the behavior, so a problem has the same causes after its behavior is
            renamed, or in a behavior created from the project defaults.
    """

    message: str
    causes: frozenset[tuple[str, str]]


def _problem(setting: str, message: str, *values: Any) -> _Problem:
    """Return a problem caused by ``values`` of ``setting``."""
    return _Problem(
        message,
        frozenset((setting, json.dumps(v, sort_keys=True, default=repr)) for v in values),
    )


def _is_int(value: object) -> bool:
    """Return True for an int that is not a bool (a JSON true is an int in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: Any) -> int:
    """Return ``value`` if it is a positive integer.

    Raises:
        _UnusableValueError: If it is not.
    """
    if _is_int(value) and value > 0:
        return value
    raise _UnusableValueError(f"must be a positive integer, not {_describe(value)}", [value])


def _is_flag(value: object) -> bool:
    """Return True for a bool, or for 0 or 1, which feature extraction reads as one."""
    return isinstance(value, bool) or (_is_int(value) and value in (0, 1))


def _flag(value: Any) -> bool:
    """Return a true or false value, which can be stored as 1 or 0.

    Raises:
        _UnusableValueError: If it is neither a bool nor 0 or 1.
    """
    if _is_flag(value):
        return bool(value)
    raise _UnusableValueError(f"must be true or false, not {_describe(value)}", [value])


def _flag_map(value: Any) -> dict[str, bool]:
    """Return a mapping of names to true or false.

    Raises:
        _UnusableValueError: If ``value`` is not such a mapping.
    """
    unusable: list[Any] = [value]
    if isinstance(value, Mapping):
        unusable = [
            [name, enabled]
            for name, enabled in value.items()
            if not (isinstance(name, str) and _is_flag(enabled))
        ]
    if unusable:
        raise _UnusableValueError(
            f"must map names to true or false, not {_describe(value)}", unusable
        )
    return {name: bool(enabled) for name, enabled in value.items()}


def _stage_list(value: Any) -> tuple[dict[str, Any], ...]:
    """Return a list of postprocessing stage configurations.

    Only the shape is checked here: each stage's name and parameters are checked by the
    postprocessing pipeline.

    Raises:
        _UnusableValueError: If ``value`` is not a list of objects.
    """
    unusable: list[Any] = [value]
    if isinstance(value, list):
        unusable = [stage for stage in value if not isinstance(stage, Mapping)]
    if unusable:
        raise _UnusableValueError(
            f"must be a list of stage configurations, not {_describe(value)}", unusable
        )
    return tuple(copy.deepcopy(dict(stage)) for stage in value)


# How each behavior setting is read, keyed by its name in project.json. A parser returns
# the value JABS uses, or raises _UnusableValueError for a value JABS cannot use.
_BEHAVIOR_PARSERS: dict[str, Callable[[Any], Any]] = {
    "window_size": _positive_int,
    "cm_units": _flag,
    "social": _flag,
    "segmentation": _flag,
    "static_objects": _flag_map,
    "window": _flag,
    "fft": _flag,
    "balance_labels": _flag,
    "symmetric_behavior": _flag,
    "postprocessing": _stage_list,
    "evaluate_postprocessing_in_cv": _flag,
}


@dataclass(frozen=True, kw_only=True)
class BehaviorSettings:
    """A behavior's feature and training settings, with every value resolved.

    The field names are the keys used in ``project.json``. Build one with
    :meth:`from_dict`, which takes each value from the behavior's stored settings, then
    from the project defaults, then from the field default. The field defaults are what
    feature extraction does when a key is missing: a missing feature group is computed,
    so ``social``, ``segmentation``, ``window`` and ``fft`` default to true.

    Attributes:
        window_size: Frames on each side of a frame that window features use.
        cm_units: Whether distances are in centimeters rather than pixels.
        social: Whether social features are used.
        segmentation: Whether segmentation features are used.
        static_objects: Whether each landmark's features are used, keyed by landmark
            name. A landmark not listed is used.
        window: Whether window features are used.
        fft: Whether FFT window features are used.
        balance_labels: Whether training balances the classes.
        symmetric_behavior: Whether training adds left/right mirrored copies.
        postprocessing: Prediction postprocessing stage configurations, in order.
        evaluate_postprocessing_in_cv: Whether cross-validation also reports metrics
            with postprocessing applied.
        extra: Stored keys this release does not define, with their values.
    """

    window_size: int = DEFAULT_WINDOW_SIZE
    cm_units: bool = False
    social: bool = True
    segmentation: bool = True
    static_objects: Mapping[str, bool] = field(default_factory=dict)
    window: bool = True
    fft: bool = True
    balance_labels: bool = False
    symmetric_behavior: bool = False
    postprocessing: tuple[Mapping[str, Any], ...] = ()
    evaluate_postprocessing_in_cv: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        stored: Mapping[str, Any] | None,
        *,
        defaults: Mapping[str, Any] | None = None,
    ) -> BehaviorSettings:
        """Resolve settings from a behavior's stored values and the project defaults.

        Each value comes from ``stored`` when it holds a usable one, then from
        ``defaults``, then from the field default. ``static_objects`` is resolved per
        landmark the same way. A value JABS cannot use counts as missing;
        :func:`behavior_settings_problems` names them.

        Args:
            stored: The behavior's settings as stored in ``project.json``, or None.
            defaults: The project's default behavior settings, or None.

        Returns:
            The resolved settings.
        """
        stored = stored if isinstance(stored, Mapping) else {}
        defaults = defaults if isinstance(defaults, Mapping) else {}
        values: dict[str, Any] = {}
        for key, parse in _BEHAVIOR_PARSERS.items():
            if key == "static_objects":
                continue
            for source in (stored, defaults):
                if key in source:
                    try:
                        values[key] = parse(source[key])
                        break
                    except _UnusableValueError:
                        continue

        landmarks: dict[str, bool] = {}
        for source in (defaults, stored):
            try:
                landmarks.update(_flag_map(source.get("static_objects", {})))
            except _UnusableValueError:
                continue
        values["static_objects"] = landmarks

        extra = {
            key: copy.deepcopy(value)
            for key, value in stored.items()
            if key not in _BEHAVIOR_PARSERS
        }
        return cls(**values, extra=extra)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as ``project.json`` stores them.

        Every field is written, so the result does not depend on the project defaults.
        Keys from :attr:`extra` are kept.

        Returns:
            A new dict that can be stored as a behavior's settings.
        """
        data: dict[str, Any] = copy.deepcopy(dict(self.extra))
        data.update(
            {
                "window_size": self.window_size,
                "cm_units": self.cm_units,
                "social": self.social,
                "segmentation": self.segmentation,
                "static_objects": dict(self.static_objects),
                "window": self.window,
                "fft": self.fft,
                "balance_labels": self.balance_labels,
                "symmetric_behavior": self.symmetric_behavior,
                "postprocessing": [copy.deepcopy(dict(stage)) for stage in self.postprocessing],
                "evaluate_postprocessing_in_cv": self.evaluate_postprocessing_in_cv,
            }
        )
        return data


def behavior_settings_problems(stored: Any) -> list[str]:
    """Describe the stored behavior settings JABS cannot use.

    Keys this release does not define are not problems: they are kept as they are.

    Args:
        stored: A behavior's settings as stored in ``project.json``.

    Returns:
        One description for each value JABS cannot use, empty if there are none.
    """
    return [problem.message for problem in _behavior_problems(stored)]


def _behavior_problems(stored: Any, where: str = "") -> list[_Problem]:
    """Find the stored behavior settings JABS cannot use.

    Args:
        stored: A behavior's settings as stored in ``project.json``.
        where: Text to start each message with.

    Returns:
        One problem for each setting JABS cannot use, empty if there are none.
    """
    if not isinstance(stored, Mapping):
        message = f"{where}must be an object, not {_describe(stored)}"
        return [_problem(BEHAVIORS_KEY, message, stored)]
    problems = []
    for key, parse in _BEHAVIOR_PARSERS.items():
        if key in stored:
            try:
                parse(stored[key])
            except _UnusableValueError as e:
                problems.append(_problem(key, f"{where}{key} {e}", *e.values))
    return problems


def new_settings_problems(content: Any, *earlier: Any) -> list[str]:
    """Describe the values JABS cannot use that no earlier version of the file held.

    A value counts as held if the same setting had it anywhere, in any behavior or in the
    project defaults. Renaming a behavior, creating one from the defaults, or changing
    another entry of the same list or object therefore adds no problem.

    Args:
        content: Content of ``project.json`` to check.
        *earlier: Earlier versions of the content to compare it with.

    Returns:
        One description for each such value, empty if there are none.
    """
    problems = ProjectSettings._read(content)[1]
    if not problems:
        return []
    held = {
        cause
        for version in earlier
        for problem in ProjectSettings._read(version)[1]
        for cause in problem.causes
    }
    return [problem.message for problem in problems if not problem.causes <= held]


@dataclass(frozen=True, kw_only=True)
class ProjectVideo:
    """What ``project.json`` records about one of the project's videos.

    Attributes:
        identities: Number of animals in the video's pose file, or None if not recorded.
        metadata: User metadata for the video.
        extra: Stored keys this release does not define, with their values.
    """

    identities: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, entry: Any) -> ProjectVideo:
        """Read one entry of ``video_files``.

        Use :meth:`ProjectSettings.from_dict` to also learn which values JABS cannot use.

        Args:
            entry: The stored entry.

        Returns:
            What the entry records; a value JABS cannot use is left at its default.
        """
        return _video("", entry, [])

    @property
    def excluded_from_training(self) -> bool:
        """Whether the video is held out of classifier training."""
        return bool(self.metadata.get(EXCLUDE_FROM_TRAINING_KEY, False))


_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {
        BEHAVIORS_KEY,
        DEFAULT_BEHAVIOR_SETTINGS_KEY,
        PROJECT_SETTINGS_KEY,
        WINDOW_SIZES_KEY,
        SELECTED_BEHAVIOR_KEY,
        VIDEO_FILES_KEY,
        PROJECT_METADATA_KEY,
        PROJECT_VERSION_KEY,
    }
)
_KNOWN_PROJECT_SETTINGS = frozenset(
    {CLASSIFIER_MODE_KEY, CV_GROUPING_KEY, CV_GROUPING_REGEX_KEY, CACHE_FORMAT_KEY}
)
_KNOWN_VIDEO_KEYS = frozenset({VIDEO_IDENTITIES_KEY, VIDEO_METADATA_KEY})


@dataclass(frozen=True, kw_only=True)
class ProjectSettings:
    """The content of a project's ``project.json``, with every fallback applied.

    Build one with :meth:`from_dict`. It is a snapshot: it does not change when the
    file does, and changing the mappings it holds does not change the file.

    Attributes:
        classifier_mode: Whether the project trains one binary classifier per behavior
            or one multi-class classifier.
        cv_grouping_strategy: How cross-validation groups the labeled data.
        cv_grouping_regex: Regular expression that extracts a group from a video's file
            name, used with the filename-pattern grouping strategy.
        cache_format: Format of the project's feature cache, or None if not recorded.
        window_sizes: Window sizes offered in the GUI.
        selected_behavior: Behavior the GUI had selected, or None.
        behaviors: Each behavior's settings as stored, keyed by behavior name, in the
            order the file lists them. :meth:`behavior_settings` resolves them.
        defaults: The project's default behavior settings as stored, or None if the
            file has none.
        videos: What the file records about each video, keyed by video file name.
        metadata: User metadata for the project.
        version: JABS version that last saved the file, or None.
        extra_settings: Keys under ``settings`` that this release does not define.
        extra: Top-level keys this release does not define.
        problems: One description for each value JABS cannot use; each was replaced by
            its fallback.
    """

    classifier_mode: ClassifierMode = DEFAULT_CLASSIFIER_MODE
    cv_grouping_strategy: CrossValidationGroupingStrategy = DEFAULT_CV_GROUPING_STRATEGY
    cv_grouping_regex: str = ""
    cache_format: CacheFormat | None = None
    window_sizes: tuple[int, ...] = (DEFAULT_WINDOW_SIZE,)
    selected_behavior: str | None = None
    behaviors: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    defaults: Mapping[str, Any] | None = None
    videos: Mapping[str, ProjectVideo] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    version: str | None = None
    extra_settings: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)
    problems: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> ProjectSettings:
        """Read the content of a ``project.json`` file.

        Never raises for a bad value: it is replaced by its fallback and described in
        :attr:`problems`.

        Args:
            data: The parsed JSON content of the file.

        Returns:
            The settings.
        """
        return cls._read(data)[0]

    @classmethod
    def _read(cls, data: Any) -> tuple[ProjectSettings, list[_Problem]]:
        """Read the content of a file, and find the values in it JABS cannot use."""
        problems: list[_Problem] = []
        if not isinstance(data, Mapping):
            message = f"the file must hold a JSON object, not {_describe(data)}"
            problems.append(_problem("", message, data))
            data = {}
        values: dict[str, Any] = {}

        section = _object(data, PROJECT_SETTINGS_KEY, problems)
        values.update(_project_section(section, problems))
        values["extra_settings"] = {
            key: copy.deepcopy(value)
            for key, value in section.items()
            if key not in _KNOWN_PROJECT_SETTINGS
        }

        if WINDOW_SIZES_KEY in data:
            sizes = data[WINDOW_SIZES_KEY]
            unusable: list[Any] = [sizes]
            if isinstance(sizes, list) and sizes:
                unusable = [s for s in sizes if not (_is_int(s) and s > 0)]
            if unusable:
                message = (
                    f"{WINDOW_SIZES_KEY} must be a list of positive integers, "
                    f"not {_describe(sizes)}"
                )
                problems.append(_problem(WINDOW_SIZES_KEY, message, *unusable))
            else:
                values["window_sizes"] = tuple(sizes)

        selected = data.get(SELECTED_BEHAVIOR_KEY)
        if selected is None or isinstance(selected, str):
            values["selected_behavior"] = selected
        else:
            message = f"{SELECTED_BEHAVIOR_KEY} must be a string, not {_describe(selected)}"
            problems.append(_problem(SELECTED_BEHAVIOR_KEY, message, selected))

        behaviors: dict[str, Mapping[str, Any]] = {}
        for name, stored in _object(data, BEHAVIORS_KEY, problems).items():
            problems.extend(_behavior_problems(stored, f"behavior {name!r}: "))
            behaviors[name] = copy.deepcopy(stored) if isinstance(stored, Mapping) else {}
        values["behaviors"] = behaviors

        if DEFAULT_BEHAVIOR_SETTINGS_KEY in data:
            stored_defaults = data[DEFAULT_BEHAVIOR_SETTINGS_KEY]
            problems.extend(
                _behavior_problems(stored_defaults, f"{DEFAULT_BEHAVIOR_SETTINGS_KEY}: ")
            )
            if isinstance(stored_defaults, Mapping):
                values["defaults"] = copy.deepcopy(stored_defaults)

        values["videos"] = {
            name: _video(name, entry, problems)
            for name, entry in _object(data, VIDEO_FILES_KEY, problems).items()
        }
        values["metadata"] = copy.deepcopy(_object(data, PROJECT_METADATA_KEY, problems))

        version = data.get(PROJECT_VERSION_KEY)
        if version is None or isinstance(version, str):
            values["version"] = version
        else:
            message = f"{PROJECT_VERSION_KEY} must be a string, not {_describe(version)}"
            problems.append(_problem(PROJECT_VERSION_KEY, message, version))

        values["extra"] = {
            key: copy.deepcopy(value)
            for key, value in data.items()
            if key not in _KNOWN_TOP_LEVEL_KEYS
        }
        settings = cls(**values, problems=tuple(problem.message for problem in problems))
        return settings, problems

    @property
    def behavior_names(self) -> list[str]:
        """Names of the project's behaviors, in the order the file lists them."""
        return list(self.behaviors)

    def behavior_settings(self, behavior: str) -> BehaviorSettings:
        """Return a behavior's settings, resolved over the project defaults.

        Args:
            behavior: Name of the behavior.

        Returns:
            The settings: each value is the behavior's own, then the project default,
            then the field default.

        Raises:
            KeyError: If the project has no behavior with that name.
        """
        if behavior not in self.behaviors:
            raise KeyError(f"Behavior {behavior!r} not found in project.")
        return BehaviorSettings.from_dict(self.behaviors[behavior], defaults=self.defaults)

    def default_behavior_settings(self) -> BehaviorSettings:
        """Return the project's default behavior settings, resolved.

        Returns:
            The settings a new behavior starts with: each value is the project default,
            then the field default.
        """
        return BehaviorSettings.from_dict(self.defaults)

    def is_video_excluded(self, video: str) -> bool:
        """Return whether a video is held out of classifier training.

        Args:
            video: Video file name.

        Returns:
            True if the file marks the video as excluded; False otherwise, including for
            a video the file does not list.
        """
        entry = self.videos.get(video)
        return entry is not None and entry.excluded_from_training


def _object(data: Mapping[str, Any], key: str, problems: list[_Problem]) -> Mapping[str, Any]:
    """Return the object stored under ``key``, or an empty one if it is missing or not one.

    Args:
        data: Object to read from.
        key: Key to read.
        problems: List to append a problem to if the value is not an object.
    """
    value = data.get(key, {})
    if isinstance(value, Mapping):
        return value
    problems.append(_problem(key, f"{key} must be an object, not {_describe(value)}", value))
    return {}


def _project_section(section: Mapping[str, Any], problems: list[_Problem]) -> dict[str, Any]:
    """Read the known keys of the ``settings`` section.

    Args:
        section: The ``settings`` object.
        problems: List to append a problem to for each value JABS cannot use.

    Returns:
        Field values for :class:`ProjectSettings`; a value JABS cannot use is left out
        so the field keeps its default.
    """
    values: dict[str, Any] = {}
    for key, enum, field_name in (
        (CLASSIFIER_MODE_KEY, ClassifierMode, "classifier_mode"),
        (CV_GROUPING_KEY, CrossValidationGroupingStrategy, "cv_grouping_strategy"),
        (CACHE_FORMAT_KEY, CacheFormat, "cache_format"),
    ):
        if key not in section:
            continue
        try:
            values[field_name] = enum(section[key])
        except ValueError:
            choices = ", ".join(repr(member.value) for member in enum)
            message = (
                f"{PROJECT_SETTINGS_KEY}.{key} must be one of {choices}, "
                f"not {_describe(section[key])}"
            )
            problems.append(_problem(key, message, section[key]))

    regex = section.get(CV_GROUPING_REGEX_KEY, "")
    if not isinstance(regex, str):
        message = (
            f"{PROJECT_SETTINGS_KEY}.{CV_GROUPING_REGEX_KEY} must be a string, "
            f"not {_describe(regex)}"
        )
        problems.append(_problem(CV_GROUPING_REGEX_KEY, message, regex))
        regex = ""
    values["cv_grouping_regex"] = regex
    if values.get("cv_grouping_strategy") == CrossValidationGroupingStrategy.FILENAME_PATTERN:
        try:
            compile_grouping_regex(regex)
        except ValueError as e:
            message = f"{PROJECT_SETTINGS_KEY}.{CV_GROUPING_REGEX_KEY}: {e}"
            problems.append(_problem(CV_GROUPING_REGEX_KEY, message, regex))
    return values


def _video(name: str, entry: Any, problems: list[_Problem]) -> ProjectVideo:
    """Read one entry of ``video_files``.

    Args:
        name: Video file name.
        entry: The stored entry.
        problems: List to append a problem to for each value JABS cannot use.

    Returns:
        What the entry records; a value JABS cannot use is left at its default.
    """
    if not isinstance(entry, Mapping):
        message = f"video {name!r} must be an object, not {_describe(entry)}"
        problems.append(_problem(VIDEO_FILES_KEY, message, entry))
        return ProjectVideo()
    identities = entry.get(VIDEO_IDENTITIES_KEY)
    if identities is not None and not (_is_int(identities) and identities >= 0):
        message = (
            f"video {name!r}: {VIDEO_IDENTITIES_KEY} must be a non-negative integer, "
            f"not {_describe(identities)}"
        )
        problems.append(_problem(VIDEO_IDENTITIES_KEY, message, identities))
        identities = None
    metadata = entry.get(VIDEO_METADATA_KEY, {})
    if not isinstance(metadata, Mapping):
        message = (
            f"video {name!r}: {VIDEO_METADATA_KEY} must be an object, not {_describe(metadata)}"
        )
        problems.append(_problem(VIDEO_METADATA_KEY, message, metadata))
        metadata = {}
    return ProjectVideo(
        identities=identities,
        metadata=copy.deepcopy(metadata),
        extra={
            key: copy.deepcopy(value)
            for key, value in entry.items()
            if key not in _KNOWN_VIDEO_KEYS
        },
    )
