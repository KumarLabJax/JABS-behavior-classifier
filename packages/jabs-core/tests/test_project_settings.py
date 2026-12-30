"""Tests for the typed view of a project's settings file."""

from __future__ import annotations

from typing import Any

import pytest

from jabs.core.constants import DEFAULT_WINDOW_SIZE
from jabs.core.enums import CacheFormat, ClassifierMode, CrossValidationGroupingStrategy
from jabs.core.types import (
    BehaviorSettings,
    ProjectSettings,
    ProjectSettingsError,
    ProjectVideo,
    behavior_settings_problems,
    new_settings_problems,
)

_DEFAULTS: dict[str, Any] = {
    "balance_labels": False,
    "cm_units": True,
    "fft": True,
    "segmentation": False,
    "social": True,
    "static_objects": {"corners": True, "food_hopper": False, "lixit": True},
    "symmetric_behavior": False,
    "window": True,
    "window_size": 5,
}


def _project_file() -> dict[str, Any]:
    """Return content shaped like a project.json written by a recent release."""
    return {
        "behavior": {
            "Grooming": {**_DEFAULTS, "window_size": 16, "postprocessing": []},
            "Rearing": {**_DEFAULTS, "cm_units": 1, "evaluate_postprocessing_in_cv": True},
        },
        "defaults": dict(_DEFAULTS),
        "selected_behavior": "Grooming",
        "settings": {
            "cache_format": "parquet",
            "classifier_mode": "binary",
            "cv_grouping": "Video",
        },
        "version": "0.55.0",
        "video_files": {
            "a.mp4": {"identities": 3, "metadata": {"exclude_from_training": True}},
            "b.mp4": {"identities": 1},
        },
        "window_sizes": [2, 5, 16],
    }


def test_behavior_settings_resolve_stored_then_defaults_then_field_defaults() -> None:
    """Each value comes from the behavior, then the project defaults, then the field default."""
    settings = BehaviorSettings.from_dict(
        {"window_size": 16, "social": False}, defaults={"window_size": 3, "cm_units": True}
    )

    assert settings.window_size == 16
    assert settings.social is False
    assert settings.cm_units is True
    assert settings.fft is True
    assert settings.balance_labels is False


def test_behavior_settings_with_nothing_stored_match_feature_extraction() -> None:
    """A missing feature group is computed, so it defaults to on."""
    settings = BehaviorSettings.from_dict(None)

    assert settings == BehaviorSettings()
    assert settings.window_size == DEFAULT_WINDOW_SIZE
    assert (settings.social, settings.segmentation, settings.window, settings.fft) == (
        True,
        True,
        True,
        True,
    )
    assert settings.cm_units is False


def test_behavior_settings_resolve_static_objects_per_landmark() -> None:
    """A landmark the behavior does not list takes the project default."""
    settings = BehaviorSettings.from_dict(
        {"static_objects": {"lixit": False}},
        defaults={"static_objects": {"lixit": True, "corners": True}},
    )

    assert settings.static_objects == {"lixit": False, "corners": True}


@pytest.mark.parametrize(
    ("stored", "expected"), [(1, True), (0, False), (True, True)], ids=["1", "0", "bool"]
)
@pytest.mark.parametrize("flag", ["cm_units", "social", "segmentation", "window", "fft"])
def test_behavior_settings_read_flags_stored_as_integers(
    flag: str, stored: int | bool, expected: bool
) -> None:
    """A flag stored as 0 or 1 reads as feature extraction reads it."""
    assert getattr(BehaviorSettings.from_dict({flag: stored}), flag) is expected
    assert behavior_settings_problems({flag: stored}) == []


def test_behavior_settings_read_landmark_flags_stored_as_integers() -> None:
    """A landmark stored as 0 is off, as it is for feature extraction."""
    stored = {"static_objects": {"lixit": 0, "corners": 1}}

    settings = BehaviorSettings.from_dict(stored)

    assert settings.static_objects == {"lixit": False, "corners": True}
    assert settings.static_objects["lixit"] is False
    assert behavior_settings_problems(stored) == []


def test_behavior_settings_replace_an_unusable_value_with_the_default() -> None:
    """A value JABS cannot use counts as missing."""
    settings = BehaviorSettings.from_dict(
        {"window_size": -1, "social": "yes"}, defaults={"window_size": 7, "social": False}
    )

    assert settings.window_size == 7
    assert settings.social is False


def test_behavior_settings_keep_unknown_keys() -> None:
    """Keys this release does not define are kept, not reported."""
    stored = {"window_size": 5, "added_later": {"a": 1}}

    settings = BehaviorSettings.from_dict(stored)

    assert settings.extra == {"added_later": {"a": 1}}
    assert behavior_settings_problems(stored) == []
    assert settings.to_dict()["added_later"] == {"a": 1}


def test_behavior_settings_do_not_alias_the_stored_values() -> None:
    """Changing the input afterwards does not change the settings."""
    stored = {"postprocessing": [{"stage_name": "BoutStitchingStage", "parameters": {}}]}

    settings = BehaviorSettings.from_dict(stored)
    stored["postprocessing"][0]["parameters"]["max_stitch_gap"] = 3

    assert settings.postprocessing == ({"stage_name": "BoutStitchingStage", "parameters": {}},)


def test_behavior_settings_round_trip_through_to_dict() -> None:
    """to_dict writes every field, and reading it back gives the same settings."""
    settings = BehaviorSettings.from_dict(
        _project_file()["behavior"]["Rearing"], defaults=_DEFAULTS
    )

    data = settings.to_dict()

    assert BehaviorSettings.from_dict(data) == settings
    assert data["cm_units"] is True
    assert behavior_settings_problems(data) == []


@pytest.mark.parametrize(
    ("stored", "problem"),
    [
        ({"window_size": 0}, "window_size must be a positive integer"),
        ({"window_size": True}, "window_size must be a positive integer"),
        ({"window_size": 5.0}, "window_size must be a positive integer"),
        ({"window": 2}, "window must be true or false"),
        ({"cm_units": 2}, "cm_units must be true or false"),
        ({"static_objects": {"lixit": "on"}}, "static_objects must map names"),
        ({"postprocessing": {"stage_name": "x"}}, "postprocessing must be a list"),
        ({"evaluate_postprocessing_in_cv": "true"}, "evaluate_postprocessing_in_cv must be"),
    ],
    ids=[
        "zero-window",
        "bool-window",
        "float-window",
        "int-flag",
        "cm-units-2",
        "landmark-value",
        "stage-dict",
        "string-flag",
    ],
)
def test_behavior_settings_problems(stored: dict[str, Any], problem: str) -> None:
    """Each value JABS cannot use is described once."""
    problems = behavior_settings_problems(stored)

    assert len(problems) == 1
    assert problems[0].startswith(problem)


def test_behavior_settings_problems_for_a_non_object() -> None:
    """Behavior settings must be a JSON object."""
    assert behavior_settings_problems([1, 2]) == ["must be an object, not [1, 2]"]


def test_project_settings_read_a_recent_file() -> None:
    """Every known key is read, with no problems."""
    settings = ProjectSettings.from_dict(_project_file())

    assert settings.problems == ()
    assert settings.classifier_mode is ClassifierMode.BINARY
    assert settings.cv_grouping_strategy is CrossValidationGroupingStrategy.VIDEO
    assert settings.cache_format is CacheFormat.PARQUET
    assert settings.window_sizes == (2, 5, 16)
    assert settings.selected_behavior == "Grooming"
    assert settings.behavior_names == ["Grooming", "Rearing"]
    assert settings.version == "0.55.0"
    assert settings.videos["a.mp4"].identities == 3
    assert settings.is_video_excluded("a.mp4")
    assert not settings.is_video_excluded("b.mp4")
    assert not settings.is_video_excluded("not-in-project.mp4")


def test_project_settings_resolve_behavior_settings_over_defaults() -> None:
    """behavior_settings fills a key the behavior does not store from the defaults."""
    data = _project_file()
    del data["behavior"]["Grooming"]["segmentation"]
    data["defaults"]["segmentation"] = True

    settings = ProjectSettings.from_dict(data)

    assert settings.behavior_settings("Grooming").segmentation is True
    assert settings.behavior_settings("Grooming").window_size == 16
    assert settings.behavior_settings("Rearing").cm_units is True
    assert settings.default_behavior_settings().window_size == 5
    with pytest.raises(KeyError, match="Walking"):
        settings.behavior_settings("Walking")


def test_project_settings_use_fallbacks_for_an_empty_file() -> None:
    """A new project's empty file reads as every default."""
    settings = ProjectSettings.from_dict({})

    assert settings == ProjectSettings()
    assert settings.classifier_mode is ClassifierMode.BINARY
    assert settings.cv_grouping_strategy is CrossValidationGroupingStrategy.INDIVIDUAL
    assert settings.cache_format is None
    assert settings.window_sizes == (DEFAULT_WINDOW_SIZE,)
    assert settings.default_behavior_settings() == BehaviorSettings()


def test_project_settings_keep_unknown_keys() -> None:
    """Unknown keys at the top, under settings, and in a video entry are kept."""
    data = _project_file()
    data["label_format"] = 2
    data["settings"]["added_later"] = "x"
    data["video_files"]["b.mp4"]["checksum"] = "abc"

    settings = ProjectSettings.from_dict(data)

    assert settings.problems == ()
    assert settings.extra == {"label_format": 2}
    assert settings.extra_settings == {"added_later": "x"}
    assert settings.videos["b.mp4"].extra == {"checksum": "abc"}


@pytest.mark.parametrize(
    ("change", "field_name", "fallback"),
    [
        ({"settings": {"classifier_mode": "bogus"}}, "classifier_mode", ClassifierMode.BINARY),
        (
            {"settings": {"cv_grouping": "By Cage"}},
            "cv_grouping_strategy",
            CrossValidationGroupingStrategy.INDIVIDUAL,
        ),
        ({"settings": {"cache_format": "zarr"}}, "cache_format", None),
        ({"settings": {"cv_grouping_regex": 3}}, "cv_grouping_regex", ""),
        ({"window_sizes": [5, 0]}, "window_sizes", (DEFAULT_WINDOW_SIZE,)),
        ({"window_sizes": []}, "window_sizes", (DEFAULT_WINDOW_SIZE,)),
        ({"selected_behavior": 3}, "selected_behavior", None),
        ({"version": 55}, "version", None),
        ({"metadata": [1]}, "metadata", {}),
    ],
    ids=[
        "mode",
        "grouping",
        "cache-format",
        "regex-type",
        "window-size",
        "no-window-sizes",
        "selected",
        "version",
        "metadata",
    ],
)
def test_project_settings_replace_an_unusable_value(
    change: dict[str, Any], field_name: str, fallback: Any
) -> None:
    """A value JABS cannot use is replaced by its fallback and described once."""
    data = {**_project_file(), **change}

    settings = ProjectSettings.from_dict(data)

    assert getattr(settings, field_name) == fallback
    assert len(settings.problems) == 1


@pytest.mark.parametrize("regex", ["", "(unclosed"], ids=["empty", "invalid"])
def test_project_settings_report_an_unusable_filename_pattern(regex: str) -> None:
    """Filename-pattern grouping needs a regular expression that compiles."""
    data = _project_file()
    data["settings"].update(cv_grouping="Filename Pattern", cv_grouping_regex=regex)

    settings = ProjectSettings.from_dict(data)

    assert settings.cv_grouping_strategy is CrossValidationGroupingStrategy.FILENAME_PATTERN
    assert len(settings.problems) == 1
    assert "cv_grouping_regex" in settings.problems[0]


def test_project_settings_ignore_the_regex_for_other_strategies() -> None:
    """An empty or broken regex is not a problem when nothing uses it."""
    data = _project_file()
    data["settings"]["cv_grouping_regex"] = "(unclosed"

    assert ProjectSettings.from_dict(data).problems == ()


def test_project_settings_report_problems_in_behaviors_videos_and_defaults() -> None:
    """Problems name where they are."""
    data = _project_file()
    data["behavior"]["Grooming"]["window_size"] = "big"
    data["defaults"]["fft"] = "no"
    data["video_files"]["a.mp4"]["identities"] = -1
    data["video_files"]["c.mp4"] = "missing"

    problems = ProjectSettings.from_dict(data).problems

    assert len(problems) == 4
    assert any(p.startswith("behavior 'Grooming': window_size") for p in problems)
    assert any(p.startswith("defaults: fft") for p in problems)
    assert any(p.startswith("video 'a.mp4': identities") for p in problems)
    assert any(p.startswith("video 'c.mp4' must be an object") for p in problems)


def test_project_settings_report_a_file_that_is_not_an_object() -> None:
    """A file holding a list reads as an empty project with one problem."""
    settings = ProjectSettings.from_dict([1, 2])

    assert settings.behaviors == {}
    assert settings.problems == ("the file must hold a JSON object, not [1, 2]",)


def test_project_settings_do_not_alias_the_input() -> None:
    """The settings are a snapshot: changing the input afterwards changes nothing."""
    data = _project_file()
    settings = ProjectSettings.from_dict(data)

    data["behavior"]["Grooming"]["window_size"] = 99
    data["video_files"]["a.mp4"]["metadata"]["exclude_from_training"] = False

    assert settings.behavior_settings("Grooming").window_size == 16
    assert settings.is_video_excluded("a.mp4")


def test_project_video_from_dict_is_lenient() -> None:
    """A video entry JABS cannot use reads as an empty one."""
    assert ProjectVideo.from_dict("bad") == ProjectVideo()
    assert ProjectVideo.from_dict({"identities": "3"}).identities is None
    assert ProjectVideo.from_dict(
        {"metadata": {"exclude_from_training": 1}}
    ).excluded_from_training


def test_project_settings_error_lists_every_problem() -> None:
    """The error message joins the problems."""
    error = ProjectSettingsError(["one", "two"])

    assert error.problems == ("one", "two")
    assert str(error) == "one; two"
    assert isinstance(error, ValueError)


_BAD_VALUES: dict[str, Any] = {
    "behavior": {"Walk": {"social": "no", "static_objects": {"lixit": "on", "corners": True}}},
    "defaults": {"window_size": 0},
    "window_sizes": [5, "x"],
}


@pytest.mark.parametrize(
    "content",
    [
        _BAD_VALUES,
        {**_BAD_VALUES, "behavior": {"Run": _BAD_VALUES["behavior"]["Walk"]}},
        {
            **_BAD_VALUES,
            "behavior": {"Walk": {"static_objects": {"lixit": "on", "corners": False}}},
        },
        {**_BAD_VALUES, "window_sizes": [5, 10, "x"]},
        {**_BAD_VALUES, "behavior": {"New": {"window_size": 0}}},
        {},
    ],
    ids=[
        "unchanged",
        "renamed-behavior",
        "other-landmark-toggled",
        "window-size-added",
        "behavior-from-defaults",
        "all-removed",
    ],
)
def test_new_settings_problems_ignores_values_already_stored(content: dict[str, Any]) -> None:
    """A value the file already held is not new when something around it changes."""
    assert new_settings_problems(content, _BAD_VALUES) == []


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        ({"behavior": {"Walk": {"social": "yes"}}}, "behavior 'Walk': social"),
        ({"behavior": {"Walk": {"fft": "no"}}}, "behavior 'Walk': fft"),
        (
            {"behavior": {"Walk": {"static_objects": {"lixit": "on", "corners": "on"}}}},
            "behavior 'Walk': static_objects",
        ),
        ({"window_sizes": [5, "x", 0]}, "window_sizes"),
        ({"settings": {"classifier_mode": "bogus"}}, "settings.classifier_mode"),
    ],
    ids=["other-value", "other-setting", "other-landmark", "other-window-size", "mode"],
)
def test_new_settings_problems_names_added_values(content: dict[str, Any], problem: str) -> None:
    """Only the values that no earlier version held are described."""
    problems = new_settings_problems({**_BAD_VALUES, **content}, _BAD_VALUES)

    assert len(problems) == 1
    assert problems[0].startswith(problem)


def test_new_settings_problems_compares_with_every_version_given() -> None:
    """A value held by any of the earlier versions is not new."""
    content = {"window_sizes": ["x"], "defaults": {"window_size": 0}}

    assert new_settings_problems(content, {"window_sizes": ["x"]}, _BAD_VALUES) == []
    assert len(new_settings_problems(content, {"window_sizes": ["x"]})) == 1
    assert len(new_settings_problems(content)) == 2


def test_problem_messages_shorten_long_values() -> None:
    """A long stored value doesn't fill the message."""
    problems = behavior_settings_problems({"window_size": list(range(100))})

    assert problems == ["window_size must be a positive integer, not [0, 1, 2, 3, ...]"]
