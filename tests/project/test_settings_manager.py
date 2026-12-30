import json
import logging
from unittest.mock import MagicMock

import pytest

from jabs.core.enums import ClassifierMode, CrossValidationGroupingStrategy
from jabs.core.exceptions import ProjectReadOnlyError
from jabs.core.types import ProjectSettingsError
from jabs.project.settings_manager import SettingsManager


@pytest.fixture
def mock_project(tmp_path):
    """Fixture to create a mock project with necessary paths."""
    project_file = tmp_path / "project.json"
    project_paths = MagicMock()
    project_paths.project_file = project_file

    mock_project = MagicMock()
    mock_project.project_paths = project_paths

    return mock_project


def test_get_behavior(mock_project):
    """Test retrieving behavior settings."""
    # Create a mock settings file
    settings = {
        "behavior": {
            "Walking": {
                "window_size": 5,
                "balance_labels": True,
                "symmetric_behavior": False,
            }
        }
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(settings, f)

    # Create a new instance of SettingsManager to read the updated file
    settings_manager = SettingsManager(mock_project.project_paths)
    behavior_settings = settings_manager.get_behavior("Walking")
    assert behavior_settings == settings["behavior"]["Walking"]


def test_update_behavior(mock_project):
    """Test updating behavior settings."""
    # Create a mock settings file
    settings = {
        "behavior": {
            "Walking": {
                "window_size": 5,
                "balance_labels": True,
                "symmetric_behavior": False,
            }
        }
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(settings, f)

    # Create a new instance of SettingsManager to read the updated file
    settings_manager = SettingsManager(mock_project.project_paths)

    # Update behavior settings
    new_settings = {
        "window_size": 10,
        "balance_labels": False,
        "symmetric_behavior": True,
    }
    settings_manager.save_behavior("Walking", new_settings)

    # Verify the updated settings
    with mock_project.project_paths.project_file.open("r") as f:
        updated_settings = json.load(f)
    assert updated_settings["behavior"]["Walking"] == new_settings


def test_get_behavior_missing(mock_project):
    """Test retrieving settings for a missing behavior."""
    # Create a mock settings file with no behaviors
    settings = {"behavior": {}}
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(settings, f)

    # Create a new instance of SettingsManager to read the updated file
    settings_manager = SettingsManager(mock_project.project_paths)
    behavior_settings = settings_manager.get_behavior("Running")
    assert behavior_settings == {}


def test_invalid_settings_file(mock_project):
    """Test handling of an invalid settings file."""
    # Create an invalid settings file
    with mock_project.project_paths.project_file.open("w") as f:
        f.write("invalid content")

    # Create a new instance of SettingsManager to read the updated file
    with pytest.raises(json.JSONDecodeError):
        SettingsManager(mock_project.project_paths)


def test_save_behavior(mock_project):
    """Test saving behavior settings."""
    # Create a mock settings file with initial data
    initial_settings = {
        "behavior": {
            "Walking": {
                "window_size": 5,
                "balance_labels": True,
                "symmetric_behavior": False,
            }
        }
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(initial_settings, f)

    # Create an instance of SettingsManager
    settings_manager = SettingsManager(mock_project.project_paths)

    # Save new behavior settings
    new_behavior_settings = {
        "window_size": 10,
        "balance_labels": False,
        "symmetric_behavior": True,
    }
    settings_manager.save_behavior("Running", new_behavior_settings)

    # Verify the updated settings in the file
    with mock_project.project_paths.project_file.open("r") as f:
        updated_settings = json.load(f)

    assert "Running" in updated_settings["behavior"]
    assert updated_settings["behavior"]["Running"] == new_behavior_settings
    assert updated_settings["behavior"]["Walking"] == initial_settings["behavior"]["Walking"]

    # Verify that the SettingsManager instance has the updated settings in memory
    behavior_settings = settings_manager.get_behavior("Running")
    assert behavior_settings == new_behavior_settings


@pytest.fixture
def project_with_defaults(mock_project):
    """A SettingsManager for a project file that has per-behavior defaults."""
    initial_settings = {
        "defaults": {
            "window_size": 5,
            "social": False,
            "static_objects": {"corners": True, "lixit": False},
        },
        "behavior": {},
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(initial_settings, f)
    return SettingsManager(mock_project.project_paths), initial_settings["defaults"]


def test_save_new_behavior_preserves_defaults(project_with_defaults):
    """Saving a new behavior seeded from the defaults must not modify the defaults."""
    settings_manager, defaults = project_with_defaults

    # this is how the GUI creates a behavior: seed it from the project defaults
    settings_manager.save_behavior("Walking", {})
    settings_manager.save_behavior("Walking", {"window_size": 99, "social": True})

    assert settings_manager.get_behavior("Walking")["window_size"] == 99
    assert settings_manager.project_settings["defaults"] == defaults


def test_save_new_behavior_defaults_not_aliased_on_disk(mock_project, project_with_defaults):
    """The defaults written to project.json are unaffected by behavior edits."""
    settings_manager, defaults = project_with_defaults

    settings_manager.save_behavior("Walking", {})
    settings_manager.save_behavior("Walking", {"window_size": 99})

    with mock_project.project_paths.project_file.open("r") as f:
        saved = json.load(f)
    assert saved["defaults"] == defaults


def test_save_new_behavior_does_not_share_nested_settings(mock_project, project_with_defaults):
    """A new behavior's nested settings are its own, not the defaults' nested dicts.

    A shallow copy of the defaults would leave ``static_objects`` shared, so
    editing it through the behavior would still rewrite the project defaults.
    """
    settings_manager, defaults = project_with_defaults

    settings_manager.save_behavior("Walking", {})

    # mutate the nested dict in place through the behavior, as a caller holding
    # the behavior's settings would, and persist it
    settings_manager.get_behavior("Walking")["static_objects"]["corners"] = False
    settings_manager.save_project_file()

    assert settings_manager.project_settings["defaults"] == defaults
    with mock_project.project_paths.project_file.open("r") as f:
        saved = json.load(f)
    assert saved["defaults"] == defaults
    assert saved["behavior"]["Walking"]["static_objects"]["corners"] is False


def test_save_new_behavior_does_not_inherit_sibling_settings(project_with_defaults):
    """A behavior created after another was edited still starts from the defaults."""
    settings_manager, defaults = project_with_defaults

    settings_manager.save_behavior("Walking", {})
    settings_manager.save_behavior("Walking", {"window_size": 99, "social": True})
    settings_manager.save_behavior("Grooming", {})

    assert settings_manager.get_behavior("Grooming") == defaults


def test_rename_behavior(mock_project):
    """Test renaming a behavior in the settings."""
    initial_settings = {
        "behavior": {
            "Walking": {
                "window_size": 5,
                "balance_labels": True,
                "symmetric_behavior": False,
            }
        }
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(initial_settings, f)

    settings_manager = SettingsManager(mock_project.project_paths)

    # Perform rename
    settings_manager.rename_behavior("Walking", "Walk")

    # Verify file contents
    with mock_project.project_paths.project_file.open("r") as f:
        updated_settings = json.load(f)

    assert "Walking" not in updated_settings["behavior"]
    assert "Walk" in updated_settings["behavior"]
    assert updated_settings["behavior"]["Walk"] == initial_settings["behavior"]["Walking"]

    # Verify in-memory settings
    behavior_settings = settings_manager.get_behavior("Walk")
    assert behavior_settings == initial_settings["behavior"]["Walking"]


def test_rename_behavior_updates_selected(mock_project):
    """Test that renaming also updates selected_behavior if it matches the old name."""
    initial_settings = {
        "behavior": {
            "Walking": {
                "window_size": 5,
                "balance_labels": True,
                "symmetric_behavior": False,
            }
        },
        "selected_behavior": "Walking",
    }
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(initial_settings, f)

    settings_manager = SettingsManager(mock_project.project_paths)

    # Perform rename
    settings_manager.rename_behavior("Walking", "Walk")

    with mock_project.project_paths.project_file.open("r") as f:
        updated_settings = json.load(f)

    # selected_behavior should be updated
    assert updated_settings["selected_behavior"] == "Walk"

    # Old behavior removed, new one present
    assert "Walking" not in updated_settings["behavior"]
    assert "Walk" in updated_settings["behavior"]
    assert updated_settings["behavior"]["Walk"] == initial_settings["behavior"]["Walking"]


def test_is_video_excluded_default_false(mock_project):
    """A video with no metadata is not excluded by default."""
    settings_manager = SettingsManager(mock_project.project_paths)
    assert settings_manager.is_video_excluded("video1.avi") is False


def test_set_video_excluded_roundtrip_and_persists(mock_project):
    """Excluding a video persists to the project file and reloads."""
    settings_manager = SettingsManager(mock_project.project_paths)
    settings_manager.set_video_excluded("video1.avi", True)

    assert settings_manager.is_video_excluded("video1.avi") is True

    # a fresh manager reading the saved file sees the same state
    reloaded = SettingsManager(mock_project.project_paths)
    assert reloaded.is_video_excluded("video1.avi") is True


def test_set_video_excluded_creates_missing_entry(mock_project):
    """Excluding a video with no prior video_files entry creates one."""
    settings_manager = SettingsManager(mock_project.project_paths)
    settings_manager.set_video_excluded("new_video.avi", True)

    video_files = settings_manager.project_settings.get("video_files", {})
    assert video_files["new_video.avi"]["metadata"]["exclude_from_training"] is True


def test_set_video_excluded_toggle_back_to_included(mock_project):
    """Toggling exclusion off returns the video to included."""
    settings_manager = SettingsManager(mock_project.project_paths)
    settings_manager.set_video_excluded("video1.avi", True)
    settings_manager.set_video_excluded("video1.avi", False)

    assert settings_manager.is_video_excluded("video1.avi") is False


def test_cv_grouping_regex_defaults_to_empty(mock_project):
    """cv_grouping_regex returns an empty string when not configured."""
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump({}, f)

    settings_manager = SettingsManager(mock_project.project_paths)
    assert settings_manager.cv_grouping_regex == ""


def test_cv_grouping_regex_reads_configured_value(mock_project):
    """cv_grouping_regex returns the value stored under project settings."""
    settings = {"settings": {"cv_grouping_regex": r"cage_(\d+)"}}
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump(settings, f)

    settings_manager = SettingsManager(mock_project.project_paths)
    assert settings_manager.cv_grouping_regex == r"cage_(\d+)"


def _write_behavior_settings(mock_project, behavior: str, behavior_settings: dict) -> None:
    """Write a project file containing settings for a single behavior."""
    with mock_project.project_paths.project_file.open("w") as f:
        json.dump({"behavior": {behavior: behavior_settings}}, f)


def test_postprocessing_config_returns_stage_list(mock_project):
    """The stage list is returned in the order it was saved."""
    stages = [
        {"stage_name": "GapInterpolationStage", "enabled": False, "parameters": {}},
        {"stage_name": "BoutStitchingStage", "enabled": True, "parameters": {"max_stitch_gap": 3}},
    ]
    _write_behavior_settings(mock_project, "Walking", {"postprocessing": stages})

    settings_manager = SettingsManager(mock_project.project_paths)

    assert settings_manager.postprocessing_config("Walking") == stages


def test_postprocessing_config_defaults_to_empty(mock_project):
    """A behavior with no postprocessing configured yields an empty list."""
    _write_behavior_settings(mock_project, "Walking", {"window_size": 5})

    settings_manager = SettingsManager(mock_project.project_paths)

    assert settings_manager.postprocessing_config("Walking") == []
    assert settings_manager.postprocessing_config("Unknown") == []


@pytest.mark.parametrize(
    ("stored", "expected"),
    [({"evaluate_postprocessing_in_cv": True}, True), ({}, False)],
    ids=["enabled", "default"],
)
def test_evaluate_postprocessing_in_cv(mock_project, stored: dict, expected: bool):
    """The cross-validation evaluation flag reads back, defaulting to off."""
    _write_behavior_settings(mock_project, "Walking", stored)

    settings_manager = SettingsManager(mock_project.project_paths)

    assert settings_manager.evaluate_postprocessing_in_cv("Walking") is expected


def _write_project_file(mock_project, content: dict) -> None:
    """Write ``content`` as the project's settings file."""
    mock_project.project_paths.project_file.write_text(json.dumps(content), encoding="utf-8")


def _read_project_file(mock_project) -> dict:
    """Read the project's settings file."""
    return json.loads(mock_project.project_paths.project_file.read_text(encoding="utf-8"))


def test_save_keeps_changes_another_session_saved(mock_project):
    """Two sessions with the project open don't undo each other's saves."""
    _write_project_file(
        mock_project, {"behavior": {"Walking": {"window_size": 5}}, "selected_behavior": "Walking"}
    )
    gui = SettingsManager(mock_project.project_paths)
    cli = SettingsManager(mock_project.project_paths)

    cli.save_behavior("Rearing", {"window_size": 9})
    gui.save_behavior("Walking", {"window_size": 16})
    gui.set_video_excluded("a.mp4", True)

    saved = _read_project_file(mock_project)
    assert saved["behavior"]["Rearing"] == {"window_size": 9}
    assert saved["behavior"]["Walking"] == {"window_size": 16}
    assert saved["video_files"]["a.mp4"]["metadata"]["exclude_from_training"] is True
    # the merged result is what the session now holds
    assert set(gui.behavior_names) == {"Walking", "Rearing"}


def test_save_keeps_another_sessions_change_to_a_setting_we_did_not_touch(mock_project):
    """The GUI's next save does not undo a setting a command changed meanwhile."""
    _write_project_file(mock_project, {"settings": {"cv_grouping": "Video"}})
    gui = SettingsManager(mock_project.project_paths)
    cli = SettingsManager(mock_project.project_paths)

    cli.save_project_file({"settings": {"cv_grouping": "Individual Animal"}})
    gui.save_project_file({"selected_behavior": "Walking"})

    reopened = SettingsManager(mock_project.project_paths)
    assert reopened.cv_grouping_strategy == CrossValidationGroupingStrategy.INDIVIDUAL
    assert reopened.project_settings["selected_behavior"] == "Walking"


def test_save_behavior_refuses_a_value_jabs_cannot_use(mock_project):
    """A new invalid value raises, and nothing changes in memory or on disk."""
    _write_project_file(mock_project, {"behavior": {"Walking": {"window_size": 5}}})
    settings_manager = SettingsManager(mock_project.project_paths)

    with pytest.raises(ProjectSettingsError, match="window_size must be a positive integer"):
        settings_manager.save_behavior("Walking", {"window_size": 0})

    assert settings_manager.get_behavior("Walking") == {"window_size": 5}
    assert _read_project_file(mock_project)["behavior"]["Walking"] == {"window_size": 5}


def test_save_project_file_refuses_a_value_jabs_cannot_use(mock_project):
    """An invalid top-level value raises and is not written."""
    _write_project_file(mock_project, {"settings": {"classifier_mode": "binary"}})
    settings_manager = SettingsManager(mock_project.project_paths)

    with pytest.raises(ProjectSettingsError, match="classifier_mode"):
        settings_manager.save_project_file({"settings": {"classifier_mode": "bogus"}})

    assert settings_manager.classifier_mode == ClassifierMode.BINARY
    assert _read_project_file(mock_project)["settings"] == {"classifier_mode": "binary"}


def test_a_value_already_in_the_file_does_not_block_saving(mock_project, caplog):
    """An invalid value the file already holds is logged on open, not refused on save."""
    _write_project_file(mock_project, {"behavior": {"Walking": {"window_size": "big"}}})

    with caplog.at_level(logging.WARNING):
        settings_manager = SettingsManager(mock_project.project_paths)
    settings_manager.save_project_file({"selected_behavior": "Walking"})

    assert "window_size must be a positive integer" in caplog.text
    assert _read_project_file(mock_project)["selected_behavior"] == "Walking"


def test_save_keeps_unknown_keys_and_older_values(mock_project):
    """Keys this release doesn't know, and values in an older form, survive a save."""
    content = {
        "behavior": {"Walking": {"cm_units": 1, "future_option": [1]}},
        "label_format": 2,
        "settings": {"future_setting": True},
        "window_sizes": [5],
    }
    _write_project_file(mock_project, content)
    settings_manager = SettingsManager(mock_project.project_paths)

    settings_manager.save_project_file()

    saved = _read_project_file(mock_project)
    assert saved == {**content, "version": saved["version"]}
    assert saved["behavior"]["Walking"]["cm_units"] == 1
    assert saved["behavior"]["Walking"]["cm_units"] is not True


def test_behavior_settings_resolve_over_the_defaults(mock_project):
    """behavior_settings fills keys the behavior doesn't store from the project defaults."""
    _write_project_file(
        mock_project,
        {
            "behavior": {"Walking": {"window_size": 16}},
            "defaults": {"window_size": 5, "social": False, "cm_units": 1},
        },
    )
    settings_manager = SettingsManager(mock_project.project_paths)

    settings = settings_manager.behavior_settings("Walking")

    assert settings.window_size == 16
    assert settings.social is False
    assert settings.cm_units is True
    assert settings_manager.default_behavior_settings().window_size == 5
    with pytest.raises(KeyError, match="Rearing"):
        settings_manager.behavior_settings("Rearing")


def test_settings_snapshot_includes_unsaved_changes(mock_project):
    """settings reads the in-memory content, including edits not saved yet."""
    _write_project_file(mock_project, {"behavior": {"Walking": {"window_size": 5}}})
    settings_manager = SettingsManager(mock_project.project_paths)

    settings_manager.get_behavior("Walking")["window_size"] = 7

    assert settings_manager.settings.behavior_settings("Walking").window_size == 7


# --- read-only ---------------------------------------------------------------


@pytest.fixture
def read_only_manager(mock_project) -> SettingsManager:
    """A read-only manager over a project file with one behavior and one video."""
    mock_project.project_paths.project_file.write_text(
        json.dumps(
            {
                "behavior": {"grooming": {"window_size": 5}},
                "video_files": {"a.avi": {"identities": 1}},
                "version": "0.0.1",
            }
        )
    )
    return SettingsManager(mock_project.project_paths, read_only=True)


def test_read_only_manager_reads_the_file(read_only_manager):
    """A read-only manager reads the settings as a writable one does."""
    assert read_only_manager.behavior_names == ["grooming"]
    assert read_only_manager.get_behavior("grooming")["window_size"] == 5


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.save_project_file(),
        lambda m: m.save_project_file({"selected_behavior": "grooming"}),
        lambda m: m.save_behavior("rearing", {}),
        lambda m: m.remove_behavior("grooming"),
        lambda m: m.remove_behavior("missing"),
        lambda m: m.rename_behavior("grooming", "preening"),
        lambda m: m.set_video_excluded("a.avi", True),
        lambda m: m.remove_video_from_project_file("a.avi", sync=False),
        lambda m: m.set_project_metadata({"project": {"lab": "x"}}),
        lambda m: m.update_version(),
    ],
    ids=[
        "save",
        "save-data",
        "save-behavior",
        "remove-behavior",
        "remove-missing-behavior",
        "rename-behavior",
        "exclude-video",
        "remove-video-no-sync",
        "set-metadata",
        "update-version",
    ],
)
def test_read_only_manager_refuses_every_change(mock_project, read_only_manager, change):
    """Each change raises before touching the file or the settings held in memory."""
    project_file = mock_project.project_paths.project_file
    before = project_file.read_bytes(), project_file.stat().st_mtime_ns
    settings_before = read_only_manager.project_settings

    with pytest.raises(ProjectReadOnlyError, match="read-only"):
        change(read_only_manager)

    assert (project_file.read_bytes(), project_file.stat().st_mtime_ns) == before
    assert read_only_manager.project_settings == settings_before
