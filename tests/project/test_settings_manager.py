import json
import logging
import threading
from unittest.mock import MagicMock

import pytest

import jabs.project.settings_manager as settings_manager_module
from jabs.core.enums import CacheFormat, ClassifierMode, CrossValidationGroupingStrategy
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
    # the session keeps its own settings, until the project is opened again
    assert gui.behavior_names == ["Walking"]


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


def _on_disk_json(mock_project) -> str:
    """Return the project's settings file as text."""
    return mock_project.project_paths.project_file.read_text(encoding="utf-8")


_UNUSABLE = {
    "behavior": {
        "Walk": {"window_size": "big", "static_objects": {"lixit": "on", "corners": True}}
    },
    "defaults": {"window_size": "big"},
    "window_sizes": [5, "x"],
}


@pytest.mark.parametrize(
    "change",
    [
        lambda sm: sm.rename_behavior("Walk", "Run"),
        lambda sm: sm.save_behavior("Walk", {"static_objects": {"lixit": "on", "corners": False}}),
        lambda sm: sm.save_behavior("New", {"social": True}),
        lambda sm: sm.save_project_file({"window_sizes": [5, 10, "x"]}),
    ],
    ids=["rename", "other-landmark", "new-behavior-from-defaults", "add-window-size"],
)
def test_an_unusable_value_already_stored_does_not_block_changes_around_it(
    mock_project, change
) -> None:
    """Only a value that this save adds is refused."""
    _write_project_file(mock_project, _UNUSABLE)
    settings_manager = SettingsManager(mock_project.project_paths)

    change(settings_manager)

    assert _read_project_file(mock_project) == settings_manager.project_settings
    assert _read_project_file(mock_project) != _UNUSABLE


@pytest.mark.parametrize(
    "change",
    [
        lambda sm: sm.save_behavior("Walking", {"window_size": 0}),
        lambda sm: sm.save_behavior("Rearing", {"window_size": 0}),
        lambda sm: sm.set_project_metadata({"project": [["a", {1}]]}),
        lambda sm: sm.rename_behavior("Walking", 3.5j),
        lambda sm: sm.set_project_metadata(
            {"project": {"a": 1}, "videos": {"missing.mp4": {}}}, replace=True
        ),
    ],
    ids=["save", "save-new", "not-json", "rename-not-json", "metadata-unknown-video"],
)
def test_a_refused_change_leaves_nothing_behind(mock_project, change) -> None:
    """After a refused change the session still matches the file, and can save again."""
    _write_project_file(
        mock_project,
        {
            "behavior": {"Walking": {"window_size": 5}},
            "metadata": {"lab": "x"},
            "video_files": {"a.mp4": {"metadata": {"m": 1}}},
            "window_sizes": [5],
        },
    )
    settings_manager = SettingsManager(mock_project.project_paths)
    before = _on_disk_json(mock_project)

    with pytest.raises((ProjectSettingsError, TypeError, ValueError, KeyError)):
        change(settings_manager)

    assert settings_manager.project_settings == json.loads(before)
    assert _on_disk_json(mock_project) == before
    settings_manager.save_project_file({"selected_behavior": "Walking"})
    assert _read_project_file(mock_project)["selected_behavior"] == "Walking"


@pytest.mark.parametrize(
    "change",
    [
        lambda sm: sm.save_behavior("Walking", {"window_size": 9}),
        lambda sm: sm.rename_behavior("Walking", "Run"),
        lambda sm: sm.remove_behavior("Walking"),
        lambda sm: sm.set_video_excluded("a.mp4", True),
        lambda sm: sm.remove_video_from_project_file("a.mp4"),
        lambda sm: sm.set_project_metadata({"project": {"a": 1}}, replace=True),
    ],
    ids=["save", "rename", "remove", "exclude", "remove-video", "metadata"],
)
def test_a_change_that_cannot_be_written_is_not_kept_in_memory(
    mock_project, monkeypatch, change
) -> None:
    """A failed write leaves the session matching the file."""
    _write_project_file(
        mock_project,
        {"behavior": {"Walking": {}}, "video_files": {"a.mp4": {}}, "window_sizes": [5]},
    )
    settings_manager = SettingsManager(mock_project.project_paths)
    before = settings_manager.project_settings
    snapshot = json.dumps(before, sort_keys=True)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("jabs.io.project.settings_file.write_project_file", fail)
    with pytest.raises(OSError, match="disk full"):
        change(settings_manager)

    assert json.dumps(settings_manager.project_settings, sort_keys=True) == snapshot


def test_save_never_shows_another_thread_an_empty_project(mock_project) -> None:
    """The settings are replaced in one step, so a reader sees the old or the new ones."""
    _write_project_file(
        mock_project,
        {
            "settings": {"classifier_mode": "multiclass"},
            "video_files": {"a.mp4": {"metadata": {"exclude_from_training": True}}},
        },
    )
    settings_manager = SettingsManager(mock_project.project_paths)
    held = settings_manager._project_info
    snapshot = json.dumps(held, sort_keys=True)

    settings_manager.save_project_file({"selected_behavior": "Walking"})

    # a thread part way through reading the old settings still has all of them
    assert json.dumps(held, sort_keys=True) == snapshot
    assert settings_manager.classifier_mode == ClassifierMode.MULTICLASS


def test_saves_from_two_threads_are_both_kept(mock_project, monkeypatch) -> None:
    """A thread that saves while another is changing the settings doesn't undo the change."""
    _write_project_file(mock_project, {"video_files": {"a.mp4": {}, "b.mp4": {}}})
    settings_manager = SettingsManager(mock_project.project_paths)
    other = threading.Thread(target=settings_manager.set_video_excluded, args=("b.mp4", True))
    version = settings_manager_module.version_str

    def save_in_other_thread() -> str:
        # called when this thread has changed its copy, and before it saves it
        if threading.current_thread() is not other and not other.is_alive():
            monkeypatch.setattr(settings_manager_module, "version_str", version)
            other.start()
            other.join(timeout=0.5)
        return version()

    monkeypatch.setattr(settings_manager_module, "version_str", save_in_other_thread)

    settings_manager.set_video_excluded("a.mp4", True)
    other.join()

    assert settings_manager.is_video_excluded("a.mp4")
    assert settings_manager.is_video_excluded("b.mp4")
    assert _read_project_file(mock_project)["video_files"].keys() == {"a.mp4", "b.mp4"}
    reopened = SettingsManager(mock_project.project_paths)
    assert reopened.is_video_excluded("a.mp4")
    assert reopened.is_video_excluded("b.mp4")


def test_a_behavior_that_labels_are_saved_for_stays_listed(mock_project, monkeypatch) -> None:
    """Labels saved under a name that another program removed don't belong to no behavior."""
    _write_project_file(
        mock_project, {"behavior": {"Walking": {"window_size": "big"}, "Rear": {}, "Groom": {}}}
    )
    gui = SettingsManager(mock_project.project_paths)
    gui.on_outside_change = MagicMock()
    read = MagicMock(wraps=settings_manager_module.read_project_file)
    monkeypatch.setattr(settings_manager_module, "read_project_file", read)

    gui.keep_labeled_behaviors(["Walking", "None"])
    read.assert_not_called()  # it is called for every label edit, so it is quick
    gui.on_outside_change.assert_not_called()

    other = SettingsManager(mock_project.project_paths)
    other.rename_behavior("Walking", "Run")
    other.remove_behavior("Groom")
    gui.keep_labeled_behaviors(["Rear"])
    gui.on_outside_change.assert_called_once_with()
    assert _read_project_file(mock_project)["behavior"].keys() == {"Rear", "Run"}

    # also when the change was seen earlier, and with a value JABS can't use
    gui.keep_labeled_behaviors(["Walking", "Rear", "None"])
    saved = _read_project_file(mock_project)["behavior"]
    assert saved.keys() == {"Rear", "Run", "Walking"}
    assert saved["Walking"] == {"window_size": "big"}
    gui.save_behavior("Walking", {"window_size": 9})
    assert _read_project_file(mock_project)["behavior"]["Walking"] == {"window_size": 9}


@pytest.mark.parametrize(
    "found",
    [None, "{not json", "[]", '{"behavior": [{}]}'],
    ids=["missing", "damaged", "list", "behaviors-list"],
)
def test_saving_labels_does_not_fail_when_the_settings_cannot_be_read(
    mock_project, found: str | None
) -> None:
    """The labels are saved already, so a problem with the settings doesn't stop the edit."""
    _write_project_file(mock_project, {"behavior": {"Walking": {}}})
    gui = SettingsManager(mock_project.project_paths)
    path = mock_project.project_paths.project_file
    path.unlink()
    gui.on_outside_change = MagicMock()
    if found is not None:
        path.write_text(found)

    gui.keep_labeled_behaviors(["Walking"])

    if found is None:
        # the next save of the settings restores it, or fails if the folder is gone
        gui.on_outside_change.assert_not_called()
        assert not path.exists()


def test_a_failed_check_is_made_again_at_the_next_label_save(mock_project, monkeypatch) -> None:
    """A change that couldn't be read once isn't taken as seen."""
    _write_project_file(mock_project, {"behavior": {"Walking": {}}})
    gui = SettingsManager(mock_project.project_paths)
    gui.on_outside_change = MagicMock()
    SettingsManager(mock_project.project_paths).rename_behavior("Walking", "Run")
    read = settings_manager_module.read_project_file
    failing = MagicMock(side_effect=PermissionError("in use"))
    monkeypatch.setattr(settings_manager_module, "read_project_file", failing)

    gui.keep_labeled_behaviors(["Walking"])
    failing.assert_called_once()
    monkeypatch.setattr(settings_manager_module, "read_project_file", read)
    gui.keep_labeled_behaviors(["Walking"])

    gui.on_outside_change.assert_called()
    assert _read_project_file(mock_project)["behavior"].keys() == {"Walking", "Run"}


def test_changes_that_clash_once_merged_are_refused(mock_project) -> None:
    """Two sessions' valid changes can combine into settings JABS can't use."""
    start = {"cv_grouping": "Individual Animal", "cv_grouping_regex": r"cage_(\d+)"}
    _write_project_file(mock_project, {"settings": start})
    gui = SettingsManager(mock_project.project_paths)
    other = SettingsManager(mock_project.project_paths)
    other.save_project_file({"settings": {"cv_grouping": "Individual Animal"}})
    before = _on_disk_json(mock_project)
    wanted = {**start, "cv_grouping": "Filename Pattern"}

    with pytest.raises(ProjectSettingsError, match="cv_grouping_regex"):
        gui.save_project_file({"settings": wanted})
    assert _on_disk_json(mock_project) == before
    assert gui.project_settings["settings"] == start

    # a session that knows the pattern is gone counts it as its own change
    reopened = SettingsManager(mock_project.project_paths)
    reopened.save_project_file({"settings": wanted})
    assert _read_project_file(mock_project)["settings"] == wanted


def test_a_default_window_size_does_not_replace_saved_ones(mock_project) -> None:
    """Opening a project before another program sets its window sizes keeps them."""
    gui = SettingsManager(mock_project.project_paths)
    _write_project_file(mock_project, {"window_sizes": [5, 10, 20]})

    gui.save_project_file({"selected_behavior": "Walking"})

    assert _read_project_file(mock_project)["window_sizes"] == [5, 10, 20]
    assert gui.project_settings["window_sizes"] == [5]


def test_changing_a_behavior_does_not_bring_it_back(mock_project) -> None:
    """A setting of a behavior that another program renamed is not saved under the old name."""
    _write_project_file(mock_project, {"behavior": {"Walking": {"window_size": 5}}})
    gui = SettingsManager(mock_project.project_paths)
    SettingsManager(mock_project.project_paths).rename_behavior("Walking", "Run")

    gui.save_behavior("Walking", {"window_size": 9})
    gui.save_behavior("Walking", {"window_size": 11})

    assert _read_project_file(mock_project)["behavior"] == {"Run": {"window_size": 5}}


def test_a_session_keeps_its_own_settings_and_reports_outside_changes(mock_project) -> None:
    """The settings don't change in the middle of what the session is doing."""
    _write_project_file(mock_project, {"behavior": {"Walking": {"window_size": 5}}})
    gui = SettingsManager(mock_project.project_paths)
    cli = SettingsManager(mock_project.project_paths)
    reported = MagicMock()
    gui.on_outside_change = reported

    gui.save_behavior("Walking", {"window_size": 9})
    gui.save_project_file({"settings": {"cache_format": CacheFormat.HDF5}})
    # which behavior another session has selected doesn't matter to this one
    cli.save_project_file({"selected_behavior": "Walking"})
    gui.save_behavior("Walking", {"window_size": 10})
    reported.assert_not_called()

    cli.rename_behavior("Walking", "Run")
    cli.set_video_excluded("a.mp4", True)
    gui.save_project_file({"selected_behavior": "Walking"})
    reported.assert_called_once_with()
    gui.save_behavior("Added", {"window_size": 7})
    gui.save_behavior("Walking", {"window_size": 11})

    assert set(gui.behavior_names) == {"Walking", "Added"}
    assert gui.get_behavior("Walking")["window_size"] == 11
    assert not gui.is_video_excluded("a.mp4")
    saved = _read_project_file(mock_project)
    assert saved["behavior"].keys() == {"Run", "Added"}
    assert saved["video_files"] == {"a.mp4": {"metadata": {"exclude_from_training": True}}}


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
        lambda m: m.keep_labeled_behaviors({"grooming"}),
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
        "keep-labeled-behaviors",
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
