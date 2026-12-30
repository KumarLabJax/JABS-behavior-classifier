"""Tests for saving project settings from the main window.

They drive a real MainWindow with a real project, which another program can be changing, or
which can't be written.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd
import pytest

from jabs.behavior_search import LabelBehaviorSearchQuery
from jabs.classifier import Classifier
from jabs.core.enums import ClassifierMode, ClassifierType
from jabs.io.pose_estimation.pose import Pose
from jabs.project import Project, VideoLabels
from jabs.project.project_paths import ProjectPaths
from jabs.project.settings_manager import SettingsManager

try:
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication, QInputDialog

    from jabs.ui.dialogs import MessageDialog
    from jabs.ui.main_control_widget.main_control_widget import MainControlWidget
    from jabs.ui.main_window.main_window import MainWindow

    SKIP_UI_TESTS = False
    SKIP_REASON = None
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)

_FRAMES = 120
# a legacy pose file with 120 frames
_POSE = Path(__file__).parents[2] / "packages/jabs-io/tests/data/legacy-pose/v8-with-centers.h5"


class _MemorySettings:
    """Stands in for QSettings, so tests don't change the user's own JABS settings."""

    def __init__(self, *_args: object) -> None:
        self._values: dict[str, Any] = {}

    def value(self, key: str, default: Any = None, type: type | None = None) -> Any:
        """Return a stored value, or the default."""
        return self._values.get(key, default)

    def setValue(self, key: str, value: Any) -> None:
        """Store a value."""
        self._values[key] = value

    def sync(self) -> None:
        """Do nothing: the values are only in memory."""


@pytest.fixture(scope="module")
def project_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project with two short videos and the behaviors Rear and Walk."""
    root = tmp_path_factory.mktemp("template")
    for name in ("a", "b"):
        writer = cv2.VideoWriter(
            str(root / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 64)
        )
        for _ in range(_FRAMES):
            writer.write(np.zeros((64, 64, 3), np.uint8))
        writer.release()
        shutil.copyfile(_POSE, root / f"{name}_pose_est_v8.h5")
    project = Project(root, enable_session_tracker=False)
    for behavior in ("Rear", "Walk"):
        project.settings_manager.save_behavior(behavior, {})
    project.settings_manager.save_project_file({"selected_behavior": "Walk"})
    return root


@pytest.fixture
def project_dir(project_template: Path, tmp_path: Path) -> Path:
    """A copy of the template project."""
    return shutil.copytree(project_template, tmp_path / "project")


@pytest.fixture
def open_window(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], MainWindow]]:
    """Return a function that opens the project in a main window."""
    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QtCore, "QSettings", _MemorySettings)
    for kind in ("warning", "error", "information"):
        monkeypatch.setattr(MessageDialog, kind, MagicMock())
    windows: list[MainWindow] = []
    # an exception in a slot doesn't reach the test: Qt only reports it here
    slot_errors: list[BaseException] = []
    monkeypatch.setattr(
        sys, "excepthook", lambda _type, error, _traceback: slot_errors.append(error)
    )

    def open_project() -> MainWindow:
        window = MainWindow("JABS-test", "JABS test", process_pool=MagicMock())
        windows.append(window)
        project = Project(project_dir, enable_session_tracker=False)
        window._project_loader_thread = SimpleNamespace(project=project)
        window._progress_dialog = MagicMock()
        window.refresh_feature_cache_status = lambda: None
        window._project_loaded_callback()
        _wait_for(lambda: window._central_widget._loaded_video is not None)
        return window

    yield open_project

    for window in windows:
        window.close()
        window.deleteLater()
    QApplication.processEvents()
    assert slot_errors == []


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    """Process events until a condition holds, or fail."""
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.002)


def _change_mode(project_dir: Path, mode: ClassifierMode) -> None:
    """Change the project's classifier mode from another program."""
    other = _other_session(project_dir)
    settings = other.project_settings["settings"]
    other.save_project_file({"settings": {**settings, "classifier_mode": mode.value}})


def _save(window: MainWindow) -> None:
    """Save from the window's session, and let it handle what the save found."""
    window._project.settings_manager.save_project_file()
    for _ in range(5):
        QApplication.processEvents()


def _other_session(project_dir: Path) -> SettingsManager:
    """Return another program's view of the project's settings."""
    return SettingsManager(ProjectPaths(project_dir))


def test_window_reports_settings_it_cannot_save(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """When the project folder is gone, a change is reported and shown as not made."""
    window = open_window()
    controls = window._central_widget.controls
    settings = window._project.settings_manager
    before = json.dumps(settings.project_settings, sort_keys=True)
    balance = controls.use_balance_labels
    landmark = next(iter(settings.get_behavior("Walk").get("static_objects", {"lixit": False})))
    project_dir.rename(project_dir.with_name("moved"))

    for change, item in (
        (
            lambda: window.menu_handlers.set_social_features_enabled(False),
            window._menu_refs.enable_social_features,
        ),
        (
            lambda: window.menu_handlers.set_static_object_features_enabled(
                not settings.get_behavior("Walk").get("static_objects", {}).get(landmark), landmark
            ),
            None,
        ),
        (lambda: setattr(controls, "use_balance_labels", not balance), None),
    ):
        MessageDialog.error.reset_mock()
        checked = item.isChecked() if item is not None else None
        change()
        MessageDialog.error.assert_called_once()
        assert json.dumps(settings.project_settings, sort_keys=True) == before
        if item is not None:
            assert item.isChecked() is checked

    assert controls.use_balance_labels is balance
    assert not project_dir.exists()
    project_dir.with_name("moved").rename(project_dir)


def test_adding_a_behavior_that_cannot_be_saved_changes_nothing(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user is told, and the window stays on the behavior it had."""
    window = open_window()
    controls = window._central_widget.controls
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("New", True))
    project_dir.rename(project_dir.with_name("moved"))

    controls._new_label()

    MessageDialog.error.assert_called_once()
    assert controls.behaviors == ["Rear", "Walk"]
    assert controls.current_behavior == "Walk"
    # selecting another behavior works, although which one is selected can't be saved
    controls.set_behavior("Rear")
    MessageDialog.error.assert_called_once()
    assert controls.current_behavior == "Rear"
    project_dir.with_name("moved").rename(project_dir)


def _window_sizes(controls: MainControlWidget) -> list[int]:
    """Return the sizes the window size drop-down lists."""
    return [controls._window_size.itemData(i) for i in range(controls._window_size.count())]


def test_adding_a_window_size_saves_it_once(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuilding the list saves only the new list and the new selection."""
    window = open_window()
    controls = window._central_widget.controls
    monkeypatch.setattr(QInputDialog, "getInt", lambda *_args, **_kwargs: (20, True))
    changes: list[int] = []
    controls.window_size_changed.connect(changes.append)

    controls._new_window_size()

    assert _window_sizes(controls) == [5, 20]
    assert changes == [20]
    saved = _other_session(project_dir)
    assert saved.project_settings["window_sizes"] == [5, 20]
    assert saved.get_behavior("Walk")["window_size"] == 20
    MessageDialog.warning.assert_called_once()


def test_adding_a_window_size_that_cannot_be_saved_changes_nothing(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user gets one error, and no message that the size was added."""
    other = _other_session(project_dir)
    other.save_project_file({"window_sizes": [5, 10]})
    other.save_behavior("Walk", {"window_size": 10})
    window = open_window()
    controls = window._central_widget.controls
    monkeypatch.setattr(QInputDialog, "getInt", lambda *_args, **_kwargs: (20, True))
    project_dir.rename(project_dir.with_name("moved"))

    controls._new_window_size()

    MessageDialog.error.assert_called_once()
    MessageDialog.warning.assert_not_called()
    assert _window_sizes(controls) == [5, 10]
    assert controls._window_size.currentData() == 10

    # selecting a listed size reports the failure once, and goes back
    MessageDialog.error.reset_mock()
    controls.set_window_size(5)
    MessageDialog.error.assert_called_once()
    assert controls._window_size.currentData() == 10
    assert window._central_widget.window_size == 10
    project_dir.with_name("moved").rename(project_dir)


def test_the_user_is_told_once_that_another_program_changed_the_project(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The window keeps its own settings, and says which of its changes aren't saved."""
    window = open_window()
    controls = window._central_widget.controls
    _save(window)
    MessageDialog.information.assert_not_called()
    other = _other_session(project_dir)
    other.rename_behavior("Rear", "Zed")
    other.set_video_excluded("b.avi", True)

    controls.use_balance_labels = not controls.use_balance_labels
    _save(window)
    _change_mode(project_dir, ClassifierMode.MULTICLASS)
    _save(window)

    MessageDialog.information.assert_called_once()
    message = MessageDialog.information.call_args.kwargs["message"]
    assert "saved under its old name" in message
    assert controls.behaviors == ["Rear", "Walk"]
    assert window._project.settings_manager.classifier_mode == ClassifierMode.BINARY
    saved = _other_session(project_dir)
    assert set(saved.behavior_names) == {"Walk", "Zed"}
    assert saved.get_behavior("Walk")["balance_labels"] is controls.use_balance_labels
    assert saved.is_video_excluded("b.avi")
    assert saved.classifier_mode == ClassifierMode.MULTICLASS


def test_a_save_in_another_thread_reports_the_change_in_the_windows_thread(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """A dialog can only be shown from the main thread."""
    window = open_window()
    _other_session(project_dir).save_behavior("Added", {})
    threads: list[threading.Thread] = []
    MessageDialog.information.side_effect = lambda *_args, **_kwargs: threads.append(
        threading.current_thread()
    )

    worker = threading.Thread(target=window._project.settings_manager.save_project_file)
    worker.start()
    worker.join()
    _wait_for(lambda: bool(threads))

    assert threads == [threading.main_thread()]


@pytest.mark.parametrize("change", ["select", "archive", "new-behavior", "window-size", "menu"])
def test_changing_the_window_keeps_another_programs_changes(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Nothing the user does undoes the other changes or fails because of them."""
    window = open_window()
    controls = window._central_widget.controls
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("Added", True))
    monkeypatch.setattr(QInputDialog, "getInt", lambda *_args, **_kwargs: (20, True))
    other = _other_session(project_dir)
    other.save_behavior("Rear", {"symmetric_behavior": True, "window_size": 60})
    other.save_project_file({"window_sizes": [5, 60, 90]})
    other.rename_behavior("Walk", "Zed")
    _change_mode(project_dir, ClassifierMode.MULTICLASS)

    if change == "select":
        controls.set_behavior("Rear")
    elif change == "archive":
        window.menu_handlers.archive_behavior_callback("Walk")
    elif change == "new-behavior":
        controls._new_label()
    elif change == "window-size":
        controls._new_window_size()
    else:
        window._menu_refs.enable_social_features.trigger()
    _save(window)

    saved = _other_session(project_dir)
    assert set(saved.behavior_names) == {"Rear", "Zed"} | (
        {"Added"} if change == "new-behavior" else set()
    )
    assert saved.get_behavior("Rear")["symmetric_behavior"] is True
    assert saved.get_behavior("Rear")["window_size"] == 60
    assert {5, 60, 90} <= set(saved.project_settings["window_sizes"])
    assert (20 in saved.project_settings["window_sizes"]) is (change == "window-size")
    assert saved.classifier_mode == ClassifierMode.MULTICLASS
    # the open_window fixture checks that no slot raised an error


@pytest.mark.parametrize("stored", [None, "big", 0], ids=["null", "text", "zero"])
def test_a_behavior_with_an_unusable_window_size_can_be_shown(
    project_dir: Path, open_window: Callable[[], MainWindow], stored: object
) -> None:
    """It is shown with the default window size, which training then uses too."""
    project_file = project_dir / "jabs" / "project.json"
    content = json.loads(project_file.read_text())
    content["behavior"]["Walk"]["window_size"] = stored
    project_file.write_text(json.dumps(content))

    window = open_window()

    assert window._central_widget.controls.current_behavior == "Walk"
    assert window._central_widget.window_size == 5
    assert window._central_widget._counts is not None
    # training reads the stored value
    assert window._project.settings_manager.get_behavior("Walk")["window_size"] == 5
    assert json.loads(project_file.read_text())["behavior"]["Walk"]["window_size"] == 5


def test_labels_saved_under_a_renamed_behavior_stay_visible(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The user is told at the first label edit, and the old name is listed with its labels."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)

    def label(start: int, end: int) -> None:
        central.controls.toggle_select_button()
        central._start_selection(True)
        central._selection_start, central._selection_end = start, end
        central._label_behavior()
        for _ in range(5):
            QApplication.processEvents()

    label(10, 20)
    MessageDialog.information.assert_not_called()
    Project(project_dir, enable_session_tracker=False).rename_behavior("Walk", "Zed")

    label(40, 50)

    MessageDialog.information.assert_called_once()
    _save(window)
    reopened = Project(project_dir, enable_session_tracker=False)
    assert set(reopened.settings_manager.behavior_names) == {"Rear", "Walk", "Zed"}
    document = json.loads((project_dir / "jabs/annotations/a.json").read_text())
    assert [bout["start"] for bout in document["unfragmented_labels"]["0"]["Walk"]] == [10, 40]


def test_labels_are_not_saved_where_the_project_was_moved_from(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The user is told, rather than going on in a new folder at the old place."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    project_dir.rename(project_dir.with_name("moved"))

    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 10, 20
    central._label_behavior()
    for _ in range(5):
        QApplication.processEvents()

    MessageDialog.error.assert_called_once()
    MessageDialog.information.assert_not_called()
    assert not project_dir.exists()
    # the label is kept in the window, and saved with the next one once the folder is back
    project_dir.with_name("moved").rename(project_dir)
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    document = json.loads((project_dir / "jabs/annotations/a.json").read_text())
    assert [bout["start"] for bout in document["unfragmented_labels"]["0"]["Walk"]] == [10, 40]
    MessageDialog.error.assert_called_once()


def _write_labels(project_dir: Path, behavior: str, start: int, end: int) -> None:
    """Label a bout of animal 0 in a.avi."""
    project = Project(project_dir, enable_session_tracker=False)
    video = project.video_manager.video_path("a.avi")
    pose = project.load_pose_est(video)
    labels = project.video_manager.load_video_labels("a.avi", pose) or VideoLabels(
        "a.avi", pose.num_frames
    )
    labels.get_track_labels("0", behavior).label_behavior(start, end)
    project.save_annotations(labels, pose)
    pose.close()


def _saved_bouts(project_dir: Path) -> dict[str, list[tuple[int, int]]]:
    """Return animal 0's labeled bouts in a.avi, by behavior."""
    document = json.loads((project_dir / "jabs/annotations/a.json").read_text())
    return {
        behavior: [(bout["start"], bout["end"]) for bout in bouts]
        for behavior, bouts in document["unfragmented_labels"]["0"].items()
    }


def _train(project: Project, behavior: str, classifier_type: ClassifierType) -> None:
    """Train a classifier for a behavior on made-up values, and save it."""
    classifier = Classifier(classifier_type)
    classifier.behavior_name = behavior
    classifier.set_dict_settings(project.settings_manager.get_behavior(behavior))
    values = np.repeat([0.0, 1.0], 20)
    classifier.train(
        {"training_data": pd.DataFrame({"a": values}), "training_labels": values.astype(np.int8)}
    )
    project.save_classifier(classifier, behavior)


@pytest.mark.parametrize("archived", ["Rear", "Walk"], ids=["not-selected", "selected"])
def test_the_multiclass_timeline_follows_added_and_archived_behaviors(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    archived: str,
) -> None:
    """Each behavior has rows in the timeline, also right after it is added or archived."""
    _change_mode(project_dir, ClassifierMode.MULTICLASS)
    window = open_window()
    central = window._central_widget
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("Added", True))

    central.controls._new_label()
    assert central._jabs_timeline.behavior_names == ["Added", "Rear", "Walk"]

    central.controls.set_behavior("Walk")
    window.menu_handlers.archive_behavior_callback(archived)
    remaining = [name for name in ("Added", "Rear", "Walk") if name != archived]
    assert central.controls.behaviors == remaining
    assert central._jabs_timeline.behavior_names == remaining
    # one row for each behavior, and one for None
    assert len(central._jabs_timeline._prediction_overview_widgets[0]) == 3


@pytest.mark.parametrize("animal", [0, 1])
def test_adding_a_behavior_keeps_the_frames_being_selected(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    animal: int,
) -> None:
    """The multi-class timeline is laid out again, and still highlights the selection."""
    _change_mode(project_dir, ClassifierMode.MULTICLASS)
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(animal)
    central._player_widget.seek_to_frame(30)
    _wait_for(lambda: central._curr_frame_index == 30)
    central.controls.toggle_select_button()
    central._start_selection(True)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("Added", True))

    central.controls._new_label()

    assert central.controls.select_button_is_checked
    tracks = central._jabs_timeline._label_overview_widgets
    selected = [track._label_widget._selection_start for track in tracks]
    assert selected == [30 if i == animal else None for i in range(len(tracks))]


@pytest.mark.parametrize("archived", ["Rear", "Walk"], ids=["not-selected", "selected"])
def test_labeling_after_archiving_does_not_bring_the_archived_labels_back(
    project_dir: Path, open_window: Callable[[], MainWindow], archived: str
) -> None:
    """The archived behavior's labels are dropped from the open video's labels in memory."""
    for behavior in ("Rear", "Walk"):
        _write_labels(project_dir, behavior, 10, 20)
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    kept = "Walk" if archived == "Rear" else "Rear"

    window.menu_handlers.archive_behavior_callback(archived)
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()

    assert _saved_bouts(project_dir) == {kept: [(10, 20), (40, 50)]}


def test_a_new_behavior_with_an_archived_name_starts_without_labels(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Archiving the only behavior asks for a new one, which can have the same name."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    window.menu_handlers.archive_behavior_callback("Rear")
    monkeypatch.setattr(QInputDialog, "exec", lambda _self: 1)
    monkeypatch.setattr(QInputDialog, "textValue", lambda _self: "Walk")

    window.menu_handlers.archive_behavior_callback("Walk")

    assert window._central_widget.controls.behaviors == ["Walk"]
    assert not window._central_widget._labels.get_track_labels("0", "Walk").get_blocks()


def _save_mode(window: MainWindow, mode: ClassifierMode) -> None:
    """Save Project Settings with a classifier mode, as the dialog does."""
    settings = window._project.settings_manager
    section = settings.project_settings["settings"]
    settings.save_project_file({"settings": {**section, "classifier_mode": mode.value}})
    window.on_project_settings_changed()


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_saving_project_settings_keeps_what_the_timeline_shows(
    project_dir: Path, open_window: Callable[[], MainWindow], mode: ClassifierMode
) -> None:
    """The timeline stays on the active animal and frame, and keeps the search hits."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    central = window._central_widget
    central._search_bar_widget.update_search(
        LabelBehaviorSearchQuery(behavior_label="Walk", positive=True)
    )
    central.controls.set_identity_index(1)
    central._player_widget.seek_to_frame(57)
    _wait_for(lambda: central._curr_frame_index == 57)

    _save_mode(window, mode)

    timeline = central._jabs_timeline
    assert timeline._classifier_mode == mode
    assert timeline.active_identity_index == central.controls.current_identity_index == 1
    tracks = timeline._label_overview_widgets
    assert {track._timeline_widget._current_frame for track in tracks} == {57}
    assert [len(track._timeline_widget._search_results) for track in tracks] == [1, 0, 0]


def test_a_video_without_animals_does_not_stop_a_mode_change(
    open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No animal is active when the open video's pose has none."""
    monkeypatch.setattr(Pose, "num_identities", property(lambda _self: 0))
    monkeypatch.setattr(Pose, "identities", property(lambda _self: []))
    window = open_window()

    _save_mode(window, ClassifierMode.MULTICLASS)

    assert window._central_widget.controls._classifier_mode == ClassifierMode.MULTICLASS
    assert window._central_widget._jabs_timeline.active_identity_index is None


def test_saving_project_settings_keeps_the_classifier_type_chosen_next(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Settings that don't change the mode don't load the saved classifier again."""
    _train(
        Project(project_dir, enable_session_tracker=False), "Walk", ClassifierType.RANDOM_FOREST
    )
    window = open_window()
    controls = window._central_widget.controls
    controls.set_classifier_selection(ClassifierType.HIST_GRADIENT_BOOSTING)

    _save_mode(window, ClassifierMode.BINARY)

    assert controls.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING


def test_labels_that_could_not_be_saved_are_saved_before_archiving(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive is made from the label files, so nothing is archived until they have them."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    store = window._project.annotation_store
    save = store.save_document
    monkeypatch.setattr(store, "save_document", MagicMock(side_effect=OSError("disk full")))
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    assert MessageDialog.error.call_count == 1

    window.menu_handlers.archive_behavior_callback("Walk")
    assert MessageDialog.error.call_count == 2
    assert central.controls.behaviors == ["Rear", "Walk"]
    assert central._labels.get_track_labels("0", "Walk").get_blocks()

    monkeypatch.setattr(store, "save_document", save)
    window.menu_handlers.archive_behavior_callback("Walk")
    assert central.controls.behaviors == ["Rear"]
    [archive] = (project_dir / "jabs/archive").glob("Walk_*.json.gz")
    with gzip.open(archive, "rt") as f:
        archived = json.load(f)
    bouts = archived["a.avi"]["unfragmented_labels"]["Walk"]["0"]
    assert [(bout["start"], bout["end"]) for bout in bouts] == [(40, 50)]
