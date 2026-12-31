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

from jabs.behavior_search import LabelBehaviorSearchQuery, SearchHit
from jabs.classifier import Classifier, MultiClassClassifier
from jabs.core.enums import ClassifierMode, ClassifierType
from jabs.io.annotations import LabelStoreBusy, LocalAnnotationStore, ProjectMigratedError
from jabs.io.labels import (
    Editor,
    EditResult,
    LabelDocument,
    LabelValue,
    TimelineAnnotation,
    read_labels,
)
from jabs.io.pose_estimation.pose import Pose
from jabs.project import Project, VideoLabels
from jabs.project.project_paths import ProjectPaths
from jabs.project.settings_manager import SettingsManager

try:
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QPushButton

    from jabs.ui.dialogs import ArchiveBehaviorDialog, MessageDialog
    from jabs.ui.dialogs.progress_dialog import create_progress_dialog
    from jabs.ui.main_control_widget.main_control_widget import MainControlWidget
    from jabs.ui.main_window import central_widget as central_widget_module
    from jabs.ui.main_window import labels_menu as labels_menu_module
    from jabs.ui.main_window import main_window as main_window_module
    from jabs.ui.main_window import menu_handlers as menu_handlers_module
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
    for kind in ("warning", "error", "information", "confirm"):
        monkeypatch.setattr(MessageDialog, kind, MagicMock(return_value=False))
    # the one-time offer to migrate the labels is not what these tests are about
    monkeypatch.setattr(MainWindow, "_offer_label_migration", lambda self: None)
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


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_excluding_a_video_from_training_updates_whether_there_is_enough_to_train(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    mode: ClassifierMode,
) -> None:
    """Labels of excluded videos don't count, as soon as the video is excluded."""

    def threshold_met(*args: Any, **kwargs: Any) -> bool:
        """Return whether b.avi is used, as if it had all of the labels."""
        return "b.avi" in (args[0] if args else kwargs["counts_by_behavior"]["Walk"])

    monkeypatch.setattr("jabs.classifier.Classifier.label_threshold_met", threshold_met)
    monkeypatch.setattr("jabs.classifier.MultiClassClassifier.label_threshold_met", threshold_met)
    _change_mode(project_dir, mode)
    window = open_window()
    video_list = window.video_list
    train = window._central_widget.controls
    export = window._menu_refs.export_training
    assert train.train_button_enabled and export.isEnabled()

    video_list._set_video_excluded(video_list._file_list.item(1), "b.avi", True)
    assert not train.train_button_enabled and not export.isEnabled()

    video_list._set_video_excluded(video_list._file_list.item(1), "b.avi", False)
    assert train.train_button_enabled and export.isEnabled()


def test_the_user_is_told_once_that_another_program_changed_the_project(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Until the project is opened again, the window keeps its own settings."""
    window = open_window()
    controls = window._central_widget.controls
    _save(window)
    MessageDialog.confirm.assert_not_called()
    other = _other_session(project_dir)
    other.rename_behavior("Rear", "Zed")
    other.set_video_excluded("b.avi", True)

    controls.use_balance_labels = not controls.use_balance_labels
    _save(window)
    _change_mode(project_dir, ClassifierMode.MULTICLASS)
    _save(window)

    MessageDialog.confirm.assert_called_once()
    message = MessageDialog.confirm.call_args.kwargs["message"]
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
    MessageDialog.confirm.side_effect = lambda *_args, **_kwargs: threads.append(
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
    """The user is told at the first label edit, and the old name is listed with its labels.

    The save merges with the rename: the labels saved before it moved to the new name, and
    the label made after it, under the only name the window knew, keeps the old one.
    """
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
    MessageDialog.confirm.assert_not_called()
    Project(project_dir, enable_session_tracker=False).rename_behavior("Walk", "Zed")

    label(40, 50)

    MessageDialog.confirm.assert_called_once()
    _save(window)
    reopened = Project(project_dir, enable_session_tracker=False)
    assert set(reopened.settings_manager.behavior_names) == {"Rear", "Walk", "Zed"}
    assert _bout_starts(project_dir, "Zed") == [10]
    assert _bout_starts(project_dir, "Walk") == [40]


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
    MessageDialog.confirm.assert_not_called()
    assert not project_dir.exists()
    # the label is kept in the window, and saved with the next one once the folder is back
    project_dir.with_name("moved").rename(project_dir)
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    assert _bout_starts(project_dir) == [10, 40]
    MessageDialog.error.assert_called_once()


def _open_again(window: MainWindow) -> None:
    """Answer the question with "Open Again", and wait for the project to load."""
    before = window._project
    # the project is loaded by a thread, without a pool of worker processes
    pool, window._process_pool = window._process_pool, None
    MessageDialog.confirm.return_value = True
    try:
        window._project.settings_manager.save_project_file()
        _wait_for(lambda: window._project not in (None, before))
        _wait_for(lambda: window._central_widget._loaded_video is not None)
    finally:
        window._process_pool = pool
        MessageDialog.confirm.return_value = False


def test_opening_the_project_again_shows_the_changes_at_the_same_place(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The window returns to the behavior, video, animal and frame it was at."""
    _other_session(project_dir).save_behavior("Groom", {})
    window = open_window()
    central = window._central_widget
    window.video_list.select_video("b.avi")
    _wait_for(lambda: central._loaded_video is not None and central._loaded_video.name == "b.avi")
    central.controls.set_behavior("Rear")
    central.controls.set_identity_index(1)
    central._player_widget.seek_to_frame(57)
    _wait_for(lambda: central._curr_frame_index == 57)
    other = _other_session(project_dir)
    other.save_project_file({"selected_behavior": "Walk", "window_sizes": [5, 9]})
    other.rename_behavior("Walk", "Stroll")
    _change_mode(project_dir, ClassifierMode.MULTICLASS)

    _open_again(window)

    MessageDialog.confirm.assert_called_once()
    assert central.controls.behaviors == ["Groom", "Rear", "Stroll"]
    assert window._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
    assert _window_sizes(central.controls) == [5, 9]
    assert central._loaded_video.name == "b.avi"
    assert window.video_list._file_list.currentItem().text() == "b.avi"
    assert central.controls.current_behavior == "Rear"
    assert central.controls.current_identity_index == 1
    _wait_for(lambda: central._player_widget.current_frame == 57)

    # it is asked again for later changes, now that the window shows these
    _save(window)
    MessageDialog.confirm.assert_called_once()
    _other_session(project_dir).save_behavior("Added", {})
    _save(window)
    assert MessageDialog.confirm.call_count == 2


def test_opening_the_project_again_when_the_place_is_gone(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """A behavior or video that was removed is replaced by what the project opens with."""
    window = open_window()
    central = window._central_widget
    window.video_list.select_video("b.avi")
    _wait_for(lambda: central._loaded_video is not None and central._loaded_video.name == "b.avi")
    _other_session(project_dir).remove_behavior("Walk")
    for path in project_dir.glob("b*"):
        path.unlink()

    _open_again(window)

    assert central.controls.behaviors == ["Rear"]
    assert central.controls.current_behavior == "Rear"
    assert central._loaded_video.name == "a.avi"
    # opening another video later doesn't go back to the old place
    assert window._return_to is None


@pytest.fixture
def without_worker_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load projects in the window's loader thread without a pool of worker processes."""
    loader = main_window_module.ProjectLoaderThread
    monkeypatch.setattr(
        main_window_module,
        "ProjectLoaderThread",
        lambda path, process_pool, **kwargs: loader(path, process_pool=None, **kwargs),
    )


@pytest.mark.usefixtures("without_worker_pool")
def test_the_window_keeps_working_when_the_project_cannot_be_opened_again(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The error is shown, and the user can go on and is asked again."""
    window = open_window()
    before = window._project
    _other_session(project_dir).save_behavior("Added", {})
    MessageDialog.confirm.return_value = True
    before.settings_manager.save_project_file()
    project_file = project_dir / "jabs/project.json"
    content = project_file.read_text()
    project_file.write_text("{not json")
    _wait_for(lambda: MessageDialog.error.called)
    project_file.write_text(content)
    MessageDialog.confirm.return_value = False

    assert window._project is before
    window._central_widget.controls.set_behavior("Rear")
    window.video_list.select_video("b.avi")
    _wait_for(lambda: window._central_widget._loaded_video.name == "b.avi")
    assert MessageDialog.confirm.call_count == 2


@pytest.mark.usefixtures("without_worker_pool")
def test_the_place_is_not_used_for_another_project(
    project_dir: Path, open_window: Callable[[], MainWindow], tmp_path: Path
) -> None:
    """A place that couldn't be gone back to is forgotten."""
    other_project = shutil.copytree(project_dir, tmp_path / "other")
    window = open_window()
    central = window._central_widget
    central.controls.set_behavior("Rear")
    central.controls.set_identity_index(1)
    before = window._project
    _other_session(project_dir).save_behavior("Added", {})
    # every pose file becomes unusable, so no video is opened
    for path in [*project_dir.glob("*pose*"), *(project_dir / "jabs/cache").rglob("*pose*")]:
        path.write_bytes(b"not a pose file")
    MessageDialog.confirm.return_value = True
    before.settings_manager.save_project_file()
    _wait_for(lambda: window._project not in (None, before))
    MessageDialog.confirm.return_value = False

    window.open_project(str(other_project))
    _wait_for(lambda: window._project is not None and central._loaded_video is not None)

    assert central.controls.current_behavior == "Walk"
    assert _other_session(other_project).project_settings["selected_behavior"] == "Walk"
    assert central.controls.current_identity_index == 0


@pytest.mark.usefixtures("without_worker_pool")
def test_the_project_opens_again_when_the_selection_cannot_be_saved(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dialog shown while going back to the place doesn't leave the window loading."""
    window = open_window()
    central = window._central_widget
    before = window._project
    # selecting the behavior stores the size it is shown with, which fails
    other = _other_session(project_dir)
    other.save_project_file({"selected_behavior": "Rear"})
    other.save_behavior("Added", {})
    content = json.loads((project_dir / "jabs/project.json").read_text())
    before.settings_manager.on_outside_change = None
    before.settings_manager.save_project_file()
    content["behavior"]["Walk"]["window_size"] = None
    content["selected_behavior"] = "Rear"
    (project_dir / "jabs/project.json").write_text(json.dumps(content))
    monkeypatch.setattr(
        SettingsManager, "save_behavior", MagicMock(side_effect=OSError("read-only"))
    )

    def error(*_args: Any, **_kwargs: Any) -> None:
        # the dialog's event loop handles the timer that opens the first video
        _wait_for(lambda: central._loaded_video is not None)

    MessageDialog.error.side_effect = error
    window._open_project_again()
    _wait_for(lambda: MessageDialog.error.called)
    _wait_for(lambda: window._progress_dialog is None)

    assert window._project not in (None, before)
    assert central.controls.current_behavior == "Walk"
    # the video was opened while the dialog was shown
    assert window._menu_refs.export_frame.isEnabled()
    assert window._menu_refs.export_overlay_video.isEnabled()


@pytest.mark.usefixtures("without_worker_pool")
def test_exports_are_off_after_opening_again_without_a_usable_video(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Stopping the video that was playing doesn't turn them on again."""
    window = open_window()
    player = window._central_widget._player_widget
    before = window._project
    for path in [*project_dir.glob("*pose*"), *(project_dir / "jabs/cache").rglob("*pose*")]:
        path.write_bytes(b"not a pose file")
    player.toggle_play()
    _wait_for(lambda: player.is_playing_or_pending)

    window._open_project_again()
    _wait_for(lambda: window._project not in (None, before) and window._progress_dialog is None)

    assert window._central_widget._loaded_video is None
    assert not window._menu_refs.export_frame.isEnabled()
    assert not window._menu_refs.export_overlay_video.isEnabled()


def _bout_starts(project_dir: Path, behavior: str = "Walk") -> list[int]:
    """Return the first frame of each bout of ``behavior`` saved for identity 0 of a.avi."""
    document = read_labels(project_dir / "jabs/labels/a.jsonl")
    return [bout.start for bout in document.bouts(behavior, 0)]


def _question() -> str:
    """Return the text of the question that was asked last."""
    return MessageDialog.confirm.call_args.kwargs["message"]


def test_the_question_says_what_happens_to_unsaved_labels(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """They are only in the window until a save works."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    store = window._project.annotation_store
    save = store.save_labels
    monkeypatch.setattr(store, "save_labels", MagicMock(side_effect=OSError("disk full")))

    def label(start: int, end: int) -> None:
        central.controls.toggle_select_button()
        central._start_selection(True)
        central._selection_start, central._selection_end = start, end
        central._label_behavior()

    label(10, 20)
    monkeypatch.setattr(store, "save_labels", save)
    _other_session(project_dir).save_behavior("Added", {})
    _save(window)

    MessageDialog.confirm.assert_called_once()
    assert "a.avi" in _question()
    assert "could not be saved" in _question()
    # saving merges them with labels the other program saved
    assert "tries to save them first" in _question()
    # nothing was written meanwhile, and the next label edit saves them all, as it says
    assert not (project_dir / "jabs/labels/a.jsonl").exists()
    label(40, 50)
    assert _bout_starts(project_dir) == [10, 40]


@pytest.mark.parametrize("companion", ["_bale_dialog", "continuum_dialog", None])
def test_the_question_says_which_windows_opening_again_closes(
    project_dir: Path, open_window: Callable[[], MainWindow], companion: str | None
) -> None:
    """BALE and the Bout Visualizer hold work that isn't saved."""
    window = open_window()
    if companion is not None:
        dialog = QDialog(window)
        dialog.show()
        setattr(window, companion, dialog)
    _other_session(project_dir).save_behavior("Added", {})

    _save(window)

    MessageDialog.confirm.assert_called_once()
    assert ("BALE" in _question()) is (companion == "_bale_dialog")
    assert ("Bout Visualizer" in _question()) is (companion == "continuum_dialog")
    assert "could not be saved" not in _question()


@pytest.mark.parametrize("queue", [True, False])
def test_the_question_says_that_a_review_queue_would_be_cleared(
    project_dir: Path, open_window: Callable[[], MainWindow], queue: bool
) -> None:
    """A search is run again, but a queue sent from BALE can't be."""
    window = open_window()
    central = window._central_widget
    if queue:
        hit = SearchHit(file="a.avi", identity="0", behavior="Walk", start_frame=1, end_frame=5)
        central.load_custom_search_queue([hit])
    else:
        central._search_bar_widget.update_search(
            LabelBehaviorSearchQuery(behavior_label="Walk", positive=True)
        )
    _other_session(project_dir).save_behavior("Added", {})

    _save(window)

    MessageDialog.confirm.assert_called_once()
    assert ("review queue" in _question()) is queue


def test_the_question_waits_until_the_video_is_loaded(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading a video handles events part way, when the window shows a mix of two videos."""
    window = open_window()
    central = window._central_widget
    reset = central._player_widget.reset
    asked: list[bool] = []

    def handle_events() -> None:
        _other_session(project_dir).save_behavior("Added", {})
        _save(window)
        asked.append(MessageDialog.confirm.called)
        reset()

    load = central._player_widget.load_video
    monkeypatch.setattr(
        central._player_widget, "load_video", lambda *args: (handle_events(), load(*args))
    )
    window.video_list.select_video("b.avi")
    _wait_for(lambda: MessageDialog.confirm.called)

    assert asked == [False]
    assert central._loaded_video.name == "b.avi"
    MessageDialog.confirm.assert_called_once()


def test_the_question_waits_until_no_dialog_is_open(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Opening the project again under a dialog, or during training, would pull it away."""
    window = open_window()
    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.open()
    _other_session(project_dir).save_behavior("Added", {})

    _save(window)
    MessageDialog.confirm.assert_not_called()

    dialog.close()
    _wait_for(lambda: MessageDialog.confirm.called)
    MessageDialog.confirm.assert_called_once()


def test_the_question_has_its_own_buttons(monkeypatch: pytest.MonkeyPatch) -> None:
    """A confirmation dialog has Yes and No buttons unless it is given others."""
    _app = QApplication.instance() or QApplication([])
    shown: list[list[str]] = []

    def answer(dialog: MessageDialog) -> int:
        shown.append([button.text() for button in dialog.findChildren(QPushButton)])
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(MessageDialog, "exec", answer)

    assert MessageDialog.confirm(None, message="Sure?")
    assert MessageDialog.confirm(None, accept_text="Open Again", reject_text="Not Now")
    assert shown == [["No", "Yes"], ["Not Now", "Open Again"]]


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
    document = read_labels(project_dir / "jabs/labels/a.jsonl")
    return {
        behavior: [(bout.start, bout.end) for bout in document.bouts(behavior, 0)]
        for behavior in document.behaviors()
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


@pytest.mark.parametrize("archived", ["Rear", "Walk"], ids=["selected", "not-selected"])
def test_a_multiclass_project_can_be_trained_after_archiving_a_behavior(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    archived: str,
) -> None:
    """The archived behavior has no labels left, and none are needed."""
    _change_mode(project_dir, ClassifierMode.MULTICLASS)
    threshold_met = MagicMock(
        side_effect=lambda **kwargs: archived not in kwargs["behavior_names"]
    )
    monkeypatch.setattr(MultiClassClassifier, "label_threshold_met", threshold_met)
    window = open_window()
    controls = window._central_widget.controls
    controls.set_behavior("Rear")
    assert not controls.train_button_enabled

    window.menu_handlers.archive_behavior_callback(archived)

    assert controls.train_button_enabled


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


def test_archiving_a_behavior_another_program_renamed_keeps_its_labels(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """They are in the label file under the new name, which the next label saved keeps."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    Project(project_dir, enable_session_tracker=False).rename_behavior("Walk", "Stroll")

    window.menu_handlers.archive_behavior_callback("Walk")
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()

    assert _saved_bouts(project_dir) == {"Stroll": [(10, 20)], "Rear": [(40, 50)]}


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


@pytest.mark.parametrize(
    ("error", "archive_title"),
    [
        (OSError("disk full"), "Unable to Archive"),
        (LabelStoreBusy(Path("a.jsonl.lock")), "Labels Not Saved"),
    ],
    ids=["disk-full", "lock-busy"],
)
def test_labels_that_could_not_be_saved_are_saved_before_archiving(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    archive_title: str,
) -> None:
    """The archive is made from the label files, so nothing is archived until they have them."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    store = window._project.annotation_store
    save = store.save_labels
    monkeypatch.setattr(store, "save_labels", MagicMock(side_effect=error))
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    assert MessageDialog.error.call_count == 1

    label_file = project_dir / "jabs/labels/a.jsonl"
    monkeypatch.setattr(ArchiveBehaviorDialog, "exec", lambda _self: 0)
    monkeypatch.setattr(store, "save_labels", save)
    window.menu_handlers.open_archive_behavior_dialog()
    assert not label_file.exists(), "saved although nothing was archived"

    def archive_walk_twice(dialog: ArchiveBehaviorDialog) -> int:
        monkeypatch.setattr(store, "save_labels", MagicMock(side_effect=error))
        dialog._behavior_selection.setCurrentText("Walk")
        dialog._confirm.setChecked(True)
        dialog._archive_button.click()
        assert MessageDialog.error.call_count == 2
        assert MessageDialog.error.call_args.kwargs["title"] == archive_title
        assert dialog._behavior_selection.currentText() == "Walk"
        assert central.controls.behaviors == ["Rear", "Walk"]
        assert central._labels.get_track_labels("0", "Walk").get_blocks()

        monkeypatch.setattr(store, "save_labels", save)
        dialog._archive_button.click()
        assert dialog._behavior_selection.findText("Walk") == -1
        return 1

    monkeypatch.setattr(ArchiveBehaviorDialog, "exec", archive_walk_twice)
    window.menu_handlers.open_archive_behavior_dialog()
    assert central.controls.behaviors == ["Rear"]
    [archive] = (project_dir / "jabs/archive").glob("Walk_*.json.gz")
    with gzip.open(archive, "rt") as f:
        archived = json.load(f)
    bouts = LabelDocument.from_dict(archived["videos"]["a.avi"]).bouts("Walk", 0)
    assert [(bout.start, bout.end) for bout in bouts] == [(40, 50)]


def _label_without_saving(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], None]:
    """Label frames 40-50 of a.avi while saving fails, and return a function that ends that."""
    central = window._central_widget
    central.controls.set_identity_index(0)
    store = window._project.annotation_store
    save = store.save_labels
    busy = LabelStoreBusy(Path("a.jsonl.lock"))
    monkeypatch.setattr(store, "save_labels", MagicMock(side_effect=busy))
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    assert central.video_with_unsaved_labels == "a.avi"
    return lambda: monkeypatch.setattr(store, "save_labels", save)


def test_unsaved_labels_are_saved_before_another_video_opens(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching videos retries the save, which usually works by then, without asking."""
    window = open_window()
    _label_without_saving(window, monkeypatch)()

    window._central_widget.load_video(project_dir / "b.avi")

    assert _saved_bouts(project_dir) == {"Walk": [(40, 50)]}
    MessageDialog.confirm.assert_not_called()
    assert window._central_widget.video_with_unsaved_labels is None


@pytest.mark.parametrize("leave", ["video", "project", "window"])
def test_labels_that_still_cannot_be_saved_are_kept_in_a_file(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    leave: str,
) -> None:
    """The user can try again, or have them written to jabs/label-conflicts."""
    window = open_window()
    _label_without_saving(window, monkeypatch)
    monkeypatch.setattr(MessageDialog, "confirm", MagicMock(side_effect=[False, True]))
    monkeypatch.setattr(main_window_module, "ProjectLoaderThread", MagicMock())

    if leave == "video":
        window._central_widget.load_video(project_dir / "b.avi")
    elif leave == "project":
        window.open_project(str(project_dir))
    else:
        window.close()

    assert MessageDialog.confirm.call_count == 2, "asked again after trying again"
    [kept] = (project_dir / "jabs/label-conflicts").glob("a-*.jsonl")
    assert [(b.start, b.end) for b in read_labels(kept).bouts("Walk", 0)] == [(40, 50)]
    assert kept.name in MessageDialog.information.call_args.kwargs["message"]
    assert not (project_dir / "jabs/labels/a.jsonl").exists()


def test_labels_that_cannot_be_written_anywhere_are_not_let_go(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the project folder gone, they stay in the window until the user discards them."""
    window = open_window()
    save_works = _label_without_saving(window, monkeypatch)
    moved = project_dir.with_name("moved")
    project_dir.rename(moved)
    questions: list[str] = []

    def answer(*_args: object, **kwargs: Any) -> bool:
        """Keep them in a file, which fails, then bring the folder back and try again."""
        questions.append(kwargs["accept_text"])
        if kwargs["accept_text"] == "Discard Changes":
            moved.rename(project_dir)
            save_works()
            return False
        return True

    monkeypatch.setattr(MessageDialog, "confirm", answer)

    window.open_project(str(project_dir))

    assert questions == ["Keep in a File", "Discard Changes"]
    assert _saved_bouts(project_dir) == {"Walk": [(40, 50)]}


@pytest.mark.parametrize("changed", [True, False], ids=["changed", "unchanged"])
def test_a_format_1_retry_does_not_replace_another_programs_labels(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
) -> None:
    """A format 1 save writes the whole file, so it is retried only if the file is unchanged."""
    shutil.rmtree(project_dir / "jabs")
    project = Project(project_dir, enable_session_tracker=False, new_label_format=1)
    for behavior in ("Rear", "Walk"):
        project.settings_manager.save_behavior(behavior, {})
    window = open_window()
    central = window._central_widget
    central.controls.set_behavior("Walk")
    central.controls.set_identity_index(0)
    label_file = project_dir / "jabs/annotations/a.json"

    def label(start: int, end: int) -> None:
        """Label frames as the behavior, as the label button does."""
        central.controls.toggle_select_button()
        central._start_selection(True)
        central._selection_start, central._selection_end = start, end
        central._label_behavior()

    label(10, 20)
    store = window._project.annotation_store
    with monkeypatch.context() as patch:
        patch.setattr(store, "save_document", MagicMock(side_effect=OSError("offline")))
        label(40, 50)
    if changed:
        content = json.loads(label_file.read_text())
        label_file.write_text(json.dumps({**content, "labeler": "someone else"}))
    before = label_file.read_bytes()

    central.load_video(project_dir / "b.avi")

    MessageDialog.confirm.assert_not_called()
    kept = list((project_dir / "jabs").glob("label-conflicts/a-*.jsonl"))
    if changed:
        assert label_file.read_bytes() == before
        bouts = read_labels(kept[0]).bouts("Walk", 0)
        assert "another program" in MessageDialog.information.call_args.kwargs["message"]
    else:
        assert kept == []
        bouts = read_labels(label_file).bouts("Walk", 0)
    assert [(bout.start, bout.end) for bout in bouts] == [(10, 20), (40, 50)]


def test_closing_the_window_never_asks_to_open_the_project_again(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving the labels on the way out can find another program's changes."""
    window = open_window()
    _label_without_saving(window, monkeypatch)()
    _other_session(project_dir).save_behavior("Added", {})

    window.close()
    for _ in range(5):
        QApplication.processEvents()

    assert _saved_bouts(project_dir) == {"Walk": [(40, 50)]}
    MessageDialog.confirm.assert_not_called()


def test_a_migrated_project_keeps_its_behaviors_in_an_old_window(
    open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive dialog keeps the behavior and says to open the project again."""
    window = open_window()
    error = ProjectMigratedError("Open the project again to keep labeling.")
    monkeypatch.setattr(window._project, "check_not_migrated", MagicMock(side_effect=error))

    assert not window.menu_handlers._save_labels_to_archive()

    assert "again" in MessageDialog.error.call_args.kwargs["details"]


def test_opening_a_project_names_the_labels_that_do_not_fit_their_pose(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """They don't count toward enabling training, so the user has to know why."""
    document = LabelDocument("b.avi", _FRAMES, pose="points-blake2b:" + "0" * 64)
    document.set_label("Walk", 0, 10, 20, LabelValue.BEHAVIOR, Editor("alice"))
    LocalAnnotationStore(project_dir / "jabs/labels", label_format=2).save_labels(document)

    open_window()

    [call] = [c for c in MessageDialog.warning.call_args_list if "Labels Not Used" in c.args]
    assert "b.avi" in call.kwargs["details"]


@pytest.mark.parametrize("change", ["add", "edit"])
def test_an_annotation_change_that_cannot_be_saved_is_taken_back(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The next save has the annotations as they were, and as whoever's they were."""
    agent = Editor("bob", agent="claude-code/claude-opus-5-5")
    document = LabelDocument("a.avi", _FRAMES)
    document.upsert_annotation(TimelineAnnotation("n", 5, 8, "note", "#FF0000"), agent)
    LocalAnnotationStore(project_dir / "jabs/labels", label_format=2).save_labels(document)
    window = open_window()
    central = window._central_widget
    before = central._labels.document.annotations()
    updated = {"tag": "mine", "color": "#00FF00", "description": "", "identity_scoped": False}
    dialog = MagicMock()
    dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
    dialog.return_value.get_annotation.return_value = updated
    monkeypatch.setattr(central_widget_module, "AnnotationEditDialog", dialog)

    with monkeypatch.context() as patch:
        busy = LabelStoreBusy(Path("a.jsonl.lock"))
        patch.setattr(window._project.annotation_store, "save_labels", MagicMock(side_effect=busy))
        with pytest.raises(LabelStoreBusy):
            if change == "add":
                central._on_timeline_annotation_button_clicked()
            else:
                key = {"id": "n", "start": 5, "end": 8, "tag": "note", "identity": None}
                central.on_annotation_edited(key, updated)
    MessageDialog.error.assert_called_once()
    assert MessageDialog.error.call_args.kwargs["title"] == "Annotation Not Saved"

    central.controls.set_identity_index(0)
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()

    saved = read_labels(project_dir / "jabs/labels/a.jsonl").annotations()
    assert saved == before
    assert [a.editor for a in saved] == [agent]


@pytest.mark.parametrize("action", ["train", "export", "prune"])
def test_unsaved_labels_are_saved_before_the_label_files_are_read(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Training, exporting and pruning would not see a change that is only in the window."""
    window = open_window()
    central = window._central_widget
    _label_without_saving(window, monkeypatch)()
    seen: list[dict[str, list[tuple[int, int]]]] = []

    def read(*_args: object, **_kwargs: object) -> MagicMock:
        """Stand in for whatever reads the label files next."""
        seen.append(_saved_bouts(project_dir))
        return MagicMock(exec=lambda: 0)

    monkeypatch.setattr(menu_handlers_module, "ExportTrainingDataThread", read)
    monkeypatch.setattr(menu_handlers_module, "ProjectPruningDialog", read)
    monkeypatch.setattr(
        central, "_confirm_training_features", lambda _size: bool(read()) and False
    )
    monkeypatch.setattr(type(central), "classify_button_enabled", property(lambda _self: True))

    if action == "train":
        central._train_button_clicked()
    elif action == "export":
        window.menu_handlers.export_training_data()
    else:
        window.menu_handlers.show_project_pruning_dialog()

    assert seen == [{"Walk": [(40, 50)]}]


def test_a_timer_saves_labels_once_the_lock_is_free(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It doesn't wait for the lock, and doesn't tell the user again that it is held."""
    window = open_window()
    central = window._central_widget
    save_works = _label_without_saving(window, monkeypatch)
    failed = window._project.annotation_store.save_labels
    told = MessageDialog.error.call_count
    modified = MagicMock()
    central.labels_modified.connect(modified)

    central._poll_label_file()
    assert failed.call_args.kwargs["lock_timeout"] == 0
    assert central.video_with_unsaved_labels == "a.avi"
    modified.assert_not_called()

    save_works()
    central._poll_label_file()
    assert central.video_with_unsaved_labels is None
    assert _saved_bouts(project_dir) == {"Walk": [(40, 50)]}
    modified.assert_called_once()
    assert MessageDialog.error.call_count == told


def test_an_edit_in_bale_keeps_labels_the_window_could_not_save(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """BALE saves the open video without them, and then tells the window."""
    window = open_window()
    central = window._central_widget
    _label_without_saving(window, monkeypatch)()
    project = window._project
    pose = project.load_pose_est(project_dir / "a.avi")
    from_bale = VideoLabels("a.avi", _FRAMES, editor=project.editor)
    from_bale.get_track_labels("0", "Walk").label_behavior(10, 20)
    project.save_annotations(from_bale, pose)

    central.sync_external_video_labels("a.avi", from_bale)

    both = {"Walk": [(10, 20), (40, 50)]}
    assert _saved_bouts(project_dir) == both
    blocks = central._labels.get_track_labels("0", "Walk").get_blocks()
    assert [(block["start"], block["end"]) for block in blocks] == both["Walk"]


@pytest.mark.parametrize("action", ["train", "export", "prune"])
def test_nothing_reads_the_label_files_while_labels_cannot_be_saved(
    open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """Pruning would list a video as unlabeled whose labels are on the screen."""
    window = open_window()
    central = window._central_widget
    _label_without_saving(window, monkeypatch)
    told = MessageDialog.error.call_count
    read = MagicMock()
    monkeypatch.setattr(menu_handlers_module, "ExportTrainingDataThread", read)
    monkeypatch.setattr(menu_handlers_module, "ProjectPruningDialog", read)
    monkeypatch.setattr(central, "_confirm_training_features", read)
    monkeypatch.setattr(type(central), "classify_button_enabled", property(lambda _self: True))

    {
        "train": central._train_button_clicked,
        "export": window.menu_handlers.export_training_data,
        "prune": window.menu_handlers.show_project_pruning_dialog,
    }[action]()

    read.assert_not_called()
    assert MessageDialog.error.call_count == told + 1
    assert central.video_with_unsaved_labels == "a.avi"
    monkeypatch.setattr(MessageDialog, "confirm", MagicMock(return_value=True))


def test_the_timer_does_not_retry_a_save_that_cannot_work(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each try would write the labels to jabs/label-conflicts again."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    moved = LabelDocument("a.avi", _FRAMES, pose="points-blake2b:" + "0" * 64)
    moved.set_label("Walk", 0, 1, 5, LabelValue.BEHAVIOR, Editor("bob"))
    LocalAnnotationStore(project_dir / "jabs/labels", label_format=2).save_labels(moved)
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()
    conflicts = project_dir / "jabs/label-conflicts"
    [kept] = conflicts.iterdir()
    save = MagicMock(side_effect=window._project.save_annotations)
    monkeypatch.setattr(window._project, "save_annotations", save)

    central._poll_label_file()

    save.assert_not_called()
    central._label_button_common()
    assert list(conflicts.iterdir()) == [kept], "the same labels are written once"
    monkeypatch.setattr(MessageDialog, "confirm", MagicMock(return_value=True))


def test_labels_the_timer_saves_during_the_question_are_not_set_aside(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timer goes on while the dialog is open, and the user must not be told otherwise."""
    window = open_window()
    central = window._central_widget
    save_works = _label_without_saving(window, monkeypatch)

    def answer(*_args: object, **_kwargs: object) -> bool:
        save_works()
        central._poll_label_file()
        return True

    monkeypatch.setattr(MessageDialog, "confirm", answer)

    central.load_video(project_dir / "b.avi")

    assert _saved_bouts(project_dir) == {"Walk": [(40, 50)]}
    assert not (project_dir / "jabs/label-conflicts").exists()
    MessageDialog.information.assert_not_called()


def test_the_timer_shows_what_it_saved(
    open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Accepting or removing AI proposals isn't shown when its first save fails."""
    window = open_window()
    central = window._central_widget
    _label_without_saving(window, monkeypatch)()
    shown = MagicMock(side_effect=central._show_changed_labels)
    monkeypatch.setattr(central, "_show_changed_labels", shown)

    central._poll_label_file()

    shown.assert_called_once_with()


def test_including_ai_labels_marks_open_reports_as_out_of_date(
    open_window: Callable[[], MainWindow],
) -> None:
    """BALE's and the Bout Visualizer's scores come from models that use the filter."""
    window = open_window()
    modified = MagicMock()
    window._central_widget.labels_modified.connect(modified)

    window._labels_menu._toggle_ai_labels(True)

    modified.assert_called_once()


def test_a_closed_window_stops_checking_the_label_file(
    open_window: Callable[[], MainWindow],
) -> None:
    """Qt deletes a closed window later, and until then its timer could show a dialog."""
    window = open_window()
    timer = window._central_widget._label_poll_timer
    assert timer.isActive()

    window.close()

    assert not timer.isActive()


def test_the_player_shows_annotations_a_save_merged_in(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The merge replaces the open annotations, which the video overlay draws too."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    shown = MagicMock()
    monkeypatch.setattr(central._player_widget, "set_timeline_annotations", shown)
    document = LabelDocument("a.avi", _FRAMES)
    document.upsert_annotation(TimelineAnnotation("n", 5, 8, "note", "#FF0000"), Editor("bob"))
    LocalAnnotationStore(project_dir / "jabs/labels", label_format=2).save_labels(document)

    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start, central._selection_end = 40, 50
    central._label_behavior()

    shown.assert_called_with(central._labels.timeline_annotations)
    [annotation] = central._labels.timeline_annotations.iter_annotations()
    assert annotation.id == "n"


def test_the_user_is_told_that_a_damaged_label_file_stops_saves(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """A git merge can leave conflict markers in the file of the open video."""
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)
    label_file = project_dir / "jabs/labels/a.jsonl"

    def label(start: int, end: int) -> None:
        central.controls.toggle_select_button()
        central._start_selection(True)
        central._selection_start, central._selection_end = start, end
        central._label_behavior()

    label(10, 20)
    good = label_file.read_bytes()
    label_file.write_bytes(b"<<<<<<< ours\n" + good)
    label(40, 50)

    MessageDialog.error.assert_called_once()
    assert MessageDialog.error.call_args.kwargs["title"] == "Labels Not Saved"
    assert "a.jsonl" in MessageDialog.error.call_args.kwargs["details"]
    assert central.video_with_unsaved_labels == "a.avi"

    label_file.write_bytes(good)
    label(60, 70)
    assert _saved_bouts(project_dir) == {"Walk": [(10, 20), (40, 50), (60, 70)]}


def test_a_damaged_label_file_stops_archiving_with_a_reason(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The archive is made from the label files, so the open video's have to be saved first."""
    window = open_window()
    MessageDialog.confirm.return_value = True  # closing the window keeps the labels in a file
    _label_without_saving(window, monkeypatch)()
    label_file = project_dir / "jabs/labels/a.jsonl"
    label_file.write_bytes(b"<<<<<<< ours\n")
    MessageDialog.error.reset_mock()

    assert not window.menu_handlers._save_labels_to_archive()

    assert "a.jsonl" in MessageDialog.error.call_args.kwargs["details"]


def test_a_change_to_all_labels_is_shown_when_it_cannot_be_saved(
    open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user is told that the change is kept in the window, so the window shows it."""
    window = open_window()
    MessageDialog.confirm.return_value = True  # closing the window keeps the labels in a file
    central = window._central_widget
    failed = MagicMock(side_effect=LabelStoreBusy(Path("a.jsonl.lock")))
    monkeypatch.setattr(central._project, "save_annotations", failed)
    shown = MagicMock()
    monkeypatch.setattr(central._player_widget, "set_timeline_annotations", shown)
    modified = MagicMock()
    central.labels_modified.connect(modified)

    def annotate(document: LabelDocument) -> EditResult:
        document.upsert_annotation(TimelineAnnotation("n", 5, 8, "x", "#FF0000"), Editor("bob"))
        return EditResult()

    assert central.change_open_labels(annotate) is None

    shown.assert_called_once_with(central._labels.timeline_annotations)
    assert [a.id for a in central._labels.timeline_annotations.iter_annotations()] == ["n"]
    modified.assert_not_called()


@pytest.mark.parametrize("in_place", [True, False])
def test_a_migration_that_fails_late_is_finished_by_opening_the_project(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    in_place: bool,
) -> None:
    """Once the new labels are in place, this window could not save labels any more."""
    window = open_window()
    labels_dir = window._project.project_paths.labels_dir
    if not in_place:
        shutil.rmtree(labels_dir)
    failed = MagicMock(side_effect=PermissionError("in use"))
    monkeypatch.setattr(labels_menu_module, "migrate_project", failed)
    monkeypatch.setattr(labels_menu_module, "create_progress_dialog", MagicMock())
    reopen = MagicMock()
    monkeypatch.setattr(window, "open_project", reopen)

    window._labels_menu.migrate_and_reopen()

    if in_place:
        reopen.assert_called_once_with(str(project_dir))
        assert "Migration Not Finished" in MessageDialog.warning.call_args.args
    else:
        reopen.assert_not_called()
        assert MessageDialog.error.call_args.kwargs["message"] == "Not migrated."


def _save_for_another_pose(project_dir: Path, video: str) -> LabelDocument:
    """Save labels that name a pose file other than the one in the project."""
    document = LabelDocument(video, _FRAMES, pose="points-blake2b:" + "0" * 64)
    document.set_label("Walk", 0, 10, 20, LabelValue.BEHAVIOR, Editor("alice"))
    store = LocalAnnotationStore(project_dir / "jabs/labels", label_format=2)
    store.save_labels(document, unconditional=True)
    return document


@pytest.mark.parametrize("through", ["bout", "search"])
def test_jumping_to_a_video_whose_labels_cannot_be_used_says_why(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    through: str,
) -> None:
    """BALE, the Bout Visualizer and a search can all name such a video."""
    _save_for_another_pose(project_dir, "b.avi")
    central = open_window()._central_widget

    if through == "bout":
        assert not central.seek_to_bout("b.avi", 0, 10)
    else:
        hit = SearchHit(file="b.avi", identity="0", behavior="Walk", start_frame=10, end_frame=20)
        bar = type(central._search_bar_widget)
        monkeypatch.setattr(bar, "current_search_hit", property(lambda _self: hit))
        central._on_search_hit_changed()

    assert MessageDialog.error.call_args.kwargs["title"] == "Unable to Use Labels"
    assert "b.avi" in MessageDialog.error.call_args.kwargs["message"]


@pytest.mark.parametrize("given", [True, False])
def test_labels_for_a_replaced_pose_are_not_shown_on_the_old_one(
    project_dir: Path, open_window: Callable[[], MainWindow], given: bool
) -> None:
    """BALE can save labels of the open video after update-pose replaced its pose."""
    _write_labels(project_dir, "Walk", 40, 50)
    central = open_window()._central_widget
    document = _save_for_another_pose(project_dir, "a.avi")
    shown = central._labels
    synced = MagicMock()
    central.external_labels_synced.connect(synced)

    for _edit in range(2):
        central.sync_external_video_labels(
            "a.avi", VideoLabels.from_document(document) if given else None
        )

    assert central._labels is shown
    warnings = [c for c in MessageDialog.warning.call_args_list if "Labels Changed" in c.args]
    assert len(warnings) == 1
    # the Bout Visualizer and the label counts still follow what is saved
    assert synced.call_count == 2


def test_archiving_that_another_program_stops_says_how_to_finish(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The behavior stays in the project, since some videos still have its labels."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    busy = MagicMock(side_effect=LabelStoreBusy(Path("a.jsonl.lock")))
    monkeypatch.setattr(window._project.annotation_store, "save_labels", busy)
    started = time.monotonic()

    window.menu_handlers.archive_behavior_callback("Walk")

    assert time.monotonic() - started < 10
    assert "again to finish" in MessageDialog.error.call_args.kwargs["message"]
    assert "Walk" in window._central_widget.behaviors


def test_opening_a_project_names_behaviors_label_files_cannot_hold(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Their labels are kept, but can't be shown until the behavior is renamed."""
    Project(project_dir, enable_session_tracker=False).settings_manager.save_behavior("a\tb", {})

    open_window()

    [call] = [
        c for c in MessageDialog.warning.call_args_list if "Behavior Names Not Supported" in c.args
    ]
    assert "'a\\tb'" in call.kwargs["details"]


def test_a_second_pose_replacement_is_reported_again(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Once labels that fit the open pose are shown, the window follows the file again."""
    _write_labels(project_dir, "Walk", 40, 50)
    central = open_window()._central_widget
    label_file = project_dir / "jabs/labels/a.jsonl"
    fitting = label_file.read_bytes()

    for warnings in (1, 2):
        _save_for_another_pose(project_dir, "a.avi")
        central.sync_external_video_labels("a.avi")
        shown = [c for c in MessageDialog.warning.call_args_list if "Labels Changed" in c.args]
        assert len(shown) == warnings

        label_file.write_bytes(fitting)
        central.sync_external_video_labels("a.avi")
        assert [bout.start for bout in central._labels.document.bouts("Walk", 0)] == [40]


def test_training_says_which_label_file_is_damaged(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other videos' labels can enable Train, and it must not just do nothing."""
    _write_labels(project_dir, "Walk", 40, 50)
    central = open_window()._central_widget
    (project_dir / "jabs/labels/b.jsonl").write_bytes(b"<<<<<<< ours\n")
    thread = MagicMock()
    monkeypatch.setattr(central_widget_module, "TrainingThread", thread)

    central._train_button_clicked()

    assert MessageDialog.error.call_args.kwargs["title"] == "Unable to Train"
    assert "b.jsonl" in MessageDialog.error.call_args.kwargs["details"]
    thread.assert_not_called()


def test_the_summary_counts_none_labels_of_an_animal_without_other_labels(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a multi-class project the None class is a label of its own."""
    settings = {"settings": {"classifier_mode": ClassifierMode.MULTICLASS}}
    Project(project_dir, enable_session_tracker=False).settings_manager.save_project_file(settings)
    _write_labels(project_dir, "None", 40, 50)
    central = open_window()._central_widget
    shown = MagicMock()
    monkeypatch.setattr(central._controls, "set_frame_counts", shown)
    central.controls.set_identity_index(0)

    central._update_label_counts()

    # frames of the behavior and of None: this animal's, then the project's
    assert shown.call_args.args[:4] == (0, 11, 0, 11)


def test_other_windows_are_told_about_labels_another_program_saved(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """BALE and the Bout Visualizer show the open video's labels too."""
    central = open_window()._central_widget
    modified, loaded, synced = MagicMock(), MagicMock(), MagicMock()
    central.labels_modified.connect(modified)
    central.outside_labels_loaded.connect(loaded)
    central.external_labels_synced.connect(synced)

    _write_labels(project_dir, "Walk", 40, 50)
    central._poll_label_file()
    central._poll_label_file()

    assert central._labels.document.behaviors() == ["Walk"]
    loaded.assert_called_once_with("a.avi")
    synced.assert_called_once_with("a.avi")
    # which BALE takes for the user's own edits
    modified.assert_not_called()


@pytest.mark.parametrize("loads", [True, False])
def test_the_loading_dialog_is_gone_before_messages_are_shown(
    project_dir: Path, open_window: Callable[[], MainWindow], loads: bool
) -> None:
    """It is always on top, ignores being closed, and is only deleted later."""
    _save_for_another_pose(project_dir, "b.avi")
    window = open_window()
    loading = create_progress_dialog(window, "Loading Project...", 0)
    loading.show()
    window._progress_dialog = loading
    visible: list[bool] = []
    message = MessageDialog.warning if loads else MessageDialog.error
    message.side_effect = lambda *_args, **_kwargs: visible.append(loading.isVisible())

    if loads:
        window._project_loader_thread = SimpleNamespace(project=window._project)
        window._project_loaded_callback()
    else:
        window._project_loader_thread = MagicMock()
        window._project_load_error_callback(OSError("drive gone"))

    assert visible and not any(visible)
