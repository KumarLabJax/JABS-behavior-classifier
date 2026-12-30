"""Tests for the main window following project settings another program changes.

They drive a real MainWindow with a real project: what goes wrong here is one part of the
window still showing the old settings, which stand-ins for its parts would hide.
"""

from __future__ import annotations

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
from jabs.classifier import Classifier, MultiClassClassifier
from jabs.core.enums import ClassifierMode, ClassifierType
from jabs.io.pose_estimation.pose import Pose
from jabs.project import Project, TrackLabels, VideoLabels
from jabs.project.project_paths import ProjectPaths
from jabs.project.settings_manager import SettingsManager

try:
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication, QDialog, QInputDialog

    from jabs.ui.dialogs import MessageDialog
    from jabs.ui.main_control_widget.main_control_widget import MainControlWidget
    from jabs.ui.main_window.main_window import MainWindow
    from jabs.ui.main_window.video_list_widget import _EXCLUDED_ROLE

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


def _save_and_refresh(window: MainWindow) -> None:
    """Save from the window's session, and let it show what the save picked up."""
    window._project.settings_manager.save_project_file()
    for _ in range(5):
        QApplication.processEvents()


def _other_session(project_dir: Path) -> SettingsManager:
    """Return another program's view of the project's settings."""
    return SettingsManager(ProjectPaths(project_dir))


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


def test_window_shows_a_renamed_behavior_with_its_labels(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """After a rename the labels are read again, so labeling doesn't bring the old name back."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    central = window._central_widget
    controls = central.controls
    controls.set_identity_index(0)
    central._controls.toggle_select_button()
    central._start_selection(True)
    Project(project_dir, enable_session_tracker=False).rename_behavior("Walk", "Run")

    _save_and_refresh(window)

    assert controls.behaviors == ["Rear", "Run"]
    assert controls.current_behavior == "Run"
    # the selection was made for the previous behavior
    assert not controls.select_button_is_checked
    track = central._labels.get_track_labels("0", "Run")
    assert [(b["start"], b["end"]) for b in track.get_blocks()] == [(10, 20)]

    controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start = 40
    central._selection_end = 50
    central._label_behavior()

    assert _saved_bouts(project_dir) == {"Run": [(10, 20), (40, 50)]}


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_window_keeps_the_active_animal_and_behavior(
    project_dir: Path, open_window: Callable[[], MainWindow], mode: ClassifierMode
) -> None:
    """The timeline, the player and the controls stay on the animal the user picked."""
    window = open_window()
    central = window._central_widget
    last = central._pose_est.num_identities - 1
    assert last > 0
    central.controls.set_identity_index(last)
    other = _other_session(project_dir)
    other.save_behavior("Added", {})
    other.save_project_file(
        {
            "settings": {**other.project_settings["settings"], "classifier_mode": mode.value},
            "window_sizes": [5, 9],
            "selected_behavior": "Added",
        }
    )

    _save_and_refresh(window)

    assert central.controls.behaviors == ["Added", "Rear", "Walk"]
    assert central.controls.current_behavior == "Walk"
    assert central.controls.classifier_mode == mode
    assert central.controls._window_size.findData(9) != -1
    assert central._jabs_timeline._classifier_mode == mode
    assert central.controls.current_identity_index == last
    assert central._jabs_timeline.active_identity_index == last


def test_window_keeps_the_classifier_type_chosen_for_the_next_training(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The saved classifier's type doesn't replace the one the user picked."""
    window = open_window()
    controls = window._central_widget.controls
    saved = Classifier(ClassifierType.RANDOM_FOREST)
    saved.behavior_name = "Walk"
    saved.set_dict_settings(window._project.settings_manager.get_behavior("Walk"))
    values = np.repeat([0.0, 1.0], 20)
    saved.train(
        {"training_data": pd.DataFrame({"a": values}), "training_labels": values.astype(np.int8)}
    )
    window._project.save_classifier(saved, "Walk")
    controls.set_classifier_selection(ClassifierType.HIST_GRADIENT_BOOSTING)
    _other_session(project_dir).save_behavior("Added", {})

    _save_and_refresh(window)

    assert controls.behaviors == ["Added", "Rear", "Walk"]
    assert controls.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
    assert (
        window._central_widget._classifier.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
    )


def test_archiving_the_last_behavior_shows_one_another_program_added(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user isn't asked for a first behavior when the project has one."""
    window = open_window()
    ask = MagicMock(side_effect=AssertionError("asked for a first behavior"))
    monkeypatch.setattr(MainControlWidget, "_get_first_label", ask)
    window.menu_handlers.archive_behavior_callback("Rear")
    _other_session(project_dir).save_behavior("Run", {})

    window.menu_handlers.archive_behavior_callback("Walk")
    for _ in range(5):
        QApplication.processEvents()

    assert window._central_widget.controls.behaviors == ["Run"]
    assert window._central_widget.controls.current_behavior == "Run"
    assert window._project.settings_manager.behavior_names == ["Run"]


def test_window_waits_for_an_open_dialog_before_showing_changes(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """A dialog opened part way through an update of the controls isn't updated under."""
    window = open_window()
    controls = window._central_widget.controls
    dialog = QDialog(window)
    dialog.setModal(True)
    dialog.open()
    _other_session(project_dir).save_behavior("Added", {})

    _save_and_refresh(window)
    assert controls.behaviors == ["Rear", "Walk"]

    dialog.close()
    _wait_for(lambda: controls.behaviors == ["Added", "Rear", "Walk"])


def test_window_shows_changes_a_worker_thread_picks_up(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The window is updated in its own thread, and only when something changed."""
    window = open_window()
    _other_session(project_dir).set_video_excluded("b.avi", True)
    refresh = MagicMock(side_effect=lambda: threads.append(threading.current_thread()))
    threads: list[threading.Thread] = []
    window._central_widget.set_train_button_enabled_state = refresh

    worker = threading.Thread(target=window._project.settings_manager.save_project_file)
    worker.start()
    worker.join()
    _wait_for(lambda: bool(threads))

    assert threads == [threading.main_thread()]
    items = [window.video_list._file_list.item(i) for i in range(2)]
    assert [item.data(_EXCLUDED_ROLE) for item in items] == [False, True]
    _save_and_refresh(window)
    assert len(threads) == 1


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


@pytest.mark.parametrize("change", ["menu", "checkbox", "new-behavior"])
def test_changing_the_project_does_not_bring_back_a_renamed_behavior(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The first change after a rename elsewhere leaves only the new name."""
    window = open_window()
    controls = window._central_widget.controls
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("Added", True))
    _other_session(project_dir).rename_behavior("Walk", "Zed")

    if change == "menu":
        window.menu_handlers.set_social_features_enabled(False)
    elif change == "checkbox":
        controls.use_balance_labels = not controls.use_balance_labels
    else:
        controls._new_label()
    expected = ["Rear", "Zed"] if change != "new-behavior" else ["Added", "Rear", "Zed"]
    _wait_for(lambda: controls.behaviors == expected)

    assert sorted(_other_session(project_dir).behavior_names) == expected
    assert controls.current_behavior == ("Added" if change == "new-behavior" else "Zed")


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


@pytest.mark.parametrize("change", ["behavior-added", "mode-changed-here"])
def test_the_timeline_keeps_search_hits_and_the_current_frame(
    project_dir: Path, open_window: Callable[[], MainWindow], change: str
) -> None:
    """Laying the timeline out again doesn't clear what it shows about the open video."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    central = window._central_widget
    central._search_bar_widget.update_search(
        LabelBehaviorSearchQuery(behavior_label="Walk", positive=True)
    )
    central._player_widget.seek_to_frame(57)
    _wait_for(lambda: central._curr_frame_index == 57)
    track = central._jabs_timeline._label_overview_widgets[0]
    assert len(track._timeline_widget._search_results) == 1

    if change == "behavior-added":
        _other_session(project_dir).save_behavior("Added", {})
        _save_and_refresh(window)
    else:
        settings = window._project.settings_manager
        settings.save_project_file(
            {
                "settings": {
                    **settings.project_settings["settings"],
                    "classifier_mode": "multiclass",
                }
            }
        )
        window.on_project_settings_changed()

    timeline = central._jabs_timeline
    assert timeline._label_overview_widgets[0] is not track
    tracks = [*timeline._label_overview_widgets, *timeline._prediction_overview_widgets[0]]
    assert {track._timeline_widget._current_frame for track in tracks} == {57}
    assert [
        len(track._timeline_widget._search_results) for track in timeline._label_overview_widgets
    ] == [1, *[0] * (central._pose_est.num_identities - 1)]


@pytest.mark.parametrize("change", ["settings-dialog", "archive"])
def test_a_behavior_that_is_gone_is_not_shown_before_the_window_refreshes(
    project_dir: Path, open_window: Callable[[], MainWindow], change: str
) -> None:
    """A change that finds a behavior gone doesn't fail while the old list is still shown."""
    _other_session(project_dir).save_behavior("Zed", {})
    window = open_window()
    controls = window._central_widget.controls
    if change == "settings-dialog":
        _other_session(project_dir).rename_behavior("Walk", "Stroll")
        # as the Project Settings dialog does
        window._project.settings_manager.save_project_file()
        window.on_project_settings_changed()
        expected = ["Rear", "Stroll", "Zed"]
    else:
        # archiving Walk selects the next behavior in the list, which is Zed
        _other_session(project_dir).remove_behavior("Zed")
        window.menu_handlers.archive_behavior_callback("Walk")
        expected = ["Rear"]

    # at once, not only after the queued refresh
    assert controls.behaviors == expected
    assert controls.current_behavior in expected
    assert sorted(window._project.settings_manager.behavior_names) == expected
    for _ in range(5):
        QApplication.processEvents()
    assert controls.behaviors == expected
    # the open_window fixture checks that no slot raised an error


def test_window_uses_the_classifier_saved_for_a_new_mode(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """After another program changes the mode, its saved classifier is ready to use."""
    window = open_window()
    central = window._central_widget
    saved = MultiClassClassifier(["Rear", "Walk"], ClassifierType.RANDOM_FOREST)
    saved.set_project_settings(window._project)
    values = np.repeat([0, 1], 20)
    label = TrackLabels.Label
    saved.train(
        {
            "per_frame": pd.DataFrame({"a": values.astype(float)}),
            "window": pd.DataFrame({"b": np.zeros(len(values))}),
            "labels_by_behavior": {
                name: np.where(values == i, label.BEHAVIOR.value, label.NONE.value)
                for i, name in enumerate(["Rear", "Walk"])
            },
        }
    )
    other = Project(project_dir, enable_session_tracker=False)
    settings = other.settings_manager
    settings.save_project_file(
        {"settings": {**settings.project_settings["settings"], "classifier_mode": "multiclass"}}
    )
    other.save_classifier(saved)
    central.controls.set_classifier_selection(ClassifierType.HIST_GRADIENT_BOOSTING)

    _save_and_refresh(window)

    assert central.controls.classifier_mode == ClassifierMode.MULTICLASS
    assert central.controls.classifier_type == ClassifierType.RANDOM_FOREST
    assert central.controls.classify_button_enabled


def test_selecting_a_behavior_does_not_undo_another_programs_change(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """Showing a behavior's settings doesn't save them."""
    other = _other_session(project_dir)
    other.save_behavior("Walk", {"balance_labels": False, "symmetric_behavior": True})
    other.save_behavior("Rear", {"balance_labels": True, "symmetric_behavior": False})
    window = open_window()
    controls = window._central_widget.controls
    assert controls.current_behavior == "Walk"
    _other_session(project_dir).save_behavior("Rear", {"symmetric_behavior": True})

    controls.set_behavior("Rear")
    _wait_for(lambda: controls.use_symmetric and controls.use_balance_labels)

    stored = _other_session(project_dir).get_behavior("Rear")
    assert (stored["balance_labels"], stored["symmetric_behavior"]) == (True, True)


def test_window_searches_again_after_another_program_changes_the_mode(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """What a label search matches depends on the mode, so its old hits can be wrong."""
    window = open_window()
    search_bar = window._central_widget._search_bar_widget
    search_bar.update_search(LabelBehaviorSearchQuery(behavior_label="Walk", positive=True))
    assert search_bar._search_mode == ClassifierMode.BINARY
    other = _other_session(project_dir)
    other.save_project_file(
        {"settings": {**other.project_settings["settings"], "classifier_mode": "multiclass"}}
    )

    _save_and_refresh(window)

    assert search_bar._search_mode == ClassifierMode.MULTICLASS


@pytest.mark.parametrize("change", ["archive", "new-behavior", "select", "window-size"])
def test_changing_the_window_while_the_mode_changes_elsewhere(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The save that finds the new mode doesn't mix it with the old timeline."""
    window = open_window()
    central = window._central_widget
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args: ("Added", True))
    monkeypatch.setattr(QInputDialog, "getInt", lambda *_args, **_kwargs: (20, True))
    _change_mode(project_dir, ClassifierMode.MULTICLASS)

    if change == "archive":
        window.menu_handlers.archive_behavior_callback("Walk")
    elif change == "new-behavior":
        central.controls._new_label()
    elif change == "select":
        central.controls.set_behavior("Rear")
    else:
        central.controls._new_window_size()
    _wait_for(lambda: central.controls.classifier_mode == ClassifierMode.MULTICLASS)

    expected = {"archive": ["Rear"], "new-behavior": ["Added", "Rear", "Walk"]}
    assert central.controls.behaviors == expected.get(change, ["Rear", "Walk"])
    assert central._jabs_timeline._classifier_mode == ClassifierMode.MULTICLASS
    # the open_window fixture checks that no slot raised an error


def test_window_uses_a_classifier_another_program_trained(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """A newly trained classifier is ready, unless the user is choosing another type."""
    _train(
        Project(project_dir, enable_session_tracker=False), "Walk", ClassifierType.RANDOM_FOREST
    )
    window = open_window()
    controls = window._central_widget.controls
    assert controls.classifier_type == ClassifierType.RANDOM_FOREST
    assert controls.classify_button_enabled
    other = Project(project_dir, enable_session_tracker=False)
    other.settings_manager.save_behavior("Walk", {"balance_labels": True})
    _train(other, "Walk", ClassifierType.HIST_GRADIENT_BOOSTING)

    _save_and_refresh(window)

    assert controls.use_balance_labels
    assert controls.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
    assert controls.classify_button_enabled


@pytest.mark.parametrize("change", ["settings-dialog", "archive"])
def test_window_sizes_another_program_added_are_kept(
    project_dir: Path, open_window: Callable[[], MainWindow], change: str
) -> None:
    """Showing a behavior with a size the drop-down lacks doesn't save the old list."""
    window = open_window()
    controls = window._central_widget.controls
    shown = "Walk" if change == "settings-dialog" else "Rear"
    other = _other_session(project_dir)
    other.save_project_file({"window_sizes": [5, 60, 90]})
    other.save_behavior(shown, {"window_size": 60})

    if change == "settings-dialog":
        window._project.settings_manager.save_project_file()
        window.on_project_settings_changed()
    else:
        window.menu_handlers.archive_behavior_callback("Walk")
    _wait_for(lambda: _window_sizes(controls) == [5, 60, 90])

    assert controls._window_size.currentData() == 60
    assert _other_session(project_dir).project_settings["window_sizes"] == [5, 60, 90]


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


@pytest.mark.parametrize("change", ["settings-dialog", "outside"])
def test_a_video_without_animals_does_not_stop_a_mode_change(
    project_dir: Path,
    open_window: Callable[[], MainWindow],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """The window shows the new mode when the open video's pose has no identities."""
    monkeypatch.setattr(Pose, "num_identities", property(lambda _self: 0))
    monkeypatch.setattr(Pose, "identities", property(lambda _self: []))
    window = open_window()
    central = window._central_widget
    assert central.controls.current_identity_index == -1

    if change == "settings-dialog":
        settings = window._project.settings_manager
        settings.save_project_file(
            {
                "settings": {
                    **settings.project_settings["settings"],
                    "classifier_mode": "multiclass",
                }
            }
        )
        window.on_project_settings_changed()
    else:
        _change_mode(project_dir, ClassifierMode.MULTICLASS)
        _save_and_refresh(window)

    assert central.controls.classifier_mode == ClassifierMode.MULTICLASS
    assert central._jabs_timeline._classifier_mode == ClassifierMode.MULTICLASS
    assert central._jabs_timeline.active_identity_index is None


def test_a_first_behavior_can_have_the_name_of_the_one_just_archived(
    project_dir: Path, open_window: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new behavior isn't taken for the archived one, and doesn't get its labels."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    controls = window._central_widget.controls
    window.menu_handlers.archive_behavior_callback("Rear")
    _other_session(project_dir).save_project_file({"window_sizes": [5, 9]})
    answers = iter(["Walk", "Second"])
    monkeypatch.setattr(QInputDialog, "exec", lambda _self: 1)
    monkeypatch.setattr(QInputDialog, "textValue", lambda _self: next(answers))

    window.menu_handlers.archive_behavior_callback("Walk")

    assert controls.behaviors == ["Walk"]
    assert _other_session(project_dir).behavior_names == ["Walk"]
    assert not window._central_widget._labels.get_track_labels("0", "Walk").get_blocks()


def test_labeling_after_archiving_does_not_bring_the_archived_labels_back(
    project_dir: Path, open_window: Callable[[], MainWindow]
) -> None:
    """The open video's labels are read again once a behavior is archived."""
    _write_labels(project_dir, "Walk", 10, 20)
    window = open_window()
    central = window._central_widget
    central.controls.set_identity_index(0)

    window.menu_handlers.archive_behavior_callback("Walk")
    central.controls.toggle_select_button()
    central._start_selection(True)
    central._selection_start = 40
    central._selection_end = 50
    central._label_behavior()

    assert _saved_bouts(project_dir) == {"Rear": [(40, 50)]}
