"""Tests for MainWindow shutdown and feature cache scan handling.

The methods under test are called unbound with lightweight stand-ins for ``self``,
so a full MainWindow (and its child widgets) never has to be constructed.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

try:
    from PySide6.QtCore import Qt

    import jabs.ui.main_window.main_window as main_window_module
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


def _scan_complete_stub(project, scan_thread, sender=None) -> SimpleNamespace:
    """Build a stub self for _feature_cache_scan_complete.

    Args:
        project: The project the window currently has open.
        scan_thread: The scan thread the window is tracking.
        sender: The thread whose signal is being delivered; defaults to
            ``scan_thread`` (the current scan).
    """
    return SimpleNamespace(
        _project=project,
        _feature_cache_scan_thread=scan_thread,
        sender=lambda: scan_thread if sender is None else sender,
    )


def _quit_stub(monkeypatch, close_accepted: bool) -> tuple[SimpleNamespace, MagicMock]:
    """Return a stub self whose close() reports the given result, and a call recorder."""
    calls = MagicMock()
    calls.close.return_value = close_accepted
    stub = SimpleNamespace(close=calls.close)
    monkeypatch.setattr(
        main_window_module,
        "QtWidgets",
        SimpleNamespace(QApplication=SimpleNamespace(quit=calls.quit)),
    )
    return stub, calls


def test_quit_application_closes_window_before_quitting(monkeypatch):
    """Quit closes the window first so closeEvent's cleanup runs, then quits.

    Closing delivers the close event synchronously; the explicit quit is what
    ends the application even when another top-level window is still open.
    """
    stub, calls = _quit_stub(monkeypatch, close_accepted=True)

    MainWindow.quit_application(stub)

    assert calls.mock_calls == [call.close(), call.quit()]


def test_quit_application_does_not_quit_when_the_close_is_declined(monkeypatch):
    """A declined close means the app is not quitting, so the event loop stays up.

    Quitting anyway would leave the loop without the cleanup closeEvent performs,
    which is the failure this method exists to prevent.
    """
    stub, calls = _quit_stub(monkeypatch, close_accepted=False)

    MainWindow.quit_application(stub)

    assert calls.mock_calls == [call.close()]
    calls.quit.assert_not_called()


def test_feature_cache_scan_results_stored_on_project():
    """Scan results are handed to the project that was scanned."""
    project = MagicMock()
    stub = _scan_complete_stub(project, MagicMock())
    statuses = {"a.avi": MagicMock()}

    MainWindow._feature_cache_scan_complete(stub, project, statuses)

    project.set_feature_cache_status.assert_called_once_with(statuses)


def test_feature_cache_scan_results_discarded_for_closed_project():
    """Results arriving after another project was opened are dropped."""
    scanned_project = MagicMock()
    current_project = MagicMock()
    stub = _scan_complete_stub(current_project, MagicMock())

    MainWindow._feature_cache_scan_complete(stub, scanned_project, {"a.avi": MagicMock()})

    scanned_project.set_feature_cache_status.assert_not_called()
    current_project.set_feature_cache_status.assert_not_called()


def test_feature_cache_scan_results_discarded_when_superseded():
    """An older scan finishing after a newer one started must not write back.

    Its results describe the cache before the newer scan's starting point (for
    example before a training run computed features).
    """
    project = MagicMock()
    current_scan = MagicMock()
    older_scan = MagicMock()
    stub = _scan_complete_stub(project, current_scan, sender=older_scan)

    MainWindow._feature_cache_scan_complete(stub, project, {"a.avi": MagicMock()})

    project.set_feature_cache_status.assert_not_called()


def _refresh_stub(scan_thread=None, pending=False, has_project=True) -> SimpleNamespace:
    """Build a stub self for the scan start/finish bookkeeping.

    Args:
        scan_thread: The scan thread the window is tracking, if any.
        pending: Whether a rescan is already queued.
        has_project: Whether a project is open.
    """
    return SimpleNamespace(
        _project=MagicMock() if has_project else None,
        _feature_cache_scan_thread=scan_thread,
        _feature_cache_scan_pending=pending,
        _start_feature_cache_scan=MagicMock(),
    )


def test_feature_cache_scan_thread_released_when_finished():
    """A finished scan thread is dropped and scheduled for deletion."""
    thread = MagicMock()
    stub = _refresh_stub(scan_thread=thread)

    MainWindow._feature_cache_scan_finished(stub, thread)

    assert stub._feature_cache_scan_thread is None
    thread.deleteLater.assert_called_once()


def test_finished_scan_thread_does_not_clear_a_newer_one():
    """An older thread finishing must not drop the reference to a running scan."""
    older = MagicMock()
    newer = MagicMock()
    stub = _refresh_stub(scan_thread=newer)

    MainWindow._feature_cache_scan_finished(stub, older)

    assert stub._feature_cache_scan_thread is newer
    older.deleteLater.assert_called_once()
    newer.deleteLater.assert_not_called()


def test_refresh_feature_cache_status_without_project_does_nothing():
    """With no project open there is nothing to scan."""
    stub = _refresh_stub(has_project=False)

    MainWindow.refresh_feature_cache_status(stub)

    stub._start_feature_cache_scan.assert_not_called()


def test_start_feature_cache_scan_tracks_and_starts_the_thread(monkeypatch):
    """The scan thread is built for the open project, tracked, and started."""
    scan_thread_class = MagicMock()
    monkeypatch.setattr(main_window_module, "FeatureCacheScanThread", scan_thread_class)
    project = MagicMock()
    stub = SimpleNamespace(
        _project=project,
        _feature_cache_scan_thread=None,
        _feature_cache_scan_complete=MagicMock(),
        _feature_cache_scan_finished=MagicMock(),
    )

    MainWindow._start_feature_cache_scan(stub)

    scan_thread_class.assert_called_once_with(project, parent=stub)
    thread = scan_thread_class.return_value
    thread.start.assert_called_once()
    assert stub._feature_cache_scan_thread is thread

    # the results and the end of the scan reach the window's handlers, the latter with
    # the thread that finished (so it can tell a superseded scan from the current one)
    thread.scan_complete.connect.assert_called_once_with(stub._feature_cache_scan_complete)
    thread.finished.connect.assert_called_once()
    (on_finished,) = thread.finished.connect.call_args.args
    on_finished()
    stub._feature_cache_scan_finished.assert_called_once_with(thread)


def test_refresh_starts_a_scan_when_none_is_running():
    """With no scan in flight, a refresh starts one immediately."""
    stub = _refresh_stub()

    MainWindow.refresh_feature_cache_status(stub)

    stub._start_feature_cache_scan.assert_called_once()
    assert stub._feature_cache_scan_pending is False


def test_refresh_during_a_scan_queues_instead_of_starting_a_second():
    """A refresh while scanning stops that scan and queues a replacement.

    Keeps a single scan in flight, so repeated refreshes cannot pile up concurrent
    passes over the feature directory or leave untracked threads at shutdown.
    """
    running = MagicMock()
    stub = _refresh_stub(scan_thread=running)

    MainWindow.refresh_feature_cache_status(stub)

    stub._start_feature_cache_scan.assert_not_called()
    running.request_termination.assert_called_once()
    assert stub._feature_cache_scan_pending is True


def test_queued_rescan_starts_when_the_running_scan_finishes():
    """The queued refresh runs once the scan it superseded has finished."""
    thread = MagicMock()
    stub = _refresh_stub(scan_thread=thread, pending=True)

    MainWindow._feature_cache_scan_finished(stub, thread)

    assert stub._feature_cache_scan_thread is None
    thread.deleteLater.assert_called_once()
    stub._start_feature_cache_scan.assert_called_once()
    assert stub._feature_cache_scan_pending is False


def test_no_rescan_started_when_none_was_queued():
    """A scan finishing with nothing queued does not start another."""
    thread = MagicMock()
    stub = _refresh_stub(scan_thread=thread, pending=False)

    MainWindow._feature_cache_scan_finished(stub, thread)

    stub._start_feature_cache_scan.assert_not_called()


def test_queued_rescan_dropped_when_no_project_is_open():
    """A queued refresh is abandoned if the project was closed meanwhile."""
    thread = MagicMock()
    stub = _refresh_stub(scan_thread=thread, pending=True, has_project=False)

    MainWindow._feature_cache_scan_finished(stub, thread)

    stub._start_feature_cache_scan.assert_not_called()


def test_stop_feature_cache_scan_without_a_scan_is_a_noop():
    """Nothing to stop when no scan is running."""
    stub = _refresh_stub()

    MainWindow._stop_feature_cache_scan(stub)  # must not raise


def test_stop_feature_cache_scan_asks_the_thread_to_stop():
    """A responsive scan is asked to stop and is not forced."""
    thread = MagicMock()
    thread.wait.return_value = True
    stub = _refresh_stub(scan_thread=thread)

    MainWindow._stop_feature_cache_scan(stub)

    thread.request_termination.assert_called_once()
    thread.wait.assert_called_once()
    thread.terminate.assert_not_called()


def test_stop_feature_cache_scan_forces_an_unresponsive_thread():
    """A scan stuck in a filesystem call is terminated rather than waited on forever.

    Leaving it running would let the window be destroyed with a live child thread,
    which aborts the process; blocking indefinitely would make JABS unquittable on
    a wedged mount.
    """
    thread = MagicMock()
    # the cooperative stop times out, the forced stop works
    thread.wait.side_effect = [False, True]
    stub = _refresh_stub(scan_thread=thread)

    MainWindow._stop_feature_cache_scan(stub)

    thread.request_termination.assert_called_once()
    thread.terminate.assert_called_once()
    assert thread.wait.call_count == 2


def test_stop_feature_cache_scan_logs_when_it_cannot_stop_the_thread(caplog):
    """A thread that survives even termination is reported rather than hidden."""
    thread = MagicMock()
    thread.wait.return_value = False
    stub = _refresh_stub(scan_thread=thread)

    with caplog.at_level(logging.ERROR, logger=main_window_module.__name__):
        MainWindow._stop_feature_cache_scan(stub)

    thread.terminate.assert_called_once()
    assert "could not be stopped" in caplog.text


def _feature_menu_stub(
    *,
    is_cm_unit: bool,
    can_use_social: bool,
    can_use_segmentation: bool,
    static_objects: set[str],
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build a stub self for update_feature_availability_menus and its menu refs."""
    menu_refs = SimpleNamespace(
        enable_cm_units=MagicMock(),
        enable_social_features=MagicMock(),
        enable_segmentation_features=MagicMock(),
        enable_landmark_features={"corners": MagicMock(), "lixit": MagicMock()},
    )
    feature_manager = SimpleNamespace(
        is_cm_unit=is_cm_unit,
        can_use_social_features=can_use_social,
        can_use_segmentation_features=can_use_segmentation,
        static_objects=static_objects,
    )
    stub = SimpleNamespace(
        _project=SimpleNamespace(feature_manager=feature_manager),
        _menu_refs=menu_refs,
    )
    return stub, menu_refs


@pytest.mark.parametrize(
    ("is_cm_unit", "can_use_social", "can_use_segmentation", "static_objects"),
    [
        (True, True, True, {"corners"}),
        (False, False, False, set()),
        (True, False, False, {"lixit"}),
        (False, True, False, set()),
        (False, False, True, {"corners", "lixit"}),
    ],
    ids=["all-supported", "none-supported", "only-cm-units", "only-social", "only-segmentation"],
)
def test_feature_menus_follow_the_projects_capabilities(
    is_cm_unit: bool,
    can_use_social: bool,
    can_use_segmentation: bool,
    static_objects: set[str],
) -> None:
    """Every feature the project's videos support is enabled; the rest are not.

    A project whose videos support nothing extra leaves every feature disabled. Each
    menu item follows its own capability, which the cases that enable a single feature
    check: with every flag equal, a menu item wired to another feature's flag would
    still look right.
    """
    stub, menu_refs = _feature_menu_stub(
        is_cm_unit=is_cm_unit,
        can_use_social=can_use_social,
        can_use_segmentation=can_use_segmentation,
        static_objects=static_objects,
    )

    MainWindow.update_feature_availability_menus(stub)

    menu_refs.enable_cm_units.setEnabled.assert_called_once_with(is_cm_unit)
    menu_refs.enable_social_features.setEnabled.assert_called_once_with(can_use_social)
    menu_refs.enable_segmentation_features.setEnabled.assert_called_once_with(can_use_segmentation)
    for landmark, menu_item in menu_refs.enable_landmark_features.items():
        menu_item.setEnabled.assert_called_once_with(landmark in static_objects)


def _selection_stub(project) -> SimpleNamespace:
    """Build a stub self for _video_list_selection."""
    return SimpleNamespace(
        _project=project,
        _central_widget=MagicMock(),
        _menu_refs=MagicMock(),
        display_status_message=MagicMock(),
        _project_load_error_callback=MagicMock(),
    )


def test_selecting_an_unusable_video_shows_the_reason_and_loads_nothing(monkeypatch):
    """An unusable video is not loaded; its reason is shown with MessageDialog."""
    project = MagicMock()
    project.is_usable.return_value = False
    project.unusable_videos = {"bad.avi": "shared tracklet"}
    dialog = MagicMock()
    monkeypatch.setattr(main_window_module, "MessageDialog", dialog)
    stub = _selection_stub(project)

    MainWindow._video_list_selection(stub, "bad.avi")

    stub._central_widget.load_video.assert_not_called()
    dialog.warning.assert_called_once()
    assert dialog.warning.call_args.kwargs["details"] == "shared tracklet"


def test_a_pose_that_fails_to_open_is_reported_without_crashing(monkeypatch):
    """A PoseOpenError on load shows the reason and leaves the export actions off."""
    project = MagicMock()
    project.is_usable.return_value = True
    dialog = MagicMock()
    monkeypatch.setattr(main_window_module, "MessageDialog", dialog)
    stub = _selection_stub(project)
    stub._central_widget.load_video.side_effect = main_window_module.PoseOpenError(
        main_window_module.Path("a_pose_est_v8.h5"), "disk full"
    )

    MainWindow._video_list_selection(stub, "a.avi")

    dialog.error.assert_called_once()
    assert dialog.error.call_args.kwargs["details"] == "disk full"
    stub._menu_refs.export_frame.setEnabled.assert_called_with(False)
    stub._project_load_error_callback.assert_not_called()


def test_conversion_progress_updates_the_loading_dialog():
    """Conversion progress turns the loading dialog into a determinate bar."""
    dialog = MagicMock()
    stub = SimpleNamespace(_progress_dialog=dialog)

    MainWindow._pose_conversion_progress(stub, 1, 3)

    dialog.setMaximum.assert_called_with(3)
    dialog.setValue.assert_called_with(1)
    assert "1 of 3" in dialog.setLabelText.call_args.args[0]


def test_conversion_progress_without_a_dialog_is_ignored():
    """A late progress signal after the dialog closed does nothing."""
    MainWindow._pose_conversion_progress(SimpleNamespace(_progress_dialog=None), 1, 1)


@pytest.mark.parametrize("digit", range(10))
def test_key_press_forwards_unmodified_digit_keys_to_central_widget(digit: int) -> None:
    """Unmodified digit keys 0..9 are forwarded to CentralWidget.keyPressEvent."""
    central = MagicMock()
    stub = SimpleNamespace(centralWidget=lambda: central)
    event = SimpleNamespace(
        key=lambda: getattr(Qt.Key, f"Key_{digit}"),
        modifiers=lambda: Qt.KeyboardModifier.NoModifier,
    )

    MainWindow.keyPressEvent(stub, event)

    central.keyPressEvent.assert_called_once_with(event)


@pytest.mark.parametrize(
    "modifier",
    ["ControlModifier", "AltModifier", "MetaModifier"],
)
def test_key_press_does_not_forward_modified_digit_keys(monkeypatch, modifier: str) -> None:
    """Digit keys paired with Ctrl/Alt/Meta pass to QMainWindow rather than switching animal."""

    class _MainWindowStub(MainWindow):
        def __init__(self, central: MagicMock) -> None:
            main_window_module.QtWidgets.QMainWindow.__init__(self)
            self._central = central
            self._feature_cache_scan_thread = None

        def centralWidget(self) -> MagicMock:
            return self._central

    qapp = main_window_module.QtWidgets.QApplication
    if qapp.instance() is None:
        qapp([])
    central = MagicMock()
    stub = _MainWindowStub(central)
    super_key_press = MagicMock()
    monkeypatch.setattr(main_window_module.QtWidgets.QMainWindow, "keyPressEvent", super_key_press)
    event = SimpleNamespace(
        key=lambda: Qt.Key.Key_1,
        modifiers=lambda: getattr(Qt.KeyboardModifier, modifier),
    )

    MainWindow.keyPressEvent(stub, event)

    central.keyPressEvent.assert_not_called()
    super_key_press.assert_called_once_with(event)


@pytest.mark.parametrize(
    ("changed", "reloads", "refreshes_videos"),
    [
        ({"behavior"}, True, False),
        ({"settings", "window_sizes"}, True, False),
        ({"video_files"}, False, True),
        ({"metadata", "defaults"}, False, False),
    ],
    ids=["behaviors", "mode-and-window-sizes", "videos", "not-shown"],
)
def test_outside_settings_changes_update_what_shows_them(
    changed: set[str], reloads: bool, refreshes_videos: bool
) -> None:
    """Only the parts of the window that show a changed setting are updated."""
    stub = SimpleNamespace(
        _project=MagicMock(),
        _central_widget=MagicMock(),
        menu_handlers=MagicMock(),
        video_list=MagicMock(),
        display_status_message=MagicMock(),
    )

    MainWindow._show_outside_settings_changes(stub, stub._project, frozenset(changed))

    assert stub._central_widget.reload_project_settings.called is reloads
    assert stub.menu_handlers.update_mc_layout_actions_enabled_state.called is reloads
    assert stub.video_list.refresh_excluded.called is refreshes_videos
    assert stub._central_widget.set_train_button_enabled_state.called is refreshes_videos


def test_outside_settings_changes_of_a_closed_project_are_ignored() -> None:
    """A save that finishes after another project was opened doesn't touch the window."""
    stub = SimpleNamespace(
        _project=MagicMock(), _central_widget=MagicMock(), video_list=MagicMock()
    )

    MainWindow._show_outside_settings_changes(stub, MagicMock(), frozenset({"behavior"}))

    stub._central_widget.reload_project_settings.assert_not_called()


def test_a_failed_search_does_not_stop_a_mode_change() -> None:
    """The timeline, controls and menus show the new mode even if the search can't run again."""
    stub = MagicMock()
    stub._central_widget.refresh_search_after_mode_change.side_effect = OSError("truncated file")

    with pytest.raises(OSError, match="truncated file"):
        MainWindow.on_project_settings_changed(stub)

    stub._central_widget.update_classifier_mode_display.assert_called_once_with()
    stub._central_widget.controls.set_classifier_mode.assert_called_once_with(
        stub._project.settings_manager.classifier_mode
    )
    stub.menu_handlers.update_mc_layout_actions_enabled_state.assert_called_once_with()
