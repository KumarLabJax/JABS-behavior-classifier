"""Tests for quick # hotkey entry, single-frame timeline annotations, and tag autocomplete."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jabs.project.timeline_annotations import TimelineAnnotations

try:
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QDialog

    from jabs.ui.behavior_timeline.behavior_timeline_widget import BehaviorTimelineWidget
    from jabs.ui.dialogs.annotation_edit_dialog import (
        AnnotationEditDialog,
        collect_local_annotation_tags,
    )
    from jabs.ui.dialogs.behavior_search_dialog import GatherTimelineAnnotationTagsThread
    from jabs.ui.main_control_widget import MainControlWidget
    from jabs.ui.main_window import central_widget as central_widget_mod
    from jabs.ui.main_window.central_widget import CentralWidget
    from jabs.ui.main_window.main_window import MainWindow

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


@pytest.fixture(scope="module", autouse=True)
def qapp() -> QApplication:
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_timeline_annotation_button_is_decoupled_from_selection_buttons() -> None:
    """New Timeline Annotation button stays independent of selection-only label buttons."""
    controls = MainControlWidget()
    try:
        assert controls.timeline_annotation_button_enabled is False
        assert controls._timeline_annotation_button.toolTip() == "[#]"

        controls.timeline_annotation_button_enabled = True
        controls.disable_label_buttons()
        assert controls.timeline_annotation_button_enabled is True

        controls.timeline_annotation_button_enabled = False
        controls.enable_label_buttons()
        assert controls.timeline_annotation_button_enabled is False
    finally:
        controls.close()


def test_update_select_button_state_enables_annotation_button_when_video_loaded() -> None:
    """Annotation button stays enabled in PREDICTIONS mode and zero-identity videos."""
    stub = SimpleNamespace(
        _loaded_video=Path("video.mp4"),
        _labels=MagicMock(),
        _pose_est=MagicMock(num_identities=0),
        _controls=MagicMock(select_button_enabled=True, timeline_annotation_button_enabled=False),
        _jabs_timeline=MagicMock(view_mode=BehaviorTimelineWidget.ViewMode.PREDICTIONS),
        _start_selection=MagicMock(),
    )

    CentralWidget._update_select_button_state(stub)
    assert stub._controls.select_button_enabled is False
    assert stub._controls.timeline_annotation_button_enabled is True

    # Unloading video disables the annotation button as well
    stub._loaded_video = None
    CentralWidget._update_select_button_state(stub)
    assert stub._controls.timeline_annotation_button_enabled is False


def test_main_window_forwards_number_sign_to_central_widget() -> None:
    """MainWindow.keyPressEvent forwards # (including Shift/Alt/AltGr) but blocks Ctrl/Meta."""
    forwarded: list[QKeyEvent] = []
    central = SimpleNamespace(keyPressEvent=forwarded.append)
    main_win = SimpleNamespace(centralWidget=lambda: central)

    for mods in (
        Qt.KeyboardModifier.ShiftModifier,
        Qt.KeyboardModifier.AltModifier,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,  # Windows AltGr
    ):
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_NumberSign, mods, "#")
        MainWindow.keyPressEvent(main_win, ev)
    assert len(forwarded) == 3

    # Ctrl+# alone and Meta+# are not forwarded to CentralWidget
    for mods in (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.MetaModifier):
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_NumberSign, mods, "#")
        with pytest.raises(TypeError):
            # Falls through to super().keyPressEvent on the SimpleNamespace stub
            MainWindow.keyPressEvent(main_win, ev)
    assert len(forwarded) == 3


def test_number_sign_hotkey_opens_annotation_dialog_when_enabled() -> None:
    """Pressing # invokes _on_timeline_annotation_button_clicked with Shift/Alt/AltGr, not Ctrl/Meta."""
    triggered: list[str] = []
    stub = SimpleNamespace(
        _controls=SimpleNamespace(
            select_button_is_checked=False,
            select_button_enabled=False,
            timeline_annotation_button_enabled=True,
        ),
        _player_widget=MagicMock(),
        _on_timeline_annotation_button_clicked=lambda: triggered.append("open"),
    )

    # US layout (Shift+3), UK macOS (Option+3), and Windows AltGr (Ctrl+Alt)
    for mods in (
        Qt.KeyboardModifier.ShiftModifier,
        Qt.KeyboardModifier.AltModifier,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
    ):
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_NumberSign, mods, "#")
        CentralWidget.keyPressEvent(stub, ev)
    assert len(triggered) == 3

    # Ctrl+# alone or Meta+# should not trigger the dialog
    for mods in (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.MetaModifier):
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_NumberSign, mods, "#")
        CentralWidget.keyPressEvent(stub, ev)
    assert len(triggered) == 3

    # Disabled button (no video loaded) does not trigger
    stub._controls.timeline_annotation_button_enabled = False
    ev_shift = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_NumberSign, Qt.KeyboardModifier.ShiftModifier, "#"
    )
    CentralWidget.keyPressEvent(stub, ev_shift)
    assert len(triggered) == 3


def test_add_annotation_defaults_to_player_current_frame_and_saves_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without active selection, adding an annotation uses player current_frame and saves once."""
    created_calls: list[tuple[tuple, dict]] = []

    class _FakeDialog:
        def __init__(self, *args, **kwargs) -> None:
            created_calls.append((args, kwargs))

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def get_annotation(self) -> dict:
            return {
                "tag": "shake",
                "color": "#ff0000",
                "description": "single frame #shake",
                "identity_scoped": True,
            }

        def deleteLater(self) -> None:
            pass

    monkeypatch.setattr(central_widget_mod, "AnnotationEditDialog", _FakeDialog)

    timeline_ann = TimelineAnnotations()
    timeline_ann.add_annotation(
        TimelineAnnotations.Annotation(
            start=5, end=10, tag="existing", color="#112233", description="note #glare"
        )
    )
    labels = MagicMock()
    labels.timeline_annotations = timeline_ann
    pose = MagicMock(num_identities=2)
    pose.identity_index_to_display.return_value = "ID-0"
    project = MagicMock()

    stub = SimpleNamespace(
        _loaded_video=Path("vid.mp4"),
        _labels=labels,
        _pose_est=pose,
        _project=project,
        _curr_frame_index=40,  # intentionally lags player_widget.current_frame
        _selection_start=None,
        _selection_end=None,
        _player_widget=MagicMock(current_frame=42),
        _controls=SimpleNamespace(current_identity_index=0, select_button_is_checked=False),
        _jabs_timeline=MagicMock(),
        _start_selection=MagicMock(),
        _label_button_common=MagicMock(),
    )
    stub.current_video_annotation_tags = lambda: CentralWidget.current_video_annotation_tags(stub)

    CentralWidget._on_timeline_annotation_button_clicked(stub)

    assert len(created_calls) == 1
    args, kwargs = created_calls[0]
    assert args == (42, 42)
    assert kwargs["identity_index"] == 0
    assert kwargs["display_identity"] == "ID-0"
    assert kwargs["available_tags"] == ["existing", "glare"]
    assert kwargs["project"] is project
    labels.add_annotation.assert_called_once()
    project.save_annotations.assert_called_once_with(labels, pose)
    stub._start_selection.assert_not_called()
    stub._label_button_common.assert_not_called()
    stub._jabs_timeline.set_timeline_annotations.assert_called_once_with(timeline_ann)
    stub._player_widget.update.assert_called_once()


def test_add_annotation_uses_selection_end_and_guards_missing_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Active selection uses _curr_selection_end; missing pose/video exits cleanly."""
    created_calls: list[tuple[tuple, dict]] = []

    class _CancelDialog:
        def __init__(self, *args, **kwargs) -> None:
            created_calls.append((args, kwargs))

        def exec(self) -> int:
            return QDialog.DialogCode.Rejected

        def deleteLater(self) -> None:
            pass

    monkeypatch.setattr(central_widget_mod, "AnnotationEditDialog", _CancelDialog)

    # Guard when _pose_est is None
    stub_no_pose = SimpleNamespace(
        _loaded_video=Path("vid.mp4"),
        _labels=MagicMock(),
        _pose_est=None,
    )
    CentralWidget._on_timeline_annotation_button_clicked(stub_no_pose)
    assert created_calls == []

    # Active selection with explicit _selection_end (e.g. select_all / select_current_bout)
    pose = MagicMock(num_identities=1)
    pose.identity_index_to_display.return_value = "0"
    stub_range = SimpleNamespace(
        _loaded_video=Path("vid.mp4"),
        _labels=MagicMock(timeline_annotations=TimelineAnnotations()),
        _pose_est=pose,
        _project=MagicMock(),
        _curr_frame_index=99,
        _selection_start=10,
        _selection_end=50,
        _curr_selection_end=50,
        _player_widget=MagicMock(current_frame=99),
        _controls=SimpleNamespace(current_identity_index=0, select_button_is_checked=True),
        _jabs_timeline=MagicMock(),
        _start_selection=MagicMock(),
    )
    stub_range.current_video_annotation_tags = lambda: []

    CentralWidget._on_timeline_annotation_button_clicked(stub_range)
    assert len(created_calls) == 1
    assert created_calls[0][0] == (10, 50)


def test_collect_local_tags_and_dialog_inline_hashtag_autocomplete() -> None:
    """Both Tag and Description #hashtag fields autocomplete from existing project tags."""
    ann = TimelineAnnotations()
    ann.add_annotation(
        TimelineAnnotations.Annotation(
            start=10,
            end=20,
            tag="Shake",
            color="#ff0000",
            description="mouse shows #head_tremor and #shake",
        )
    )
    local_tags = collect_local_annotation_tags(ann)
    assert local_tags == ["head_tremor", "Shake"]

    dlg = AnnotationEditDialog(
        10,
        10,
        identity_index=None,
        available_tags=["Shake", "head_tremor", "glare", "123"],
    )
    try:
        # Zero-identity add mode defaults to Video scope and disables Selected identity radio
        assert dlg._video_radio.isChecked() is True
        assert dlg._identity_radio.isEnabled() is False

        # Tag completer keeps all valid tags (including numeric-only); description filters to hashtag-valid
        assert dlg._tag_completer_model.stringList() == ["123", "glare", "head_tremor", "Shake"]
        assert dlg._description_edit._model.stringList() == ["glare", "head_tremor", "Shake"]

        # Typing #sha in description triggers inline popup and Enter inserts #Shake without closing dialog
        desc = dlg._description_edit
        desc.setText("mouse #sha")
        desc.setCursorPosition(len("mouse #sha"))
        desc._on_text_edited(desc.text())
        assert desc._completer.popup().isVisible()

        enter_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier, "\r"
        )
        QApplication.sendEvent(desc, enter_ev)
        assert desc.text() == "mouse #Shake"
        assert not desc._completer.popup().isVisible()
        assert dlg.result() == 0

        # Mid-token completion replaces trailing token characters cleanly and Tab works via QWidget.event
        desc.setText("mouse #sha_old note")
        desc.setCursorPosition(len("mouse #sha"))
        desc._on_text_edited(desc.text())
        assert desc._completer.popup().isVisible()
        tab_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier, "\t"
        )
        QApplication.sendEvent(desc, tab_ev)
        assert desc.text() == "mouse #Shake note"
        assert not desc._completer.popup().isVisible()

        # Typing Escape while popup is open hides popup without rejecting dialog
        desc.setText("note #he")
        desc.setCursorPosition(len("note #he"))
        desc._on_text_edited(desc.text())
        assert desc._completer.popup().isVisible()
        esc_ev = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""
        )
        QApplication.sendEvent(desc, esc_ev)
        assert not desc._completer.popup().isVisible()
        assert dlg.result() == 0

        # URL fragment does NOT trigger inline hashtag autocomplete
        desc.setText("see https://example.com/#sh")
        desc.setCursorPosition(len(desc.text()))
        desc._on_text_edited(desc.text())
        assert not desc._completer.popup().isVisible()
    finally:
        dlg.close()


def test_dialog_async_project_tag_worker_merges_and_clears_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Background project tag scan merges project tags and clears its thread reference."""
    gate = threading.Event()

    def _fake_collect(_project, *, cancel_event=None) -> list[str]:
        gate.wait(timeout=2.0)
        if cancel_event is not None and cancel_event.is_set():
            return []
        return ["ProjectTag", "shake"]

    monkeypatch.setattr(
        "jabs.ui.dialogs.behavior_search_dialog.collect_project_timeline_annotation_tags",
        _fake_collect,
    )

    dlg = AnnotationEditDialog(
        0,
        0,
        identity_index=0,
        available_tags=["Shake", "local_only"],
        project=MagicMock(),
    )
    try:
        gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and "ProjectTag" not in dlg._available_tags:
            QApplication.processEvents()
            time.sleep(0.01)
        assert dlg._available_tags == ["local_only", "ProjectTag", "Shake"]
        assert dlg._tag_completer_model.stringList() == ["local_only", "ProjectTag", "Shake"]
        assert dlg._tag_gather_thread is None
    finally:
        dlg.reject()
        dlg.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and GatherTimelineAnnotationTagsThread._draining_threads:
            QApplication.processEvents()
            time.sleep(0.01)
        assert not GatherTimelineAnnotationTagsThread._draining_threads


def test_dialog_cancels_in_flight_project_tag_worker_on_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing AnnotationEditDialog while tag scan is blocked cancels and drains cleanly."""
    gate = threading.Event()

    def _blocking_collect(_project, *, cancel_event=None) -> list[str]:
        gate.wait(timeout=2.0)
        if cancel_event is not None and cancel_event.is_set():
            return []
        return ["ShouldNotArrive"]

    monkeypatch.setattr(
        "jabs.ui.dialogs.behavior_search_dialog.collect_project_timeline_annotation_tags",
        _blocking_collect,
    )

    dlg = AnnotationEditDialog(
        0,
        0,
        identity_index=0,
        available_tags=["LocalTag"],
        project=MagicMock(),
    )
    try:
        assert dlg._tag_gather_thread is not None
        # Close while worker is still blocked on gate
        dlg.close()
        assert dlg._tag_gather_thread is None
    finally:
        gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and GatherTimelineAnnotationTagsThread._draining_threads:
            QApplication.processEvents()
            time.sleep(0.01)
        assert not GatherTimelineAnnotationTagsThread._draining_threads
        assert dlg._available_tags == ["LocalTag"]
