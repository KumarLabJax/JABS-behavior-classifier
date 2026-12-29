"""Tests for quick # hotkey entry, single-frame timeline annotations, and tag autocomplete."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jabs.behavior_search.behavior_search_util import collect_project_timeline_annotation_tags
from jabs.project.timeline_annotations import TimelineAnnotations, extract_hashtags

try:
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QCloseEvent, QKeyEvent
    from PySide6.QtWidgets import QApplication, QDialog, QWidget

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
        def __init__(self, *args: object, **kwargs: object) -> None:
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
        _project_annotation_tags=["CachedProjectTag"],
        _curr_frame_index=40,  # intentionally lags player_widget.current_frame
        _selection_start=None,
        _selection_end=None,
        _player_widget=MagicMock(current_frame=42),
        _controls=SimpleNamespace(current_identity_index=0, select_button_is_checked=False),
        _jabs_timeline=MagicMock(),
        _start_selection=MagicMock(),
        _label_button_common=MagicMock(),
    )
    stub.available_annotation_tags = lambda: CentralWidget.available_annotation_tags(stub)
    stub._record_annotation_tags = lambda ann: CentralWidget._record_annotation_tags(stub, ann)
    stub._save_annotations_safely = lambda: CentralWidget._save_annotations_safely(stub)
    stub._stop_project_annotation_tags_worker = (
        lambda **kw: CentralWidget._stop_project_annotation_tags_worker(stub, **kw)
    )
    stub._project_tags_gather_thread = None
    stub._project_tags_thread_connected = False
    stub._project_tags_scan_complete = True

    CentralWidget._on_timeline_annotation_button_clicked(stub)

    assert len(created_calls) == 1
    args, kwargs = created_calls[0]
    assert args == (42, 42)
    assert kwargs["identity_index"] == 0
    assert kwargs["display_identity"] == "ID-0"
    assert kwargs["available_tags"] == ["CachedProjectTag", "existing", "glare"]
    assert "project" not in kwargs
    assert stub._project_annotation_tags == ["CachedProjectTag", "shake"]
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
        def __init__(self, *args: object, **kwargs: object) -> None:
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
    stub_range.available_annotation_tags = lambda: []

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
        available_tags=["Shake", "head_tremor", "glare", "123", "foo-"],
    )
    try:
        # Zero-identity add mode defaults to Video scope and disables Selected identity radio
        assert dlg._video_radio.isChecked() is True
        assert dlg._identity_radio.isEnabled() is False

        # Tag completer keeps all valid tags (including numeric-only and trailing hyphens);
        # description filters to tokens recognized unchanged by iter_hashtag_spans.
        assert dlg._tag_completer_model.stringList() == [
            "123",
            "foo-",
            "glare",
            "head_tremor",
            "Shake",
        ]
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

        # Non-ASCII and combining-mark trailing chars are replaced cleanly
        for initial, cursor in (("mouse #shé note", 9), ("mouse #sh\u0301 note", 9)):
            desc.setText(initial)
            desc.setCursorPosition(cursor)
            desc._on_text_edited(desc.text())
            assert desc._completer.popup().isVisible()
            QApplication.sendEvent(desc, enter_ev)
            assert desc.text() == "mouse #Shake note"
            assert extract_hashtags(desc.text()) == ("shake",)
    finally:
        dlg.close()


class _TagCacheHostWidget(QWidget):
    """Minimal QWidget host forwarding CentralWidget tag-cache methods for unit tests."""

    def __init__(self) -> None:
        super().__init__()
        self._project: object | None = None
        self._labels: object | None = None
        self._pose_est: object | None = None
        self._last_edited_range: tuple[int, str, int, int] | None = None
        self._loaded_video: Path | None = None
        self._none_counts: object | None = None
        self._unsupported_classifier_warned: set[str] = set()
        self._project_annotation_tags: list[str] = []
        self._project_tags_gather_thread: GatherTimelineAnnotationTagsThread | None = None
        self._project_tags_thread_connected: bool = False
        self._project_tags_scan_complete: bool = False
        self._controls = MagicMock()
        self._player_widget = MagicMock()
        self._search_bar_widget = MagicMock()
        self._jabs_timeline = MagicMock()
        self._set_identities = MagicMock()
        self._update_select_button_state = MagicMock()
        self._update_timeline_search_results = MagicMock()

    set_project = CentralWidget.set_project
    _start_project_annotation_tags_worker = CentralWidget._start_project_annotation_tags_worker
    _stop_project_annotation_tags_worker = CentralWidget._stop_project_annotation_tags_worker
    _on_project_annotation_tags_ready = CentralWidget._on_project_annotation_tags_ready
    _on_project_annotation_tags_scan_failed = CentralWidget._on_project_annotation_tags_scan_failed
    _record_annotation_tags = CentralWidget._record_annotation_tags
    _save_annotations_safely = CentralWidget._save_annotations_safely
    stop_background_workers = CentralWidget.stop_background_workers
    available_annotation_tags = CentralWidget.available_annotation_tags

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop background workers when the test widget closes."""
        self.stop_background_workers()
        super().closeEvent(event)


def _wait_for_tag_threads_to_drain() -> None:
    """Process Qt events until all draining tag-scan threads finish."""
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and GatherTimelineAnnotationTagsThread._draining_threads:
        QApplication.processEvents()
        time.sleep(0.01)
    assert not GatherTimelineAnnotationTagsThread._draining_threads


def test_central_widget_caches_project_tags_once_and_merges_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CentralWidget scans project tags once per load, merges edits, and resets on switch."""
    scan_calls: list[object] = []

    def _fake_collect(
        project: object, *, cancel_event: threading.Event | None = None
    ) -> list[str]:
        scan_calls.append(project)
        if cancel_event is not None and cancel_event.is_set():
            return []
        return ["ProjectTag", "shake"]

    monkeypatch.setattr(
        "jabs.ui.dialogs.behavior_search_dialog.collect_project_timeline_annotation_tags",
        _fake_collect,
    )

    host = _TagCacheHostWidget()
    proj_a = MagicMock()
    proj_a.settings = {"window_sizes": [5], "behavior": {"Walk": {}}}
    proj_b = MagicMock()
    proj_b.settings = {"window_sizes": [5], "behavior": {"Walk": {}}}
    try:
        host.set_project(proj_a)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not host._project_tags_scan_complete:
            QApplication.processEvents()
            time.sleep(0.01)
        assert scan_calls == [proj_a]
        assert host.available_annotation_tags() == ["ProjectTag", "shake"]

        # Adding an annotation merges its tag and hashtags without triggering another scan
        ann = TimelineAnnotations.Annotation(
            start=1, end=1, tag="Shake", color="#ff0000", description="note #NewHash"
        )
        host._record_annotation_tags(ann)
        assert host.available_annotation_tags() == ["newhash", "ProjectTag", "shake"]
        assert len(scan_calls) == 1

        # Opening a new project resets the cached tags and scans the new project once
        host.set_project(proj_b)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not host._project_tags_scan_complete:
            QApplication.processEvents()
            time.sleep(0.01)
        assert scan_calls == [proj_a, proj_b]
        assert host.available_annotation_tags() == ["ProjectTag", "shake"]
    finally:
        host.close()
        _wait_for_tag_threads_to_drain()


def test_save_annotations_waits_for_in_flight_project_tag_scan_before_writing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saving stops and waits for an active tag scan before writing, then restarts the scan."""
    entered = threading.Event()
    release = threading.Event()
    scan_attempts: list[int] = []
    running_during_save: list[bool] = []

    def _blocking_collect(
        _project: object, *, cancel_event: threading.Event | None = None
    ) -> list[str]:
        attempt = len(scan_attempts) + 1
        scan_attempts.append(attempt)
        if attempt == 1:
            entered.set()
            while not release.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    time.sleep(0.02)
                    return []
                time.sleep(0.005)
            return []
        return ["RecoveredTag"]

    monkeypatch.setattr(
        "jabs.ui.dialogs.behavior_search_dialog.collect_project_timeline_annotation_tags",
        _blocking_collect,
    )

    host = _TagCacheHostWidget()
    project = MagicMock()
    project.settings = {"window_sizes": [5], "behavior": {"Walk": {}}}
    active_thread_ref: list[GatherTimelineAnnotationTagsThread] = []

    def _save_annotations(_labels: object, _pose: object) -> None:
        running_during_save.append(any(t.isRunning() for t in active_thread_ref))

    project.save_annotations.side_effect = _save_annotations
    try:
        host.set_project(project)
        assert entered.wait(timeout=2.0)
        assert host._project_tags_gather_thread is not None
        active_thread_ref.append(host._project_tags_gather_thread)

        host._save_annotations_safely()
        assert running_during_save == [False]

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not host._project_tags_scan_complete:
            QApplication.processEvents()
            time.sleep(0.01)
        assert host._project_tags_scan_complete is True
        assert host.available_annotation_tags() == ["RecoveredTag"]
        assert len(scan_attempts) == 2
    finally:
        release.set()
        host.close()
        _wait_for_tag_threads_to_drain()


def test_save_timeout_retains_worker_and_avoids_overlapping_scans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When wait() times out, saving does not drop the worker handle or spawn duplicate scans."""
    host = _TagCacheHostWidget()
    project = MagicMock()
    project.settings = {"window_sizes": [5], "behavior": {"Walk": {}}}
    fake_thread = MagicMock()
    fake_thread.wait.return_value = False
    host._project = project
    host._project_tags_gather_thread = fake_thread
    host._project_tags_thread_connected = True
    host._project_tags_scan_complete = False

    start_calls: list[object] = []
    monkeypatch.setattr(host, "_start_project_annotation_tags_worker", start_calls.append)

    host._save_annotations_safely()
    host._save_annotations_safely()
    assert fake_thread.cancel.call_count == 2
    assert host._project_tags_gather_thread is fake_thread
    assert start_calls == []
    assert project.save_annotations.call_count == 2


def test_collect_project_tags_skips_corrupt_video_and_failure_keeps_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt JSON on one video does not abort healthy tags; top-level error stays incomplete."""

    def _load(video: str) -> dict[str, object] | None:
        if video == "bad.mp4":
            raise ValueError("corrupt annotation entry")
        return {"annotations": [{"start": 0, "end": 1, "tag": "HealthyTag"}]}

    proj = SimpleNamespace(
        video_manager=SimpleNamespace(videos=["bad.mp4", "good.mp4"], load_annotations=_load)
    )
    assert collect_project_timeline_annotation_tags(proj) == ["HealthyTag"]

    def _boom(_project: object, *, cancel_event: threading.Event | None = None) -> list[str]:
        raise RuntimeError("storage unavailable")

    monkeypatch.setattr(
        "jabs.ui.dialogs.behavior_search_dialog.collect_project_timeline_annotation_tags",
        _boom,
    )
    host = _TagCacheHostWidget()
    mock_proj = MagicMock()
    mock_proj.settings = {"window_sizes": [5], "behavior": {"Walk": {}}}
    try:
        host.set_project(mock_proj)
        _wait_for_tag_threads_to_drain()
        assert host._project_tags_scan_complete is False
        assert host._project_tags_gather_thread is None
    finally:
        host.close()


def test_add_annotation_save_failure_rolls_back_cache_and_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If saving a new annotation raises OSError, cache, tree, and selection stay unchanged."""

    class _FakeDialog:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def get_annotation(self) -> dict[str, object]:
            return {
                "tag": "unsaved_tag",
                "color": "#ff0000",
                "description": "note #unsaved_hash",
                "identity_scoped": True,
            }

        def deleteLater(self) -> None:
            pass

    monkeypatch.setattr(central_widget_mod, "AnnotationEditDialog", _FakeDialog)
    timeline_ann = TimelineAnnotations()
    labels = SimpleNamespace(
        timeline_annotations=timeline_ann,
        add_annotation=timeline_ann.add_annotation,
    )
    pose = MagicMock(num_identities=1)
    pose.identity_index_to_display.return_value = "ID-0"
    project = MagicMock()
    project.save_annotations.side_effect = OSError("disk full")

    stub = SimpleNamespace(
        _loaded_video=Path("vid.mp4"),
        _labels=labels,
        _pose_est=pose,
        _project=project,
        _project_annotation_tags=["Existing"],
        _project_tags_gather_thread=None,
        _project_tags_thread_connected=False,
        _project_tags_scan_complete=True,
        _selection_start=10,
        _curr_selection_end=15,
        _player_widget=MagicMock(current_frame=10),
        _controls=SimpleNamespace(current_identity_index=0, select_button_is_checked=True),
        _jabs_timeline=MagicMock(),
        _start_selection=MagicMock(),
    )
    stub.available_annotation_tags = lambda: CentralWidget.available_annotation_tags(stub)
    stub._record_annotation_tags = lambda ann: CentralWidget._record_annotation_tags(stub, ann)
    stub._save_annotations_safely = lambda: CentralWidget._save_annotations_safely(stub)
    stub._stop_project_annotation_tags_worker = (
        lambda **kw: CentralWidget._stop_project_annotation_tags_worker(stub, **kw)
    )

    with pytest.raises(OSError, match="disk full"):
        CentralWidget._on_timeline_annotation_button_clicked(stub)

    assert timeline_ann.serialize() == []
    assert stub._project_annotation_tags == ["Existing"]
    stub._start_selection.assert_not_called()
    stub._jabs_timeline.set_timeline_annotations.assert_not_called()


def test_edit_annotation_save_failure_restores_previous_entry_and_cache() -> None:
    """If saving an edited annotation raises OSError, prior entry and cache stay intact."""
    timeline_ann = TimelineAnnotations.load(
        [
            {
                "id": "uuid-edit-1",
                "start": 5,
                "end": 8,
                "tag": "old_tag",
                "color": "#112233",
                "description": "old #oldhash",
                "identity": 0,
            }
        ]
    )
    labels = SimpleNamespace(timeline_annotations=timeline_ann)
    pose = MagicMock(num_identities=1)
    pose.identity_index_to_display.return_value = "ID-0"
    project = MagicMock()
    project.save_annotations.side_effect = OSError("disk full")

    stub = SimpleNamespace(
        _labels=labels,
        _pose_est=pose,
        _project=project,
        _project_annotation_tags=["old_tag", "oldhash"],
        _project_tags_gather_thread=None,
        _project_tags_thread_connected=False,
        _project_tags_scan_complete=True,
        _jabs_timeline=MagicMock(),
        _player_widget=MagicMock(),
    )
    stub._record_annotation_tags = lambda ann: CentralWidget._record_annotation_tags(stub, ann)
    stub._save_annotations_safely = lambda: CentralWidget._save_annotations_safely(stub)
    stub._stop_project_annotation_tags_worker = (
        lambda **kw: CentralWidget._stop_project_annotation_tags_worker(stub, **kw)
    )

    with pytest.raises(OSError, match="disk full"):
        CentralWidget.on_annotation_edited(
            stub,
            {"id": "uuid-edit-1", "start": 5, "end": 8, "tag": "old_tag", "identity": 0},
            {
                "tag": "new_tag",
                "color": "#ff0000",
                "description": "new #newhash",
                "identity_scoped": True,
            },
        )

    serialized = timeline_ann.serialize()
    assert len(serialized) == 1
    assert serialized[0]["id"] == "uuid-edit-1"
    assert serialized[0]["tag"] == "old_tag"
    assert serialized[0]["color"] == "#112233"
    assert serialized[0]["description"] == "old #oldhash"
    assert stub._project_annotation_tags == ["old_tag", "oldhash"]
    stub._jabs_timeline.set_timeline_annotations.assert_not_called()
