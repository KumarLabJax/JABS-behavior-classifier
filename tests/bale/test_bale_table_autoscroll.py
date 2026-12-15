"""Regression tests for BALE table drag-autoscroll suppression and release-deferred seek."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

QtCore = pytest.importorskip("PySide6.QtCore")
QtGui = pytest.importorskip("PySide6.QtGui")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import Qt  # noqa: E402

from jabs.bale import run_bale, summarize_project_videos  # noqa: E402
from jabs.ui.bale.dialog import BaleDialog  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from test_bale import _build_synthetic_explorer_project  # noqa: E402


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    assert isinstance(app, QtWidgets.QApplication)
    return app


def _make_cw_stub(
    parent: QtWidgets.QWidget,
    proj_dir: Path,
    seek_calls: list[tuple[str, int, int]],
) -> QtWidgets.QWidget:
    class _CWStub(QtWidgets.QWidget):
        def __init__(self, parent_widget: QtWidgets.QWidget) -> None:
            super().__init__(parent_widget)
            self.loaded_video = proj_dir / "cage_00.mp4"
            self.behavior = "Grooming"
            self.controls = SimpleNamespace(current_identity_index=0)
            self.last_edited_range = None
            self.last_edit_seq = 0

        def seek_to_bout(
            self,
            video_name: str,
            identity: int,
            start_frame: int,
            *_args: object,
            **_kwargs: object,
        ) -> None:
            seek_calls.append((Path(video_name).name, int(identity), int(start_frame)))

        def load_custom_search_queue(self, *_a: object, **_kw: object) -> None:
            pass

        def sync_external_video_labels(self, *_a: object, **_kw: object) -> None:
            pass

    return _CWStub(parent)


def _send_mouse(
    viewport: QtWidgets.QWidget,
    event_type: QtCore.QEvent.Type,
    pos: QtCore.QPointF,
    buttons: Qt.MouseButton,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
) -> None:
    QtWidgets.QApplication.sendEvent(
        viewport,
        QtGui.QMouseEvent(
            event_type,
            pos,
            pos,
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        ),
    )


def _send_key(widget: QtWidgets.QWidget, key: Qt.Key) -> None:
    for ev_type in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease):
        QtWidgets.QApplication.sendEvent(
            widget,
            QtGui.QKeyEvent(ev_type, key, Qt.KeyboardModifier.NoModifier),
        )


def _flush_events() -> None:
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)


def test_bale_bout_table_disables_autoscroll_and_defers_left_click_seek(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bout table disables drag-autoscroll, defers seek to release, and ignores whitespace clicks."""
    _ensure_qapp()
    proj, _proj_dir = _build_synthetic_explorer_project(tmp_path / "bout_table_autoscroll")
    report = run_bale(proj, "Grooming", include_predictions=True, compute_mds=False)
    main_win = QtWidgets.QMainWindow()
    seek_calls: list[tuple[str, int, int]] = []
    raise_calls: list[str] = []

    cw_stub = _make_cw_stub(main_win, proj.dir, seek_calls)
    main_win.setCentralWidget(cw_stub)
    main_win.show()
    monkeypatch.setattr(main_win, "raise_", lambda: raise_calls.append("raise"))
    monkeypatch.setattr(main_win, "activateWindow", lambda: raise_calls.append("activate"))

    dlg = BaleDialog(proj, central_widget=cw_stub)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg.resize(960, 480)
        dlg.show()
        dlg._set_queue_filter("all", redraw=True)
        QtWidgets.QApplication.processEvents()

        # 1. Both tables explicitly disable Qt edge drag-autoscroll
        assert dlg.table.hasAutoScroll() is False
        assert dlg.video_table.hasAutoScroll() is False
        assert dlg.table.rowCount() >= 6

        def _row_center(row: int, col: int = 0) -> QtCore.QPointF:
            it = dlg.table.item(row, col)
            assert it is not None
            return QtCore.QPointF(dlg.table.visualItemRect(it).center())

        # 2. MouseButtonPress updates selection without seeking/raising yet
        seek_calls.clear()
        raise_calls.clear()
        pos_r1 = _row_center(1, 0)
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            pos_r1,
            Qt.MouseButton.LeftButton,
        )
        assert dlg.table.currentRow() == 1
        assert seek_calls == []
        assert raise_calls == []
        assert dlg._pending_bring_main_window_to_front is False

        # Release completes seek and brings JABS to front without scrolling to the bottom
        vbar_before = dlg.table.verticalScrollBar().value()
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            pos_r1,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert len(seek_calls) == 1
        assert "raise" in raise_calls
        if dlg.table.verticalScrollBar().maximum() > 0:
            assert dlg.table.verticalScrollBar().value() < dlg.table.verticalScrollBar().maximum()
        assert dlg.table.verticalScrollBar().value() == vbar_before

        # 3. Horizontal pointer jitter (col 0 -> col 1 on row 0) still seeks/raises on release
        seek_calls.clear()
        raise_calls.clear()
        pos_r0_c0 = _row_center(0, 0)
        pos_r0_c1 = _row_center(0, 1)
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            pos_r0_c0,
            Qt.MouseButton.LeftButton,
        )
        assert seek_calls == []
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            pos_r0_c1,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert len(seek_calls) == 1
        assert "raise" in raise_calls

        # 4. Clicking empty viewport whitespace below the last row does not seek/raise
        dlg.resize(1100, 960)
        dlg.search_input.setText("cage_00")
        dlg._on_bout_search_applied()
        QtWidgets.QApplication.processEvents()
        assert dlg.table.rowCount() >= 1
        empty_pos = QtCore.QPointF(20.0, float(dlg.table.viewport().height() - 4))
        assert dlg.table.rowAt(int(empty_pos.y())) < 0
        seek_calls.clear()
        raise_calls.clear()
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            empty_pos,
            Qt.MouseButton.LeftButton,
        )
        assert dlg._table_left_press_pending_seek is False
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            empty_pos,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert seek_calls == []
        assert raise_calls == []

        # 5. Horizontal whitespace to the right of the last column does not seek or raise
        seek_calls.clear()
        raise_calls.clear()
        dlg.table.horizontalHeader().setSectionResizeMode(
            2, QtWidgets.QHeaderView.ResizeMode.Interactive
        )
        for c_i in range(5):
            dlg.table.setColumnWidth(c_i, 40)
        QtWidgets.QApplication.processEvents()
        row0_y = float(dlg.table.visualItemRect(dlg.table.item(0, 0)).center().y())
        horiz_empty = QtCore.QPointF(float(dlg.table.viewport().width() - 8), row0_y)
        assert dlg.table.rowAt(int(horiz_empty.y())) == 0
        assert dlg.table.columnAt(int(horiz_empty.x())) < 0
        assert not dlg.table.indexAt(horiz_empty.toPoint()).isValid()
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            horiz_empty,
            Qt.MouseButton.LeftButton,
        )
        assert dlg._table_left_press_pending_seek is False
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            horiz_empty,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert seek_calls == []
        assert raise_calls == []
    finally:
        dlg.close()
        main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_video_table_defers_left_click_seek_to_release(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Video table defers left-click seek/raise to release, handles jitter, and ignores whitespace."""
    _ensure_qapp()
    proj, _proj_dir = _build_synthetic_explorer_project(tmp_path / "video_table_autoscroll")
    bout_rep = run_bale(proj, "Grooming", include_predictions=True, compute_mds=False)
    vid_rep = summarize_project_videos(proj, "Grooming", include_all_multiclass=False)
    main_win = QtWidgets.QMainWindow()
    seek_calls: list[tuple[str, int, int]] = []
    raise_calls: list[str] = []

    cw_stub = _make_cw_stub(main_win, proj.dir, seek_calls)
    main_win.setCentralWidget(cw_stub)
    main_win.show()
    monkeypatch.setattr(main_win, "raise_", lambda: raise_calls.append("raise"))
    monkeypatch.setattr(main_win, "activateWindow", lambda: raise_calls.append("activate"))

    dlg = BaleDialog(proj, central_widget=cw_stub)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        dlg.resize(960, 480)
        dlg.show()
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()

        assert dlg._mode == "videos"
        assert dlg.video_table.hasAutoScroll() is False
        assert dlg.video_table.rowCount() >= 4

        def _vrow_center(row: int, col: int = 0) -> QtCore.QPointF:
            it = dlg.video_table.item(row, col)
            assert it is not None
            return QtCore.QPointF(dlg.video_table.visualItemRect(it).center())

        # Press on row 1 updates selection without seeking/raising yet
        seek_calls.clear()
        raise_calls.clear()
        vpos_r1 = _vrow_center(1, 0)
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            vpos_r1,
            Qt.MouseButton.LeftButton,
        )
        assert dlg.video_table.currentRow() == 1
        assert seek_calls == []
        assert raise_calls == []

        # Release completes seek and raises JABS
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            vpos_r1,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert len(seek_calls) == 1
        assert "raise" in raise_calls

        # Horizontal column jitter (col 0 -> col 1 on row 0) still seeks/raises on release
        seek_calls.clear()
        raise_calls.clear()
        vpos_r0_c0 = _vrow_center(0, 0)
        vpos_r0_c1 = _vrow_center(0, 1)
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            vpos_r0_c0,
            Qt.MouseButton.LeftButton,
        )
        assert seek_calls == []
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            vpos_r0_c1,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert len(seek_calls) == 1
        assert "raise" in raise_calls

        # Clicking whitespace below the last row does not seek/raise on release
        dlg.resize(1100, 960)
        dlg.video_search_input.setText("cage_00")
        dlg._on_video_search_applied()
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.rowCount() == 1
        vempty_pos = QtCore.QPointF(20.0, float(dlg.video_table.viewport().height() - 4))
        assert dlg.video_table.rowAt(int(vempty_pos.y())) < 0
        seek_calls.clear()
        raise_calls.clear()
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            vempty_pos,
            Qt.MouseButton.LeftButton,
        )
        assert dlg._video_table_left_press_pending_seek is False
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            vempty_pos,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert seek_calls == []
        assert raise_calls == []

        # Clicking horizontal empty space to the right of Col 9 on an occupied row
        # must not seek, raise JABS, or mark the video Seen.
        dlg.video_search_input.clear()
        dlg._on_video_search_applied()
        dlg.resize(1800, 480)
        for c_i in range(10):
            dlg.video_table.setColumnWidth(c_i, 60)
        QtWidgets.QApplication.processEvents()
        vrow1_y = float(dlg.video_table.visualItemRect(dlg.video_table.item(1, 0)).center().y())
        v_horiz_empty = QtCore.QPointF(float(dlg.video_table.viewport().width() - 8), vrow1_y)
        assert dlg.video_table.rowAt(int(v_horiz_empty.y())) == 1
        assert dlg.video_table.columnAt(int(v_horiz_empty.x())) < 0
        assert not dlg.video_table.indexAt(v_horiz_empty.toPoint()).isValid()
        dlg.video_table.selectRow(0)
        _flush_events()
        selected_vname = str(dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        if dlg._is_video_seen(selected_vname):
            dlg._toggle_video_seen(selected_vname)
            _flush_events()
        assert not dlg._is_video_seen(selected_vname)
        seek_calls.clear()
        raise_calls.clear()
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            v_horiz_empty,
            Qt.MouseButton.LeftButton,
        )
        assert dlg._video_table_left_press_pending_seek is False
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            v_horiz_empty,
            Qt.MouseButton.NoButton,
        )
        _flush_events()
        assert seek_calls == []
        assert raise_calls == []
        assert not dlg._is_video_seen(selected_vname)
    finally:
        dlg.close()
        main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_arrow_keys_middle_click_and_right_click_todo_prune(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify arrow-key visibility, middle-click seek, and right-click To-Do prune."""
    _ensure_qapp()
    proj, _proj_dir = _build_synthetic_explorer_project(tmp_path / "table_nav_and_buttons")
    bout_rep = run_bale(proj, "Grooming", include_predictions=True, compute_mds=False)
    vid_rep = summarize_project_videos(proj, "Grooming", include_all_multiclass=False)
    main_win = QtWidgets.QMainWindow()
    seek_calls: list[tuple[str, int, int]] = []
    raise_calls: list[str] = []

    cw_stub = _make_cw_stub(main_win, proj.dir, seek_calls)
    main_win.setCentralWidget(cw_stub)
    main_win.show()
    monkeypatch.setattr(main_win, "raise_", lambda: raise_calls.append("raise"))
    monkeypatch.setattr(main_win, "activateWindow", lambda: raise_calls.append("activate"))

    dlg = BaleDialog(proj, central_widget=cw_stub)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        dlg.resize(960, 320)
        dlg.show()
        dlg._set_queue_filter("all", redraw=True)
        # Shrink table viewport height so multiple rows overflow vertically.
        dlg.table.setFixedHeight(75)
        QtWidgets.QApplication.processEvents()
        assert dlg.table.rowCount() >= 6
        assert dlg.table.verticalScrollBar().maximum() > 0

        # 1. Arrow-key navigation keeps off-screen bout rows scrolled into view
        dlg.table.selectRow(0)
        dlg.table.setFocus()
        QtWidgets.QApplication.processEvents()
        for _ in range(5):
            _send_key(dlg.table, Qt.Key.Key_Down)
        QtWidgets.QApplication.processEvents()
        cur_row = dlg.table.currentRow()
        assert cur_row == 5
        assert dlg.table.verticalScrollBar().value() > 0
        cur_rect = dlg.table.visualItemRect(dlg.table.item(cur_row, 0))
        assert dlg.table.viewport().rect().intersects(cur_rect)

        # Returning up with Key_Up scrolls back up into view
        for _ in range(5):
            _send_key(dlg.table, Qt.Key.Key_Up)
        QtWidgets.QApplication.processEvents()
        assert dlg.table.currentRow() == 0
        assert dlg.table.verticalScrollBar().value() == 0

        # Programmatic signal-blocked setCurrentCell sync also keeps row visible
        dlg.table.selectRow(5)
        dlg.table.blockSignals(True)
        try:
            dlg.table.setCurrentCell(0, 0)
        finally:
            dlg.table.blockSignals(False)
        dlg.table.verticalScrollBar().setValue(0)
        QtWidgets.QApplication.processEvents()
        off_b_idx = int(dlg.table.item(5, 0).data(Qt.ItemDataRole.UserRole))
        dlg._on_scatter_point_clicked(off_b_idx, seek_and_mark=False)
        QtWidgets.QApplication.processEvents()
        assert dlg.table.currentRow() == 5
        assert (
            dlg.table.viewport().rect().intersects(dlg.table.visualItemRect(dlg.table.item(5, 0)))
        )

        # 2. Middle-click seeks bout without raising JABS
        seek_calls.clear()
        raise_calls.clear()
        row2_pos = QtCore.QPointF(dlg.table.visualItemRect(dlg.table.item(2, 0)).center())
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            row2_pos,
            Qt.MouseButton.MiddleButton,
            button=Qt.MouseButton.MiddleButton,
        )
        _send_mouse(
            dlg.table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            row2_pos,
            Qt.MouseButton.NoButton,
            button=Qt.MouseButton.MiddleButton,
        )
        _flush_events()
        assert dlg.table.currentRow() == 2
        assert len(seek_calls) == 1
        assert raise_calls == []

        # 3. Switch to Videos mode: arrow keys, middle-click seek, and right-click To-Do prune
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(True)
        dlg._on_video_todo_toggled(True)
        dlg.video_table.setFixedHeight(65)
        QtWidgets.QApplication.processEvents()
        v_count = dlg.video_table.rowCount()
        assert v_count >= 4
        assert dlg.video_table.verticalScrollBar().maximum() > 0

        # Arrow down to row 3 keeps video row visible
        dlg.video_table.selectRow(0)
        dlg.video_table.setFocus()
        QtWidgets.QApplication.processEvents()
        for _ in range(3):
            _send_key(dlg.video_table, Qt.Key.Key_Down)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.currentRow() == 3
        assert dlg.video_table.verticalScrollBar().value() > 0
        assert (
            dlg.video_table.viewport()
            .rect()
            .intersects(dlg.video_table.visualItemRect(dlg.video_table.item(3, 0)))
        )

        # Middle-click video row 1 seeks without raising JABS
        seek_calls.clear()
        raise_calls.clear()
        vrow1_pos = QtCore.QPointF(
            dlg.video_table.visualItemRect(dlg.video_table.item(1, 0)).center()
        )
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            vrow1_pos,
            Qt.MouseButton.MiddleButton,
            button=Qt.MouseButton.MiddleButton,
        )
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            vrow1_pos,
            Qt.MouseButton.NoButton,
            button=Qt.MouseButton.MiddleButton,
        )
        _flush_events()
        assert dlg.video_table.currentRow() == 1
        assert len(seek_calls) == 1
        assert raise_calls == []

        # Right-click release prunes previously Seen pinned To-Do video
        dlg.video_table.selectRow(0)
        QtWidgets.QApplication.processEvents()
        pinned_vname = str(dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        dlg._mark_video_seen(pinned_vname, pin_if_todo=True)
        QtWidgets.QApplication.processEvents()
        assert dlg._is_video_seen(pinned_vname)
        assert dlg._find_video_table_row(pinned_vname) is not None

        vrow1_pos = QtCore.QPointF(
            dlg.video_table.visualItemRect(dlg.video_table.item(1, 0)).center()
        )
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonPress,
            vrow1_pos,
            Qt.MouseButton.RightButton,
            button=Qt.MouseButton.RightButton,
        )
        _send_mouse(
            dlg.video_table.viewport(),
            QtCore.QEvent.Type.MouseButtonRelease,
            vrow1_pos,
            Qt.MouseButton.NoButton,
            button=Qt.MouseButton.RightButton,
        )
        _flush_events()
        assert dlg._find_video_table_row(pinned_vname) is None
    finally:
        dlg.close()
        main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
