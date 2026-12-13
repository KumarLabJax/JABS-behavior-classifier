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
) -> None:
    QtWidgets.QApplication.sendEvent(
        viewport,
        QtGui.QMouseEvent(
            event_type,
            pos,
            pos,
            Qt.MouseButton.LeftButton,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        ),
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
    finally:
        dlg.close()
        main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
