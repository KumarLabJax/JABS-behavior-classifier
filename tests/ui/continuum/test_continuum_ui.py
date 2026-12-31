"""Offscreen Qt UI tests for 3-mode Bout-Visualizer (BV), BALE metric sync, and editing."""

from __future__ import annotations

import os
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ui_continuum_fixtures import (
    StubBinaryProject,
    StubCentralWidget,
    StubProject,
    ensure_qapp,
    make_buffer_for_record,
    make_fake_cohort_and_buffers,
    make_ui_bundle,
)

from jabs.bale.clustering_and_embedding import compute_clustering_and_embedding
from jabs.bale.models import BaleReport, BoutRecord
from jabs.bale.relabel_guard import (
    BatchEditSnapshot,
    CVGroupImpact,
    UndoConflictError,
    _binary_baseline,
)
from jabs.bale.tsv import DEFAULT_BOUTS_TSV_HEADER, format_bout_tsv_row, format_bouts_tsv
from jabs.continuum.models import ALL_BEHAVIORS_KEY, ContinuumCohort, ContinuumSelectionResult
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.project import Project, VideoLabels

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    from jabs.ui.bale.dialog import BaleDialog
    from jabs.ui.colors import NOT_BEHAVIOR_COLOR, make_behavior_color_map
    from jabs.ui.continuum.dialog import BoutContinuumDialog
    from jabs.ui.continuum.relabel_controller import ContinuumUndoEntry, RelabelController
    from jabs.ui.continuum.row_tab import VerticalRowTab
    from jabs.ui.continuum.theme import build_behavior_colors, quiet_class_color
    from jabs.ui.continuum.tile_widget import BoutTileWidget, compute_zoom_source_rect
    from jabs.ui.continuum.view_state import (
        compute_next_selection,
        format_axis_banner,
        format_selected_info,
        resolve_animal_id,
    )
    from jabs.ui.continuum.workers import ContinuumCohortWorker
    from jabs.ui.main_window.central_widget import CentralWidget
    from jabs.ui.main_window.main_window import MainWindow
    from jabs.ui.main_window.menu_builder import MenuBuilder
    from jabs.ui.main_window.menu_handlers import MenuHandlers

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False

pytestmark = pytest.mark.skipif(not QT_AVAILABLE, reason="PySide6 not available")


def _patch_workers(
    monkeypatch: pytest.MonkeyPatch,
    cohort_or_bundle: object,
    buffers: list,
) -> None:
    """Stub synchronous BV background loaders so offscreen dialog tests run deterministically."""
    monkeypatch.setattr(
        "jabs.ui.continuum.workers.load_cohort_bundle",
        lambda *_args, **_kwargs: cohort_or_bundle,
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.workers.extract_tile_buffers",
        lambda *_args, **_kwargs: buffers,
    )


def _key_press(widget: QtWidgets.QWidget, key: Qt.Key) -> None:
    """Send a synthetic non-autorepeat KeyPress event to ``widget``."""
    widget.keyPressEvent(
        QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
    )


def test_zoom_source_rect_math() -> None:
    """Zero-redecode QRectF zoom scales centered crop smoothly inside 3.2x buffer."""
    r1 = compute_zoom_source_rect(200, 200, 1.0)
    assert np.isclose(r1.width(), 150.0, atol=1e-6)
    assert np.isclose(r1.x(), 25.0, atol=1e-6)

    r_out = compute_zoom_source_rect(200, 200, 0.75)
    assert np.isclose(r_out.width(), 200.0, atol=1e-6)

    r_in = compute_zoom_source_rect(200, 200, 3.0)
    assert np.isclose(r_in.width(), 50.0, atol=1e-6)


def test_dialog_defaults_zoom_xy_spinbox_guard_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify defaults, Zoom hotkeys, X/Y resize, spinbox focus guard, and clean close."""
    ensure_qapp()
    cohort, buffers = make_fake_cohort_and_buffers()
    _patch_workers(monkeypatch, cohort, buffers)

    host_window = QtWidgets.QMainWindow()
    central = StubCentralWidget()
    host_window.setCentralWidget(central)

    dlg = BoutContinuumDialog(
        cast(Project, StubProject()),
        central_widget=cast(CentralWidget, central),
    )
    dlg._on_cohort_loaded(cohort)
    dlg._on_clips_ready(buffers)

    assert not dlg.view_state.blind_mode
    assert dlg.view_state.scope == "labeled_only"
    assert dlg.view_state.sync_mode == "onset"
    assert dlg.view_state.window_cfg.pre_seconds == pytest.approx(0.2, abs=1e-6)
    assert dlg.view_state.window_cfg.post_seconds == pytest.approx(0.2, abs=1e-6)
    assert dlg.controls_bar.buffer_seconds() == (
        pytest.approx(0.2, abs=1e-6),
        pytest.approx(0.2, abs=1e-6),
    )
    assert dlg.view_state.zoom == 1.0
    assert len(dlg.tiles) == 10
    assert dlg.tiles[0].buffer is not None

    _key_press(dlg, Qt.Key.Key_T)
    assert dlg.view_state.sync_mode == "peak_motion"
    _key_press(dlg, Qt.Key.Key_T)
    assert dlg.view_state.sync_mode == "onset"

    _key_press(dlg, Qt.Key.Key_Plus)
    assert dlg.view_state.zoom > 1.0
    assert dlg.tiles[0].zoom == dlg.view_state.zoom
    _key_press(dlg, Qt.Key.Key_0)
    assert dlg.view_state.zoom == 1.0

    dlg.controls_bar.set_grid_shape(3, 3, emit_signal=True)
    assert dlg.grid_panel.n_rows == 3
    assert dlg.grid_panel.n_cols == 3
    assert len(dlg.tiles) == 9

    dlg.controls_bar.set_view_mode("rows", emit_signal=True)
    assert dlg.view_state.view_mode == "rows"

    spin = dlg.findChildren(QtWidgets.QDoubleSpinBox)[0]
    spin.setFocus()
    if dlg.focusWidget() is spin:
        _key_press(dlg, Qt.Key.Key_B)
        assert not dlg.view_state.blind_mode

    spin.clearFocus()
    dlg.setFocus()
    _key_press(dlg, Qt.Key.Key_A)
    assert dlg.view_state.arena_peek is True
    dlg.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.Type.FocusOut))
    assert dlg.view_state.arena_peek is False

    dlg.close()
    assert dlg.is_closing is True
    assert dlg.tiles[0].buffer is None
    host_window.close()


def test_review_mode_density_fixed_size_pager_and_neighbors_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Review Mode density presets, Fixed Size scroll, paging hotkeys, and Neighbors Back."""
    ensure_qapp()
    bundle = make_ui_bundle(
        scope="labeled_only", n_per_class=26, classes=("BodyTwitch", "Startle")
    )
    _, buffers = make_fake_cohort_and_buffers(n_rows=4, n_cols=5)
    _patch_workers(monkeypatch, bundle, buffers)

    host_window = QtWidgets.QMainWindow()
    central = StubCentralWidget()
    host_window.setCentralWidget(central)
    dlg = BoutContinuumDialog(
        cast(Project, StubProject()),
        central_widget=cast(CentralWidget, central),
    )
    dlg._on_cohort_loaded(bundle)
    dlg._on_clips_ready(buffers)

    # Switch to Review Behavior mode (default Standard 20/pg -> 2 pages for 26 bouts)
    dlg.controls_bar.set_view_mode("review", emit_signal=True)
    dlg._on_clips_ready(buffers)
    assert dlg.view_state.view_mode == "review"
    assert dlg.playback_bar.is_pager_visible is True
    assert dlg.playback_bar.page_text == "Page 1/2 (1-20 of 26)"
    assert all(not tile.show_class_badge for tile in dlg.tiles)

    # Next page hotkey steps to Page 2/2, Prev steps back to Page 1/2
    _key_press(dlg, Qt.Key.Key_PageDown)
    dlg._on_clips_ready(buffers[:6])
    assert dlg.view_state.review_page == 1
    assert dlg.playback_bar.page_text == "Page 2/2 (21-26 of 26)"
    _key_press(dlg, Qt.Key.Key_BracketLeft)
    assert dlg.view_state.review_page == 0

    # Compact 30/pg fits all 26 bouts on 1 page and hides pager automatically
    dlg.controls_bar.set_review_density("compact", emit_signal=True)
    assert dlg.grid_panel.n_rows == 5
    assert dlg.grid_panel.n_cols == 6
    assert dlg.playback_bar.is_pager_visible is False

    # Fixed Size lock enforces 220x246 scrollable tiles
    dlg.controls_bar.set_fixed_tile_size(True, emit_signal=True)
    assert dlg.grid_panel.is_fixed_tile_size is True
    assert dlg.tiles[0].minimumWidth() == 220

    # Neighbors mode reveals Back button and returns to Review cleanly
    dlg._on_clips_ready(buffers)
    dlg._on_tile_neighbors_requested(0)
    assert dlg.view_state.view_mode == "neighbors"
    assert dlg.playback_bar.is_neighbors_back_visible is True
    dlg._exit_neighbors_mode()
    assert dlg.view_state.view_mode == "review"
    assert dlg.playback_bar.is_neighbors_back_visible is False

    dlg.close()
    host_window.close()


def test_bale_lens_order_sync_and_preds_only_honest_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Predictions-only disables supervised RF spaces and restores prior lens on Labels return."""
    ensure_qapp()
    lab_bundle = make_ui_bundle(scope="labeled_only", n_per_class=14)
    pred_bundle = make_ui_bundle(scope="preds_only", n_per_class=14)
    _, buffers = make_fake_cohort_and_buffers()
    _patch_workers(monkeypatch, lab_bundle, buffers)

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    dlg._on_cohort_loaded(lab_bundle)
    dlg._on_clips_ready(buffers)

    # Choose supervised RF Proximity lens in Labels
    dlg.controls_bar.set_lens("rf_proximity", emit_signal=True)
    assert dlg.view_state.lens_key == "rf_proximity"

    # Switch Source -> Predictions: supervised options fall back to intrinsic cleanly
    dlg.controls_bar.set_scope("preds_only", emit_signal=True)
    dlg._on_cohort_loaded(pred_bundle)
    assert dlg.view_state.lens_key == "intrinsic"
    assert dlg.controls_bar.selected_lens == "intrinsic"

    # Switch Source -> Labels (served from bundle cache): prior RF Proximity lens restores!
    dlg.controls_bar.set_scope("labeled_only", emit_signal=True)
    assert dlg.view_state.lens_key == "rf_proximity"
    assert dlg.controls_bar.selected_lens == "rf_proximity"

    # NaN mean_pred_prob must never render 'p=nan'
    nan_rec = BoutRecord(99, "predicted", "v.mp4", 0, "HTR", "HTR", True, 10, 20, 11, float("nan"))
    nan_buf = make_buffer_for_record(0, nan_rec)
    txt = format_selected_info(nan_buf, blind_mode=False, deleted_bouts=frozenset())
    assert "p=nan" not in txt.lower()
    assert "HTR [Pred]" in txt

    dlg.close()


def test_relabel_controller_multiclass_binary_delete_and_undo_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify action routing (flip/promote/delete), binary Not-beh, and OSError undo stack sync."""
    ensure_qapp()
    central = StubCentralWidget()
    recorded_edits: list[dict[str, object]] = []
    echoes: list[bool] = []

    class _FakeUndoStack:
        def __init__(self) -> None:
            self.undo_items: list[object] = []
            self.redo_items: list[object] = []
            self.fail_undo = False

        @property
        def can_undo(self) -> bool:
            return bool(self.undo_items)

        @property
        def can_redo(self) -> bool:
            return bool(self.redo_items)

        def undo(self, _proj: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            item = self.undo_items.pop()
            if self.fail_undo:
                raise OSError("disk full")
            self.redo_items.append(item)
            return item

        def redo(self, _proj: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            item = self.redo_items.pop()
            self.undo_items.append(item)
            return item

    fake_stack = _FakeUndoStack()

    def _fake_apply(_proj: object, behavior: str, **kwargs: object) -> object:
        recorded_edits.append({"behavior": behavior, **kwargs})
        fake_stack.undo_items.append(kwargs["action"])
        fake_stack.redo_items.clear()
        cb = kwargs.get("on_video_labels_saved")
        if callable(cb):
            cb(kwargs["video"], object())
        return object()

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: fake_stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr("jabs.ui.continuum.relabel_controller.apply_bout_edit", _fake_apply)
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning", lambda *_a, **_kw: None
    )

    ctrl = RelabelController(
        cast(Project, StubProject()),
        central_widget=cast(CentralWidget, central),
        suppress_self_signal=lambda flag: echoes.append(flag),
    )
    parent = QtWidgets.QWidget()

    rec = BoutRecord(0, "labeled", "v1.mp4", 0, "BodyTwitch", "BodyTwitch", True, 10, 20, 11)
    assert ctrl.apply_relabel(0, rec, "None", parent) is True
    assert recorded_edits[-1]["action"] == "flip"
    assert recorded_edits[-1]["behavior"] == "BodyTwitch"
    assert recorded_edits[-1]["target_is_positive"] is False
    assert rec.class_name == "None"
    assert echoes == [True, False]

    pred_rec = BoutRecord(1, "predicted", "v2.mp4", 0, "Startle", "Startle", True, 30, 40, 11)
    assert ctrl.apply_relabel(1, pred_rec, "HTR", parent) is True
    assert recorded_edits[-1]["action"] == "promote_prediction"
    assert pred_rec.source == "labeled"
    assert ctrl.apply_delete(1, pred_rec, parent) is True
    assert pred_rec.source == "predicted"
    assert pred_rec.class_name == "Startle"

    fake_stack.fail_undo = True
    assert ctrl.undo(parent) == []
    assert len(fake_stack.undo_items) == 2
    assert ctrl.can_undo is True
    fake_stack.fail_undo = False
    assert bool(ctrl.undo(parent))
    assert bool(ctrl.undo(parent))
    assert not ctrl.can_undo

    bin_ctrl = RelabelController(cast(Project, StubBinaryProject()))
    bin_rec = BoutRecord(2, "labeled", "v3.mp4", 0, "HTR", "HTR", True, 5, 12, 8)
    assert bin_ctrl.apply_relabel(2, bin_rec, "Not-HTR", parent) is True
    assert recorded_edits[-1]["target_behavior"] == "HTR"
    assert recorded_edits[-1]["target_is_positive"] is False
    assert bin_rec.class_name == "Not-HTR"
    parent.close()


def test_menu_builder_wires_bout_continuum_action() -> None:
    """MenuBuilder registers Tools -> Bout-Visualizer (BV) with Ctrl+Shift+K shortcut."""
    ensure_qapp()

    class _HostWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.continuum_dialog = None
            self._central_widget = StubCentralWidget()
            self._settings = QtCore.QSettings()
            self.menu_handlers = MenuHandlers(cast(MainWindow, self))

    win = _HostWindow()
    builder = MenuBuilder(cast(MainWindow, win), "JABS", "JABS")
    tool_menu = QtWidgets.QMenu("Tools", win)
    actions = builder._build_tool_menu(tool_menu)
    bout_action = actions["bout_continuum"]

    assert bout_action.isEnabled() is False
    assert bout_action.shortcut().toString() == "Ctrl+Shift+K"
    assert "Bout-Visualizer (BV)" in bout_action.text().replace("&", "")
    win.close()


def test_dark_theme_vertical_rails_wider_x_and_shared_timeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dark dropdowns, vertical 28 px row tabs, X up to 16, and shared t=0 alignment."""
    ensure_qapp()
    cohort, buffers = make_fake_cohort_and_buffers()
    _patch_workers(monkeypatch, cohort, buffers)

    host_window = QtWidgets.QMainWindow()
    central = StubCentralWidget()
    host_window.setCentralWidget(central)
    dlg = BoutContinuumDialog(
        cast(Project, StubProject()),
        central_widget=cast(CentralWidget, central),
    )

    combos = dlg.findChildren(QtWidgets.QComboBox)
    assert combos
    assert all(isinstance(cb.view(), QtWidgets.QListView) for cb in combos)

    assert dlg.windowTitle() == "JABS - Bout-Visualizer (BV)"
    bv_colors = build_behavior_colors(cast(Project, StubProject()))
    main_colors = make_behavior_color_map(["BodyTwitch", "Startle", "HTR"])
    for beh_name, expected_qcolor in main_colors.items():
        assert bv_colors[beh_name].getRgb() == expected_qcolor.getRgb()
    assert bv_colors[MULTICLASS_NONE_BEHAVIOR].getRgb() == NOT_BEHAVIOR_COLOR.getRgb()

    dlg._on_cohort_loaded(cohort)
    dlg._on_clips_ready(buffers)

    dlg.controls_bar.set_view_mode("rows", emit_signal=True)
    dlg.controls_bar.set_grid_shape(3, 16, emit_signal=True)
    assert dlg.grid_panel.n_cols == 16
    assert len(dlg.grid_panel.row_tabs) == 3
    assert all(tab.width() <= 36 for tab in dlg.grid_panel.row_tabs)
    for row_idx in range(3):
        dlg.grid_panel.select_row_behavior(row_idx, "BodyTwitch")
    assert [tab.slice_suffix for tab in dlg.grid_panel.row_tabs] == ["1-5", "0", "0"]

    t0, t1 = dlg.tiles[0], dlg.tiles[1]
    t0.set_time_bounds(-0.8, 0.8)
    t1.set_time_bounds(-0.8, 0.8)
    assert dlg.controls_bar.status_text

    dlg.controls_bar.set_buffer_seconds(0.2, 1.4, emit_signal=True)
    assert dlg.view_state.window_cfg.pre_seconds == pytest.approx(0.2, abs=1e-6)
    assert dlg.view_state.window_cfg.post_seconds == pytest.approx(1.4, abs=1e-6)

    assert dlg.controls_bar.is_busy is True
    assert dlg.tiles[-1].is_loading is True
    dlg._on_clips_progress(2, len(buffers), buffers[:2])
    assert dlg.tiles[0].buffer is not None
    assert dlg.tiles[0].is_loading is False

    dlg._on_clips_ready(buffers)
    assert dlg.controls_bar.is_busy is False
    assert "Span " in dlg.controls_bar.status_text

    dlg.close()
    host_window.close()


def test_source_scope_three_way_bout_counts_and_empty_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Labels/Predictions/Both Source selector, bout counts on rails/combos, and empty preds."""
    ensure_qapp()
    cohort_lab, buffers_lab = make_fake_cohort_and_buffers()
    pred_records = [
        BoutRecord(
            bout_id=100 + idx,
            source="predicted",
            video=f"study_393.cage_{4000 + idx}.mp4",
            identity=0,
            behavior="HTR",
            class_name="HTR",
            is_positive=True,
            start_frame=20 + idx,
            end_frame=30 + idx,
            duration_frames=11,
            mean_pred_prob=0.82,
        )
        for idx in range(19)
    ] + [
        BoutRecord(
            bout_id=200 + idx,
            source="predicted",
            video=f"study_393.cage_{4100 + idx}.mp4",
            identity=0,
            behavior="Startle",
            class_name="Startle",
            is_positive=True,
            start_frame=40 + idx,
            end_frame=50 + idx,
            duration_frames=11,
            mean_pred_prob=0.76,
        )
        for idx in range(7)
    ]
    X_p = np.linspace(-1.5, 1.5, len(pred_records) * 4, dtype=np.float64).reshape(-1, 4)
    cohort_preds = ContinuumCohort(
        records=pred_records,
        X_std=X_p,
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=["HTR", "Startle"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    cohort_both = ContinuumCohort(
        records=list(cohort_lab.records) + pred_records,
        X_std=np.vstack([cohort_lab.X_std, X_p]),
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=["HTR", "Startle", "BodyTwitch"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    cohort_empty = ContinuumCohort(
        records=[],
        X_std=np.zeros((0, 0), dtype=np.float64),
        feature_names=[],
        available_classes=[],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    _patch_workers(monkeypatch, cohort_lab, buffers_lab)

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    dlg._on_cohort_loaded(cohort_lab)
    dlg._on_clips_ready(buffers_lab)
    assert dlg.controls_bar.selected_classes()[0] == "BodyTwitch"
    assert "Labels (10 bouts)" in dlg.controls_bar.status_text

    dlg.controls_bar.set_scope("preds_only", emit_signal=True)
    dlg._on_cohort_loaded(cohort_preds)
    dlg._on_clips_ready(buffers_lab)
    assert "Predictions (26 bouts)" in dlg.controls_bar.status_text

    dlg.controls_bar.set_view_mode("rows", emit_signal=True)
    dlg.controls_bar.set_grid_shape(5, 5, emit_signal=True)
    for row_idx in range(4):
        dlg.grid_panel.select_row_behavior(row_idx, "HTR")
    dlg.grid_panel.select_row_behavior(4, "Startle")
    assert [tab.display_label() for tab in dlg.grid_panel.row_tabs] == [
        "HTR  1-5/19",
        "HTR  6-10/19",
        "HTR  11-15/19",
        "HTR  16-19/19",
        "Startle (7)",
    ]

    dlg.controls_bar.set_scope("labeled_and_preds", emit_signal=True)
    dlg._on_cohort_loaded(cohort_both)
    dlg._on_clips_ready(buffers_lab)
    assert "Both (10 labels + 26 preds)" in dlg.controls_bar.status_text

    dlg.controls_bar.set_scope("preds_only", emit_signal=True)
    dlg._on_cohort_loaded(cohort_empty)
    assert "No predicted bouts found" in dlg.controls_bar.status_text
    dlg.close()


def test_dark_room_color_attenuation_row_badge_suppression_and_narrow_paint() -> None:
    """Verify quiet_class_color, row-context badge suppression, and collision-free tile painting."""
    ensure_qapp()
    surface = QtGui.QColor("#2B2B2B")
    assert quiet_class_color(QtGui.QColor("#FFFFFF"), surface=surface).red() < 160
    cyan = quiet_class_color(QtGui.QColor("#00FFFF"), surface=surface)
    assert cyan.green() < 160 and cyan.blue() < 160
    assert quiet_class_color(QtGui.QColor("#0056E5"), surface=surface).blue() >= 150

    _, buffers = make_fake_cohort_and_buffers(n_rows=1, n_cols=2)
    tile = BoutTileWidget(0)
    tile.set_buffer(buffers[0], QtGui.QColor("#00FF00"))
    tile.set_row_context(show_class_badge=False, row_behavior="BodyTwitch")
    assert tile.show_class_badge is False
    assert tile.row_behavior == "BodyTwitch"

    for width, height in ((124, 150), (260, 240)):
        tile.resize(width, height)
        tile.repaint()

    buffers[0].sample.record.class_name = "Startle"
    tile.update_class_visual(QtGui.QColor("#00FFFF"), deleted=False)
    tile.repaint()
    tile.close()


def test_context_menu_copy_bout_info_and_video_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Right-click Copy Bout Info and Copy Video Name match BALE TSV clipboard output."""
    ensure_qapp()
    cohort, buffers = make_fake_cohort_and_buffers()
    _patch_workers(monkeypatch, cohort, buffers)

    class _FakePoseDisplay:
        def identity_index_to_display(self, idx: int) -> str:
            return f"Animal M{10 + idx}"

    host_window = QtWidgets.QMainWindow()
    central = StubCentralWidget()
    host_window.setCentralWidget(central)
    dlg = BoutContinuumDialog(
        cast(Project, StubProject()),
        central_widget=cast(CentralWidget, central),
    )
    dlg._on_cohort_loaded(cohort)
    dlg._on_clips_ready(buffers)

    rec = buffers[0].sample.record
    ext_cache: dict[str, list[str] | None] = {}
    assert resolve_animal_id(cast(Project, StubProject()), rec.video, 0, ext_cache) == "0"

    central.loaded_video = Path(rec.video)
    central.pose_est = _FakePoseDisplay()
    expected_tsv = format_bout_tsv_row(rec.video, "M10", rec.start_frame, rec.end_frame)

    menu, dispatch = dlg.tiles[0]._build_context_menu()
    try:
        actions_by_text = {act.text(): act for act in menu.actions() if act.text()}
        assert "Copy Bout Info" in actions_by_text
        assert "Copy Video Name" in actions_by_text

        dispatch(actions_by_text["Copy Bout Info"])
        clipboard = QtWidgets.QApplication.clipboard()
        assert clipboard is not None
        assert clipboard.text() == expected_tsv
        assert "Animal M10" in dlg.controls_bar.status_text

        dispatch(actions_by_text["Copy Video Name"])
        assert clipboard.text() == rec.video
        assert dlg.controls_bar.status_text == f"Copied video name: {rec.video}"
    finally:
        menu.deleteLater()

    dlg.close()
    host_window.close()


def test_multiselect_batch_actions_and_filter_all_behaviors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Cmd/Shift/Cmd+A/Esc selection, batch relabel/copy/undo, and BALE Filter dropdown."""
    ensure_qapp()
    # 1. Pure selection helper covers Click, Cmd+Click toggle, Shift+Click range
    sel, anc = compute_next_selection({0}, 0, 3, [0, 1, 2, 3, 4], shift=True)
    assert sel == {0, 1, 2, 3} and anc == 0
    sel2, _ = compute_next_selection(sel, anc, 1, [0, 1, 2, 3, 4], ctrl_or_cmd=True)
    assert sel2 == {0, 2, 3}

    # 2. Bundle with a high-confusion Startle bout and a clean BodyTwitch bout
    bundle = make_ui_bundle(scope="labeled_only", n_per_class=8, classes=("BodyTwitch", "Startle"))
    bundle.diagnostics.confusion_scores[:] = 0.1
    bundle.diagnostics.confusion_scores[10] = 0.88
    bundle.diagnostics.oof_top_class[10] = "BodyTwitch"
    _, buffers = make_fake_cohort_and_buffers(n_rows=2, n_cols=5)
    _patch_workers(monkeypatch, bundle, buffers)

    batch_calls: list[dict[str, object]] = []

    class _BatchStack:
        def __init__(self) -> None:
            self.n = 0

        @property
        def can_undo(self) -> bool:
            return self.n > 0

        @property
        def can_redo(self) -> bool:
            return False

        def undo(self, _p: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            self.n -= 1
            return object()

        def redo(self, _p: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            self.n += 1
            return object()

    stack = _BatchStack()

    def _fake_batch_apply(_proj: object, _beh: str, items: list, **kwargs: object) -> object:
        batch_calls.append({"action": kwargs["batch_action"], "n": len(items)})
        stack.n += 1
        return object()

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_batch_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_batch_bout_edits", _fake_batch_apply
    )

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    dlg._on_cohort_loaded(bundle)
    dlg._on_clips_ready(buffers)

    # Cmd+A selects all 10 tiles, batch copy exports BALE TSV header + 10 rows
    dlg.keyPressEvent(
        QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress,
            Qt.Key.Key_A,
            Qt.KeyboardModifier.ControlModifier,
        )
    )
    assert len(dlg.view_state.selected_slots) == 10
    assert dlg.tiles[0].buffer is not None
    menu, dispatch = dlg.tiles[0]._build_context_menu()
    try:
        actions = {a.text(): a for a in menu.actions() if a.text()}
        assert "Copy Info for 10 Selected Bouts" in actions
        dispatch(actions["Copy Info for 10 Selected Bouts"])
    finally:
        menu.deleteLater()

    clipboard = QtWidgets.QApplication.clipboard()
    assert clipboard is not None
    lines = clipboard.text().splitlines()
    assert lines[0] == DEFAULT_BOUTS_TSV_HEADER
    assert len(lines) == 11
    assert format_bouts_tsv([], header=DEFAULT_BOUTS_TSV_HEADER) == DEFAULT_BOUTS_TSV_HEADER

    # Batch Flag (F) marks all 10 selected bouts, then Batch Relabel + single Undo
    _key_press(dlg, Qt.Key.Key_F)
    assert len(dlg.view_state.flagged_bouts) == 10
    dlg.grid_panel.batch_relabel_requested.emit("HTR")
    assert batch_calls[-1] == {"action": "set_behavior", "n": 10}
    assert all(buffers[s].sample.record.class_name == "HTR" for s in range(10))
    dlg._on_history_step(redo=False)
    assert buffers[0].sample.record.class_name == "BodyTwitch"
    assert buffers[5].sample.record.class_name == "Startle"

    # Esc collapses multi-selection back to 1
    _key_press(dlg, Qt.Key.Key_Escape)
    assert len(dlg.view_state.selected_slots) == 1

    # Filter counts stay scoped to chosen behavior without silent switching away
    dlg.controls_bar.set_view_mode("review", emit_signal=True)
    dlg.controls_bar.set_review_behavior("Startle", emit_signal=True)
    assert "Likely Mislabels (1)" in dlg.controls_bar._filter_combo.itemText(
        dlg.controls_bar._filter_combo.findData("likely_mislabel")
    )
    dlg.controls_bar.set_filter("likely_mislabel", emit_signal=True)
    assert dlg.view_state.filter_key == "likely_mislabel"
    assert dlg.controls_bar.review_behavior == "Startle"
    assert dlg.tiles[0].show_class_badge is False
    dlg.controls_bar.set_review_behavior(ALL_BEHAVIORS_KEY, emit_signal=True)
    assert dlg.tiles[0].show_class_badge is True

    dlg.controls_bar.set_review_behavior("BodyTwitch", emit_signal=True)
    assert dlg.controls_bar.review_behavior == "BodyTwitch"
    assert "Likely Mislabels (0)" in dlg.controls_bar._filter_combo.itemText(
        dlg.controls_bar._filter_combo.findData("likely_mislabel")
    )
    assert dlg.view_state.filter_key == "likely_mislabel"
    assert len(dlg.view_state.selected_slots) == 0
    assert "No BodyTwitch bouts match filter 'Likely Mislabels (0)'." in (
        dlg.playback_bar.selected_text
    )
    assert len(dlg.controls_bar.view_footnote) > 0
    dlg.close()


def test_partial_batch_write_failure_syncs_undo_and_tile_menu_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial OSError across multi-video batch syncs written videos, and deleted/pred menus uncheck."""
    ensure_qapp()
    rec_v1 = BoutRecord(
        bout_id=0,
        source="labeled",
        video="v1.mp4",
        identity=0,
        behavior="BodyTwitch",
        class_name="BodyTwitch",
        is_positive=True,
        start_frame=10,
        end_frame=20,
        duration_frames=11,
        mean_pred_prob=1.0,
    )
    rec_v2 = BoutRecord(
        bout_id=1,
        source="labeled",
        video="v2.mp4",
        identity=0,
        behavior="BodyTwitch",
        class_name="BodyTwitch",
        is_positive=True,
        start_frame=30,
        end_frame=40,
        duration_frames=11,
        mean_pred_prob=1.0,
    )
    rec_pred = BoutRecord(
        bout_id=2,
        source="predicted",
        video="v1.mp4",
        identity=0,
        behavior="Startle",
        class_name="Startle",
        is_positive=True,
        start_frame=60,
        end_frame=70,
        duration_frames=11,
        mean_pred_prob=0.82,
    )

    class _SyncStack:
        def __init__(self) -> None:
            self.items: list[list[str]] = []
            self.redos: list[list[str]] = []

        @property
        def can_undo(self) -> bool:
            return bool(self.items)

        @property
        def can_redo(self) -> bool:
            return bool(self.redos)

        def undo(self, _proj: object, on_video_labels_saved: object = None) -> None:
            vids = self.items.pop()
            if callable(on_video_labels_saved):
                for vid in vids:
                    on_video_labels_saved(vid, object())
            self.redos.append(vids)

    stack = _SyncStack()

    def _partial_fail_batch(
        _proj: object,
        _beh: str,
        _items: list,
        *,
        undo_stack: object = None,
        on_video_labels_saved: object = None,
        **_kw: object,
    ) -> None:
        if callable(on_video_labels_saved):
            on_video_labels_saved("v1.mp4", object())
        if undo_stack is not None:
            stack.items.append(["v1.mp4"])
        raise OSError("disk full on v2.mp4")

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_batch_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_batch_bout_edits", _partial_fail_batch
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning",
        lambda *_a, **kw: warnings.append(str(kw.get("message", ""))),
    )

    ctrl = RelabelController(cast(Project, StubProject()))
    parent = QtWidgets.QWidget()
    edited = ctrl.apply_batch_relabel([(0, rec_v1), (1, rec_v2)], "HTR", parent)
    assert len(edited) == 1
    assert rec_v1.class_name == "HTR"
    assert rec_v2.class_name == "BodyTwitch"
    assert ctrl.can_undo is True
    assert warnings and "1 video(s)" in warnings[0]

    undone = ctrl.undo(parent)
    assert len(undone) == 1
    assert rec_v1.class_name == "BodyTwitch"

    # Context menu checkmarks must clear for predicted or cleared tiles
    buf_pred = make_buffer_for_record(2, rec_pred, score=0.5)
    tile = BoutTileWidget(0)
    tile.set_relabel_options(["BodyTwitch", "Startle", "HTR"], can_undo=True, can_redo=False)
    tile.set_buffer(buf_pred, QtGui.QColor("#38BDF8"))
    menu_pred, _ = tile._build_context_menu()
    try:
        rel_sub = next(a.menu() for a in menu_pred.actions() if a.menu() is not None)
        assert not any(act.isChecked() for act in rel_sub.actions())
        clr_act = next(a for a in menu_pred.actions() if a.text() == "Clear Manual Label")
        assert clr_act.isEnabled() is False
    finally:
        menu_pred.deleteLater()

    buf_lab = make_buffer_for_record(0, rec_v1, score=0.5)
    tile.set_buffer(buf_lab, QtGui.QColor("#38BDF8"))
    tile.update_class_visual(QtGui.QColor("#38BDF8"), deleted=True)
    menu_del, _ = tile._build_context_menu()
    try:
        rel_sub2 = next(a.menu() for a in menu_del.actions() if a.menu() is not None)
        assert not any(act.isChecked() for act in rel_sub2.actions())
        clr_act2 = next(a for a in menu_del.actions() if a.text() == "Clear Manual Label")
        assert clr_act2.isEnabled() is False
    finally:
        menu_del.deleteLater()
    parent.close()


def test_bale_bv_bidirectional_linking_focus_signals_and_show_in_bale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BV emits focus/show-in-BALE signals and jumps to bouts requested from BALE."""
    ensure_qapp()
    bundle = make_ui_bundle(scope="labeled_only", n_per_class=6, classes=("BodyTwitch", "Startle"))
    _, buffers = make_fake_cohort_and_buffers(n_rows=2, n_cols=5)
    _patch_workers(monkeypatch, bundle, buffers)

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    dlg._on_cohort_loaded(bundle)
    dlg._on_clips_ready(buffers)

    focused: list[tuple[str, int, int, int]] = []
    shown_in_bale: list[tuple[str, int, int, int]] = []
    dlg.bout_focus_changed.connect(lambda v, i, s, e: focused.append((v, i, s, e)))
    dlg.show_in_bale_requested.connect(lambda v, i, s, e: shown_in_bale.append((v, i, s, e)))

    # Clicking tile emits bout_focus_changed
    dlg._on_tile_clicked(2, 0)
    r2 = buffers[2].sample.record
    assert focused == [(r2.video, int(r2.identity), int(r2.start_frame), int(r2.end_frame))]

    # Context menu "Show in BALE" emits show_in_bale_requested
    menu, dispatch = dlg.tiles[2]._build_context_menu()
    try:
        bale_act = next(a for a in menu.actions() if a.text() == "Show in BALE")
        dispatch(bale_act)
    finally:
        menu.deleteLater()
    assert shown_in_bale == [(r2.video, int(r2.identity), int(r2.start_frame), int(r2.end_frame))]

    # Incoming BALE selection selects visible tile without echoing bout_focus_changed
    r5 = buffers[5].sample.record
    before_len = len(focused)
    assert dlg.focus_bout_by_location(r5.video, r5.identity, r5.start_frame, r5.end_frame) is True
    assert dlg.view_state.selected_slot == 5
    assert len(focused) == before_len

    # Incoming BALE selection in Review mode pages to the bout across classes without echo
    dlg.controls_bar.set_view_mode("review", emit_signal=True)
    dlg.controls_bar.set_review_behavior("BodyTwitch", emit_signal=True)
    offscreen_startle = bundle.feature_matrix.records[9]
    assert (
        dlg.focus_bout_by_location(
            offscreen_startle.video,
            offscreen_startle.identity,
            offscreen_startle.start_frame,
            offscreen_startle.end_frame,
        )
        is True
    )
    assert dlg.controls_bar.review_behavior == "Startle"
    dlg.close()


def test_bookmarks_scope_and_open_bookmarks_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bookmarks / #Tags scope opens in Review mode and applies pending #tag filters."""
    ensure_qapp()
    base_bundle = make_ui_bundle(
        scope="bookmarks", n_per_class=4, classes=("BodyTwitch", "Startle")
    )
    recs = [
        replace(r, source="predicted" if i >= 4 else "labeled")
        for i, r in enumerate(base_bundle.feature_matrix.records)
    ]
    fm = replace(base_bundle.feature_matrix, records=recs)
    tags = tuple(
        ("r2_rare_mining", "r2_startle") if i >= 4 else ("check",) for i in range(len(recs))
    )
    bm_bundle = replace(base_bundle, feature_matrix=fm, comment_tags_by_bout=tags)
    _, buffers = make_fake_cohort_and_buffers(n_rows=2, n_cols=5)
    _patch_workers(monkeypatch, bm_bundle, buffers)

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    assert dlg.controls_bar._scope_combo.findData("bookmarks") >= 0

    dlg.open_bookmarks_view("tag:r2_rare_mining")
    assert dlg.view_state.scope == "bookmarks"
    assert dlg.view_state.view_mode == "review"

    dlg._on_cohort_loaded(bm_bundle)
    dlg._on_clips_ready(buffers[:4])

    assert dlg.controls_bar.review_behavior == ALL_BEHAVIORS_KEY
    assert dlg.view_state.filter_key == "tag:r2_rare_mining"
    assert str(dlg.controls_bar._filter_combo.currentData()) == "tag:r2_rare_mining"
    assert dlg.controls_bar._filter_combo.findData("unlabeled") >= 0

    # Switching behavior where active #tag has 0 bouts shows 0 clips and preserves #tag (0)
    dlg.controls_bar.set_review_behavior("BodyTwitch", emit_signal=True)
    assert dlg.view_state.filter_key == "tag:r2_rare_mining"
    assert str(dlg.controls_bar._filter_combo.currentData()) == "tag:r2_rare_mining"
    assert "#r2_rare_mining (0)" in dlg.controls_bar._filter_combo.currentText()
    assert len(dlg.view_state.selected_slots) == 0
    dlg.controls_bar.set_review_behavior(ALL_BEHAVIORS_KEY, emit_signal=True)
    assert dlg.view_state.filter_key == "tag:r2_rare_mining"

    # Switching back and re-selecting Bookmarks via combo switches to Review mode
    dlg._on_scope_changed("labeled_only")
    assert dlg.view_state.scope == "labeled_only"
    dlg._on_scope_changed("bookmarks")
    assert dlg.view_state.scope == "bookmarks"
    assert dlg.view_state.view_mode == "review"
    dlg.close()


def test_bottom_bar_relabel_dropdown_single_batch_blind_and_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bottom-bar Relabel dropdown mirrors context relabeling and guards Blind mode."""
    ensure_qapp()
    bundle = make_ui_bundle(scope="labeled_only", n_per_class=8, classes=("BodyTwitch", "Startle"))
    _, buffers = make_fake_cohort_and_buffers(n_rows=2, n_cols=5)
    _patch_workers(monkeypatch, bundle, buffers)

    class _FakeStack:
        def __init__(self) -> None:
            self.n = 0

        @property
        def can_undo(self) -> bool:
            return self.n > 0

        @property
        def can_redo(self) -> bool:
            return False

        def undo(self, _p: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            self.n -= 1
            return object()

        def redo(self, _p: object, on_video_labels_saved: object = None) -> object:
            _ = on_video_labels_saved
            self.n += 1
            return object()

    stack = _FakeStack()
    single_actions: list[str] = []
    batch_actions: list[tuple[str, int]] = []

    def _fake_apply_single(*_a: object, **kwargs: object) -> object:
        single_actions.append(str(kwargs.get("action", "")))
        stack.n += 1
        return object()

    def _fake_apply_batch(_p: object, _beh: str, items: list, **kwargs: object) -> object:
        batch_actions.append((str(kwargs.get("batch_action", "")), len(items)))
        stack.n += 1
        return object()

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_batch_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr("jabs.ui.continuum.relabel_controller.apply_bout_edit", _fake_apply_single)
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_batch_bout_edits", _fake_apply_batch
    )

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    pbar = dlg.playback_bar
    assert pbar.relabel_text == "Relabel"
    assert pbar.is_relabel_enabled is False

    dlg._on_cohort_loaded(bundle)
    dlg._on_clips_ready(buffers)

    # 1. Single bout selected -> active class checked, Clear enabled, dispatching relabels + Undo
    assert pbar.relabel_text == "Relabel"
    assert pbar.is_relabel_enabled is True
    assert buffers[0].sample.record.class_name == "BodyTwitch"
    menu, dispatch = pbar.build_relabel_menu()
    try:
        by_text = {a.text(): a for a in menu.actions() if a.text()}
        assert by_text["BodyTwitch"].isChecked() is True
        assert by_text["Startle"].isChecked() is False
        assert by_text["Clear Manual Label"].isEnabled() is True
        assert not by_text["BodyTwitch"].icon().isNull()
        dispatch(by_text["Startle"])
    finally:
        menu.deleteLater()
    assert buffers[0].sample.record.class_name == "Startle"
    assert len(single_actions) == 1
    assert pbar._undo_btn.isEnabled() is True

    # 2. Blind Mode -> button stays "Relabel" with zero checked class items
    dlg._set_blind_mode(True)
    assert pbar.relabel_text == "Relabel"
    menu_b, _ = pbar.build_relabel_menu()
    try:
        assert not any(a.isChecked() for a in menu_b.actions() if a.text())
    finally:
        menu_b.deleteLater()
    dlg._set_blind_mode(False)

    # 3. Multi-selection -> button shows "Relabel (10)", batch clear shows "(10 of 10)"
    dlg._select_all_visible()
    assert pbar.relabel_text == "Relabel (10)"
    menu_m, dispatch_m = pbar.build_relabel_menu()
    try:
        by_text_m = {a.text(): a for a in menu_m.actions() if a.text()}
        assert "Clear Manual Labels (10 of 10)" in by_text_m
        assert not any(a.isCheckable() and a.isChecked() for a in menu_m.actions())
        dispatch_m(by_text_m["Clear Manual Labels (10 of 10)"])
    finally:
        menu_m.deleteLater()
    assert batch_actions[-1] == ("clear_label", 10)
    assert pbar.is_relabel_enabled is True

    # 4. Empty selection disables the button
    dlg._apply_empty_selection("No matching bouts")
    assert pbar.relabel_text == "Relabel"
    assert pbar.is_relabel_enabled is False
    dlg.close()


def test_binary_second_behavior_targeting_and_neighbors_pill_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binary 2nd behavior routes cleanly to Startle/Not-Startle and Neighbors pill unchecks/exits."""
    ensure_qapp()

    class _TwoBehBinarySm:
        classifier_mode = ClassifierMode.BINARY
        behavior_names = ("HTR", "Startle")

    class _TwoBehBinaryProj:
        settings_manager = _TwoBehBinarySm()

    startle_recs = [
        BoutRecord(
            bout_id=i,
            source="labeled",
            video=f"v{i}.mp4",
            identity=0,
            behavior="Startle",
            class_name="Startle" if i % 2 == 0 else "Not-Startle",
            is_positive=(i % 2 == 0),
            start_frame=10 + i * 20,
            end_frame=18 + i * 20,
            duration_frames=9,
            mean_pred_prob=1.0,
        )
        for i in range(8)
    ]
    cohort, _ = make_fake_cohort_and_buffers(n_rows=2, n_cols=4)
    cohort = ContinuumCohort(
        records=startle_recs,
        X_std=cohort.X_std[:8],
        feature_names=cohort.feature_names,
        available_classes=["Startle", "Not-Startle"],
        is_multiclass=False,
        skipped_stale_cache_count=0,
    )
    buffers = [make_buffer_for_record(i, r) for i, r in enumerate(startle_recs)]
    _patch_workers(monkeypatch, cohort, buffers)

    central = StubCentralWidget()
    central.behavior = "Startle"
    dlg = BoutContinuumDialog(
        cast(Project, _TwoBehBinaryProj()),
        central_widget=cast(CentralWidget, central),
        initial_behavior="Startle",
    )
    assert dlg._relabel_ctrl.available_relabel_targets() == ["Startle", "Not-Startle"]
    dlg._on_cohort_loaded(cohort)
    dlg._on_clips_ready(buffers)

    # Enter Neighbors mode -> all 3 segmented mode pills must uncheck so clicking any exits
    dlg._on_tile_neighbors_requested(0)
    assert dlg.view_state.view_mode == "neighbors"
    assert dlg.controls_bar.active_mode == "neighbors"
    assert not any(btn.isChecked() for btn in dlg.controls_bar._mode_buttons.values())

    # Clicking Grid pill exits Neighbors mode directly into Grid ("rows")
    dlg.controls_bar._mode_buttons["rows"].click()
    assert dlg.view_state.view_mode == "rows"
    assert dlg.controls_bar._mode_buttons["rows"].isChecked() is True
    dlg.close()


def test_blind_mode_masks_row_tabs_context_checkmarks_and_axis_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind Mode conceals behavior names in VerticalRowTab, context menu checks, and banners."""
    ensure_qapp()
    tab = VerticalRowTab(1)
    tab.set_row_data(
        behavior_name="Startle",
        slice_suffix="1-5",
        accent_color=QtGui.QColor("#FF0000"),
        available_classes=["BodyTwitch", "Startle"],
        class_counts={"BodyTwitch": 8, "Startle": 12},
        color_for_class=lambda _c: QtGui.QColor("#FF0000"),
        blind=True,
    )
    assert "Startle" not in tab.display_label()
    assert tab.display_label() == "Row 2  1-5"
    assert "Startle" not in tab.toolTip()
    tab._open_behavior_menu()  # No-op when blind=True

    cohort, buffers = make_fake_cohort_and_buffers(n_rows=2, n_cols=4)
    _patch_workers(monkeypatch, cohort, buffers)
    tile = BoutTileWidget(0)
    tile.set_buffer(buffers[0], QtGui.QColor("#FF0000"))
    tile.set_relabel_options(["BodyTwitch", "Startle"], can_undo=False, can_redo=False)
    tile.set_blind(True)
    menu, _dispatch = tile._build_context_menu()
    try:
        rel_menu = next(a.menu() for a in menu.actions() if a.menu() is not None)
        assert not any(act.isChecked() for act in rel_menu.actions())
    finally:
        menu.deleteLater()

    sel = ContinuumSelectionResult(
        samples=[b.sample for b in buffers],
        class_a="BodyTwitch",
        class_b="Startle",
        mode="continuum",
        focus_band="border_zone",
        cohort_size_a=4,
        cohort_size_b=4,
        anchor_bout_index=None,
    )
    banner = format_axis_banner(sel, "shared_axis", lens_key="intrinsic", blind_mode=True)
    assert "BodyTwitch" not in banner and "Startle" not in banner
    assert "Blind" in banner

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    dlg._on_cohort_loaded(cohort)
    dlg._on_clips_ready(buffers)
    dlg._set_blind_mode(True)
    assert "Blind" in dlg.grid_panel._axis_banner.text()
    assert "BodyTwitch" not in dlg.grid_panel._axis_banner.text()
    dlg.close()


def test_cold_launch_show_in_bale_preserves_and_selects_target_bout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold-launch select_bout_by_location queues across initial refresh and selects row on finish."""
    ensure_qapp()
    bundle = make_ui_bundle(scope="labeled_only", n_per_class=4, classes=("BodyTwitch", "Startle"))
    target_rec = bundle.feature_matrix.records[5]
    proj_dir = tmp_path / "cold_bale"
    (proj_dir / "jabs" / "annotations").mkdir(parents=True)

    class _ColdSm:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names = ("BodyTwitch", "Startle")

        def is_video_excluded(self, _v: str) -> bool:
            return False

    cold_proj = SimpleNamespace(
        settings_manager=_ColdSm(),
        project_paths=SimpleNamespace(project_dir=proj_dir),
        video_manager=SimpleNamespace(
            videos=sorted({r.video for r in bundle.feature_matrix.records}),
            get_cached_pose_path=lambda _v: None,
            pose_path=lambda _v: None,
        ),
        prediction_manager=None,
    )

    monkeypatch.setattr(
        "jabs.ui.bale.dialog._ExplorerComputeTask",
        lambda *_a, **_kw: SimpleNamespace(
            signals=SimpleNamespace(
                finished=SimpleNamespace(connect=lambda _cb: None),
                error=SimpleNamespace(connect=lambda _cb: None),
                disconnect=lambda *_a: None,
            )
        ),
    )

    bale_dlg = BaleDialog(cast(Project, cold_proj))
    bale_dlg._init_refresh_timer.stop()
    bale_dlg._thread_pool = cast(QtCore.QThreadPool, SimpleNamespace(start=lambda _w: None))
    try:
        assert bale_dlg.is_closing is False
        assert bale_dlg.project is cold_proj
        assert bale_dlg._report is None

        # Cold launch while _report is None queues _reselect_bout_key_on_finish
        ok = bale_dlg.select_bout_by_location(
            target_rec.video,
            target_rec.identity,
            target_rec.start_frame,
            target_rec.end_frame,
            bring_to_front=True,
        )
        assert ok is True
        expected_key = (
            target_rec.video,
            int(target_rec.identity),
            int(target_rec.start_frame),
            int(target_rec.end_frame),
        )
        assert bale_dlg._reselect_bout_key_on_finish == expected_key

        # Triggering refresh_analysis() while _report is still None must preserve the queued key
        bale_dlg.refresh_analysis()
        assert bale_dlg._reselect_bout_key_on_finish == expected_key

        bale_dlg._proj_method = "pca"
        bale_dlg._queue_filter = "all"
        emb = compute_clustering_and_embedding(
            bundle.feature_matrix,
            bundle.diagnostics,
            space="classifier",
            subtype_scope="all_labeled",
            feature_lens="all",
            compute_tsne=False,
            compute_mds=False,
        )
        report = BaleReport(
            project_dir=str(proj_dir),
            behavior="BodyTwitch",
            is_multiclass=True,
            space="classifier",
            feature_matrix=bundle.feature_matrix,
            diagnostics=bundle.diagnostics,
            embedding=emb,
            cv_groups_count=2,
            jabs_threshold_met=True,
            dual_class_cv_met=True,
            timings_ms={"total_ms": 4.0},
            include_all_multiclass=True,
        )
        bale_dlg._on_analysis_finished(report, False)

        assert bale_dlg._reselect_bout_key_on_finish is None
        assert bale_dlg._selected_bout_idx == 5
        sel_rows = bale_dlg.table.selectionModel().selectedRows()
        assert sel_rows
        sel_it = bale_dlg.table.item(sel_rows[0].row(), 0)
        assert sel_it is not None and sel_it.data(Qt.ItemDataRole.UserRole) == 5
    finally:
        bale_dlg.close()


def test_relabel_controller_partial_batch_undo_and_redo_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial 2nd-video failure during undo/redo keeps failed video on source stack cleanly."""
    ensure_qapp()
    rec1 = BoutRecord(0, "labeled", "v1.mp4", 0, "Startle", "Startle", True, 10, 18, 9)
    rec2 = BoutRecord(1, "labeled", "v2.mp4", 0, "Startle", "Startle", True, 20, 28, 9)
    fail_on_v2 = True

    class _SplitStack:
        def __init__(self) -> None:
            self.undo_snaps: list[list[str]] = [["v1.mp4", "v2.mp4"]]
            self.redo_snaps: list[list[str]] = []

        @property
        def can_undo(self) -> bool:
            return bool(self.undo_snaps)

        @property
        def can_redo(self) -> bool:
            return bool(self.redo_snaps)

        def undo(self, _proj: object, on_video_labels_saved: object = None) -> object:
            vids = list(self.undo_snaps[-1])
            done: list[str] = []
            for v in vids:
                if fail_on_v2 and v == "v2.mp4":
                    self.undo_snaps[-1] = ["v2.mp4"]
                    self.redo_snaps.append(done)
                    raise OSError("disk full on v2.mp4 undo")
                if callable(on_video_labels_saved):
                    on_video_labels_saved(v, object())
                done.append(v)
            self.undo_snaps.pop()
            self.redo_snaps.append(done)
            return done

        def redo(self, _proj: object, on_video_labels_saved: object = None) -> object:
            vids = list(self.redo_snaps[-1])
            for v in vids:
                if callable(on_video_labels_saved):
                    on_video_labels_saved(v, object())
            self.redo_snaps.pop()
            self.undo_snaps.append(vids)
            return vids

    split_stack = _SplitStack()
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: split_stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning", lambda *_a, **_kw: None
    )
    ctrl = RelabelController(cast(Project, StubProject()))

    rec1.class_name = "BodyTwitch"
    rec1.behavior = "BodyTwitch"
    rec2.class_name = "BodyTwitch"
    rec2.behavior = "BodyTwitch"
    ctrl._undo_entries.append(
        [
            ContinuumUndoEntry(
                0,
                rec1,
                "labeled",
                "Startle",
                "Startle",
                True,
                False,
                "labeled",
                "BodyTwitch",
                "BodyTwitch",
                True,
                False,
            ),
            ContinuumUndoEntry(
                1,
                rec2,
                "labeled",
                "Startle",
                "Startle",
                True,
                False,
                "labeled",
                "BodyTwitch",
                "BodyTwitch",
                True,
                False,
            ),
        ]
    )

    parent = QtWidgets.QWidget()
    try:
        restored = ctrl.undo(parent)
        assert [e.record.video for e in restored] == ["v1.mp4"]
        assert rec1.class_name == "Startle"
        assert rec2.class_name == "BodyTwitch"
        assert [e.record.video for e in ctrl._undo_entries[-1]] == ["v2.mp4"]
        assert [e.record.video for e in ctrl._redo_entries[-1]] == ["v1.mp4"]
        # Redo v1.mp4 cleanly moves it back onto undo stack
        reapplied = ctrl.redo(parent)
        assert [e.record.video for e in reapplied] == ["v1.mp4"]
        assert rec1.class_name == "BodyTwitch"
    finally:
        parent.deleteLater()


def test_bv_workers_handle_pose_open_error_and_skip_unstarted_drain_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PoseOpenError emits worker error cleanly and shutdown does not leak unstarted runnables."""
    from jabs.continuum.clip_cache import ClipBufferCache
    from jabs.io.pose_estimation.errors import PoseOpenError
    from jabs.ui.continuum.worker_coordinator import _DRAINING_WORKERS, ContinuumWorkerCoordinator
    from jabs.ui.continuum.workers import ContinuumClipWorker, ContinuumCohortWorker

    ensure_qapp()
    monkeypatch.setattr(
        "jabs.ui.continuum.workers.load_cohort_bundle",
        lambda *_args, **_kw: (_ for _ in ()).throw(PoseOpenError(Path("bad.h5"), "bad h5")),
    )
    cw_err: list[tuple[int, str]] = []
    cohort_worker = ContinuumCohortWorker(
        7, cast(Project, StubProject()), "labeled_only", None, threading.Event()
    )
    cohort_worker.signals.error.connect(lambda rid, msg: cw_err.append((rid, msg)))
    assert not cohort_worker.has_started
    cohort_worker.run()
    assert cohort_worker.has_started
    assert len(cw_err) == 1 and cw_err[0][0] == 7 and "bad h5" in cw_err[0][1]

    monkeypatch.setattr(
        "jabs.ui.continuum.workers.extract_tile_buffers",
        lambda *_args, **_kw: (_ for _ in ()).throw(PoseOpenError(Path("clip.h5"), "bad clip h5")),
    )
    clip_err: list[tuple[int, str]] = []
    clip_worker = ContinuumClipWorker(
        8,
        cast(Project, StubProject()),
        [],
        "onset_12h",
        "onset",
        SimpleNamespace(pre_seconds=0.2, post_seconds=0.2),  # type: ignore[arg-type]
        ClipBufferCache(),
        threading.Event(),
    )
    clip_worker.signals.error.connect(lambda rid, msg: clip_err.append((rid, msg)))
    clip_worker.run()
    assert clip_worker.has_started
    assert len(clip_err) == 1 and clip_err[0][0] == 8 and "bad clip h5" in clip_err[0][1]

    coord = ContinuumWorkerCoordinator(cast(Project, StubProject()), ClipBufferCache())
    unstarted = ContinuumCohortWorker(
        9, cast(Project, StubProject()), "labeled_only", None, threading.Event()
    )
    coord._active_workers[9] = unstarted
    monkeypatch.setattr(coord._pool, "waitForDone", lambda _ms: False)
    _DRAINING_WORKERS.clear()
    try:
        assert coord.shutdown() is False
        assert unstarted not in _DRAINING_WORKERS
    finally:
        _DRAINING_WORKERS.clear()
        coord.deleteLater()


def test_wire_bale_continuum_link_deduplicates_across_reopens() -> None:
    """Reopening BALE or BV disconnects prior signals and avoids duplicate slot invocations."""
    from jabs.ui.main_window.menu_handlers import MenuHandlers

    ensure_qapp()

    class _SignalHost(QtCore.QObject):
        bout_focus_changed = QtCore.Signal(str, int, int, int)
        show_in_bale_requested = QtCore.Signal(str, int, int, int)

        def __init__(self, project: object) -> None:
            super().__init__()
            self.project = project
            self.is_closing = False
            self.focus_calls: list[tuple[str, int, int, int]] = []

        def select_bout_by_location(
            self, video: str, ident: int, s: int, e: int, *, bring_to_front: bool = False
        ) -> bool:
            self.focus_calls.append((video, ident, s, e))
            return True

        def focus_bout_by_location(self, video: str, ident: int, s: int, e: int) -> bool:
            self.focus_calls.append((video, ident, s, e))
            return True

    proj = object()
    bv = _SignalHost(proj)
    bale1 = _SignalHost(proj)
    bale2 = _SignalHost(proj)
    win = SimpleNamespace(_bale_dialog=bale1, continuum_dialog=bv)
    handlers = MenuHandlers.__new__(MenuHandlers)
    handlers.window = win
    handlers._bale_bv_linked_pair = None

    handlers._wire_bale_continuum_link()
    win._bale_dialog = bale2
    handlers._wire_bale_continuum_link()

    bv.bout_focus_changed.emit("v.mp4", 0, 10, 20)
    assert len(bale1.focus_calls) == 0
    assert len(bale2.focus_calls) == 1

    bv2 = _SignalHost(proj)
    win.continuum_dialog = bv2
    handlers._wire_bale_continuum_link()
    bale2.bout_focus_changed.emit("v.mp4", 0, 30, 40)
    assert len(bv.focus_calls) == 0
    assert len(bv2.focus_calls) == 1

    bv.deleteLater()
    bv2.deleteLater()
    bale1.deleteLater()
    bale2.deleteLater()


def test_relabel_controller_catches_pose_open_error_and_dialog_shows_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RelabelController catches PoseOpenError on undo, and BV shows Refresh after edits."""
    from jabs.io.pose_estimation.errors import PoseOpenError

    ensure_qapp()
    rec = BoutRecord(0, "labeled", "v1.mp4", 0, "HTR", "HTR", True, 10, 18, 9)

    class _ErrStack:
        can_undo = True
        can_redo = False

        def undo(self, _proj: object, on_video_labels_saved: object = None) -> None:
            raise PoseOpenError(Path("v1.h5"), "pose missing during undo")

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: _ErrStack()
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning", lambda *_a, **_kw: None
    )
    ctrl = RelabelController(cast(Project, StubProject()))
    ctrl._undo_entries.append(
        [
            ContinuumUndoEntry(
                0,
                rec,
                "labeled",
                "Startle",
                "Startle",
                True,
                False,
                "labeled",
                "HTR",
                "HTR",
                True,
                False,
            )
        ]
    )
    parent = QtWidgets.QWidget()
    try:
        assert ctrl.undo(parent) == []
        assert len(ctrl._undo_entries) == 1
    finally:
        parent.deleteLater()

    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    try:
        cohort, bufs = make_fake_cohort_and_buffers(n_rows=1, n_cols=2)
        dlg._cohort = cohort
        dlg._buffers_by_slot = dict(enumerate(bufs[:2]))
        assert dlg._controls_bar._refresh_banner_btn.isHidden()
        monkeypatch.setattr(dlg._relabel_ctrl, "apply_relabel", lambda *_a, **_kw: True)
        dlg._on_tile_edit([0], "HTR")
        assert not dlg._controls_bar._refresh_banner_btn.isHidden()
    finally:
        dlg.close()


def test_batch_sync_failure_preserves_undo_stack_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If sync_external_video_labels raises before push, no phantom undo step is recorded."""
    ensure_qapp()
    rec_v0 = BoutRecord(0, "labeled", "v0.mp4", 0, "BodyTwitch", "BodyTwitch", True, 10, 15, 6)
    rec_v1 = BoutRecord(1, "labeled", "v1.mp4", 0, "BodyTwitch", "BodyTwitch", True, 20, 25, 6)

    class _SyncStack:
        def __init__(self) -> None:
            self.undo_calls = 0

        @property
        def can_undo(self) -> bool:
            return self.undo_calls > 0

        @property
        def can_redo(self) -> bool:
            return False

    fake_stack = _SyncStack()

    class _FailingCentral:
        loaded_video = None
        pose_est = None
        labels_modified = SimpleNamespace(emit=lambda: None)

        def sync_external_video_labels(self, video_name: str, _labels: object) -> None:
            raise RuntimeError(f"sync failed for {video_name}")

    def _apply_batch(
        _proj: object,
        _beh: str,
        _items: list,
        *,
        on_video_labels_saved: object = None,
        **_kw: object,
    ) -> BatchEditSnapshot:
        if callable(on_video_labels_saved):
            on_video_labels_saved("v0.mp4", object())
        return BatchEditSnapshot(description="unreachable", snapshots=[], videos_written=[])

    warnings: list[str] = []
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: fake_stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_batch_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_batch_bout_edits", _apply_batch
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning",
        lambda *_a, **kw: warnings.append(str(kw.get("message", ""))),
    )

    ctrl = RelabelController(
        cast(Project, StubProject()),
        central_widget=cast("CentralWidget", _FailingCentral()),
    )
    parent = QtWidgets.QWidget()
    try:
        edited = ctrl.apply_batch_relabel([(0, rec_v0), (1, rec_v1)], "HTR", parent)
        assert edited == []
        assert len(ctrl._undo_entries) == 0
        assert ctrl.can_undo is False
        assert rec_v0.class_name == "BodyTwitch"
        assert warnings and "sync failed for v0.mp4" in warnings[0]
    finally:
        parent.deleteLater()


def test_bv_undo_preserved_across_scope_reload_and_external_edit_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undo persists across cohort reloads, clears on external JABS edit, and blocks conflicts."""
    ensure_qapp()
    warnings: list[str] = []
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.MessageDialog.warning",
        lambda *_a, **kw: warnings.append(str(kw.get("title", ""))),
    )

    class _MemUndoStack:
        def __init__(self, **_kw: object) -> None:
            self.undo_items: list[str] = []
            self.redo_items: list[str] = []
            self.raise_conflict = False

        @property
        def can_undo(self) -> bool:
            return bool(self.undo_items)

        @property
        def can_redo(self) -> bool:
            return bool(self.redo_items)

        def undo(self, _proj: object, on_video_labels_saved: object = None) -> str:
            if self.raise_conflict:
                raise UndoConflictError("external edit detected")
            vid = self.undo_items.pop()
            if callable(on_video_labels_saved):
                on_video_labels_saved(vid, object())
            self.redo_items.append(vid)
            return vid

        def redo(self, _proj: object, on_video_labels_saved: object = None) -> str:
            vid = self.redo_items.pop()
            if callable(on_video_labels_saved):
                on_video_labels_saved(vid, object())
            self.undo_items.append(vid)
            return vid

    stack = _MemUndoStack()

    def _ok_edit(
        _proj: object,
        _beh: str,
        *,
        video: str,
        on_video_labels_saved: object = None,
        **_kw: object,
    ) -> object:
        stack.undo_items.append(video)
        if callable(on_video_labels_saved):
            on_video_labels_saved(video, object())
        return object()

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.BaleUndoStack", lambda *_a, **_kw: stack
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr("jabs.ui.continuum.relabel_controller.apply_bout_edit", _ok_edit)

    cw = StubCentralWidget()
    dlg = BoutContinuumDialog(
        cast(Project, StubProject()), central_widget=cast("CentralWidget", cw)
    )
    try:
        lab_bundle = make_ui_bundle(scope="labeled_only")
        dlg._on_cohort_loaded(lab_bundle)
        target = dlg._cohort.records[0]
        orig_cls = target.class_name
        new_cls = "Startle" if orig_cls != "Startle" else "HTR"
        assert dlg._relabel_ctrl.apply_relabel(0, target, new_cls, dlg) is True
        dlg._sync_undo_redo_ui()
        assert dlg._relabel_ctrl.can_undo is True
        assert dlg._playback_bar._undo_btn.isEnabled() is True

        # Reload with fresh records / shifted bout_id while preserving Undo
        assert dlg._cohort is not None
        base_cohort = dlg._cohort
        other = BoutRecord(0, "predicted", "other.mp4", 0, "HTR", "HTR", True, 5, 10, 6)
        reloaded_target = replace(target, bout_id=42, class_name=new_cls, behavior=new_cls)
        mixed_records = [other, reloaded_target, *base_cohort.records[1:]]
        for i, rec in enumerate(mixed_records):
            mixed_records[i] = replace(rec, bout_id=i)
        mixed_cohort = ContinuumCohort(
            records=mixed_records,
            X_std=np.vstack([base_cohort.X_std[:1], base_cohort.X_std]),
            feature_names=list(base_cohort.feature_names),
            available_classes=list(base_cohort.available_classes),
            is_multiclass=base_cohort.is_multiclass,
            skipped_stale_cache_count=0,
        )
        dlg._on_cohort_loaded(mixed_cohort)
        assert dlg._relabel_ctrl.can_undo is True
        assert dlg._playback_bar._undo_btn.isEnabled() is True

        # Live undo & redo mutate the remapped reloaded record in mixed_cohort
        dlg._on_history_step(redo=False)
        assert mixed_records[1].class_name == orig_cls
        assert dlg._relabel_ctrl.can_redo is True
        dlg._on_history_step(redo=True)
        assert mixed_records[1].class_name == new_cls

        # Reload into a scope lacking the edited bout: undo detaches cleanly without bout_id clash
        pred_rec = replace(other, bout_id=0)
        pred_cohort = ContinuumCohort(
            records=[pred_rec],
            X_std=base_cohort.X_std[:1],
            feature_names=list(base_cohort.feature_names),
            available_classes=list(base_cohort.available_classes),
            is_multiclass=base_cohort.is_multiclass,
            skipped_stale_cache_count=0,
        )
        dlg._on_cohort_loaded(pred_cohort)
        assert dlg._relabel_ctrl.can_undo is True
        dlg._on_history_step(redo=False)
        assert pred_rec.class_name == "HTR"
        assert "not in current view" in dlg._controls_bar._status_label.text()

        # Re-apply onto mixed_cohort, then verify external signal keeps valid Undo & shows Refresh
        dlg._on_cohort_loaded(mixed_cohort)
        dlg._on_history_step(redo=True)
        assert dlg._relabel_ctrl.can_undo is True
        dlg._controls_bar.set_refresh_visible(False)
        dlg._on_external_labels_modified()
        assert dlg._relabel_ctrl.can_undo is True
        assert dlg._playback_bar._undo_btn.isEnabled() is True
        assert not dlg._controls_bar._refresh_banner_btn.isHidden()

        # Verify UndoConflictError from BaleUndoStack clears stale history and notifies user
        dlg._on_cohort_loaded(lab_bundle)
        rec_b = dlg._cohort.records[1]
        assert dlg._relabel_ctrl.apply_relabel(1, rec_b, "HTR", dlg) is True
        stack.raise_conflict = True
        assert dlg._relabel_ctrl.undo(dlg) == []
        assert dlg._relabel_ctrl.can_undo is False
        assert "Undo Blocked" in warnings
    finally:
        dlg.close()


def test_invalidate_cohort_cache_supersedes_inflight_cohort_worker_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache invalidation cancels/drops an active cohort load without killing clip extraction."""
    from jabs.continuum.clip_cache import ClipBufferCache
    from jabs.ui.continuum.worker_coordinator import ContinuumWorkerCoordinator
    from jabs.ui.continuum.workers import ContinuumClipWorker, ContinuumCohortWorker

    ensure_qapp()
    started: list[object] = []

    class _NoopPool:
        def __init__(self, _parent: object = None) -> None:
            self.max_threads = 1

        def setMaxThreadCount(self, count: int) -> None:
            self.max_threads = count

        def start(self, worker: object) -> None:
            started.append(worker)

        def clear(self) -> None:
            pass

        def waitForDone(self, _ms: int) -> bool:
            return True

    monkeypatch.setattr("jabs.ui.continuum.worker_coordinator.QtCore.QThreadPool", _NoopPool)
    coord = ContinuumWorkerCoordinator(cast(Project, StubProject()), ClipBufferCache())
    cancelled_events: list[bool] = []
    ready_bundles: list[object] = []
    coord.worker_cancelled.connect(lambda: cancelled_events.append(True))
    coord.cohort_ready.connect(lambda b: ready_bundles.append(b))

    assert coord.start_cohort_load("labeled_only") is False
    inflight_req = coord.request_id
    inflight_worker = coord._active_workers[inflight_req]
    assert isinstance(inflight_worker, ContinuumCohortWorker)
    old_cancel = coord._cancel_event
    assert old_cancel is not None and not old_cancel.is_set()

    # Invalidate while cohort worker is in flight -> cancels, advances req_id, emits cancelled
    coord.invalidate_cohort_cache()
    assert old_cancel.is_set()
    assert coord.request_id == inflight_req + 1
    assert cancelled_events == [True]

    # Late delivery of pre-edit bundle is dropped (not cached, not emitted)
    stale_bundle = make_ui_bundle(scope="labeled_only")
    coord._on_cohort_worker_finished(inflight_req, stale_bundle)
    assert ready_bundles == []
    assert "labeled_only" not in coord._bundle_cache

    # An in-flight clip worker is NOT cancelled by invalidate_cohort_cache()
    clip_req = coord.start_clip_extraction(
        [],
        alignment_mode="onset_12h",
        sync_mode="onset",
        window_cfg=SimpleNamespace(pre_seconds=0.2, post_seconds=0.2),  # type: ignore[arg-type]
    )
    clip_worker = coord._active_workers[clip_req]
    assert isinstance(clip_worker, ContinuumClipWorker)
    clip_cancel = coord._cancel_event
    coord.invalidate_cohort_cache()
    assert coord.request_id == clip_req
    assert clip_cancel is not None and not clip_cancel.is_set()


def test_relabel_controller_caches_multiclass_cv_counts() -> None:
    """RelabelController scans project.counts once per class and refreshes only edited videos."""
    ensure_qapp()
    calls = {"counts": 0, "load_counts": 0}

    class _CountingSm:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names = ("BodyTwitch", "Head_Axial_Shake")
        cv_grouping_strategy = None
        cv_grouping_regex = None

        def is_video_excluded(self, _v: str) -> bool:
            return False

    class _CountingProj:
        training_label_filter = object()

        settings_manager = _CountingSm()

        def counts(
            self, _beh: str, _label_filter: object = None
        ) -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
            calls["counts"] += 1
            assert _label_filter is self.training_label_filter
            return {"v1.mp4": {0: {"fragmented_frame_counts": (20, 0)}}}

        def load_counts(
            self, _vid: str, _beh: str, label_filter: object = None
        ) -> dict[int, dict[str, tuple[int, int]]]:
            if label_filter is self.training_label_filter:
                calls["load_counts"] += 1
            return {0: {"fragmented_frame_counts": (25, 0)}}

    ctrl = RelabelController(cast(Project, _CountingProj()))
    c1 = ctrl._get_mc_counts_cache()
    assert c1 is not None
    # 3 classes: None, BodyTwitch, Head_Axial_Shake
    assert calls["counts"] == 3

    c2 = ctrl._get_mc_counts_cache()
    assert c2 is c1
    assert calls["counts"] == 3

    ctrl._refresh_cached_video_counts("v1.mp4")
    assert calls["load_counts"] == 3
    assert c1["BodyTwitch"]["v1.mp4"][0]["fragmented_frame_counts"] == (25, 0)

    ctrl.invalidate_cv_counts_cache()
    ctrl._get_mc_counts_cache()
    assert calls["counts"] == 6


def test_bv_cohort_progress_updates_busy_label_and_drops_stale_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cohort progress relays through coordinator, drops stale/closing events, and cancels."""
    ensure_qapp()
    monkeypatch.setattr(
        "jabs.ui.continuum.worker_coordinator.ContinuumWorkerCoordinator.start_cohort_load",
        lambda *_a, **_kw: False,
    )
    dlg = BoutContinuumDialog(cast(Project, StubProject()))
    try:
        active_req = dlg._coordinator.next_request_id()
        dlg._coordinator._on_cohort_worker_progress(active_req - 1, "poses", 1, 10)
        dlg._coordinator._on_cohort_worker_progress(active_req, "poses", 40, 100)
        assert "40/100" in dlg.controls_bar._busy_label.text()
        dlg._coordinator._on_cohort_worker_progress(active_req, "features", 80, 120)
        assert "80/120" in dlg.controls_bar._busy_label.text()
        dlg._coordinator._on_cohort_worker_progress(active_req, "diagnostics", 0, 1)
        assert "diagnostics" in dlg.controls_bar._busy_label.text().lower()

        dlg._is_closing = True
        dlg._on_cohort_progress("poses", 99, 100)
        assert "99/100" not in dlg.controls_bar._busy_label.text()
        dlg._is_closing = False
    finally:
        dlg.close()

    # Mid-flight cancelled ContinuumCohortWorker emits cancelled (never finished)
    cancel_ev = threading.Event()
    finished_ids: list[int] = []
    cancelled_ids: list[int] = []

    def _fake_load(
        _proj: object,
        *,
        scope: str,
        behavior: str | None,
        cancel_check: object,
        on_progress: object,
    ) -> object:
        if callable(on_progress):
            on_progress("features", 1, 4)
        cancel_ev.set()
        return object()

    monkeypatch.setattr("jabs.ui.continuum.workers.load_cohort_bundle", _fake_load)
    worker = ContinuumCohortWorker(
        7, cast(Project, StubProject()), "labeled_only", None, cancel_ev
    )
    worker.signals.finished.connect(lambda rid, _b: finished_ids.append(rid))
    worker.signals.cancelled.connect(lambda rid: cancelled_ids.append(rid))
    worker.run()
    assert finished_ids == []
    assert cancelled_ids == [7]


def test_relabel_controller_binary_cv_counts_cache_refresh_and_invalidation() -> None:
    """Binary CV count cache refreshes one video, drops excluded videos, and clears on errors."""
    ensure_qapp()
    calls = {"counts": 0, "load_counts": 0}
    state = {"excluded": False, "mode": "ok"}

    class _BinSm:
        classifier_mode = ClassifierMode.BINARY
        behavior_names = ("HTR",)
        cv_grouping_strategy = None
        cv_grouping_regex = None

        def is_video_excluded(self, _v: str) -> bool:
            return state["excluded"]

    class _BinProj:
        training_label_filter = object()

        settings_manager = _BinSm()

        def counts(
            self, _beh: str, _label_filter: object = None
        ) -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
            calls["counts"] += 1
            assert _label_filter is self.training_label_filter
            return {
                "v1.mp4": {0: {"fragmented_frame_counts": (10, 5)}},
                "v2.mp4": {0: {"fragmented_frame_counts": (8, 4)}},
            }

        def load_counts(self, _vid: str, _beh: str, label_filter: object = None) -> object:
            if label_filter is self.training_label_filter:
                calls["load_counts"] += 1
            if state["mode"] == "error":
                raise OSError("disk read failed")
            if state["mode"] == "bad_type":
                return ["not", "a", "dict"]
            return {0: {"fragmented_frame_counts": (12, 6)}}

    ctrl = RelabelController(cast(Project, _BinProj()), target_behavior="HTR")
    c1 = ctrl._get_binary_counts_cache("HTR")
    assert c1 is not None and calls["counts"] == 1
    assert c1[("v1.mp4", 0)] == (10, 5)
    assert ctrl._get_binary_counts_cache("HTR") is c1
    assert calls["counts"] == 1

    # Single-video refresh updates only v1.mp4
    ctrl._refresh_cached_video_counts("v1.mp4")
    assert calls["load_counts"] == 1
    assert c1[("v1.mp4", 0)] == (12, 6)
    assert c1[("v2.mp4", 0)] == (8, 4)

    # Excluded video is removed without calling load_counts
    state["excluded"] = True
    ctrl._refresh_cached_video_counts("v1.mp4")
    assert calls["load_counts"] == 1
    assert ("v1.mp4", 0) not in c1
    assert ("v2.mp4", 0) in c1

    # IO error invalidates cache for that behavior without mutating v2 prematurely
    state["excluded"] = False
    state["mode"] = "error"
    ctrl._refresh_cached_video_counts("v2.mp4")
    assert "HTR" not in ctrl._binary_counts_cache

    # Non-dict load_counts invalidates cache cleanly
    c2 = ctrl._get_binary_counts_cache("HTR")
    assert c2 is not None and calls["counts"] == 2
    state["mode"] = "bad_type"
    ctrl._refresh_cached_video_counts("v2.mp4")
    assert "HTR" not in ctrl._binary_counts_cache


def test_relabel_controller_binary_old_beh_and_empty_batch_no_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binary relabel uses default_beh for CV checks; empty batch skips labels_modified."""
    ensure_qapp()
    seen_cv_behaviors: list[str] = []

    def _spy_cv_impact(
        _proj: object,
        behavior: str,
        *_args: object,
        **_kwargs: object,
    ) -> CVGroupImpact:
        seen_cv_behaviors.append(behavior)
        return CVGroupImpact(5, 5, True, True, True, True, True, None)

    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_cv_group_impact",
        _spy_cv_impact,
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_bout_edit",
        lambda *_a, **_kw: object(),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.evaluate_batch_cv_group_impact",
        lambda *_a, **_kw: CVGroupImpact(5, 5, True, True, True, True, True, None),
    )
    monkeypatch.setattr(
        "jabs.ui.continuum.relabel_controller.apply_batch_bout_edits",
        lambda *_a, **_kw: BatchEditSnapshot(description="noop", snapshots=[], videos_written=[]),
    )

    cw = StubCentralWidget()
    parent = QtWidgets.QWidget()
    proj = StubBinaryProject()
    ctrl = RelabelController(
        cast(Project, proj),
        central_widget=cast("CentralWidget", cw),
        target_behavior="HTR",
    )
    rec = BoutRecord(0, "labeled", "v1.mp4", 0, "Other", "Other", True, 5, 10, 6)
    try:
        assert ctrl.apply_relabel(0, rec, "Not-HTR", parent) is True
        assert seen_cv_behaviors == ["HTR"]

        empty_proj = SimpleNamespace(
            settings_manager=SimpleNamespace(
                classifier_mode=ClassifierMode.BINARY,
                behavior_names=[],
            )
        )
        empty_ctrl = RelabelController(cast(Project, empty_proj))
        assert empty_ctrl.apply_relabel(0, rec, "Not-HTR", parent) is False

        broadcast_calls = 0

        def _count_broadcast() -> None:
            nonlocal broadcast_calls
            broadcast_calls += 1

        monkeypatch.setattr(ctrl, "_broadcast_labels_modified", _count_broadcast)
        assert (
            ctrl._run_batch_edit(
                [(0, rec)],
                batch_action="set_behavior",
                target_behavior="HTR",
                is_positive=True,
                parent=parent,
                failure_title="Batch Relabel Failed",
            )
            == []
        )
        assert broadcast_calls == 0
    finally:
        parent.close()


def test_relabel_controller_invalidates_on_exclusion_and_behavior_change() -> None:
    """Changing video exclusions or behavior list invalidates cached CV counts automatically."""
    ensure_qapp()
    calls = {"counts": 0}
    state: dict[str, object] = {
        "excluded": set(),
        "behaviors": ["Walk"],
    }

    class _Sm:
        classifier_mode = ClassifierMode.MULTICLASS
        cv_grouping_strategy = None
        cv_grouping_regex = None

        @property
        def behavior_names(self) -> list[str]:
            """Return mutable behavior list."""
            return list(cast(list[str], state["behaviors"]))

        def is_video_excluded(self, vid: str) -> bool:
            """Return whether ``vid`` is currently excluded."""
            return vid in cast(set[str], state["excluded"])

    class _Proj:
        training_label_filter = None

        settings_manager = _Sm()
        video_manager = SimpleNamespace(videos=["v1.mp4", "v2.mp4"])

        def counts(
            self, beh: str, _label_filter: object = None
        ) -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
            """Return synthetic fragmented counts per behavior."""
            calls["counts"] += 1
            if beh == "Run":
                return {"v1.mp4": {0: {"fragmented_frame_counts": (25, 0)}}}
            return {
                "v1.mp4": {0: {"fragmented_frame_counts": (10, 5)}},
                "v2.mp4": {0: {"fragmented_frame_counts": (8, 4)}},
            }

    proj = _Proj()
    ctrl = RelabelController(cast(Project, proj), target_behavior="Walk")

    # Fill multi-class cache
    mc1 = ctrl._get_mc_counts_cache()
    assert mc1 is not None
    assert set(mc1) == {MULTICLASS_NONE_BEHAVIOR, "Walk"}
    assert "v2.mp4" in mc1["Walk"]
    initial_calls = calls["counts"]

    # Repeated call hits cache
    assert ctrl._get_mc_counts_cache() is mc1
    assert calls["counts"] == initial_calls

    # Excluding v2.mp4 invalidates cache on next lookup
    cast(set[str], state["excluded"]).add("v2.mp4")
    mc2 = ctrl._get_mc_counts_cache()
    assert mc2 is not None and mc2 is not mc1
    assert "v2.mp4" not in mc2["Walk"]
    calls_after_excl = calls["counts"]

    # Re-including v2.mp4 invalidates cache and reloads v2.mp4
    cast(set[str], state["excluded"]).discard("v2.mp4")
    mc3 = ctrl._get_mc_counts_cache()
    assert mc3 is not None and calls["counts"] > calls_after_excl
    assert "v2.mp4" in mc3["Walk"]

    # Adding a new behavior invalidates cache so it is loaded instead of counted as 0
    cast(list[str], state["behaviors"]).append("Run")
    mc4 = ctrl._get_mc_counts_cache()
    assert mc4 is not None and "Run" in mc4
    assert mc4["Run"]["v1.mp4"][0]["fragmented_frame_counts"] == (25, 0)

    # _binary_baseline also filters out excluded videos from precomputed_track_counts
    cast(set[str], state["excluded"]).add("v2.mp4")
    bin_base = _binary_baseline(
        cast(Project, proj),
        "Walk",
        {("v1.mp4", 0): (25, 25), ("v2.mp4", 0): (25, 25)},
    )
    assert ("v1.mp4", 0) in bin_base.track_counts
    assert ("v2.mp4", 0) not in bin_base.track_counts
    assert bin_base.groups == 1


def test_bv_invalidates_cache_on_external_sync_but_ignores_own_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real CentralWidget.sync_external_video_labels invalidates BV caches except on self-sync."""
    ensure_qapp()
    proj = StubProject()

    class _SyncCW(QtCore.QObject):
        labels_modified = QtCore.Signal()
        external_labels_synced = QtCore.Signal(str)

        def __init__(self) -> None:
            """Initialize minimal attributes used by CentralWidget.sync_external_video_labels."""
            super().__init__()
            self._project = proj
            self._loaded_video = None
            self._counts = None
            self._none_counts = None

        def set_train_button_enabled_state(self) -> None:
            """No-op Train button update for offscreen test."""

        def sync_external_video_labels(
            self, video_name: str, updated_labels: object = None
        ) -> None:
            """Invoke the real CentralWidget.sync_external_video_labels implementation."""
            CentralWidget.sync_external_video_labels(
                cast("CentralWidget", self), video_name, cast("VideoLabels | None", updated_labels)
            )

    cohort, buffers = make_fake_cohort_and_buffers()
    _patch_workers(monkeypatch, cohort, buffers)
    cw = _SyncCW()
    dlg = BoutContinuumDialog(cast(Project, proj), central_widget=cast("CentralWidget", cw))
    cohort_invalidations = 0
    orig_invalidate_cohort = dlg._coordinator.invalidate_cohort_cache

    def _spy_invalidate_cohort(*, cancel_inflight: bool = True) -> None:
        """Count coordinator cohort-cache invalidations."""
        nonlocal cohort_invalidations
        cohort_invalidations += 1
        orig_invalidate_cohort(cancel_inflight=cancel_inflight)

    monkeypatch.setattr(dlg._coordinator, "invalidate_cohort_cache", _spy_invalidate_cohort)
    try:
        QtWidgets.QApplication.processEvents()
        # Seed both binary and multi-class caches
        dlg._relabel_ctrl._binary_counts_cache["HTR"] = {("v1.mp4", 0): (10, 5)}
        dlg._relabel_ctrl._mc_counts_cache = {"HTR": {}}
        dlg._controls_bar.set_refresh_visible(False)

        # BV's own _sync_central_video_labels suppresses self-echo
        dlg._relabel_ctrl._sync_central_video_labels("v1.mp4", cast(object, SimpleNamespace()))
        assert "HTR" in dlg._relabel_ctrl._binary_counts_cache
        assert dlg._relabel_ctrl._mc_counts_cache is not None
        assert cohort_invalidations == 0
        assert dlg._controls_bar.is_refresh_visible() is False

        # External save (e.g., BALE calling real sync_external_video_labels) invalidates all
        cw.sync_external_video_labels("v1.mp4")
        assert dlg._relabel_ctrl._binary_counts_cache == {}
        assert dlg._relabel_ctrl._mc_counts_cache is None
        assert cohort_invalidations == 1
        assert dlg._controls_bar.is_refresh_visible() is True
    finally:
        dlg.close()
