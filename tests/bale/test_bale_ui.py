"""Headless GUI & UX responsiveness tests for the simplified `v2` `BaleDialog`."""

from __future__ import annotations

import ast
import json
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from jabs.bale import VideoScreenerReport, VideoSummaryRecord, run_bale
from jabs.bale.models import BoutRecord
from jabs.bale.plot_style import BALE_MPL_RC as PLOT_STYLE_MPL_RC
from jabs.core.enums import ClassifierMode, CrossValidationGroupingStrategy
from jabs.io.annotations import LocalAnnotationStore
from jabs.project import VideoLabels
from jabs.project.project import SavedLabels

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    import jabs.ui.bale
    from jabs.ui.bale.batch_dialog import BatchLabelConfirmDialog
    from jabs.ui.bale.dialog import BaleDialog, _short_video_name
    from jabs.ui.bale.theme import (
        BALE_MPL_RC as THEME_MPL_RC,
    )
    from jabs.ui.bale.theme import (
        ISSUE_SEVERITY_STYLES,
        cv_badge_qss,
        diagnosis_banner_qss,
        make_monochrome_svg_icon,
        make_sub_pill,
    )

    sys.path.insert(0, str(Path(__file__).parent))
    from test_bale import _build_synthetic_explorer_project

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app  # type: ignore[return-value]


def _bale_ui_sources() -> dict[str, str]:
    """Return the source of every module in `jabs.ui.bale`, by file name."""
    package_dir = Path(jabs.ui.bale.__file__).parent
    return {path.name: path.read_text(encoding="utf-8") for path in package_dir.glob("*.py")}


def test_macos_pyside6_safety_no_qtagg_or_setcursor_in_paintevent() -> None:
    """Enforce that no BALE UI module imports `FigureCanvasQTAgg` or calls `setCursor`."""
    nodes = [
        (name, node)
        for name, src in _bale_ui_sources().items()
        for node in ast.walk(ast.parse(src))
    ]
    for name, node in nodes:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [alias.name for alias in node.names]
            mod_name = getattr(node, "module", "") or ""
            assert "backend_qtagg" not in mod_name, name
            assert "FigureCanvasQTAgg" not in names, name
            assert "NavigationToolbar2QT" not in names, name
        if isinstance(node, ast.Attribute):
            assert node.attr != "setCursor", (
                f"{name}: never call setCursor (triggers macOS PySide6 crash)"
            )


def test_all_buttons_use_nofocus_so_spacebar_always_plays_clip(tmp_path: Path) -> None:
    """Ensure no `QPushButton` steals keyboard focus and swallows `Space` to re-click itself."""
    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.show()
    QtWidgets.QApplication.processEvents()

    for btn in dlg.findChildren(QtWidgets.QPushButton):
        assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus, (
            f"Button '{btn.text()}' has focusPolicy {btn.focusPolicy()}; must be NoFocus"
        )
    for tbtn in dlg.findChildren(QtWidgets.QToolButton):
        assert tbtn.focusPolicy() == Qt.FocusPolicy.NoFocus, (
            f"ToolButton '{tbtn.text()}' has focusPolicy {tbtn.focusPolicy()}; must be NoFocus"
        )
    for combo in dlg.findChildren(QtWidgets.QComboBox):
        assert combo.focusPolicy() == Qt.FocusPolicy.NoFocus, (
            f"ComboBox '{combo}' has focusPolicy {combo.focusPolicy()}; must be NoFocus"
        )

    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    dlg._on_analysis_finished(rep, included_preds=False)

    # Even when the QTableWidget has focus, pressing Space triggers play_bout_clip!
    dlg.table.setFocus()
    ev_space = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "
    )
    QtWidgets.QApplication.sendEvent(dlg.table, ev_space)
    assert central_mock.play_bout_clip.call_count == 1
    dlg.close()


def test_short_video_name_formatting() -> None:
    """Verify multi-dot timestamp video names abbreviate cleanly for the table column."""
    assert (
        _short_video_name("study_275.cage_2155.2024-11-12.22.11.top.mp4")
        == "cage_2155 • 11-12 22:11"
    )
    assert _short_video_name("cage_00.mp4") == "cage_00"


def test_simplified_3mode_triage_keep_switch_undo_and_predictions(
    tmp_path: Path, write_unified_pose: Callable[..., Path], perf_budget_scale: float
) -> None:
    """Verify consistent `[1]` Keep/Confirm vs `[2]` Switch/Reject, `< 100 ms` edits, Undo, 1-based Animal IDs, and Sub-Types."""
    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)

    # Add synthetic prediction probabilities on cage_00.mp4 so Review Predictions mode has bouts
    (proj_dir / "jabs" / "predictions" / "cage_00.h5").write_bytes(b"stub")
    preds_raw = np.zeros(600, dtype=np.int32)
    preds_post = np.zeros(600, dtype=np.int32)
    probs = np.full(600, 0.05, dtype=np.float32)
    # Predicted bout at [490..535] with stitched gap frames at [510..514] so Split is offered too
    preds_raw[490:536] = 1
    preds_raw[510:515] = 0
    preds_post[490:536] = 1
    probs[490:536] = 0.56
    project.prediction_manager.load_predictions.side_effect = lambda vid, _beh: (
        ({0: preds_raw}, {0: probs}, {0: preds_post}) if vid == "cage_00.mp4" else ({}, {}, {})
    )

    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.show()
    QtWidgets.QApplication.processEvents()
    rep_audit = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    dlg._on_analysis_finished(rep_audit, included_preds=False)

    # 1. Clean 5-column table (with Seen col), exact JABS Animal display parity (`Animal 0`), & top-ranked mislabel selected
    assert dlg.table.columnCount() == 5
    assert dlg._mode == "audit"
    assert dlg.table.rowCount() >= 2
    assert (
        "Animal 0" in dlg.table.item(0, 2).text()
    )  # Matches PoseEstimation.identity_index_to_display(0)!
    # Also verify external_identities / RFID mapping both via live pose_est AND via VideoManager.get_cached_pose_path (.h5)
    fake_pose = MagicMock()
    fake_pose.identity_index_to_display.side_effect = lambda idx: f"RFID-{idx + 1}"
    central_mock.pose_est = fake_pose
    dlg._identity_label_cache.clear()
    assert dlg._animal_display_text("cage_00.mp4", 0) == "Animal RFID-1"
    central_mock.pose_est = None
    dlg._identity_label_cache.clear()
    dlg._video_ext_id_cache.clear()

    import h5py

    # A real legacy file: the converter refuses anything else, so its names would not show
    pose_h5_path = proj_dir / "cage_01_pose_est_v4.h5"
    shutil.copyfile(Path(__file__).parents[1] / "data" / "sample_pose_est_v4.h5", pose_h5_path)
    with h5py.File(pose_h5_path, "r+") as h5f:
        h5f["poseest"].create_dataset(
            "external_identity_mapping",
            data=np.array([b"EAR-L", b"EAR-R", b"EAR-3", b"EAR-4", b"EAR-5"]),
        )
    # Simulate real VideoManager where `get_cached_pose_path` exists and `pose_path` does NOT exist
    from types import SimpleNamespace

    orig_vm = project.video_manager
    project.video_manager = SimpleNamespace(
        videos=orig_vm.videos,
        video_path=orig_vm.video_path,
        get_cached_pose_path=lambda vid: pose_h5_path if vid == "cage_01.mp4" else None,
    )
    assert dlg._animal_display_text("cage_01.mp4", 0) == "Animal EAR-L"
    assert dlg._animal_display_text("cage_01.mp4", 1) == "Animal EAR-R"
    # A unified pose file keeps the names in its jabs.identity.external_ids component
    unified_path = write_unified_pose(proj_dir / "cage_02_pose.h5", ["TAG-A", "TAG-B"])
    project.video_manager = SimpleNamespace(
        videos=orig_vm.videos,
        video_path=orig_vm.video_path,
        get_cached_pose_path=lambda vid: unified_path if vid == "cage_02.mp4" else None,
    )
    assert dlg._animal_display_text("cage_02.mp4", 1) == "Animal TAG-B"
    project.video_manager = orig_vm
    dlg._identity_label_cache.clear()
    dlg._video_ext_id_cache.clear()
    first_b_idx = dlg._selected_bout_idx
    assert first_b_idx is not None
    first_rec = dlg._report.feature_matrix.records[first_b_idx]  # type: ignore[union-attr]
    assert first_rec.video == "cage_00.mp4" and first_rec.start_frame == 320
    assert dlg.target_pos_combo.isHidden()

    # 2a. Auto-advance defaults OFF; Key [1] (`✓ Keep Grooming [1]`) signs off in-place without
    # jumping selection or JABS video player (`Needs Review` pins row as `✓ Saved` while badge decrements)
    assert dlg.auto_advance_action.isChecked() is False
    second_row_item = dlg.table.item(1, 0)
    assert second_row_item is not None
    expected_next_b_idx = int(second_row_item.data(Qt.ItemDataRole.UserRole))

    central_mock.loaded_video = proj_dir / first_rec.video
    central_mock.controls.current_identity_index = first_rec.identity
    central_mock.seek_to_bout.reset_mock()

    t_keep = time.perf_counter()
    dlg._on_primary_action_1_clicked()
    keep_ms = (time.perf_counter() - t_keep) * 1000.0
    assert keep_ms < 80.0 * perf_budget_scale
    assert first_rec.bout_id in dlg._reviewed_bout_ids
    assert first_rec.bout_id in dlg._pinned_needs_review_bout_ids
    assert dlg._pending_recalc_count == 0  # Zero disk mutation for Keep!
    assert dlg._selected_bout_idx == first_b_idx
    assert dlg._selected_bout_idx != expected_next_b_idx
    assert int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole)) == first_b_idx
    assert "Saved" in dlg.table.item(0, 0).text()
    assert central_mock.seek_to_bout.call_count == 0

    # Undo (`⌘Z`) reverts Keep sign-off immediately and stays on bout #1
    dlg._on_undo_clicked()
    assert first_rec.bout_id not in dlg._reviewed_bout_ids
    assert first_rec.bout_id not in dlg._pinned_needs_review_bout_ids
    assert dlg._selected_bout_idx == first_b_idx

    # 2b. Key [2] (`⇄ Switch to Not-Grooming [2]`) flips disk JSON in < 100 ms & stays pinned on bout #1
    central_mock.seek_to_bout.reset_mock()
    t0 = time.perf_counter()
    dlg._on_secondary_action_2_clicked()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 120.0 * perf_budget_scale, f"Triage edit took {elapsed_ms:.1f} ms"

    doc0 = json.loads((proj_dir / "jabs" / "annotations" / "cage_00.json").read_text())
    b320 = next(b for b in doc0["unfragmented_labels"]["0"]["Grooming"] if b["start"] == 320)
    assert b320["present"] is False
    assert doc0["labels"]["0"]["Grooming"] == doc0["unfragmented_labels"]["0"]["Grooming"]
    assert central_mock.sync_external_video_labels.called
    assert dlg._selected_bout_idx == first_b_idx
    assert dlg._selected_bout_idx != expected_next_b_idx
    assert int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole)) == first_b_idx
    assert central_mock.seek_to_bout.call_count == 0
    assert dlg._pending_recalc_count == 1
    assert "(1)" in dlg.recalc_btn.text()

    # 3. Instant Undo (< 100 ms) restores disk JSON, resets badge, and re-selects bout #1
    t_undo = time.perf_counter()
    dlg._on_undo_clicked()
    undo_ms = (time.perf_counter() - t_undo) * 1000.0
    assert undo_ms < 120.0 * perf_budget_scale
    assert dlg._selected_bout_idx == first_b_idx
    assert dlg._pending_recalc_count == 0
    doc0_restored = json.loads((proj_dir / "jabs" / "annotations" / "cage_00.json").read_text())
    b320_restored = next(
        b for b in doc0_restored["unfragmented_labels"]["0"]["Grooming"] if b["start"] == 320
    )
    assert b320_restored["present"] is True

    # 4. Play Clip (`Space`) & Frame Probability Scrubbing
    dlg._on_play_clip_clicked()
    central_mock.play_bout_clip.assert_called_with(
        "cage_00.mp4", 0, 320, 360, "Grooming", context_frames=10
    )
    dlg._on_prob_curve_frame_clicked(342.4)
    central_mock.seek_to_frame_only.assert_called_with(342)

    # 5. Warm switch to Mode 3 (`Sub-Types`) runs in < 250 ms and hides relabeling buttons
    t_sub = time.perf_counter()
    dlg.mode_subtypes_btn.setChecked(True)
    dlg._on_mode_pill_clicked(2)
    sub_ms = (time.perf_counter() - t_sub) * 1000.0
    assert sub_ms < 250.0 * perf_budget_scale
    assert dlg._mode == "subtypes"
    assert dlg._report.space == "unsupervised"  # type: ignore[union-attr]
    assert dlg.primary_pos_btn.isHidden()
    assert dlg.secondary_neg_btn.isHidden()
    # Pressing [1] or [2] in Sub-Types does NOT mutate labels
    dlg._on_primary_action_1_clicked()
    dlg._on_secondary_action_2_clicked()
    assert len(dlg._ui_undo_history) == 0

    # 6. Review Predictions mode: Confirm [1] promotes predicted bout to Positive label
    rep_pred = run_bale(
        project, "Grooming", include_predictions=True, max_predicted_bouts=50, space="classifier"
    )
    dlg._mode = "predict"
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_analysis_finished(rep_pred, included_preds=True)
    assert dlg.table.rowCount() >= 1
    pred_b_idx = dlg._selected_bout_idx
    assert pred_b_idx is not None
    pred_rec = dlg._report.feature_matrix.records[pred_b_idx]  # type: ignore[union-attr]
    assert pred_rec.source == "predicted" and pred_rec.start_frame == 490

    dlg._on_primary_action_1_clicked()
    doc0_after_pred = json.loads((proj_dir / "jabs" / "annotations" / "cage_00.json").read_text())
    b490 = next(
        b for b in doc0_after_pred["unfragmented_labels"]["0"]["Grooming"] if b["start"] == 490
    )
    assert b490["present"] is True

    # 7. Persistent keyboard shortcut hint stays intact even after status toast updates
    assert "Space Play" in dlg.shortcut_hint_label.text()
    assert "Saved as Grooming" in dlg.status_summary_label.text()

    # 8. Typing '1' inside search_input filters text and does NOT trigger label mutation!
    undo_depth_before = len(dlg._ui_undo_history)
    dlg.search_input.setFocus()
    ev = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier, "1"
    )
    dlg.keyPressEvent(ev)
    assert len(dlg._ui_undo_history) == undo_depth_before
    dlg.close()


def test_multiclass_auto_syncs_target_class_and_worker_queues_refresh(tmp_path: Path) -> None:
    """Verify Multi-Class auto-syncs `target_pos_combo` to selected bout class and `_queued_refresh` works."""
    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    project.settings_manager.classifier_mode = ClassifierMode.MULTICLASS
    project.settings_manager.behavior_names = ["G.1_Paw_Lick", "G.2_Unilateral_Face"]

    dlg = BaleDialog(project, central_widget=None)
    dlg.show()
    QtWidgets.QApplication.processEvents()
    assert not dlg.target_pos_combo.isHidden()
    cmap = dlg._behavior_color_hex_map()
    from jabs.ui.bale.dialog import _qcolor_to_hex
    from jabs.ui.colors import NOT_BEHAVIOR_COLOR, make_behavior_color_map

    expected_qmap = make_behavior_color_map(["G.1_Paw_Lick", "G.2_Unilateral_Face"])
    assert cmap["G.1_Paw_Lick"] == _qcolor_to_hex(expected_qmap["G.1_Paw_Lick"])
    assert cmap["G.2_Unilateral_Face"] == _qcolor_to_hex(expected_qmap["G.2_Unilateral_Face"])
    assert cmap["None"] == _qcolor_to_hex(NOT_BEHAVIOR_COLOR, darken_light=False)

    # Simulate worker in flight: calling refresh_analysis sets _queued_refresh = True instead of dropping!
    dlg._active_worker = MagicMock()
    dlg.refresh_analysis()
    assert dlg._queued_refresh is True
    dlg.close()
    assert dlg._is_closing is True


def test_map_zoom_pan_persistence_and_expand_restore(
    tmp_path: Path, perf_budget_scale: float
) -> None:
    """Verify wheel zoom, zoom-box, pan, zoom persistence across `[1]`/`[2]` triage edits, `[0]` reset, and `[M]` expand."""
    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.resize(1340, 820)
    dlg.show()
    QtWidgets.QApplication.processEvents()

    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    dlg._on_analysis_finished(rep, included_preds=False)
    dlg.scatter_canvas._render_now()
    QtWidgets.QApplication.processEvents()

    assert dlg._scatter_view_limits is None
    assert not dlg.map_reset_zoom_btn.isEnabled()
    def_xlim, def_ylim = dlg._scatter_default_limits  # type: ignore[misc]
    def_span_x = def_xlim[1] - def_xlim[0]

    # 1. Wheel zoom into a dense pocket (< 25 ms)
    coords, _, _ = dlg._current_2d_coords()
    anchor_pt = coords[0]
    t0 = time.perf_counter()
    dlg._on_scatter_wheel_zoom(float(anchor_pt[0]), float(anchor_pt[1]), 0.55)
    zoom_ms = (time.perf_counter() - t0) * 1000.0
    assert zoom_ms < 40.0 * perf_budget_scale
    assert dlg._scatter_view_limits is not None
    assert dlg.map_reset_zoom_btn.isEnabled()
    z_xlim = dlg.scatter_ax.get_xlim()
    assert (z_xlim[1] - z_xlim[0]) < 0.65 * def_span_x

    # 2. Zoom-box mode zooms to exact pocket bounds
    dlg.drag_zoom_btn.click()
    assert dlg.scatter_canvas.drag_mode == "zoom"
    bx0, bx1 = float(anchor_pt[0]) - 0.5, float(anchor_pt[0]) + 0.5
    by0, by1 = float(anchor_pt[1]) - 0.4, float(anchor_pt[1]) + 0.4
    dlg._on_scatter_zoom_box(bx0, bx1, by0, by1)
    zx0, zx1 = dlg.scatter_ax.get_xlim()
    assert abs((zx1 - zx0) - 1.0) < 0.05

    # 3. Pan shifts limits smoothly while preserving zoom width
    dlg._on_scatter_pan_dragged(zx0 + 0.3, zx1 + 0.3, by0, by1)
    px0, px1 = dlg.scatter_ax.get_xlim()
    assert abs((px0 - zx0) - 0.3) < 0.05
    assert abs((px1 - px0) - (zx1 - zx0)) < 1e-4

    # 4. Zoom persists across [1] Keep triage edit so user never loses zoomed cluster view!
    saved_zoom = dlg._scatter_view_limits
    dlg._on_primary_action_1_clicked()
    assert dlg._scatter_view_limits == saved_zoom
    assert abs(dlg.scatter_ax.get_xlim()[0] - px0) < 1e-4

    # 5. Shortcut [0] resets zoom back to full map view
    ev_zero = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_0, Qt.KeyboardModifier.NoModifier, "0"
    )
    dlg.keyPressEvent(ev_zero)
    assert dlg._scatter_view_limits is None
    assert not dlg.map_reset_zoom_btn.isEnabled()
    assert abs(dlg.scatter_ax.get_xlim()[0] - def_xlim[0]) < 1e-4

    # 6. Expand Map [M] maximizes the 2D scatter pane from the 2/3:1/3 default and restores saved splitter sizes on toggle off
    orig_upper = list(dlg._upper_splitter.sizes())
    orig_main = list(dlg._main_splitter.sizes())
    ratio_left = orig_upper[0] / max(1, sum(orig_upper))
    assert 0.63 <= ratio_left <= 0.70, (
        f"Expected ~2/3 left 2D map default ratio, got {ratio_left:.3f} ({orig_upper})"
    )
    ev_m = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_M, Qt.KeyboardModifier.NoModifier, "m"
    )
    dlg.keyPressEvent(ev_m)
    assert dlg._map_expanded is True
    assert dlg.expand_map_btn.isChecked()
    assert not dlg._card_panel.isVisible()
    exp_upper = dlg._upper_splitter.sizes()
    assert exp_upper[0] > orig_upper[0] * 1.35
    assert exp_upper[1] == 0

    dlg.keyPressEvent(ev_m)
    assert dlg._map_expanded is False
    assert not dlg.expand_map_btn.isChecked()
    assert dlg._card_panel.isVisible()
    restored_upper = dlg._upper_splitter.sizes()
    restored_main = dlg._main_splitter.sizes()
    assert abs(restored_upper[0] - orig_upper[0]) <= 6
    assert abs(restored_main[0] - orig_main[0]) <= 6
    dlg.close()


def test_lasso_additive_knn_similar_quick_select_and_cohort_selection(
    tmp_path: Path, perf_budget_scale: float
) -> None:
    """Verify freehand Lasso (+ Shift union), k-NN Similar `[N]`, Quick Select slices, Track/Cluster cohorts, and Esc clear."""
    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.show()
    QtWidgets.QApplication.processEvents()
    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    dlg._on_analysis_finished(rep, included_preds=False)

    coords, _, _ = dlg._current_2d_coords()
    records = rep.feature_matrix.records

    # 1. Freehand polygon Lasso around bout 0 + Shift-additive Lasso around bout 5
    dlg.drag_lasso_btn.click()
    assert dlg.scatter_canvas.drag_mode == "lasso"
    x0, y0 = float(coords[0, 0]), float(coords[0, 1])
    poly_a = np.array(
        [
            [x0 - 0.15, y0 - 0.15],
            [x0 + 0.15, y0 - 0.15],
            [x0 + 0.15, y0 + 0.15],
            [x0 - 0.15, y0 + 0.15],
        ]
    )
    dlg._on_scatter_lasso_selected(poly_a, additive=False)
    assert 0 in dlg._lasso_selected_indices
    assert not dlg.active_chips_bar.isHidden()
    count_a = len(dlg._lasso_selected_indices)

    # Pick a distant bout outside poly_a and union via additive=True (Shift+Drag)
    far_idx = int(np.argmax(np.hypot(coords[:, 0] - x0, coords[:, 1] - y0)))
    xf, yf = float(coords[far_idx, 0]), float(coords[far_idx, 1])
    poly_b = np.array(
        [
            [xf - 0.15, yf - 0.15],
            [xf + 0.15, yf - 0.15],
            [xf + 0.15, yf + 0.15],
            [xf - 0.15, yf + 0.15],
        ]
    )
    dlg._on_scatter_lasso_selected(poly_b, additive=True)
    assert 0 in dlg._lasso_selected_indices and far_idx in dlg._lasso_selected_indices
    assert len(dlg._lasso_selected_indices) >= count_a + 1

    # 2. k-NN Similar [N]: selects anchor + closest bouts in monotonic feature-distance order (< 20 ms)
    dlg._selected_bout_idx = 0
    t0 = time.perf_counter()
    ev_n = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_N, Qt.KeyboardModifier.NoModifier, "n"
    )
    dlg.keyPressEvent(ev_n)
    sim_ms = (time.perf_counter() - t0) * 1000.0
    assert sim_ms < 80.0 * perf_budget_scale
    assert dlg._custom_selection_preserve_order is True
    assert len(dlg._lasso_selected_indices) == min(15, len(records))
    assert dlg._lasso_selected_indices[0] == 0
    assert int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole)) == 0

    X_repr = dlg._get_active_repr_matrix()
    dists = [float(np.linalg.norm(X_repr[gi] - X_repr[0])) for gi in dlg._lasso_selected_indices]
    assert dists == sorted(dists), "k-NN Similar cohort must preserve monotonic similarity order"

    # 3. Send to JABS pushes exact k-NN similarity-ordered cohort to SearchBarWidget
    dlg.send_queue_action.trigger()
    assert central_mock.load_custom_search_queue.called
    sent_hits = central_mock.load_custom_search_queue.call_args[0][0]
    assert len(sent_hits) == len(dlg._lasso_selected_indices)
    assert (
        sent_hits[0].file == records[0].video
        and sent_hits[0].start_frame == records[0].start_frame
    )

    # 4. Same Animal Track cohort preserves chronological start_frame order
    dlg._select_same_track_cohort(0)
    trk_starts = [records[gi].start_frame for gi in dlg._lasso_selected_indices]
    assert trk_starts == sorted(trk_starts)
    assert all(
        records[gi].video == records[0].video and records[gi].identity == records[0].identity
        for gi in dlg._lasso_selected_indices
    )

    # 5. Current JABS Video cohort & Cluster cohort & Quick Select Menu population
    dlg._populate_quick_select_menu()
    assert len(dlg.quick_select_menu.actions()) >= 8
    dlg._select_current_jabs_video_cohort()
    assert all(Path(records[gi].video).name == "cage_00.mp4" for gi in dlg._lasso_selected_indices)

    cid0 = int(rep.embedding.cluster_labels[0])
    dlg._select_cluster_cohort(cid0)
    assert all(int(rep.embedding.cluster_labels[gi]) == cid0 for gi in dlg._lasso_selected_indices)

    dlg._select_quick_slice("class:Grooming")
    assert all(records[gi].class_name == "Grooming" for gi in dlg._lasso_selected_indices)

    # 6. Escape clears active selection when search box is unfocused
    ev_esc = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""
    )
    dlg.keyPressEvent(ev_esc)
    assert dlg._lasso_selected_indices == []
    assert dlg.active_chips_bar.isHidden()
    dlg.close()


def test_audit_fixes_cohort_advance_expanded_shortcuts_and_canvas_deadzone(
    tmp_path: Path,
) -> None:
    """Verify cohort end-of-queue stability, expanded-map shortcuts (`[T]`/`[Del]`/`[Esc]`), right-click deadzone, out-of-table dot click, and live badge count."""
    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.show()
    QtWidgets.QApplication.processEvents()
    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    dlg._on_analysis_finished(rep, included_preds=False)
    assert not dlg._init_refresh_timer.isActive()

    records = rep.feature_matrix.records

    # 1. Right-click with 3 px hand jitter (< 5 px deadzone) emits context_menu_requested WITHOUT panning
    pan_events: list[tuple[float, float, float, float]] = []
    ctx_events: list[int] = []
    dlg.scatter_canvas.pan_dragged.connect(
        lambda x0, x1, y0, y1: pan_events.append((x0, x1, y0, y1))
    )
    dlg.scatter_canvas.context_menu_requested.connect(lambda _pt, gi: ctx_events.append(gi))
    # Disconnect popup menu exec during headless synthetic right-click test
    dlg.scatter_canvas.context_menu_requested.disconnect(dlg._on_scatter_context_menu)
    try:
        p_press = QtCore.QPointF(120.0, 100.0)
        p_jitter = QtCore.QPointF(123.0, 102.0)
        ev_rpress = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            p_press,
            dlg.scatter_canvas.mapToGlobal(p_press),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_rmove = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            p_jitter,
            dlg.scatter_canvas.mapToGlobal(p_jitter),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_rrel = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            p_jitter,
            dlg.scatter_canvas.mapToGlobal(p_jitter),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        dlg.scatter_canvas.mousePressEvent(ev_rpress)
        dlg.scatter_canvas.mouseMoveEvent(ev_rmove)
        dlg.scatter_canvas.mouseReleaseEvent(ev_rrel)
        assert pan_events == [], "Sub-5px right-click jitter must not pan the 2D map"
        assert len(ctx_events) == 1
        assert dlg._scatter_view_limits is None
    finally:
        dlg.scatter_canvas.context_menu_requested.connect(dlg._on_scatter_context_menu)

    # 2. Out-of-table dot click clears stale table row highlight
    dlg._set_queue_filter("reviewed")
    assert dlg.table.rowCount() == 0 or all(
        records[int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))].bout_id
        in dlg._reviewed_bout_ids
        for r in range(dlg.table.rowCount())
    )
    dlg._set_queue_filter("all")
    dlg.table.selectRow(0)
    assert len(dlg.table.selectedItems()) > 0
    dlg._set_queue_filter("reviewed")
    # Pick any unreviewed bout not in the empty "Done" table (dot click marks Seen when auto-mark is ON)
    dlg._on_scatter_point_clicked(0)
    assert dlg._selected_bout_idx == 0
    assert dlg.table.selectedItems() == []
    assert records[0].bout_id in dlg._reviewed_bout_ids
    dlg._toggle_bout_examined(0)
    assert records[0].bout_id not in dlg._reviewed_bout_ids

    # 3. Opt-in cohort auto-advance stops cleanly on final row (never bounces N-1 <-> N-2) & order stays fixed
    dlg._set_queue_filter("needs_review")
    dlg._apply_custom_selection([0, 1, 2], "Map Box", preserve_order=False)
    initial_order = [
        int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        for r in range(dlg.table.rowCount())
    ]
    assert len(initial_order) == 3

    assert dlg._auto_advance_delay_ms == dlg._AUTO_ADVANCE_DELAY_MS == 400
    dlg._auto_advance_delay_ms = 25
    dlg.auto_advance_action.setChecked(True)
    ev_1 = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier, "1"
    )
    dlg.keyPressEvent(ev_1)
    # Holds briefly on initial_order[0] while the dwell timer is active so the updated label is visible
    assert dlg._selected_bout_idx == initial_order[0]
    assert dlg._auto_advance_timer.isActive() is True
    deadline = time.monotonic() + 0.5
    while dlg._auto_advance_timer.isActive() and time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == initial_order[1]
    dlg.keyPressEvent(ev_1)
    assert dlg._selected_bout_idx == initial_order[1]
    deadline = time.monotonic() + 0.5
    while dlg._auto_advance_timer.isActive() and time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == initial_order[2]
    dlg.keyPressEvent(ev_1)
    # All 3 rows are now reviewed — selection stays on initial_order[2] and never bounces to initial_order[1]!
    assert dlg._auto_advance_timer.isActive() is False
    assert dlg._selected_bout_idx == initial_order[2]
    dlg.keyPressEvent(ev_1)
    assert dlg._selected_bout_idx == initial_order[2]
    after_order = [
        int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        for r in range(dlg.table.rowCount())
    ]
    assert after_order == initial_order
    dlg.auto_advance_action.setChecked(False)

    # 4. Expanded Map [M] shortcuts ([T] Trim preserves row order, [Backspace] Delete clears selection + live badge count, and 3-step [Esc] cascade)
    trim_bi = 3
    orig_s, orig_e = records[trim_bi].start_frame, records[trim_bi].end_frame
    if orig_e - orig_s >= 6:
        rep.diagnostics.suggested_trim_bounds[trim_bi] = (orig_s + 2, orig_e - 2)
    dlg._apply_custom_selection([trim_bi, 4, 5], "Map Box", preserve_order=True)
    assert any(
        b.text() == "✕ Map Box (3)"
        for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
    )
    trim_order_before = [
        int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        for r in range(dlg.table.rowCount())
    ]

    dlg._zoom_scatter_by_step(0.76)
    assert dlg._scatter_view_limits is not None
    dlg._toggle_expand_map(True)
    assert dlg._map_expanded is True
    assert not dlg._card_panel.isVisible()

    if rep.diagnostics.suggested_trim_bounds[trim_bi] is not None:
        ev_t = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier, "t"
        )
        dlg.keyPressEvent(ev_t)
        assert records[trim_bi].start_frame == orig_s + 2
        assert dlg._selected_bout_idx == trim_bi
        trim_order_after = [
            int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.table.rowCount())
        ]
        assert trim_order_after == trim_order_before
        dlg._on_undo_clicked()
        assert records[trim_bi].start_frame == orig_s

    # Delete while auto_advance is off updates clear_box_btn count (3 -> 2), clears selection without jumping, and Undo restores (2 -> 3)
    dlg._selected_bout_idx = 5
    dlg._update_inspector_card()
    with patch("jabs.ui.bale.dialog.MessageDialog.confirm", return_value=True):
        ev_del = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier, ""
        )
        dlg.keyPressEvent(ev_del)
    assert any(
        b.text() == "✕ Map Box (2)"
        for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
    )
    assert dlg._selected_bout_idx is None
    assert dlg.table.selectedItems() == []
    dlg._on_undo_clicked()
    assert dlg._selected_bout_idx == 5
    assert any(
        b.text() == "✕ Map Box (3)"
        for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
    )

    # Cascaded Escape: (1) clears cohort -> (2) collapses expanded map -> (3) resets zoom, without closing dialog!
    ev_esc = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""
    )
    dlg.keyPressEvent(ev_esc)
    assert dlg._lasso_selected_indices == []
    assert dlg._map_expanded is True
    assert dlg._scatter_view_limits is not None
    assert dlg.isVisible()

    dlg.keyPressEvent(ev_esc)
    assert dlg._map_expanded is False
    assert dlg._scatter_view_limits is not None
    assert dlg.isVisible()

    dlg.keyPressEvent(ev_esc)
    assert dlg._scatter_view_limits is None
    assert dlg.isVisible()
    dlg.close()


def test_animal_id_sync_already_selected_row_click_prob_scrub_and_mc_queue(tmp_path: Path) -> None:
    """Verify row-0 auto-sync, already-selected row click sync, prob-curve animal sync, and MC SearchHit behavior."""
    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)
    # Copy cage_00 feature dir to animal '1' and put bouts on animal '1' as well
    anno0 = proj_dir / "jabs" / "annotations" / "cage_00.json"
    doc0 = json.loads(anno0.read_text())
    import shutil

    fdir0 = proj_dir / "jabs" / "features" / "cage_00" / "0"
    fdir1 = proj_dir / "jabs" / "features" / "cage_00" / "1"
    if not fdir1.exists():
        shutil.copytree(fdir0, fdir1)
    doc0["unfragmented_labels"]["1"] = {
        "Grooming": [
            {"start": 40, "end": 85, "present": True},
            {"start": 160, "end": 205, "present": False},
        ]
    }
    doc0["labels"]["1"] = doc0["unfragmented_labels"]["1"]
    anno0.write_text(json.dumps(doc0))

    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.pose_est = None
    central_mock.controls = MagicMock()
    central_mock.controls.current_identity_index = 0

    dlg = BaleDialog(project, central_widget=central_mock)
    dlg.show()
    QtWidgets.QApplication.processEvents()

    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    central_mock.seek_to_bout.reset_mock()
    dlg._on_analysis_finished(rep, included_preds=False)

    # 1. Analysis finish populates row 0 visually WITHOUT jumping JABS main window
    assert dlg.table.rowCount() >= 2
    row0_bidx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
    row0_rec = rep.feature_matrix.records[row0_bidx]
    assert central_mock.seek_to_bout.call_count == 0

    # 2. Clicking row 0 explicitly seeks JABS GUI to row 0's exact video & 0-based identity
    central_mock.seek_to_bout.reset_mock()
    dlg.table.cellClicked.emit(0, 3)
    assert central_mock.seek_to_bout.call_count == 1
    assert central_mock.seek_to_bout.call_args[0][1] == row0_rec.identity

    # 3. Selecting a DIFFERENT row via Qt selectRow + cellClicked (simulating mouse click) seeks only ONCE
    central_mock.seek_to_bout.reset_mock()
    row1_bidx = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
    row1_rec = rep.feature_matrix.records[row1_bidx]
    dlg.table.selectRow(1)
    dlg.table.cellClicked.emit(1, 3)
    assert central_mock.seek_to_bout.call_count == 1
    assert central_mock.seek_to_bout.call_args[0][1] == row1_rec.identity

    # 4. Clicking prob curve when same video is loaded on Animal 0 while bout is Animal 1 switches animal FIRST!
    id1_row = next(
        r
        for r in range(dlg.table.rowCount())
        if rep.feature_matrix.records[
            int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        ].identity
        == 1
        and rep.feature_matrix.records[
            int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
        ].video
        == "cage_00.mp4"
    )
    dlg.table.selectRow(id1_row)
    central_mock.seek_to_bout.reset_mock()
    central_mock.seek_to_frame_only.reset_mock()
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.controls.current_identity_index = 0
    central_mock.behavior = "Grooming"
    id1_rec = rep.feature_matrix.records[
        int(dlg.table.item(id1_row, 0).data(Qt.ItemDataRole.UserRole))
    ]
    dlg._on_prob_curve_frame_clicked(float(id1_rec.start_frame + 5))
    assert central_mock.seek_to_bout.call_count == 1
    assert central_mock.seek_to_bout.call_args[0][1] == 1
    central_mock.seek_to_frame_only.assert_called_once_with(id1_rec.start_frame + 5)

    # 5. Send to JABS maps MULTICLASS_NONE_BEHAVIOR ("None") to report.behavior, never emitting "None"
    from dataclasses import replace as dc_replace

    mc_rec0 = dc_replace(rep.feature_matrix.records[row0_bidx], behavior="None", class_name="None")
    rep.feature_matrix.records[row0_bidx] = mc_rec0
    central_mock.load_custom_search_queue.reset_mock()
    dlg._on_send_queue_to_search_bar()
    sent_hits = central_mock.load_custom_search_queue.call_args[0][0]
    assert all(h.behavior != "None" for h in sent_hits)

    # 6. Strictly one-way Picker -> JABS: filter/mode/cohort clicks & JABS GUI behavior/label changes never yank JABS or mutate Picker
    from types import SimpleNamespace

    from jabs.ui.main_window.menu_handlers import MenuHandlers

    central_mock.seek_to_bout.reset_mock()
    dlg.qf_all_btn.setChecked(True)
    dlg._on_queue_filter_pill_clicked(1)
    dlg.mode_subtypes_btn.setChecked(True)
    dlg._on_mode_pill_clicked(2)
    dlg._apply_custom_selection([row0_bidx, row1_bidx], "Test Cohort", preserve_order=True)
    assert central_mock.seek_to_bout.call_count == 0

    assert not hasattr(dlg, "sync_to_central_behavior")
    mode_before = dlg._mode
    sel_before = dlg._selected_bout_idx
    central_mock.behavior = "OtherBehavior"
    MenuHandlers.open_bale_dialog(
        SimpleNamespace(window=SimpleNamespace(_project=project, _bale_dialog=dlg))
    )
    assert dlg.behavior_combo.currentText() == "Grooming"
    assert dlg._mode == mode_before
    assert dlg._selected_bout_idx == sel_before
    assert central_mock.seek_to_bout.call_count == 0

    dlg._on_external_jabs_labels_modified()
    assert "•" in dlg.recalc_btn.text() and "Labels changed on disk" in dlg.recalc_btn.toolTip()
    assert dlg._selected_bout_idx == sel_before
    assert central_mock.seek_to_bout.call_count == 0
    dlg.close()


def _build_mc_ui_test_harness(tmp_path: Path, *, all_multiclass: bool = False):
    """Build a headless Multi-Class JABS project, report, and mocked central widget."""
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    from jabs.bale.bout_extractor import strip_known_video_suffix
    from jabs.bale.models import (
        BaleReport,
        BoutFeatureMatrix,
        BoutRecord,
        ClusterAndEmbeddingResult,
        ConfusionAndOutlierResult,
    )
    from jabs.core.enums import ClassifierMode

    proj_dir = tmp_path / "ui_mc_proj"
    for sub in ("annotations", "features", "predictions", "classifiers", "training_logs"):
        (proj_dir / "jabs" / sub).mkdir(parents=True, exist_ok=True)

    vid = "cage1.top.mp4"
    (proj_dir / vid).touch()
    stem = strip_known_video_suffix(vid)
    feat_dir = proj_dir / "jabs" / "features" / stem / "0"
    feat_dir.mkdir(parents=True, exist_ok=True)
    from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
    from jabs.feature_extraction import FEATURE_VERSION
    from jabs.io.feature_cache.parquet import ParquetFeatureCacheWriter

    n_frames = 220
    ParquetFeatureCacheWriter().write_per_frame(
        feat_dir,
        FeatureCacheMetadata(
            feature_version=FEATURE_VERSION,
            identity=0,
            num_frames=n_frames,
            pose_hash="mc_ui_hash",
            distance_scale_factor=None,
            avg_wall_length=None,
            cached_window_sizes=frozenset(),
        ),
        PerFrameCacheData(
            frame_valid=np.ones(n_frames, dtype=np.uint8),
            features={f"f{k}": np.zeros(n_frames, dtype=np.float32) for k in range(4)},
        ),
    )

    anno_doc = {
        "file": vid,
        "num_frames": n_frames,
        "labels": {
            "0": {
                "Turn_Left": [{"start": 10, "end": 24, "present": True}],
                "Turn_Right": [{"start": 35, "end": 49, "present": True}],
                "None": [{"start": 60, "end": 74, "present": True}],
            }
        },
        "unfragmented_labels": {
            "0": {
                "Turn_Left": [{"start": 10, "end": 24, "present": True}],
                "Turn_Right": [{"start": 35, "end": 49, "present": True}],
                "None": [{"start": 60, "end": 74, "present": True}],
            }
        },
    }
    (proj_dir / "jabs" / "annotations" / f"{stem}.json").write_text(
        json.dumps(anno_doc), encoding="utf-8"
    )

    proj = MagicMock()
    proj.label_mismatch.return_value = None
    proj.dir = proj_dir
    proj.annotation_dir = proj_dir / "jabs" / "annotations"
    proj.feature_dir = proj_dir / "jabs" / "features"
    proj.classifier_dir = proj_dir / "jabs" / "classifiers"
    proj.project_paths.project_dir = proj_dir
    proj.annotation_store = LocalAnnotationStore(Path(proj_dir) / "jabs" / "annotations")
    proj.video_manager.videos = [vid]
    proj.settings_manager.classifier_mode = ClassifierMode.MULTICLASS
    proj.settings_manager.behavior_names = ["Turn_Left", "Turn_Right"]
    proj.settings_manager.is_video_excluded.return_value = False
    beh_cfg = {"window_size": 10, "balance_labels": False, "symmetric_behavior": False}
    proj.settings_manager.get_behavior.return_value = beh_cfg
    proj.settings_manager.project_settings = {
        "defaults": beh_cfg,
        "settings": {"social": False},
        "behaviors": {"Turn_Left": dict(beh_cfg), "Turn_Right": dict(beh_cfg)},
    }

    records = [
        BoutRecord(1, "labeled", vid, 0, "Turn_Left", "Turn_Left", True, 10, 24, 15),
        BoutRecord(2, "labeled", vid, 0, "Turn_Right", "Turn_Right", True, 35, 49, 15),
        BoutRecord(3, "labeled", vid, 0, "None", "None", False, 60, 74, 15),
        BoutRecord(
            4,
            "predicted",
            vid,
            0,
            "Turn_Left",
            "Turn_Left",
            True,
            90,
            104,
            15,
            mean_pred_prob=0.58,
            origin_source="predicted",
            origin_behavior="Turn_Left",
        ),
        BoutRecord(
            5,
            "predicted",
            vid,
            0,
            "Turn_Right",
            "Turn_Right",
            True,
            125,
            139,
            15,
            mean_pred_prob=0.61,
            origin_source="predicted",
            origin_behavior="Turn_Right",
        ),
        BoutRecord(
            6,
            "predicted",
            vid,
            0,
            "Turn_Left",
            "Turn_Left",
            True,
            160,
            174,
            15,
            mean_pred_prob=0.63,
            origin_source="predicted",
            origin_behavior="Turn_Left",
        ),
    ]
    n = len(records)
    coords = np.array(
        [
            [-5.0, -5.0],
            [-4.5, -4.5],
            [-4.0, -5.5],
            [4.0, 4.0],
            [5.0, 5.0],
            [6.0, 4.5],
        ],
        dtype=np.float32,
    )
    frame_probs = {
        r.bout_id: np.full(r.duration_frames, 0.65 if r.is_positive else 0.15, dtype=np.float32)
        for r in records
    }
    fm = BoutFeatureMatrix(
        records=records,
        X_bout=np.zeros((n, 4), dtype=np.float32),
        stat_names=["f0", "f1", "f2", "f3"],
        base_feature_names=["f0", "f1", "f2", "f3"],
        stat_to_base_idx=np.arange(4, dtype=np.int32),
        frame_probs_by_bout=frame_probs,
    )
    diag = ConfusionAndOutlierResult(
        confusion_scores=np.array([0.10, 0.12, 0.15, 0.84, 0.72, 0.52], dtype=np.float32),
        oof_mean_probs=np.array([0.92, 0.90, 0.12, 0.42, 0.58, 0.63], dtype=np.float32),
        knn_disagreement=np.array([0.0, 0.0, 0.0, 0.71, 0.28, 0.14], dtype=np.float32),
        ood_scores=np.zeros(n, dtype=np.float32),
        transition_scores=np.zeros(n, dtype=np.float32),
        suggested_trim_bounds=[None] * n,
        suggested_split_frame=[None] * n,
        outlier_scores=np.zeros(n, dtype=np.float32),
        outlier_votes=np.zeros(n, dtype=np.int32),
        lof_scores=np.zeros(n, dtype=np.float32),
        isoforest_scores=np.zeros(n, dtype=np.float32),
        base_feature_weights=np.full(4, 0.25, dtype=np.float32),
        stat_feature_weights=np.ones(4, dtype=np.float32),
        oof_top_class=[
            "Turn_Left",
            "Turn_Right",
            "None",
            "Turn_Right",
            "Turn_Right",
            "Turn_Left",
        ],
        knn_majority_class=[
            "Turn_Left",
            "Turn_Right",
            "None",
            "Turn_Right",
            "Turn_Right",
            "Turn_Left",
        ],
    )
    emb = ClusterAndEmbeddingResult(
        coords_pca_2d=coords,
        pca_explained_variance_ratio=(0.55, 0.25),
        coords_tsne_2d=None,
        coords_mds_2d=coords,
        cluster_labels=np.array([1, 2, 1, 2, 2, 1], dtype=np.int32),
        optimal_k=2,
        silhouette=0.45,
        cluster_top_features={1: [("f0", 1.2)], 2: [("f1", -1.1)]},
        top_z_diffs_per_bout=[[("f0", 1.0)] for _ in range(n)],
    )
    report = BaleReport(
        project_dir=str(proj_dir),
        behavior="Turn_Left",
        is_multiclass=True,
        space="classifier",
        feature_matrix=fm,
        diagnostics=diag,
        embedding=emb,
        cv_groups_count=16,
        jabs_threshold_met=True,
        dual_class_cv_met=True,
        timings_ms={"total_ms": 10.0},
        cv_track_counts={},
        include_all_multiclass=all_multiclass,
    )

    cw = SimpleNamespace(
        behavior="Turn_Left",
        loaded_video=None,
        seek_to_bout=MagicMock(),
        load_custom_search_queue=MagicMock(),
        sync_external_video_labels=MagicMock(),
    )
    return proj, report, cw


def test_mc_prediction_separation_auto_select_assign_and_no_human_leakage(
    tmp_path: Path,
) -> None:
    """Multi-Class opens on `Turn_Left`, uses `Assign:`, isolates predictions, names chirality."""
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path)
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        # 1. Default behavior matches central_widget.behavior even in Multi-Class mode
        assert dlg.behavior_combo.currentData() == "Turn_Left"
        assert dlg.mc_target_lbl.text() == "Assign:"
        assert not dlg.target_pos_combo.isHidden()

        # Load report & simulate reviewing human Bout #1 in 1. Audit Labels
        dlg._report = report
        dlg._report_includes_predictions = True
        dlg._reviewed_bout_ids.add(1)
        dlg._pinned_needs_review_bout_ids.add(1)

        # 2. Switch to 2. Review Predictions: ONLY Turn_Left predictions (indices 3, 5) allowed
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        assert dlg._mode == "predict"
        assert dlg._mode_eligible_indices() == [3, 5]
        assert not dlg.target_pos_combo.isHidden()

        # 3. Chiral k-NN / OOF diagnosis names competing Turn_Right instead of None
        badge, fix_txt, diag_txt, _ = dlg._describe_bout_issue(3)
        assert "False Pos?" in badge
        assert "Turn_Right" in fix_txt
        assert "Turn_Right" in diag_txt

        # 4. Primary [Z] button reflects Confirm vs Save as when Assign: target changes
        dlg._selected_bout_idx = 3
        idx_tl = dlg.target_pos_combo.findData("Turn_Left")
        dlg.target_pos_combo.setCurrentIndex(idx_tl)
        assert dlg.primary_pos_btn.text() == "✓ Confirm Turn_Left (Z)"

        idx_tr = dlg.target_pos_combo.findData("Turn_Right")
        dlg.target_pos_combo.setCurrentIndex(idx_tr)
        assert dlg.primary_pos_btn.text() == "⇄ Save as Turn_Right (Z)"
    finally:
        dlg.close()


def test_predict_reviewed_rendering_search_bar_all_classes_and_scatter_backdrop(
    tmp_path: Path,
) -> None:
    """Confirm/Reject formatting, Search Bar exclusion/All Classes, non-pickable backdrop."""
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path)
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._report = report
        dlg._report_includes_predictions = True
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)

        # 2D map pickable points exclude labeled backdrop (0, 1, 2) and Turn_Right pred (4)
        assert dlg.show_pred_backdrop_action.isCheckable()
        assert dlg.show_pred_backdrop_action.isChecked() is True
        pick_ids = list(dlg.scatter_canvas._pick_global_indices.tolist())
        assert pick_ids == [3, 5]

        # Clicking/box/lassoing human backdrop coordinate (-5, -5) never selects human bout 0/2
        dlg._on_scatter_point_clicked(0)
        assert dlg._selected_bout_idx != 0
        dlg._on_scatter_box_selected(-6.0, -3.0, -6.0, -3.0)
        assert dlg._lasso_selected_indices == []
        dlg._on_scatter_lasso_selected([[-6.0, -6.0], [-3.0, -6.0], [-3.0, -3.0], [-6.0, -3.0]])
        assert dlg._lasso_selected_indices == []

        # Toggling backdrop off clears backdrop dots
        dlg.show_pred_backdrop_action.setChecked(False)
        assert dlg._scatter_backdrop_indices() == []

        # Simulate confirming Bout #4 (idx 3) and rejecting Bout #5 (idx 4) in-session
        rec_conf = report.feature_matrix.records[3]
        rec_conf.source = "labeled"
        dlg._reviewed_bout_ids.add(rec_conf.bout_id)

        rec_rej = report.feature_matrix.records[4]
        rec_rej.source = "labeled"
        rec_rej.behavior = "None"
        rec_rej.class_name = "None"
        rec_rej.is_positive = False
        dlg._reviewed_bout_ids.add(rec_rej.bout_id)

        # Single-class Turn_Left Reviewed ✓ tab shows Confirmed Turn_Left (no ● Labeled)
        dlg._set_queue_filter("reviewed", redraw=True)
        assert dlg.table.rowCount() == 1
        assert dlg.table.item(0, 1).text() == "✓ Turn_Left"
        dlg._selected_bout_idx = 3
        dlg._update_inspector_card()
        assert "Reviewed Prediction: Turn_Left" in dlg.card_title_lbl.text()

        # Switch to Needs Review: Search Bar sends only unreviewed prediction (idx 5 / bout 6)
        dlg._set_queue_filter("needs_review", redraw=True)
        dlg._on_send_queue_to_search_bar()
        sent_hits = cw.load_custom_search_queue.call_args[0][0]
        kwargs = cw.load_custom_search_queue.call_args[1]
        assert len(sent_hits) == 1
        assert sent_hits[0].start_frame == 160
        assert "Turn_Left" in kwargs["description"]

        # Switch to All Classes (__ALL_MC__): All Classes label + rejected keeps origin_behavior
        cw.load_custom_search_queue.reset_mock()
        report.include_all_multiclass = True
        idx_all = dlg.behavior_combo.findData("__ALL_MC__")
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(idx_all)
        dlg.behavior_combo.blockSignals(False)
        dlg._set_queue_filter("all", redraw=True)
        assert any(dlg.table.item(r, 1).text() == "✗ None" for r in range(dlg.table.rowCount()))
        dlg._on_send_queue_to_search_bar()
        sent_all = cw.load_custom_search_queue.call_args[0][0]
        desc_all = cw.load_custom_search_queue.call_args[1]["description"]
        assert "All Classes" in desc_all
        assert "Turn_Left" not in desc_all
        assert "All Classes" in dlg.status_summary_label.text()
        rej_hits = [h for h in sent_all if h.start_frame == 125]
        assert len(rej_hits) == 1 and rej_hits[0].behavior == "Turn_Right"

        # Empty-prediction scatter state cites jabs/predictions/*.h5
        report_empty = report
        report_empty.feature_matrix.records = [
            r for r in report.feature_matrix.records if r.origin_source == "labeled"
        ]
        report_empty.include_all_multiclass = False
        idx_tl2 = dlg.behavior_combo.findData("Turn_Left")
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(idx_tl2)
        dlg.behavior_combo.blockSignals(False)
        dlg._draw_scatter()
        assert dlg.scatter_canvas._pick_global_indices is None
        ax_texts = " ".join(t.get_text() for t in dlg.scatter_ax.texts)
        assert "jabs/predictions/*.h5" in ax_texts
    finally:
        dlg.close()


def test_subtypes_tier1_controls_cluster_heatmap_click_and_mode_restore(tmp_path: Path) -> None:
    """Verify Tier 1 Sub-Types controls, clickable heatmap filter, and clean Audit restore."""
    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = None

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        rep_audit = run_bale(project, "Grooming", compute_mds=True)
        dlg._on_analysis_finished(rep_audit, included_preds=False)

        # Hidden in 1. Audit Labels
        assert dlg.subtypes_bar.isHidden()
        assert dlg.view_clusters_btn.isHidden()
        assert not dlg.view_prob_btn.isHidden()

        # Hidden in 2. Review Predictions
        rep_pred = run_bale(
            project,
            "Grooming",
            include_predictions=True,
            max_predicted_bouts=50,
            space="classifier",
        )
        dlg._mode = "predict"
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg._on_analysis_finished(rep_pred, included_preds=True)
        assert dlg.subtypes_bar.isHidden()
        assert dlg.view_clusters_btn.isHidden()

        # Switch to 3. Sub-Types -> progressive-disclosure controls & Cluster Profiles appear
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        assert not dlg.subtypes_bar.isHidden()
        assert not dlg.view_clusters_btn.isHidden()
        assert dlg.view_prob_btn.isHidden()
        assert dlg._inspector_view == "clusters"
        assert dlg.view_clusters_btn.isChecked()
        assert dlg.insp_canvas._interactive_y_pick is True
        assert dlg._report is not None
        assert dlg._report.space == "unsupervised"
        assert dlg._report.embedding.subtype_scope == "pos_only"
        assert dlg._report.embedding.feature_lens == "intrinsic"

        n_pos_only = sum(dlg._report.embedding.cluster_counts.values())
        assert n_pos_only > 0
        assert all(
            dlg._report.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ].is_positive
            for r in range(dlg.table.rowCount())
        )

        # Scope -> All Labeled (Pos + Neg), then back to Positive Only
        idx_all = dlg.subtypes_scope_combo.findData("all_labeled")
        dlg.subtypes_scope_combo.setCurrentIndex(idx_all)
        assert dlg._report.embedding.subtype_scope == "all_labeled"
        assert sum(dlg._report.embedding.cluster_counts.values()) > n_pos_only
        idx_pos = dlg.subtypes_scope_combo.findData("pos_only")
        dlg.subtypes_scope_combo.setCurrentIndex(idx_pos)
        assert dlg._report.embedding.subtype_scope == "pos_only"

        # Lens transitions update space & lens immediately
        for lens_key, expected_space, expected_lens in (
            ("locomotion", "unsupervised", "locomotion"),
            ("social", "unsupervised", "social"),
            ("classifier_weighted", "classifier", "classifier_weighted"),
            ("rf_proximity", "rf_proximity", "all"),
            ("intrinsic", "unsupervised", "intrinsic"),
        ):
            idx_l = dlg.subtypes_lens_combo.findData(lens_key)
            dlg.subtypes_lens_combo.setCurrentIndex(idx_l)
            assert dlg._report.space == expected_space
            assert dlg._report.embedding.feature_lens == expected_lens

        # Clusters combo k = 3 overrides Ward.D2 count
        idx_k3 = dlg.subtypes_k_combo.findData(3)
        dlg.subtypes_k_combo.setCurrentIndex(idx_k3)
        assert dlg._report.embedding.optimal_k == 3
        assert dlg._report.embedding.forced_k == 3
        assert len(dlg._report.embedding.cluster_counts) == 3

        # Cage skew badge shows when p < 0.005 and Cramér's V >= 0.35
        dlg._report.embedding.cage_skew_p = 1e-6
        dlg._report.embedding.cage_skew_cramers_v = 0.68
        dlg._report.embedding.dominant_cage_by_cluster = {
            1: ("cage_00", 0.90),
            2: ("cage_01", 0.85),
            3: ("cage_00", 0.50),
        }
        dlg._sync_subtypes_bar_from_report()
        assert not dlg.cage_skew_badge.isHidden()
        assert "Concentrated in few cages" in dlg.cage_skew_badge.text()

        # Render Cluster Profiles heatmap offscreen and simulate row 0 click -> filters Group 1
        dlg._update_inspector_card()
        dlg.insp_canvas._render_now()
        assert dlg.insp_canvas._pixmap is not None and not dlg.insp_canvas._pixmap.isNull()
        dlg.insp_canvas.y_value_clicked.emit(0.0)
        assert any(
            ("Group 1" in b.text())
            for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
        )
        assert dlg.table.rowCount() > 0
        for r in range(dlg.table.rowCount()):
            b_i = int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            assert int(dlg._report.embedding.cluster_labels[b_i]) == 1

        # Restore back to 1. Audit Labels resets all Sub-Types overrides cleanly
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        assert dlg.subtypes_bar.isHidden()
        assert dlg.view_clusters_btn.isHidden()
        assert not dlg.view_prob_btn.isHidden()
        assert dlg._inspector_view == "prob"
        assert dlg._report.space == "classifier"
        assert dlg._report.embedding.subtype_scope == "all_labeled"
        assert dlg._report.embedding.feature_lens == "all"
        assert dlg._report.embedding.forced_k is None
    finally:
        dlg.close()


def test_inspector_traj_to_prob_resets_aspect_without_matplotlib_warning(
    tmp_path: Path, caplog
) -> None:
    """Verify switching Arena Trajectory -> Probability Curve resets aspect and avoids y-limit warnings."""
    import logging

    import pytest

    from jabs.bale.trajectory_and_export import BoutPoseTrajectory

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    dlg = BaleDialog(project)
    rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    try:
        dlg._on_analysis_finished(rep, included_preds=False)
        assert dlg._selected_bout_idx is not None
        rec = rep.feature_matrix.records[dlg._selected_bout_idx]
        frames = np.arange(rec.start_frame, rec.end_frame + 1)
        xy = np.column_stack(
            [
                np.linspace(100.0, 220.0, len(frames)),
                np.linspace(300.0, 340.0, len(frames)),
            ]
        )
        fake_traj = BoutPoseTrajectory(
            video=rec.video,
            identity=rec.identity,
            start_frame=rec.start_frame,
            end_frame=rec.end_frame,
            frames=frames,
            nose_xy=xy,
            neck_xy=xy,
            spine_xy=xy,
            tail_xy=xy,
            centroid_xy=xy,
        )

        with (
            patch(
                "jabs.ui.bale.dialog.load_bout_pose_trajectory",
                return_value=fake_traj,
            ),
            caplog.at_level(logging.WARNING, logger="matplotlib.axes._base"),
        ):
            dlg._set_inspector_view("traj", redraw=True)
            dlg.insp_canvas._render_now()
            assert dlg.insp_ax.get_adjustable() == "datalim"
            assert dlg.insp_ax.yaxis_inverted()

            dlg._set_inspector_view("prob", redraw=True)
            dlg.insp_canvas._render_now()
            assert "Ignoring fixed y limits" not in caplog.text
            assert dlg.insp_ax.get_aspect() == "auto"
            assert dlg.insp_ax.get_adjustable() == "box"
            assert not dlg.insp_ax.yaxis_inverted()
            assert dlg.insp_ax.get_ylim() == pytest.approx((-0.04, 1.06))
    finally:
        dlg.close()


def test_sortable_table_columns_numeric_and_send_to_jabs_order(tmp_path: Path) -> None:
    """Clicking bottom table headers sorts numerically (Dur/Animal/Priority) and preserves selection & queue order."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=True)
    # Give varied durations and a multi-digit identity to verify natural numeric sort vs alphabetical
    recs = report.feature_matrix.records
    recs[0].start_frame, recs[0].end_frame, recs[0].duration_frames = 10, 34, 25
    recs[1].start_frame, recs[1].end_frame, recs[1].duration_frames = 20, 119, 100
    recs[2].start_frame, recs[2].end_frame, recs[2].duration_frames = 5, 19, 15
    recs[0].identity = 2
    recs[1].identity = 10
    recs[2].identity = 1

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        idx_all = dlg.behavior_combo.findData("__ALL_MC__")
        assert idx_all >= 0
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(idx_all)
        dlg.behavior_combo.blockSignals(False)
        dlg._on_analysis_finished(report, included_preds=True)
        dlg._set_queue_filter("all", redraw=False)
        dlg._populate_table(redraw_scatter_on_change=False)
        assert dlg.table.rowCount() >= 3

        selected_before = dlg._selected_bout_idx
        cw.seek_to_bout.reset_mock()

        # Click Col 3 ("Duration"): defaults to Descending numeric duration (100f before 25f before 15f)
        dlg._on_table_header_clicked(3)
        durs_desc = [
            recs[int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))].duration_frames
            for r in range(dlg.table.rowCount())
        ]
        assert durs_desc == sorted(durs_desc, reverse=True)
        assert dlg._selected_bout_idx == selected_before
        assert cw.seek_to_bout.call_count == 0
        assert dlg.table.horizontalHeader().isSortIndicatorShown()

        # Click Col 3 again -> toggles to Ascending numeric duration (15f before 25f before 100f)
        dlg._on_table_header_clicked(3)
        durs_asc = [
            recs[int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))].duration_frames
            for r in range(dlg.table.rowCount())
        ]
        assert durs_asc == sorted(durs_asc)

        # Click Col 2 ("Clip"): defaults to Ascending natural numeric order (1, 2, 10 — NOT "1", "10", "2")
        dlg._on_table_header_clicked(2)
        idents_asc = [
            recs[int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))].identity
            for r in range(dlg.table.rowCount())
        ]
        assert idents_asc == sorted(idents_asc)

        # Send to JABS Search Bar must follow the exact sorted table row order
        cw.load_custom_search_queue.reset_mock()
        dlg._on_send_queue_to_search_bar()
        assert cw.load_custom_search_queue.call_count == 1
        sent_hits = cw.load_custom_search_queue.call_args.args[0]
        assert [int(h.identity) for h in sent_hits] == idents_asc

        # Sort column persists across _populate_table()
        dlg._populate_table(redraw_scatter_on_change=False)
        idents_after_repop = [
            recs[int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))].identity
            for r in range(dlg.table.rowCount())
        ]
        assert idents_after_repop == idents_asc
    finally:
        dlg.close()


def test_z_x_c_shortcuts_no_label_and_fast_inplace_triage(tmp_path: Path) -> None:
    """`Z` (Behavior), `X` (No Label / Clear), and `C` (Not-Behavior/None) work cleanly in Predict & Audit modes."""
    from types import SimpleNamespace

    from jabs.project import VideoLabels

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    live_labels = VideoLabels("cage1.top.mp4", 220)
    recs = report.feature_matrix.records
    live_labels.get_track_labels("0", "Turn_Left").label_behavior(
        recs[0].start_frame, recs[0].end_frame
    )
    live_labels.get_track_labels("0", "Turn_Right").label_behavior(
        recs[1].start_frame, recs[1].end_frame
    )
    live_labels.get_track_labels("0", "None").label_behavior(
        recs[2].start_frame, recs[2].end_frame
    )
    proj.video_manager.load_video_labels.side_effect = lambda *_a, **_kw: live_labels
    proj.load_pose_est.side_effect = lambda *_a, **_kw: SimpleNamespace(num_frames=220)
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.pose_est = SimpleNamespace(num_frames=220)
    cw.labels = live_labels

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg.pair_opposite_action.setChecked(False)

        # Switch to 2. Review Predictions (predicted Turn_Left bouts: indices 3, 5)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        assert dlg._mode == "predict"
        assert dlg.clear_label_action.isEnabled()
        assert "(X / Del)" in dlg.clear_label_action.text()

        # Select predicted bout #3 and press [X] -> marks No Label in-place (zero disk write), Undoable!
        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        ev_x = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_X, Qt.KeyboardModifier.NoModifier, "x"
        )
        dlg.keyPressEvent(ev_x)
        assert recs[3].bout_id in dlg._unlabeled_bout_ids
        assert dlg.table.item(row_b3, 1).text() == "○ No Label"
        assert recs[3].source == "predicted"
        dlg._on_undo_clicked()
        assert recs[3].bout_id not in dlg._unlabeled_bout_ids

        # Press [Z] on predicted bout #3 -> confirms Turn_Left and updates row in-place
        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        ev_z = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier, "z"
        )
        dlg.keyPressEvent(ev_z)
        assert recs[3].source == "labeled"
        assert recs[3].class_name == "Turn_Left"
        assert dlg.table.item(row_b3, 1).text() == "✓ Turn_Left"
        # Live pose from CentralWidget was reused directly (zero extra HDF5 pose opens!)
        assert proj.load_pose_est.call_count == 0

        # Now press [X] on that newly labeled predicted bout -> clears annotation on disk & keeps row as ○ No Label
        dlg.keyPressEvent(ev_x)
        assert recs[3].source == "predicted"
        assert recs[3].bout_id in dlg._unlabeled_bout_ids
        assert dlg.table.item(row_b3, 1).text() == "○ No Label"

        # Press [C] -> labels explicit None and updates row in-place
        ev_c = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.NoModifier, "c"
        )
        dlg.keyPressEvent(ev_c)
        assert recs[3].source == "labeled"
        assert recs[3].class_name == "None"
        assert not recs[3].is_positive
        assert dlg.table.item(row_b3, 1).text() == "✗ None"

        # In 1. Audit Labels: on a None bout, [C] keeps None while [Z] switches to Turn_Left
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._set_queue_filter("all", redraw=False)
        dlg._populate_table(redraw_scatter_on_change=False)
        none_idx = next(i for i in dlg._mode_eligible_indices() if recs[i].class_name == "None")
        row_none = dlg._find_table_row_for_bout(none_idx)
        assert row_none is not None
        dlg.table.selectRow(row_none)
        dlg.keyPressEvent(ev_c)
        assert recs[none_idx].class_name == "None"
        assert "Saved" in dlg.table.item(row_none, 0).text()
        with patch("jabs.ui.bale.dialog.MessageDialog.confirm", return_value=True):
            dlg.keyPressEvent(ev_z)
        assert recs[none_idx].class_name == "Turn_Left"
        assert recs[none_idx].is_positive
    finally:
        dlg.close()


def test_gui_timeline_edits_reflect_live_in_explorer_table_and_inspector(tmp_path: Path) -> None:
    """Labeling or clearing a bout in the main JABS GUI reflects immediately in Explorer's table & inspector."""
    from jabs.project import VideoLabels

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    recs = report.feature_matrix.records
    live_labels = VideoLabels("cage1.top.mp4", 220)
    # Seed initial manual labels matching audit bouts 0, 1, 2
    live_labels.get_track_labels("0", "Turn_Left").label_behavior(
        recs[0].start_frame, recs[0].end_frame
    )
    live_labels.get_track_labels("0", "Turn_Right").label_behavior(
        recs[1].start_frame, recs[1].end_frame
    )
    live_labels.get_track_labels("0", "None").label_behavior(
        recs[2].start_frame, recs[2].end_frame
    )
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.labels = live_labels

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        # Switch to 2. Review Predictions and select predicted bout #3
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        cw.seek_to_bout.reset_mock()

        # 1. User labels predicted bout #3 as Turn_Left directly in the main JABS GUI -> emits labels_modified
        live_labels.get_track_labels("0", "Turn_Left").label_behavior(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[3].source == "labeled"
        assert recs[3].class_name == "Turn_Left"
        assert dlg.table.item(row_b3, 1).text() == "✓ Turn_Left"
        assert "Reviewed Prediction: Turn_Left" in dlg.card_title_lbl.text()
        assert (
            "•" in dlg.recalc_btn.text() and "Labels changed on disk" in dlg.recalc_btn.toolTip()
        )
        assert dlg._selected_bout_idx == 3
        assert cw.seek_to_bout.call_count == 0

        # 2. User changes that bout to None in the main JABS GUI -> table updates immediately to Rejected -> None
        live_labels.get_track_labels("0", "Turn_Left").clear_labels(
            recs[3].start_frame, recs[3].end_frame
        )
        live_labels.get_track_labels("0", "None").label_behavior(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[3].class_name == "None"
        assert not recs[3].is_positive
        assert dlg.table.item(row_b3, 1).text() == "✗ None"

        # 3. User clears that bout with [X] in the main JABS GUI -> reverts to Pred: Turn_Left
        live_labels.get_track_labels("0", "None").clear_labels(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[3].source == "predicted"
        assert dlg.table.item(row_b3, 1).text() == "◆ Turn_Left"

        # 4. In 1. Audit Labels, clearing a manual bout in the main GUI marks row ○ No Label without losing selection
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._set_queue_filter("all", redraw=False)
        dlg._populate_table(redraw_scatter_on_change=False)
        row_b0 = dlg._find_table_row_for_bout(0)
        assert row_b0 is not None
        dlg.table.selectRow(row_b0)
        live_labels.get_track_labels("0", "Turn_Left").clear_labels(
            recs[0].start_frame, recs[0].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert dlg._selected_bout_idx == 0
        assert dlg.table.item(row_b0, 1).text() == "○ No Label"
        assert "No Label" in dlg.card_title_lbl.text()

        # Re-labeling it in the main GUI flips the row right back to Labeled: Turn_Right
        live_labels.get_track_labels("0", "Turn_Right").label_behavior(
            recs[0].start_frame, recs[0].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[0].source == "labeled"
        assert recs[0].class_name == "Turn_Right"
        assert dlg.table.item(row_b0, 1).text() == "● Turn_Right"
    finally:
        dlg.close()


def test_label_edges_tab_and_persistent_examined_v_across_reopen(tmp_path: Path) -> None:
    """Label Edge halos isolate cleanly into their own tab and `[V]` Examined flags persist across dialog restarts."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    recs = report.feature_matrix.records
    # Tag predicted Turn_Left bout #5 as a touching Onset Label Edge halo while #3 remains standalone
    recs[5].is_label_halo = True
    recs[5].halo_side = "before"
    recs[5].halo_distance_frames = 0

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        # Switch to Predictions -> To Do isolates standalone bout #3 (zero halo clutter!),
        # and Focus -> Label Edges isolates halo bout #5 cleanly.
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        assert "To Do (1)" in dlg.qf_needs_btn.text()
        assert dlg.table.rowCount() == 1
        assert int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole)) == 3

        # Selecting Focus -> Label Edges shows ONLY halo bout #5 with Label Edge (Onset) badge
        dlg._select_quick_slice("label_edges")
        assert dlg.table.rowCount() == 1
        assert int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole)) == 5
        assert "Label Edge (Onset)" in dlg.table.item(0, 0).text()

        # Quick Select slice helper finds the Label Edge halo cleanly
        matched_halos, _ = dlg._quick_slice_matches("label_edges")
        assert matched_halos == [5]

        # Press [V] on standalone bout #3 -> marks Seen (✓) in-place (Col 4 tag), persists to JSON, Undoable
        dlg._on_filter_reset_all()
        dlg._on_queue_filter_pill_clicked(0)
        dlg.table.selectRow(0)
        assert dlg.table.item(0, 4).text() == "—"
        assert dlg.examine_btn.text() == "✓ Seen (V)"
        ev_v = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier, "v"
        )
        dlg.keyPressEvent(ev_v)
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert (
            "False Pos?" in dlg.table.item(0, 0).text()
        )  # Preserves issue diagnosis while Col 4 shows tag
        assert dlg.table.item(0, 4).text() == "✓"
        assert dlg.examine_btn.text() == "↺ Unseen (V)"
        assert dlg._examined_store.path.is_file()

        # Direct mouse click on Col 4 (`Seen`) toggles Seen OFF and back ON cleanly
        dlg._on_table_cell_clicked(0, 4)
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(0, 4).text() == "—"
        dlg._on_table_cell_clicked(0, 4)
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(0, 4).text() == "✓"

        # Undo restores unseen state both in UI (Col 4 -> "—") and on disk
        dlg._on_undo_clicked()
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(0, 4).text() == "—"
        assert dlg._examined_store.find_match(recs[3]) is None

        # Mark [V] again, then close & reopen a brand-new dialog (simulating JABS restart / Recalculate)
        dlg.keyPressEvent(ev_v)
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg._examined_store.find_match(recs[3]) is not None
    finally:
        dlg.close()

    # Reopen a brand-new BaleDialog on the same project -> bout #3 stays in Done!
    dlg2 = BaleDialog(proj, central_widget=cw)
    dlg2._init_refresh_timer.stop()
    try:
        dlg2._mode = "predict"
        dlg2.mode_predict_btn.setChecked(True)
        dlg2._on_analysis_finished(report, included_preds=True)
        assert recs[3].bout_id in dlg2._reviewed_bout_ids
        assert "To Do (0)" in dlg2.qf_needs_btn.text()
        assert "Done (1)" in dlg2.qf_done_btn.text()
    finally:
        dlg2.close()


def test_auto_examined_on_gui_view_click_play_scrub_search_and_opt_out(tmp_path: Path) -> None:
    """Viewing a bout on the JABS GUI automatically marks `✓ Examined` (Col 4 + disk) without losing diagnosis or breaking Col 4 toggle."""
    from types import SimpleNamespace

    from jabs.behavior_search import SearchHit
    from jabs.project import VideoLabels

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    recs = report.feature_matrix.records
    live_labels = VideoLabels("cage1.top.mp4", 220)
    proj.video_manager.load_video_labels.side_effect = lambda *_a, **_kw: live_labels
    proj.load_pose_est.side_effect = lambda *_a, **_kw: SimpleNamespace(num_frames=220)
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.pose_est = SimpleNamespace(num_frames=220)
    cw.labels = live_labels
    cw.play_bout_clip = MagicMock()
    cw.seek_to_frame_only = MagicMock()

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        assert dlg.auto_mark_viewed_action.isCheckable()
        assert dlg.auto_mark_viewed_action.isChecked() is True

        dlg._on_analysis_finished(report, included_preds=True)
        dlg.pair_opposite_action.setChecked(False)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)

        # 1. Loading the table does NOT auto-mark row 0 before the user views it on the JABS GUI
        assert dlg.table.rowCount() == 2
        row_b3 = dlg._find_table_row_for_bout(3)
        row_b5 = dlg._find_table_row_for_bout(5)
        assert row_b3 is not None and row_b5 is not None
        assert dlg.table.item(row_b3, 4).text() == "—"
        assert dlg.table.item(row_b5, 4).text() == "—"
        assert recs[3].bout_id not in dlg._reviewed_bout_ids

        # 2. Passive keyboard/programmatic selection seeks JABS GUI WITHOUT marking Seen (—)
        dlg._table_mouse_press_btn = None
        dlg._table_mouse_press_col = -1
        dlg.table.selectRow(row_b5)
        assert cw.seek_to_bout.call_count >= 1
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "—"
        dlg.table.selectRow(row_b3)
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "—"
        assert dlg.examine_btn.text() == "✓ Seen (V)"

        # 2a. Single-row left-click (`_on_table_cell_clicked`) seeks JABS and marks Seen (✓)
        dlg._on_table_cell_clicked(row_b3, 2)
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "✓"
        assert "False Pos?" in dlg.table.item(row_b3, 0).text()
        assert "Seen" in dlg.diagnosis_lbl.text() or "✓" in dlg.diagnosis_lbl.text()
        assert dlg.examine_btn.text() == "↺ Unseen (V)"
        assert dlg._examined_store.find_match(recs[3]) is not None
        assert len(dlg._ui_undo_history) == 0
        assert "To Do (1)" in dlg.qf_needs_btn.text()
        assert "Done (1)" in dlg.qf_done_btn.text()

        # 2a-ii. Deferred single-row left-click release fallback marks Seen; multi-row stays unmarked
        dlg._on_table_cell_clicked(row_b3, 4)  # unmark first
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(row_b3)
        dlg._suppress_auto_seek = False
        dlg._table_left_press_pending_seek = True
        dlg._finish_table_left_click_release()
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "✓"

        dlg._on_table_cell_clicked(row_b3, 4)  # unmark again
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        row_flags = (
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows
        )
        dlg._suppress_auto_seek = True
        sel_model = dlg.table.selectionModel()
        sel_model.clearSelection()
        sel_model.select(dlg.table.model().index(row_b3, 0), row_flags)
        sel_model.select(dlg.table.model().index(row_b5, 0), row_flags)
        dlg._suppress_auto_seek = False
        dlg._table_left_press_pending_seek = True
        dlg._finish_table_left_click_release()
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg.table.selectRow(row_b3)

        # 2b. Timeline frame scrub on prob curve auto-marks Seen (✓) without pushing undo
        undo_before_scrub = len(dlg._ui_undo_history)
        dlg._on_prob_curve_frame_clicked(float(recs[3].start_frame + 5))
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "✓"
        assert "False Pos?" in dlg.table.item(row_b3, 0).text()
        assert "Seen" in dlg.diagnosis_lbl.text() or "✓" in dlg.diagnosis_lbl.text()
        assert dlg.examine_btn.text() == "↺ Unseen (V)"
        assert dlg._examined_store.find_match(recs[3]) is not None
        assert len(dlg._ui_undo_history) == undo_before_scrub
        assert "To Do (1)" in dlg.qf_needs_btn.text()
        assert "Done (1)" in dlg.qf_done_btn.text()

        # 3. Clicking Col 4 on auto-seen row_b3 unmarks it back to "—" WITHOUT immediately re-marking
        dlg._on_table_cell_clicked(row_b3, 4)
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "—"
        assert dlg._examined_store.find_match(recs[3]) is None

        # 4. Clicking Col 4 directly on an UNSELECTED unseen row_b5 toggles ON cleanly (no double-toggle!)
        dlg._table_mouse_press_col = 4
        dlg._table_mouse_press_btn = Qt.MouseButton.LeftButton
        dlg.table.selectRow(row_b5)
        dlg._on_table_cell_clicked(row_b5, 4)
        assert recs[5].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "✓"
        # Toggle row_b5 back off so we can test 2D map dot click, Play Clip & external Search Bar
        dlg._on_table_cell_clicked(row_b5, 4)
        assert recs[5].bout_id not in dlg._reviewed_bout_ids

        # 4b. Clicking a 2D map dot with seek_and_mark=True auto-marks Seen (✓); False does not
        dlg._on_scatter_point_clicked(5, seek_and_mark=False)
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg._on_scatter_point_clicked(5, seek_and_mark=True)
        assert recs[5].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "✓"
        dlg._on_table_cell_clicked(row_b5, 4)  # toggle back off
        assert recs[5].bout_id not in dlg._reviewed_bout_ids

        # 5. Pressing Space (Play Clip) on bout #3 auto-marks it Seen (✓)
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(row_b3)
        dlg._suppress_auto_seek = False
        dlg._on_play_clip_clicked()
        assert cw.play_bout_clip.call_count == 1
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "✓"

        # 6. Labeling auto-seen bout #3 with [Z] keeps Col 4 as ✓; viewing again never downgrades it
        ev_z = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier, "z"
        )
        dlg.keyPressEvent(ev_z)
        assert dlg.table.item(row_b3, 4).text() == "✓"
        dlg._on_table_cell_clicked(row_b3, 2)
        assert dlg.table.item(row_b3, 4).text() == "✓"
        assert recs[3].bout_id not in dlg._examined_only_bout_ids

        # 7. External JABS Search Bar navigation (`search_hit_loaded`) auto-marks matching bout #5
        hit_b5 = SearchHit(
            file="cage1.top.mp4",
            identity="0",
            behavior="Turn_Left",
            start_frame=recs[5].start_frame,
            end_frame=recs[5].end_frame,
        )
        dlg._on_external_search_hit_loaded(hit_b5)
        assert recs[5].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "✓"

        # 8. Unchecking `Auto-Mark Seen When Played or Opened in JABS` disables automatic marking
        dlg._on_table_cell_clicked(row_b5, 4)  # unmark
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg.auto_mark_viewed_action.setChecked(False)
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(row_b5)
        dlg._suppress_auto_seek = False
        cw.seek_to_bout.reset_mock()
        dlg._on_table_cell_clicked(row_b5, 2)
        assert cw.seek_to_bout.call_count == 1
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(row_b5)
        dlg._suppress_auto_seek = False
        dlg._table_left_press_pending_seek = True
        dlg._finish_table_left_click_release()
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg._on_scatter_point_clicked(5, seek_and_mark=True)
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg._on_prob_curve_frame_clicked(float(recs[5].start_frame + 5))
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "—"
    finally:
        dlg.close()


def test_bale_auto_seen_real_mouse_events_and_seek_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Real viewport clicks auto-mark Seen, key browsing stays passive, and failed seeks never mark Seen."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    recs = report.feature_matrix.records
    main_win = QtWidgets.QMainWindow()
    raise_calls: list[str] = []
    monkeypatch.setattr(main_win, "raise_", lambda: raise_calls.append("raise"))
    monkeypatch.setattr(main_win, "activateWindow", lambda: raise_calls.append("activate"))

    cw.window = lambda: main_win
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.play_bout_clip = MagicMock(return_value=True)
    cw.seek_to_frame_only = MagicMock()
    cw.seek_to_bout = MagicMock(return_value=True)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.show()
        dlg._on_analysis_finished(report, included_preds=True)
        dlg.pair_opposite_action.setChecked(False)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()

        row_b3 = dlg._find_table_row_for_bout(3)
        row_b5 = dlg._find_table_row_for_bout(5)
        assert row_b3 is not None and row_b5 is not None

        def _click_cell(row: int, col: int) -> None:
            it = dlg.table.item(row, col)
            assert it is not None
            pos = QtCore.QPointF(dlg.table.visualItemRect(it).center())
            press = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(dlg.table.viewport(), press)
            QtWidgets.QApplication.sendEvent(dlg.table.viewport(), release)
            QtWidgets.QApplication.processEvents()

        # 1. Real Down arrow key seeks without marking Seen
        dlg.table.selectRow(row_b3)
        dlg.table.setFocus()
        cw.seek_to_bout.reset_mock()
        key_down = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier, ""
        )
        QtWidgets.QApplication.sendEvent(dlg.table, key_down)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count >= 1
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b5, 4).text() == "—"

        # 2. Real left-click on Col 2 seeks and marks Seen without manual private-attr seeding
        cw.seek_to_bout.reset_mock()
        raise_calls.clear()
        _click_cell(row_b3, 2)
        assert cw.seek_to_bout.call_count == 1
        assert recs[3].bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "✓"

        # 3. Real left-click on Col 4 unmarks cleanly without re-marking
        _click_cell(row_b3, 4)
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(row_b3, 4).text() == "—"

        # 4. Unchecking Auto-Seek prevents row/map clicks from seeking or marking Seen
        dlg.auto_seek_action.setChecked(False)
        cw.seek_to_bout.reset_mock()
        _click_cell(row_b5, 2)
        assert cw.seek_to_bout.call_count == 0
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg._on_scatter_point_clicked(5, seek_and_mark=True)
        assert cw.seek_to_bout.call_count == 0
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        dlg.auto_seek_action.setChecked(True)

        # 5. Header sort clears stale _pending_click_already_sought_row; valid pending row marks Seen without double-seek
        dlg._pending_click_already_sought_row = row_b5
        dlg._on_table_header_clicked(0)
        assert dlg._pending_click_already_sought_row is None
        row_b5 = dlg._find_table_row_for_bout(5)
        assert row_b5 is not None
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(row_b5)
        dlg._suppress_auto_seek = False
        cw.seek_to_bout.reset_mock()
        dlg._pending_click_already_sought_row = row_b5
        dlg._on_table_cell_clicked(row_b5, 2)
        assert cw.seek_to_bout.call_count == 0
        assert recs[5].bout_id in dlg._reviewed_bout_ids
        _click_cell(row_b5, 4)  # unmark again
        assert recs[5].bout_id not in dlg._reviewed_bout_ids

        # 6. Failed seek_to_bout (returns False) never marks Seen, bumps epoch, scrubs old video, or raises JABS
        cw.seek_to_bout.return_value = False
        cw.seek_to_bout.reset_mock()
        cw.seek_to_frame_only.reset_mock()
        raise_calls.clear()
        epoch_before = dlg._bout_seek_epoch
        _click_cell(row_b5, 2)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 1
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg._bout_seek_epoch == epoch_before
        assert raise_calls == []

        cw.seek_to_bout.reset_mock()
        dlg._on_scatter_point_clicked(5, seek_and_mark=True)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 1
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg._bout_seek_epoch == epoch_before
        assert raise_calls == []

        cw.seek_to_bout.reset_mock()
        dlg._on_scatter_point_clicked(3, seek_and_mark=True)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 1
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg._bout_seek_epoch == epoch_before
        assert raise_calls == []

        cw.loaded_video = proj.dir / "other_video.mp4"
        dlg._on_prob_curve_frame_clicked(float(recs[5].start_frame + 5))
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_frame_only.call_count == 0
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert dlg._bout_seek_epoch == epoch_before
        assert raise_calls == []

        # 7. play_bout_clip returning False (stop-playback or failed open) never marks Seen or raises JABS
        cw.play_bout_clip.return_value = False
        raise_calls.clear()
        dlg._on_play_clip_clicked()
        QtWidgets.QApplication.processEvents()
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert raise_calls == []

        # 8. Videos-mode failed seek / stop-playback never marks Seen, bumps epoch, scrubs, or raises JABS
        vrec = VideoSummaryRecord(video="cage_missing.mp4", cage="cage_missing")
        dlg._video_report = VideoScreenerReport(
            project_dir=str(proj.dir),
            behavior="Turn_Left",
            is_multiclass=False,
            include_all_multiclass=False,
            use_postprocessed=False,
            records=[vrec],
            has_any_predictions=True,
            has_any_labels=False,
        )
        dlg._selected_video_name = vrec.video
        vid_epoch_before = dlg._video_seek_epoch
        cw.seek_to_bout.return_value = False
        cw.play_bout_clip.return_value = False
        cw.seek_to_frame_only.reset_mock()
        raise_calls.clear()
        assert dlg._seek_video_in_main_window(vrec, bring_to_front=True, mark_viewed=True) is False
        assert (
            dlg._seek_video_in_main_window(
                vrec, play_focal=True, bring_to_front=True, mark_viewed=True
            )
            is False
        )
        assert not dlg._is_video_seen(vrec.video)
        assert dlg._video_seek_epoch == vid_epoch_before
        assert raise_calls == []
        cw.loaded_video = proj.dir / "other_video.mp4"
        dlg._on_video_timeline_frame_clicked(10.0)
        assert cw.seek_to_frame_only.call_count == 0
        assert not dlg._is_video_seen(vrec.video)
        assert dlg._video_seek_epoch == vid_epoch_before
        assert raise_calls == []

        # 9. ExtendedSelection Ctrl/Cmd+click deselection never seeks or marks Seen
        cw.seek_to_bout.return_value = True
        dlg.auto_mark_viewed_action.setChecked(True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        row_b3 = dlg._find_table_row_for_bout(3)
        row_b5 = dlg._find_table_row_for_bout(5)
        assert row_b3 is not None and row_b5 is not None
        assert (
            dlg.table.selectionMode()
            == QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )

        def _ctrl_click_cell(row: int, col: int) -> None:
            it = dlg.table.item(row, col)
            assert it is not None
            pos = QtCore.QPointF(dlg.table.visualItemRect(it).center())
            press = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.ControlModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
            )
            QtWidgets.QApplication.sendEvent(dlg.table.viewport(), press)
            QtWidgets.QApplication.sendEvent(dlg.table.viewport(), release)
            QtWidgets.QApplication.processEvents()

        # Ensure both bouts are unseen before testing deselection
        for b_id in (recs[3].bout_id, recs[5].bout_id):
            dlg._reviewed_bout_ids.discard(b_id)
            dlg._examined_only_bout_ids.discard(b_id)
        dlg._suppress_auto_seek = True
        row_flags = (
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows
        )
        sel_model = dlg.table.selectionModel()
        sel_model.clearSelection()
        sel_model.select(dlg.table.model().index(row_b3, 0), row_flags)
        sel_model.select(dlg.table.model().index(row_b5, 0), row_flags)
        dlg._selected_bout_idx = 3
        dlg._suppress_auto_seek = False
        cw.seek_to_bout.reset_mock()
        _ctrl_click_cell(row_b5, 2)
        assert {it.row() for it in dlg.table.selectedItems()} == {row_b3}
        assert row_b5 not in {it.row() for it in dlg.table.selectedItems()}
        assert cw.seek_to_bout.call_count == 0
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert recs[3].bout_id not in dlg._reviewed_bout_ids
        assert dlg._selected_bout_idx == 3

        # 9b. Column-jitter release fallback ignores deselected press_row even if one other row stays selected
        cw.seek_to_bout.reset_mock()
        dlg._table_left_press_pending_seek = True
        dlg._table_left_press_row = row_b5
        dlg._finish_table_left_click_release()
        assert cw.seek_to_bout.call_count == 0
        assert recs[5].bout_id not in dlg._reviewed_bout_ids
        assert recs[3].bout_id not in dlg._reviewed_bout_ids

        # 9c. Ctrl/Cmd+clicking the sole selected row leaves selection empty without seeking or marking Seen
        cw.seek_to_bout.reset_mock()
        _ctrl_click_cell(row_b3, 2)
        assert dlg.table.selectedItems() == []
        assert cw.seek_to_bout.call_count == 0
        assert recs[3].bout_id not in dlg._reviewed_bout_ids

        # 10. Closest Bouts: single-click previews without marking Seen; recenter (double-click)
        # marks Seen in Labels mode; labeled reference (Predictions mode) stays unmarked
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        QtWidgets.QApplication.processEvents()
        assert dlg.closest_bouts_table.rowCount() >= 1
        audit_anchor = dlg._selected_bout_idx
        nbr_idx = dlg.closest_bouts_panel.bout_idx_at_row(0)
        assert nbr_idx is not None
        dlg._reviewed_bout_ids.discard(recs[nbr_idx].bout_id)
        dlg._examined_only_bout_ids.discard(recs[nbr_idx].bout_id)
        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_clicked(0, 1)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == audit_anchor
        assert cw.seek_to_bout.call_count == 1
        assert recs[nbr_idx].bout_id not in dlg._reviewed_bout_ids

        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_idx_double_clicked(nbr_idx)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == nbr_idx
        assert cw.seek_to_bout.call_count == 1
        assert recs[nbr_idx].bout_id in dlg._reviewed_bout_ids

        # With Auto-Mark Seen disabled, recentering on a same-tab neighbor still seeks without marking Seen
        assert dlg.closest_bouts_table.rowCount() >= 1
        nbr2_idx = dlg.closest_bouts_panel.bout_idx_at_row(0)
        assert nbr2_idx is not None
        dlg._reviewed_bout_ids.discard(recs[nbr2_idx].bout_id)
        dlg._examined_only_bout_ids.discard(recs[nbr2_idx].bout_id)
        dlg.auto_mark_viewed_action.setChecked(False)
        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_idx_double_clicked(nbr2_idx)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == nbr2_idx
        assert cw.seek_to_bout.call_count == 1
        assert recs[nbr2_idx].bout_id not in dlg._reviewed_bout_ids

        # Predictions mode labeled-reference comparison keeps working bout unchanged and does NOT mark Seen
        dlg.auto_mark_viewed_action.setChecked(True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        assert dlg.closest_bouts_table.rowCount() >= 1
        ref_idx = dlg.closest_bouts_panel.bout_idx_at_row(0)
        assert ref_idx is not None
        assert recs[ref_idx].source == "labeled"
        dlg._reviewed_bout_ids.discard(recs[ref_idx].bout_id)
        dlg._examined_only_bout_ids.discard(recs[ref_idx].bout_id)
        pred_anchor = dlg._selected_bout_idx
        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_clicked(0, 1)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == pred_anchor
        assert cw.seek_to_bout.call_count == 1
        assert recs[ref_idx].bout_id not in dlg._reviewed_bout_ids
    finally:
        dlg.close()
        main_win.close()


def test_bale_resizes_freely_in_x_and_y_across_all_modes_and_stress_states(
    tmp_path: Path,
) -> None:
    """Verify cross-platform X/Y resizability (shrink & grow), zero button clipping/overlap, and dynamic toast stability."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=True)
    # Stress-test long behavior names & long status strings
    proj.settings_manager.behavior_names = [
        "Turn_Left_Very_Long_Behavior_Name",
        "Turn_Right_Very_Long_Behavior_Name",
    ]

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.show()
        QtWidgets.QApplication.processEvents()

        # 1. Cross-platform window flags, size grip, and non-fixed layout constraints
        flags = dlg.windowFlags()
        assert bool(flags & Qt.WindowType.Window)
        assert bool(flags & Qt.WindowType.WindowTitleHint)
        assert bool(flags & Qt.WindowType.WindowSystemMenuHint)
        assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
        assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
        assert bool(flags & Qt.WindowType.WindowCloseButtonHint)
        assert not bool(flags & Qt.WindowType.MSWindowsFixedSizeDialogHint)
        assert dlg.isSizeGripEnabled() is True
        assert dlg.layout() is not None
        assert dlg.layout().sizeConstraint() != QtWidgets.QLayout.SizeConstraint.SetFixedSize
        assert dlg.maximumWidth() >= 10_000
        assert dlg.maximumHeight() >= 10_000
        assert dlg.minimumWidth() <= 700
        assert dlg.minimumSizeHint().width() <= 700

        dlg._on_analysis_finished(report, included_preds=True)

        # 2. Stress state: Predict mode + Label Edges + active Lasso chip + huge status toast + Sub-Types summary
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg._apply_custom_selection(
            list(range(min(3, len(report.feature_matrix.records)))),
            "15 Similar to #9999",
        )
        long_toast = (
            "✓ Saved as Turn_Left_Very_Long_Behavior_Name (+ paired None 120-145) "
            "on study_275.cage_2155.2024-11-12.22.11.top.mp4 (Animal 1) — Undo [⌘Z]"
        )
        dlg.status_summary_label.setText(long_toast)
        assert dlg.status_summary_label.text() == long_toast
        QtWidgets.QApplication.processEvents()

        # Minimum width stays compact even under worst-case badges & 140-char status toast
        assert dlg.minimumSizeHint().width() <= 700

        # 3. Bidirectional X resizing (shrink down to 640 px and expand up to 2100 px)
        for target_w in (1340, 960, 720, 640, 820, 1150, 1600, 2100):
            dlg.resize(target_w, 760)
            QtWidgets.QApplication.processEvents()
            assert dlg.width() == target_w, (
                f"Expected dialog width {target_w}, got {dlg.width()} "
                f"(minHint={dlg.minimumSizeHint()})"
            )
            assert dlg.search_input.width() >= 120

        # 4. Bidirectional Y resizing
        for target_h in (820, 620, 540, 980):
            dlg.resize(1100, target_h)
            QtWidgets.QApplication.processEvents()
            assert dlg.height() == target_h

        # 5. Dynamic toast & Sub-Types mode never jump/expand the user's chosen narrow width
        dlg.resize(740, 680)
        QtWidgets.QApplication.processEvents()
        assert dlg.width() == 740
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        dlg.cage_skew_badge.setText("⚠ Cage Skew (V=0.72)")
        dlg.cage_skew_badge.setVisible(True)
        dlg.subtypes_summary_lbl.setText(
            "Pos+Neg • k=6 (C1:19 • C2:13 • C3:6 • C4:12 • C5:8 • C6:4) • Sil=0.53 • Top η²: long_feature (82%)"
        )
        dlg.status_summary_label.setText("Loaded 500 bouts in 140 ms — " + "x" * 160)
        QtWidgets.QApplication.processEvents()
        assert dlg.width() == 740
        assert dlg.minimumSizeHint().width() <= 700

        # 6. Zero clipped or overlapping visible buttons at narrow (720), medium (960), and wide (1340) widths
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        for w, h in ((720, 680), (960, 720), (1340, 820)):
            dlg.resize(w, h)
            QtWidgets.QApplication.processEvents()
            dlg.scatter_canvas._render_now()
            dlg.insp_canvas._render_now()
            QtWidgets.QApplication.processEvents()
            assert dlg.width() == w and dlg.height() == h
            buttons = [b for b in dlg.findChildren(QtWidgets.QAbstractButton) if b.isVisible()]
            assert len(buttons) >= 15
            for i, b1 in enumerate(buttons):
                parent_w = b1.parentWidget()
                if parent_w is not None:
                    assert parent_w.rect().contains(b1.geometry()), (
                        f"Button '{b1.text()}' clipped at {w}x{h}: {b1.geometry()} vs {parent_w.rect()}"
                    )
                for b2 in buttons[i + 1 :]:
                    if b1.parentWidget() is b2.parentWidget():
                        assert not b1.geometry().intersects(b2.geometry()), (
                            f"Buttons '{b1.text()}' and '{b2.text()}' overlap at {w}x{h}"
                        )

        # 7. Expanded Map [M] also resizes freely in X without locking width
        dlg._toggle_expand_map(True)
        for target_w in (680, 1280, 800):
            dlg.resize(target_w, 700)
            QtWidgets.QApplication.processEvents()
            assert dlg.width() == target_w
        dlg._toggle_expand_map(False)
    finally:
        dlg.close()


@pytest.mark.usefixtures("isolated_app_settings")
def test_jabs_core_windows_resize_freely_in_x_and_y(tmp_path: Path) -> None:
    """Guard core JABS windows (`MainWindow`, `BehaviorSearchDialog`, `MessageDialog`, `AnnotationEditDialog`) against X-axis resize locks."""
    from jabs.ui.dialogs.annotation_edit_dialog import AnnotationEditDialog
    from jabs.ui.dialogs.behavior_search_dialog import BehaviorSearchDialog
    from jabs.ui.dialogs.message_dialog import MessageDialog
    from jabs.ui.main_window import MainWindow

    _ensure_qapp()
    proj, _ = _build_synthetic_explorer_project(tmp_path)
    proj.settings = proj.settings_manager.project_settings

    windows = [
        ("MainWindow", MainWindow("jabs", "JABS", process_pool=MagicMock()), (800, 1100, 1500)),
        ("BehaviorSearchDialog", BehaviorSearchDialog(proj), (500, 800, 1200)),
        (
            "MessageDialog",
            MessageDialog(title="Resize Check", message="Short message"),
            (550, 800, 1100),
        ),
        ("AnnotationEditDialog", AnnotationEditDialog(10, 50), (760, 950, 1250)),
    ]
    for name, win, widths in windows:
        try:
            win.show()
            QtWidgets.QApplication.processEvents()
            assert win.maximumWidth() >= 10_000, f"{name} has locked maximumWidth"
            min_h = max(480, win.minimumSizeHint().height())
            for tw in widths:
                win.resize(tw, min_h)
                QtWidgets.QApplication.processEvents()
                assert win.width() == tw, (
                    f"{name} failed horizontal resize to {tw}px (got {win.width()}px, "
                    f"minHint={win.minimumSizeHint()})"
                )
        finally:
            win.close()


def test_mode4_videos_screener_sorting_filtering_timeline_scrub_and_jabs_handoff(
    tmp_path: Path,
) -> None:
    """Verify Mode 4 (`4. Videos`) whole-video screener: quick pills, 50k buckets, sorting, timeline scrub, JABS handoff, and resize hygiene."""
    from jabs.bale import summarize_project_videos

    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)
    n_frames = 600

    # Configure distinct whole-video profiles across the 6 synthetic cages:
    # cage_00: high frames (420f = 70%), cage_01: high bouts (9 bouts),
    # cage_02: E3a low-confidence positive bout at [100..130], cage_03: normal moderate,
    # cage_04: 0 behavior + E3b near-miss at [220..255], cage_05: 0 behavior clean control
    pred_map: dict[
        str, tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]
    ] = {}

    r0 = np.zeros(n_frames, dtype=np.int32)
    r0[80:500] = 1
    p0 = np.full(n_frames, 0.95, dtype=np.float32)
    pred_map["cage_00.mp4"] = ({0: r0}, {0: p0}, {0: r0.copy()})

    r1 = np.zeros(n_frames, dtype=np.int32)
    p1 = np.full(n_frames, 0.95, dtype=np.float32)
    for k in range(9):
        s = 20 + k * 60
        r1[s : s + 15] = 1
    pred_map["cage_01.mp4"] = ({0: r1}, {0: p1}, {0: r1.copy()})

    r2 = np.zeros(n_frames, dtype=np.int32)
    r2[100:130] = 1
    r2[320:350] = 1
    p2 = np.full(n_frames, 0.04, dtype=np.float32)
    p2[100:130] = 0.57
    p2[320:350] = 0.93
    pred_map["cage_02.mp4"] = ({0: r2}, {0: p2}, {0: r2.copy()})

    r3 = np.zeros(n_frames, dtype=np.int32)
    r3[150:190] = 1
    p3 = np.full(n_frames, 0.95, dtype=np.float32)
    pred_map["cage_03.mp4"] = ({0: r3}, {0: p3}, {0: r3.copy()})

    r4 = np.zeros(n_frames, dtype=np.int32)
    p4 = np.full(n_frames, 0.96, dtype=np.float32)
    p4[220:256] = 0.55
    pred_map["cage_04.mp4"] = ({0: r4}, {0: p4}, {0: r4.copy()})

    r5 = np.zeros(n_frames, dtype=np.int32)
    p5 = np.full(n_frames, 0.98, dtype=np.float32)
    pred_map["cage_05.mp4"] = ({0: r5}, {0: p5}, {0: r5.copy()})

    for v_name in pred_map:
        (proj_dir / "jabs" / "predictions" / f"{Path(v_name).stem}.h5").write_bytes(b"stub")

    project.prediction_manager.load_predictions.side_effect = lambda v, _b: pred_map.get(
        v, ({}, {}, {})
    )

    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = Path(proj_dir / "cage_00.mp4")
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        dlg.show()
        QtWidgets.QApplication.processEvents()

        # Preload bout report + switch to 4. Videos mode with synchronously computed video report
        bout_rep = run_bale(project, "Grooming", include_predictions=True, space="classifier")
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        # Keep cage_05.mp4 as a genuine unlabeled zero-behavior clean control (no human-vs-model E4 disagreement)
        (proj_dir / "jabs" / "annotations" / "cage_05.json").unlink(missing_ok=True)
        vid_rep = summarize_project_videos(project, "Grooming", include_all_multiclass=False)

        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()

        # 1. Mode 4 UI stack, table schema, visibility, and strict NoFocus policy
        assert dlg._mode == "videos"
        assert dlg.bottom_table_stack.currentIndex() == 1
        assert dlg.table.columnCount() == 5
        assert dlg.video_table.columnCount() == 10
        assert dlg.video_table.horizontalHeaderItem(9).text() == "Seen"
        assert dlg.video_table.rowCount() == 6
        assert dlg.videos_bar.isVisible()
        assert dlg.video_action_bar.isVisible()
        assert not dlg.bout_act_container.isVisible()
        for w_host in (dlg.videos_bar, dlg.video_action_bar, dlg.video_qbar_widget):
            for btn in w_host.findChildren(QtWidgets.QPushButton):
                assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus
            for combo in w_host.findChildren(QtWidgets.QComboBox):
                assert combo.focusPolicy() == Qt.FocusPolicy.NoFocus

        # 2. Quick filter pills find high-frame, high-bout, zero-behavior, and 50k outlier videos immediately
        dlg.vf_high_frames_btn.click()
        assert dlg.video_table.rowCount() == 1
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_00.mp4"

        dlg.vf_high_bouts_btn.click()
        assert dlg.video_table.rowCount() == 1
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_01.mp4"

        dlg.vf_zero_btn.click()
        zero_vids = {
            dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for r in range(dlg.video_table.rowCount())
        }
        assert zero_vids == {"cage_04.mp4", "cage_05.mp4"}

        dlg.vf_outliers_btn.click()
        outlier_vids = {
            dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for r in range(dlg.video_table.rowCount())
        }
        assert {"cage_00.mp4", "cage_01.mp4", "cage_02.mp4", "cage_04.mp4"}.issubset(outlier_vids)
        assert "cage_05.mp4" not in outlier_vids

        # 3. Restore All Videos + verify numeric header sorting on Frames (% Time) and Bouts
        dlg.vf_all_btn.click()
        assert dlg.video_table.rowCount() == 6
        dlg._video_table_sort_col = 0  # Reset so clicking col 2 sets descending cleanly
        dlg._on_video_table_header_clicked(2)  # Frames (% Time) DESC
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_00.mp4"
        dlg._on_video_table_header_clicked(3)  # Bouts DESC
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_01.mp4"

        # 4. Send Videos to JABS Search Bar preserves exact displayed video_table sort order
        expected_order = [
            dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for r in range(dlg.video_table.rowCount())
        ]
        dlg._on_send_videos_to_search_bar()
        assert central_mock.load_custom_search_queue.call_count == 1
        sent_hits = central_mock.load_custom_search_queue.call_args[0][0]
        assert [h.file for h in sent_hits] == expected_order

        # 5. Select E3a video (cage_02.mp4) -> Open in JABS, Frame 0, Timeline scrub, and Space play
        central_mock.reset_mock()
        dlg._select_video_by_name("cage_02.mp4")
        dlg._on_video_open_clicked()
        assert central_mock.seek_to_bout.call_count >= 1
        last_args = central_mock.seek_to_bout.call_args
        assert last_args[0][0] == "cage_02.mp4"
        assert last_args[0][2] == 100

        central_mock.reset_mock()
        dlg._on_video_open_start_clicked()
        assert central_mock.seek_to_bout.call_count == 1
        assert central_mock.seek_to_bout.call_args[0][2] == 0
        assert central_mock.seek_to_bout.call_args[1].get("select_span") is False

        central_mock.reset_mock()
        central_mock.loaded_video = Path(proj_dir / "cage_02.mp4")
        dlg._on_prob_curve_frame_clicked(125.0)
        central_mock.seek_to_frame_only.assert_called_once_with(125)

        central_mock.reset_mock()
        dlg.video_table.setFocus()
        ev_space = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "
        )
        QtWidgets.QApplication.sendEvent(dlg.video_table, ev_space)
        assert central_mock.play_bout_clip.call_count == 1

        # 6. Resize freedom & zero overlapping/clipped visible buttons in 4. Videos mode
        assert dlg.minimumSizeHint().width() <= 700
        for w, h in ((720, 680), (1340, 820)):
            dlg.resize(w, h)
            QtWidgets.QApplication.processEvents()
            dlg.scatter_canvas._render_now()
            dlg.insp_canvas._render_now()
            QtWidgets.QApplication.processEvents()
            assert dlg.width() == w and dlg.height() == h
            buttons = [b for b in dlg.findChildren(QtWidgets.QAbstractButton) if b.isVisible()]
            for i, b1 in enumerate(buttons):
                parent_w = b1.parentWidget()
                if parent_w is not None:
                    assert parent_w.rect().contains(b1.geometry()), (
                        f"Mode 4 button '{b1.text()}' clipped at {w}x{h}: {b1.geometry()} vs {parent_w.rect()}"
                    )
                for b2 in buttons[i + 1 :]:
                    if b1.parentWidget() is b2.parentWidget():
                        assert not b1.geometry().intersects(b2.geometry()), (
                            f"Mode 4 buttons '{b1.text()}' and '{b2.text()}' overlap at {w}x{h}"
                        )

        # 7. Drill down into `2. Predictions` for selected video restores bout table cleanly
        dlg._on_video_inspect_bouts_clicked("predict")
        QtWidgets.QApplication.processEvents()
        assert dlg._mode == "predict"
        assert dlg.bottom_table_stack.currentIndex() == 0
    finally:
        dlg.close()


def test_bale_ui_mode4_speed_races_shortcuts_and_filters(
    tmp_path: Path, monkeypatch, perf_budget_scale: float
) -> None:
    """Verify Mode 4 performance (250 rows), worker race/stale rejection, shortcut isolation, search, lasso, and CSV export."""
    import time

    from jabs.bale import (
        VideoScreenerReport,
        VideoSummaryRecord,
        classify_video_outliers,
        run_bale,
        summarize_project_videos,
    )
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path / "mode4_hardening")
    n_frames = 600
    pred_map: dict[
        str, tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]
    ] = {}
    for idx, v_name in enumerate(project.video_manager.videos):
        r = np.zeros(n_frames, dtype=np.int32)
        p = np.full(n_frames, 0.96, dtype=np.float32)
        if idx == 0:
            r[80:500] = 1
        elif idx == 1:
            for k in range(6):
                r[20 + k * 70 : 35 + k * 70] = 1
        elif idx == 2:
            r[100:130] = 1
            p[100:130] = 0.57
        elif idx == 3:
            r[150:190] = 1
        elif idx == 4:
            p[220:256] = 0.55
        pred_map[v_name] = ({0: r}, {0: p}, {0: r.copy()})
        (proj_dir / "jabs" / "predictions" / f"{Path(v_name).stem}.h5").write_bytes(b"stub")
    project.prediction_manager.load_predictions.side_effect = lambda v, _b: pred_map.get(
        v, ({}, {}, {})
    )
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = None
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        dlg.show()
        QtWidgets.QApplication.processEvents()

        bout_rep = run_bale(project, "Grooming", include_predictions=True, space="classifier")
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        vid_rep = summarize_project_videos(project, "Grooming", include_all_multiclass=False)

        # Enter Mode 4
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()

        # 1. Undo button hidden, recalc_btn shows "↻" with Rescan tooltip, and bout shortcuts (Z/X/C/V/1/2/Cmd+Z) are isolated
        assert not dlg.undo_btn.isVisible()
        assert "↻" in dlg.recalc_btn.text() and "Rescan" in dlg.recalc_btn.toolTip()
        dlg._ui_undo_history.append({"disk_mutated": False})
        dlg.undo_btn.setEnabled(True)
        for key_code, mod in (
            (Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier),
            (Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_X, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_C, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_2, Qt.KeyboardModifier.NoModifier),
        ):
            ev = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key_code, mod, "")
            dlg._dispatch_shortcut_key(ev)
        assert len(dlg._ui_undo_history) == 1  # Cmd+Z did NOT pop bout undo stack in Mode 4!
        dlg._ui_undo_history.clear()
        dlg.undo_btn.setEnabled(False)

        # 2. Worker race & stale-key rejection
        launched: list[tuple[str, bool]] = []
        monkeypatch.setattr(
            dlg._thread_pool,
            "start",
            lambda w: launched.append((str(w.behavior or ""), bool(w.include_all_multiclass))),
        )
        dlg._video_worker = MagicMock()
        dlg.refresh_video_summary(force=True)
        assert dlg._queued_video_refresh is True
        # Deliver stale key -> ignored & triggers queued fresh scan
        dlg._on_video_summary_finished(vid_rep, ("StaleBehavior", False), req_id=9999)
        assert len(launched) == 1
        dlg._video_worker = None
        dlg._queued_video_refresh = False

        # 3. Behavior change in Mode 4 does NOT launch slow Parquet CV (`refresh_analysis`)
        bout_refresh_called = False
        orig_refresh = dlg.refresh_analysis

        def _spy_refresh() -> None:
            nonlocal bout_refresh_called
            bout_refresh_called = True
            orig_refresh()

        monkeypatch.setattr(dlg, "refresh_analysis", _spy_refresh)
        dlg._on_behavior_combo_changed()
        assert not bout_refresh_called
        assert dlg._analysis_needed_on_bout_mode is True
        dlg._video_worker = None

        # Restore report and verify background _on_analysis_finished preserves Mode 4 zoom & status
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg._scatter_view_limits = ((0.0, 5.0), (0.0, 20.0))
        dlg.status_summary_label.setText("Mode 4 preserved status")
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        assert dlg._scatter_view_limits == ((0.0, 5.0), (0.0, 20.0))
        assert dlg.status_summary_label.text() == "Mode 4 preserved status"
        assert "↻" in dlg.recalc_btn.text() and "Rescan" in dlg.recalc_btn.toolTip()

        # 4. Search text updates table + scatter cleanly via debounce flush
        dlg.video_search_input.setText("cage_00")
        dlg._flush_video_search_if_pending()
        assert dlg.video_table.rowCount() == 1
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_00.mp4"
        dlg.video_search_input.clear()
        dlg._flush_video_search_if_pending()
        assert dlg.video_table.rowCount() == 6

        # 5. Box selecting a dimmed point outside active preset relaxes filter back to `all` so rows appear
        dlg.vf_zero_btn.click()
        assert dlg._video_preset == "zero_all"
        # cage_00.mp4 has high frames/bouts (dimmed under zero_all); box around it!
        rec0 = dlg._get_video_record("cage_00.mp4")
        assert rec0 is not None
        bx, by = float(rec0.active_bouts("predictions")), float(rec0.active_pct("predictions"))
        dlg._on_video_scatter_box_selected(bx - 0.5, bx + 0.5, by - 0.5, by + 0.5)
        assert dlg._video_preset == "all"
        assert dlg.video_table.rowCount() >= 1
        assert dlg.video_clear_sel_btn.isVisible()
        dlg._on_clear_video_map_selection()
        assert not dlg.video_clear_sel_btn.isVisible()

        # 6. Right-click suppresses auto-seek; same-row left-click on row 1 seeks JABS & auto-marks Seen
        central_mock.reset_mock()
        dlg._video_table_mouse_press_btn = Qt.MouseButton.RightButton
        dlg.video_table.selectRow(1)
        assert central_mock.seek_to_bout.call_count == 0
        dlg._video_table_mouse_press_btn = Qt.MouseButton.LeftButton
        dlg._pending_video_click_already_sought_name = None
        dlg._on_video_table_cell_clicked(1, 0)
        assert central_mock.seek_to_bout.call_count == 1
        assert "To Do (5)" in dlg.video_todo_btn.text()

        # 7. Unlabeled Only toggle (all 6 synthetic cages carry labels -> 0 unlabeled) + Source switch + CSV export
        dlg.video_todo_btn.setChecked(False)
        dlg.videos_unlabeled_btn.setChecked(True)
        assert dlg.video_table.rowCount() == 0
        dlg.videos_unlabeled_btn.setChecked(False)
        assert dlg.video_table.rowCount() == 6
        lbl_idx = dlg.videos_source_combo.findData("labels")
        assert lbl_idx >= 0
        dlg.videos_source_combo.setCurrentIndex(lbl_idx)
        assert dlg._video_source == "labels"
        dlg.videos_source_combo.setCurrentIndex(dlg.videos_source_combo.findData("predictions"))

        # Export CSV writes ONLY currently filtered visible rows in displayed sort order
        dlg.vf_zero_btn.click()
        csv_out = tmp_path / "exported_zero.csv"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *a, **kw: (str(csv_out), "CSV Files (*.csv)"),
        )
        monkeypatch.setattr(
            "jabs.ui.bale.dialog.MessageDialog.information",
            lambda *a, **kw: None,
        )
        dlg._on_export_videos_csv_clicked()
        assert csv_out.is_file()
        lines = csv_out.read_text().strip().splitlines()
        assert len(lines) == 1 + dlg.video_table.rowCount()

        # 8. Table repopulation & row-stepping performance regression guard (250 synthetic videos!)
        synth_recs = [
            VideoSummaryRecord(
                video=f"study_275.cage_{2100 + (i % 20)}.2024-11-12.{i // 60:02d}.{i % 60:02d}.top.mp4",
                n_animals=3,
                valid_frames=5400,
                max_track_frames=1800,
                has_predictions=True,
                pred_pos_frames=int((i * 19) % 900),
                pred_bout_count=int(i % 18),
                pred_max_bout_frames=int(15 + (i % 120)),
                pred_pos_pct=float(((i * 19) % 900) / 54.0),
                pred_mean_prob=0.84,
                pred_min_bout_prob=0.62 if (i % 11 == 0) else 0.84,
                pred_low_conf_pos_bouts=1 if (i % 11 == 0) else 0,
                pred_low_conf_none_spans=1 if (i % 13 == 0) else 0,
                pred_low_conf_none_frames=21 if (i % 13 == 0) else 0,
                has_labels=(i % 7 == 0),
                label_pos_bouts=2 if (i % 7 == 0) else 0,
                label_neg_bouts=2 if (i % 7 == 0) else 0,
                label_dual_class_tracks=1 if (i % 7 == 0) else 0,
            )
            for i in range(250)
        ]
        classify_video_outliers(synth_recs, source="predictions")
        big_rep = VideoScreenerReport(
            project_dir=proj_dir,
            behavior="Grooming",
            is_multiclass=False,
            include_all_multiclass=False,
            use_postprocessed=True,
            records=synth_recs,
            has_any_predictions=True,
            has_any_labels=True,
        )
        dlg._video_preset = "all"
        dlg._video_report = big_rep
        t0 = time.perf_counter()
        dlg._populate_video_table(redraw_scatter_on_change=False)
        t_pop_ms = (time.perf_counter() - t0) * 1000.0
        assert dlg.video_table.rowCount() == 250
        assert t_pop_ms < 750.0 * perf_budget_scale, (
            f"250-row video_table repopulate too slow: {t_pop_ms:.1f} ms"
        )
        # Check Near-Miss formatting has zero `s` unit collision (uses `1 (0.7s)`, never `1s (21f)`)
        e3b_cells = [
            dlg.video_table.item(r, 6).text()
            for r in range(dlg.video_table.rowCount())
            if dlg.video_table.item(r, 6) is not None and dlg.video_table.item(r, 6).text() != "—"
        ]
        assert e3b_cells and all("s (" not in txt and txt.endswith("s)") for txt in e3b_cells)

        # Fast ring-only row stepping
        dlg._draw_video_scatter()
        t_step0 = time.perf_counter()
        dlg._step_table_row(1)
        dlg._step_table_row(1)
        t_step_ms = (time.perf_counter() - t_step0) * 1000.0
        assert t_step_ms < 300.0 * perf_budget_scale, (
            f"Mode 4 row stepping too slow: {t_step_ms:.1f} ms"
        )
    finally:
        dlg.close()


def test_examined_bout_store_legacy_filename_fallback(tmp_path: Path) -> None:
    """Verify ExaminedBoutStore reads legacy label_explorer_reviewed.json and writes bale_reviewed.json."""
    from jabs.bale.examined_store import (
        LEGACY_FILENAME,
        ExaminedBoutStore,
        make_bout_signature_key,
    )
    from jabs.bale.models import BoutRecord

    rec = BoutRecord(
        bout_id=0,
        video="vid_a.mp4",
        identity=0,
        behavior="Grooming",
        class_name="Grooming",
        start_frame=10,
        end_frame=30,
        duration_frames=21,
        source="labeled",
        is_positive=True,
    )
    key = make_bout_signature_key(rec)
    session_dir = tmp_path / "jabs" / "session"
    session_dir.mkdir(parents=True, exist_ok=True)
    legacy_path = session_dir / LEGACY_FILENAME
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": {
                    key: {
                        "key": key,
                        "video": "vid_a.mp4",
                        "identity": 0,
                        "behavior": "Grooming",
                        "origin_source": "labeled",
                        "start_frame": 10,
                        "end_frame": 30,
                        "action": "examined",
                        "note": "✓ Examined",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    store = ExaminedBoutStore(tmp_path)
    assert store.count() == 1
    assert store.find_match(rec) is not None
    store.save()
    assert (session_dir / "bale_reviewed.json").is_file()


def test_custom_bout_list_search_query_preserves_rank_order() -> None:
    """Verify CustomBoutListSearchQuery keeps explicit rank order in search_behaviors and SearchBarWidget."""
    from jabs.behavior_search import CustomBoutListSearchQuery, SearchHit, search_behaviors
    from jabs.ui.search_bar_widget import SearchBarWidget

    _ensure_qapp()
    hits = (
        SearchHit(
            file="vid_z.mp4", identity="1", behavior="Grooming", start_frame=200, end_frame=240
        ),
        SearchHit(
            file="vid_a.mp4", identity="0", behavior="Grooming", start_frame=10, end_frame=30
        ),
        SearchHit(
            file="vid_m.mp4", identity="2", behavior="Grooming", start_frame=50, end_frame=80
        ),
    )
    query = CustomBoutListSearchQuery(
        hits=hits, description="BALE Top Suspects", preserve_rank_order=True
    )
    assert search_behaviors(None, query) == list(hits)

    bar = SearchBarWidget()
    try:
        bar.update_search(query)
        assert bar.text_label.text() == "BALE Top Suspects"
        assert bar.current_search_hit == hits[0]
        bar._on_next_clicked()
        assert bar.current_search_hit == hits[1]
        bar._on_next_clicked()
        assert bar.current_search_hit == hits[2]
        bar._on_prev_clicked()
        assert bar.current_search_hit == hits[1]
    finally:
        bar.close()


def test_arena_spatial_map_toggle_inverted_y_zoom_and_nan_selection(tmp_path: Path) -> None:
    """Verify `🗺 Arena [A]` toggle, `A` shortcut, inverted-Y zoom preservation, and NaN-safe selection."""
    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        n_bouts = len(rep.feature_matrix.records)
        coords_xy = np.tile(np.array([[220.0, 180.0]], dtype=np.float32), (n_bouts, 1))
        coords_xy[-1] = np.nan  # Include an unmapped NaN bout cleanly
        valid_mask = np.ones(n_bouts, dtype=bool)
        valid_mask[-1] = False
        rep.spatial = BoutSpatialResult(
            coords_xy=coords_xy,
            nose_xy=coords_xy.copy(),
            valid_mask=valid_mask,
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 120, dtype=np.uint8),
            static_objects={
                "corners": np.array(
                    [[100, 100], [700, 100], [700, 500], [100, 500]], dtype=np.float32
                )
            },
            elapsed_ms=4.2,
        )
        dlg._on_analysis_finished(rep, included_preds=False)
        dlg.show()
        QtWidgets.QApplication.processEvents()

        # Default to Cage Map ("spatial") when spatial coordinates are mapped
        assert dlg._proj_method == "spatial"
        assert dlg.map_view_cage_btn.isChecked()
        assert dlg._proj_menu_actions["spatial"].isChecked()

        y0, y1 = dlg.scatter_ax.get_ylim()
        assert y0 > y1, "Arena spatial map must keep top-down inverted Y axis"

        # Box zoom AND wheel zoom must preserve inverted Y (never flip upside down)
        dlg._on_scatter_zoom_box(150.0, 350.0, 100.0, 300.0)
        zy0, zy1 = dlg.scatter_ax.get_ylim()
        assert zy0 > zy1
        dlg._on_scatter_wheel_zoom(250.0, 200.0, 0.8)
        wy0, wy1 = dlg.scatter_ax.get_ylim()
        assert wy0 > wy1

        # NaN-safe box & lasso selection must not select the NaN bout
        dlg._on_scatter_box_selected(100.0, 400.0, 100.0, 300.0, additive=False)
        assert (n_bouts - 1) not in dlg._lasso_selected_indices
        poly = np.array([[100.0, 100.0], [400.0, 100.0], [400.0, 300.0], [100.0, 300.0]])
        dlg._on_scatter_lasso_selected(poly, additive=False)
        assert (n_bouts - 1) not in dlg._lasso_selected_indices

        # Switch to Groups -> defaults cleanly to Similarity ("pca"), preserves cached spatial!
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        QtWidgets.QApplication.processEvents()
        assert dlg._report is not None
        assert dlg._report.spatial is not None
        assert dlg._proj_method == "pca"
        assert dlg.map_view_sim_btn.isChecked()

        # Pressing A toggles to Cage Map ("spatial") inside Groups, then back to Similarity ("pca")
        ev_a = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier, "a"
        )
        QtWidgets.QApplication.sendEvent(dlg, ev_a)
        assert dlg._proj_method == "spatial"
        assert dlg.map_view_cage_btn.isChecked()
        QtWidgets.QApplication.sendEvent(dlg, ev_a)
        assert dlg._proj_method == "pca"
        assert dlg.map_view_sim_btn.isChecked()

        # Mode 4 (Videos) hides the map view overlay and unified Filter button
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        assert not dlg.map_view_overlay.isVisible()
        assert not dlg.table_filter_btn.isVisible()
    finally:
        dlg.close()


def test_class_and_table_filters_sync_pca_and_arena_plots(tmp_path: Path) -> None:
    """Verify Class Filter dropdowns, search text, Quick Select, and Esc sync across Table, PCA, and Arena plots."""
    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        n_bouts = len(rep.feature_matrix.records)
        rng = np.random.default_rng(7)
        coords_xy = rng.uniform(100.0, 500.0, size=(n_bouts, 2)).astype(np.float32)
        rep.spatial = BoutSpatialResult(
            coords_xy=coords_xy,
            nose_xy=coords_xy.copy(),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 120, dtype=np.uint8),
            static_objects={},
            elapsed_ms=2.1,
        )
        dlg._on_analysis_finished(rep, included_preds=False)
        dlg.show()
        QtWidgets.QApplication.processEvents()

        # Unified Filter button carries NoFocus so Spacebar still plays clips cleanly
        assert dlg.table_filter_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        records = rep.feature_matrix.records
        pos_ids = {i for i, r in enumerate(records) if r.is_positive}
        neg_ids = {i for i, r in enumerate(records) if not r.is_positive}
        assert pos_ids and neg_ids

        # Switch to All Bouts queue and Similarity Map to capture full-cloud PCA limits
        dlg.qf_all_btn.setChecked(True)
        dlg._on_queue_filter_pill_clicked(1)
        dlg._toggle_arena_map(False)
        assert dlg._scatter_default_limits is not None
        full_pca_xlim, full_pca_ylim = dlg._scatter_default_limits

        # 1. Selecting Positive Only in table_filter_btn syncs table rows AND PCA plot
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        assert dlg.table_filter_btn.popup_widget().isVisible()
        assert (
            dlg.table_filter_btn.popup_widget().height()
            >= dlg.table_filter_btn._panel_layout.sizeHint().height()
        )
        dlg.table_filter_btn._only_buttons[("class", "pos")].click()
        dlg.table_filter_btn.popup_widget().hide()
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_class_filters == {"pos"}
        pca_picks = set(dlg.scatter_canvas._pick_global_indices.tolist())
        assert pca_picks == pos_ids
        assert dlg.table.rowCount() == len(pos_ids)
        assert dlg._scatter_default_limits == (full_pca_xlim, full_pca_ylim)

        # Switching to Arena [A] keeps the exact same positive class filter + inverted-Y bounds
        dlg._toggle_arena_map(True)
        arena_picks_pos = set(dlg.scatter_canvas._pick_global_indices.tolist())
        assert arena_picks_pos == pos_ids
        ay0, ay1 = dlg.scatter_ax.get_ylim()
        assert ay0 > ay1

        # 2. Selecting Negative Only in table_filter_btn updates Arena plot & table rows
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        assert dlg.table_filter_btn.popup_widget().isVisible()
        dlg.table_filter_btn._only_buttons[("class", "neg")].click()
        assert dlg._selected_class_filters == {"neg"}
        arena_picks_neg = set(dlg.scatter_canvas._pick_global_indices.tolist())
        assert arena_picks_neg == neg_ids
        assert dlg.table.rowCount() == len(neg_ids)

        # Back to All Classes via Reset All button
        dlg.table_filter_btn._reset_btn.click()
        dlg.table_filter_btn.popup_widget().hide()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (pos_ids | neg_ids)

        # 3. Text filtering ("Grooming" vs "Not-Grooming") never matches "Not-Grooming" for "Grooming"
        # and immediately updates Arena + PCA scatter plots even when row 0 stays identical
        dlg.search_input.setText("Grooming")
        QtWidgets.QApplication.processEvents()
        search_pos_picks = set(dlg.scatter_canvas._pick_global_indices.tolist())
        assert search_pos_picks == pos_ids
        assert dlg.table.rowCount() == len(pos_ids)

        dlg.search_input.setText("Not-Grooming")
        QtWidgets.QApplication.processEvents()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == neg_ids
        assert dlg.table.rowCount() == len(neg_ids)
        dlg.search_input.clear()
        QtWidgets.QApplication.processEvents()

        # 4. Quick Select cohort filters Arena plot (and PCA on toggle back), and Esc restores all
        dlg._select_quick_slice("class:Grooming")
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == pos_ids
        dlg._toggle_arena_map(False)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == pos_ids
        ev_esc = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""
        )
        dlg.keyPressEvent(ev_esc)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (pos_ids | neg_ids)
    finally:
        dlg.close()


def test_perf_ui_interactive_header_o1_ring_search_debounce_and_clean_close(
    tmp_path: Path,
) -> None:
    """C2 + C3 + C4 + C6/M6 regressions: Interactive table header, O(1) scatter ring, search debounce, timer stop."""
    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        dlg._on_analysis_finished(rep, included_preds=False)
        dlg.resize(1340, 820)
        dlg.show()
        QtWidgets.QApplication.processEvents()

        # C2: Header modes stay Interactive (col 2 Stretch) after populate and in-place row update
        hdr = dlg.table.horizontalHeader()
        for col in (0, 1, 3, 4):
            assert hdr.sectionResizeMode(col) == QtWidgets.QHeaderView.ResizeMode.Interactive
        assert hdr.sectionResizeMode(2) == QtWidgets.QHeaderView.ResizeMode.Stretch
        dlg._update_table_rows_in_place({0})
        for col in (0, 1, 3, 4):
            assert hdr.sectionResizeMode(col) == QtWidgets.QHeaderView.ResizeMode.Interactive

        # C3: Row stepping moves the persistent O(1) selection ring without calling _draw_scatter
        # (Visit row 1 and row 0 once first so their initial auto-Examined transitions settle)
        assert dlg._bout_scatter_sel_artist is not None
        if dlg.table.rowCount() >= 2:
            from PySide6.QtTest import QTest

            dlg.table.selectRow(1)
            QTest.qWait(80)
            dlg.table.selectRow(0)
            QTest.qWait(80)
            for _ in range(25):
                if not dlg._scatter_redraw_timer.isActive():
                    break
                QTest.qWait(20)
            QtWidgets.QApplication.processEvents()
            assert not dlg._scatter_redraw_timer.isActive()
            with patch.object(dlg, "_draw_scatter", wraps=dlg._draw_scatter) as spy_draw:
                dlg.table.selectRow(1)
                QTest.qWait(70)
                dlg.table.selectRow(0)
                QTest.qWait(70)
                assert not dlg._scatter_redraw_timer.isActive()
                assert spy_draw.call_count == 0
                assert dlg._bout_scatter_sel_artist.get_visible()

        # C4: Focused typing activates 120 ms debounce timer; flush applies filter immediately
        dlg._set_queue_filter("all", redraw=False)
        with patch.object(dlg.search_input, "hasFocus", return_value=True):
            dlg.search_input.setText("Not-Grooming")
            assert dlg._bout_search_timer.isActive()
            dlg._flush_bout_search_if_pending()
            assert not dlg._bout_search_timer.isActive()
            assert dlg.table.rowCount() >= 1

        # C6 / M6: Coalesced resize/viewport timers and active worker cancel_event stop on close
        assert dlg.scatter_canvas._resize_timer.interval() == 50
        assert dlg.scatter_canvas._viewport_timer.interval() == 60
        dummy_worker = MagicMock()
        import threading

        dummy_worker.cancel_event = threading.Event()
        dlg._active_worker = dummy_worker
        dlg.scatter_canvas._resize_timer.start()
        dlg.insp_canvas._viewport_timer.start()
        dlg.close()
        assert dummy_worker.cancel_event.is_set()
        assert not dlg.scatter_canvas._resize_timer.isActive()
        assert not dlg.insp_canvas._viewport_timer.isActive()
    finally:
        dlg.close()


def test_pr608_review_lazy_import_menu_lifecycle_worker_slots_and_timeline_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #608 review (#1, #3, #4, #6, #8, #10): lazy dialog export, guarded destroyed, bound worker slots, MessageDialog, timeline & signal sync."""
    from types import SimpleNamespace

    import jabs.ui.dialogs as dialogs_pkg
    from jabs.ui.dialogs.message_dialog import MessageDialog
    from jabs.ui.main_window.central_widget import CentralWidget
    from jabs.ui.main_window.menu_handlers import MenuHandlers

    # #1: BaleDialog is not re-exported from jabs.ui.dialogs (keeps startup lazy & matplotlib-safe)
    assert "BaleDialog" not in dialogs_pkg.__all__
    assert not hasattr(dialogs_pkg, "BaleDialog")

    # #8: Zero QMessageBox calls in the BALE UI modules
    assert [name for name, src in _bale_ui_sources().items() if "QMessageBox" in src] == []

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"

    # #3: Old dialog's deferred `destroyed` signal must NOT clear replacement dialog reference
    win = SimpleNamespace(
        _project=project,
        _central_widget=central_mock,
        _bale_dialog=None,
    )
    mh = MenuHandlers(win)
    mh.open_bale_dialog()
    dlg1 = win._bale_dialog
    assert dlg1 is not None
    project2, _ = _build_synthetic_explorer_project(tmp_path / "proj2")
    win._project = project2
    mh.open_bale_dialog()
    dlg2 = win._bale_dialog
    assert dlg2 is not None and dlg2 is not dlg1
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    QtWidgets.QApplication.processEvents()
    assert win._bale_dialog is dlg2

    # #8: _on_reset_examined_flags uses MessageDialog.confirm
    confirm_msgs: list[str] = []
    monkeypatch.setattr(
        MessageDialog,
        "confirm",
        staticmethod(lambda *_a, **kw: confirm_msgs.append(str(kw.get("message", ""))) or False),
    )
    rep = run_bale(project2, "Grooming", include_predictions=False, space="classifier")
    dlg2._on_analysis_finished(rep, included_preds=False)
    dlg2._examined_only_bout_ids.add(rep.feature_matrix.records[0].bout_id)
    dlg2._examined_store.count = MagicMock(return_value=1)
    dlg2._on_reset_examined_flags(all_behaviors=False)
    assert len(confirm_msgs) == 1

    # #4: Calling _on_analysis_finished / _on_analysis_error after close returns safely without touching _init_refresh_timer
    dlg2.close()
    assert dlg2._is_closing is True
    dlg2._init_refresh_timer = MagicMock()
    dlg2._on_analysis_finished(rep, False)
    dlg2._on_analysis_error("late error")
    dlg2._init_refresh_timer.stop.assert_not_called()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    QtWidgets.QApplication.processEvents()

    # #6 & #10: CentralWidget.sync_external_video_labels updates player timeline_annotations;
    # on_annotation_edited / on_annotation_deleted / _save_and_refresh_annotations change no
    # labels, so they must not emit labels_modified.
    new_annos = object()
    new_labels = SimpleNamespace(
        timeline_annotations=new_annos, document=SimpleNamespace(pose=None)
    )
    set_annos_calls: list[object] = []
    emitted_count = 0

    class _Sig:
        def emit(self) -> None:
            nonlocal emitted_count
            emitted_count += 1

    cw_stub = SimpleNamespace(
        _poll_refused_videos=set(),
        _project=SimpleNamespace(
            settings_manager=SimpleNamespace(classifier_mode=ClassifierMode.BINARY),
            save_annotations=MagicMock(return_value=SavedLabels(None, merged=False, conflicts=[])),
        ),
        _loaded_video=SimpleNamespace(name="cage_00.mp4"),
        _pose_est=SimpleNamespace(identity_index_to_display=lambda i: str(i)),
        _labels=SimpleNamespace(
            timeline_annotations=SimpleNamespace(
                annotation_exists=lambda **_kw: False,
                remove_annotation_by_key=MagicMock(),
                add_annotation=MagicMock(),
            )
        ),
        _labels_unsaved=False,
        _counts=None,
        _none_counts=None,
        _controls=SimpleNamespace(select_button_set_checked=MagicMock()),
        _start_selection=MagicMock(),
        _update_label_counts=MagicMock(),
        _set_label_track=MagicMock(),
        set_train_button_enabled_state=MagicMock(),
        _player_widget=SimpleNamespace(
            set_timeline_annotations=lambda ann: set_annos_calls.append(ann),
            update=MagicMock(),
        ),
        _jabs_timeline=SimpleNamespace(set_timeline_annotations=MagicMock()),
        labels_modified=_Sig(),
        external_labels_synced=MagicMock(),
    )
    CentralWidget.sync_external_video_labels(cw_stub, "cage_00.mp4", updated_labels=new_labels)
    assert set_annos_calls == [new_annos]
    cw_stub.external_labels_synced.emit.assert_called_once_with("cage_00.mp4")

    cw_stub._labels = SimpleNamespace(
        timeline_annotations=SimpleNamespace(
            annotation_exists=lambda **_kw: False,
            find_matching_intervals=lambda **_kw: [],
            remove_annotation_by_key=MagicMock(),
            add_annotation=MagicMock(),
        ),
        annotations_restorer=MagicMock(),
    )
    cw_stub._record_annotation_tags = MagicMock()
    cw_stub._labels_unsaved = False
    cw_stub._save_labels = lambda: CentralWidget._save_labels(cw_stub)
    cw_stub._save_annotation_change = lambda undo: CentralWidget._save_annotation_change(
        cw_stub, undo
    )
    CentralWidget.on_annotation_edited(
        cw_stub,
        {"start": 10, "end": 20, "tag": "t1", "identity": 0},
        {"tag": "t2", "identity_scoped": True, "color": "#00FF00", "description": ""},
    )
    CentralWidget.on_annotation_deleted(
        cw_stub, {"start": 10, "end": 20, "tag": "t2", "identity_index": 0}
    )
    CentralWidget._save_and_refresh_annotations(cw_stub)
    assert emitted_count == 0


def test_arena_view_real_mouse_clicks_and_full_gui_connectivity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real mouse clicks on Arena [A] & all BALE->JABS GUI sync entry points never disconnect."""
    from jabs.bale.models import BoutSpatialResult
    from jabs.ui.dialogs.message_dialog import MessageDialog

    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path)
    (proj_dir / "jabs" / "predictions" / "cage_00.h5").write_bytes(b"stub")
    preds_raw = np.zeros(600, dtype=np.int32)
    preds_post = np.zeros(600, dtype=np.int32)
    probs = np.full(600, 0.05, dtype=np.float32)
    preds_raw[490:536] = 1
    preds_post[490:536] = 1
    probs[490:536] = 0.56
    project.prediction_manager.load_predictions.side_effect = lambda vid, _beh: (
        ({0: preds_raw}, {0: probs}, {0: preds_post}) if vid == "cage_00.mp4" else ({}, {}, {})
    )
    monkeypatch.setattr(MessageDialog, "confirm", staticmethod(lambda *_a, **_kw: True))
    monkeypatch.setattr(MessageDialog, "information", staticmethod(lambda *_a, **_kw: None))
    monkeypatch.setattr(MessageDialog, "warning", staticmethod(lambda *_a, **_kw: None))

    rep = run_bale(project, "Grooming", include_predictions=True, space="classifier")
    records = rep.feature_matrix.records
    n_bouts = len(records)
    assert n_bouts >= 6

    # Build deterministic spread coordinates across a 2048x1536 arena, including a wall/perimeter bout
    # and a trailing unmapped NaN bout.
    coords_xy = np.column_stack(
        [
            np.linspace(180.0, 1880.0, n_bouts, dtype=np.float32),
            np.linspace(220.0, 1340.0, n_bouts, dtype=np.float32),
        ]
    )
    labeled_idxs = [i for i, r in enumerate(records) if r.source == "labeled"]
    pred_idxs = [i for i, r in enumerate(records) if r.source == "predicted"]
    assert len(labeled_idxs) >= 4
    assert len(pred_idxs) >= 1

    # Put one labeled bout right at the right/top arena perimeter wall (`2047.5, 2.0`),
    # and keep the last bout unmapped NaN if it's not needed below.
    perim_gi = labeled_idxs[2]
    coords_xy[perim_gi] = np.array([2047.5, 2.0], dtype=np.float32)
    valid_mask = np.ones(n_bouts, dtype=bool)
    rep.spatial = BoutSpatialResult(
        coords_xy=coords_xy,
        nose_xy=coords_xy.copy(),
        valid_mask=valid_mask,
        frame_width=2048.0,
        frame_height=1536.0,
        normalized=False,
        reference_frame_gray=np.full((480, 640), 120, dtype=np.uint8),
        static_objects={},
        elapsed_ms=2.5,
    )

    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = None
    central_mock.seek_to_bout = MagicMock()
    central_mock.play_bout_clip = MagicMock()
    central_mock.seek_to_frame_only = MagicMock()
    central_mock.load_custom_search_queue = MagicMock()
    central_mock.sync_external_video_labels = MagicMock()

    def _click_canvas_at_data(
        canvas: QtWidgets.QWidget,
        data_xy: tuple[float, float] | np.ndarray,
        *,
        dx_px: float = 0.0,
        dy_px: float = 0.0,
    ) -> None:
        px, py = canvas.ax.transData.transform(data_xy)  # type: ignore[attr-defined]
        dpr = max(1.0, float(canvas.devicePixelRatioF()))
        qt_pos = QtCore.QPointF(
            float(px) / dpr + dx_px,
            (float(canvas.height()) - float(py) / dpr) + dy_px,
        )
        ev_p = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            qt_pos,
            qt_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        ev_r = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            qt_pos,
            qt_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        canvas.mousePressEvent(ev_p)
        canvas.mouseReleaseEvent(ev_r)

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        dlg.resize(1200, 760)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        # Switch to Needs Review or All so we have both in-table and out-of-table labeled bouts
        assert dlg.table.rowCount() >= 2
        row0_gi = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        row1_gi = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
        table_bis = {
            int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.table.rowCount())
        }
        out_of_table_labeled = [i for i in labeled_idxs if i not in table_bis]
        if not out_of_table_labeled:
            dlg.qf_needs_btn.click()
            QtWidgets.QApplication.processEvents()
            table_bis = {
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
                for r in range(dlg.table.rowCount())
            }
            out_of_table_labeled = [i for i in labeled_idxs if i not in table_bis]

        # 1. Ensure Cage Map ("spatial") via overlay click and flush initial Agg render
        dlg.map_view_cage_btn.click()
        assert dlg._proj_method == "spatial"
        assert dlg.map_view_cage_btn.isChecked()
        dlg.scatter_canvas._render_now()
        QtWidgets.QApplication.processEvents()

        # Click an in-table bout different from current selection via real mouse press+release
        target_gi = row1_gi if dlg._selected_bout_idx == row0_gi else row0_gi
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[target_gi])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == target_gi
        assert central_mock.seek_to_bout.call_count == 1
        rec_t = records[target_gi]
        assert central_mock.seek_to_bout.call_args.args[:4] == (
            rec_t.video,
            rec_t.identity,
            rec_t.start_frame,
            rec_t.end_frame,
        )
        assert central_mock.seek_to_bout.call_args.kwargs.get("select_span") is True

        # 2. Re-clicking the already-selected bout on Arena still seeks JABS GUI
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[target_gi])
        QtWidgets.QApplication.processEvents()
        assert central_mock.seek_to_bout.call_count == 1

        # 3. Clicking an out-of-table bout (clean bout while Needs Review tab is active) seeks GUI
        if out_of_table_labeled:
            out_gi = out_of_table_labeled[0]
            central_mock.seek_to_bout.reset_mock()
            _click_canvas_at_data(dlg.scatter_canvas, coords_xy[out_gi])
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == out_gi
            assert central_mock.seek_to_bout.call_count == 1
            assert central_mock.seek_to_bout.call_args.args[:3] == (
                records[out_gi].video,
                records[out_gi].identity,
                records[out_gi].start_frame,
            )

        # 4. Perimeter/wall bout clicked 3 px past ax.bbox edge (within 14 px pick tolerance) still seeks GUI
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[perim_gi], dx_px=3.0, dy_px=-3.0)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == perim_gi
        assert central_mock.seek_to_bout.call_count == 1

        # 5. Regression: stale RightButton press (no release, as when QMenu.exec() steals it)
        # and stale Col 6 press on table.viewport() must NEVER block subsequent Arena/table/arrow seeks!
        ev_tbl_right = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPointF(20.0, 10.0),
            QtCore.QPointF(20.0, 10.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(dlg.table.viewport(), ev_tbl_right)
        assert dlg._table_mouse_press_btn == Qt.MouseButton.RightButton

        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[row0_gi])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == row0_gi
        assert central_mock.seek_to_bout.call_count == 1

        # Also test stale Col 4 press -> Cage Map click & arrow step
        col4_x = float(max(0, dlg.table.columnViewportPosition(4)) + 5)
        ev_tbl_col4 = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPointF(col4_x, 10.0),
            QtCore.QPointF(col4_x, 10.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(dlg.table.viewport(), ev_tbl_col4)
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[row1_gi])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == row1_gi
        assert central_mock.seek_to_bout.call_count == 1

        QtWidgets.QApplication.sendEvent(dlg.table.viewport(), ev_tbl_right)
        central_mock.seek_to_bout.reset_mock()
        dlg._step_table_row(1)
        QtWidgets.QApplication.processEvents()
        assert central_mock.seek_to_bout.call_count == 1

        # 6. Zoomed-in Arena BEFORE 60 ms _viewport_timer settles + Retina DPR=2.0 still seeks GUI accurately
        orig_dpr_fn = dlg.scatter_canvas.devicePixelRatioF
        try:
            dlg.scatter_canvas.devicePixelRatioF = lambda: 2.0  # type: ignore[method-assign]
            dlg.scatter_canvas.mark_layout_dirty()
            dlg.scatter_canvas._render_now()
            z_gi = perim_gi if perim_gi != row1_gi else row0_gi
            zx, zy = float(coords_xy[z_gi, 0]), float(coords_xy[z_gi, 1])
            dlg._on_scatter_wheel_zoom(zx, zy, 0.45)
            # Notice _viewport_timer is still active (fast preview before 60 ms Agg settle)
            assert dlg.scatter_canvas._viewport_timer.isActive()
            central_mock.seek_to_bout.reset_mock()
            _click_canvas_at_data(dlg.scatter_canvas, coords_xy[z_gi])
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == z_gi
            assert central_mock.seek_to_bout.call_count == 1
        finally:
            dlg.scatter_canvas.devicePixelRatioF = orig_dpr_fn  # type: ignore[method-assign]
            dlg._reset_scatter_zoom()
            dlg.scatter_canvas._render_now()

        # 7. Mode 2 (Review Predictions) + Arena real mouse click seeks JABS GUI
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        dlg.scatter_canvas._render_now()
        p_gi = pred_idxs[0]
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[p_gi])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == p_gi
        assert central_mock.seek_to_bout.call_count == 1

        # 8. Groups + Cage Map real mouse click seeks JABS GUI (defaults to Similarity, toggle Cage Map)
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        QtWidgets.QApplication.processEvents()
        assert dlg._proj_method == "pca"
        dlg.map_view_cage_btn.click()
        QtWidgets.QApplication.processEvents()
        assert dlg._proj_method == "spatial"
        dlg.scatter_canvas._render_now()
        pos_labeled = [i for i in labeled_idxs if records[i].is_positive]
        s_gi = pos_labeled[0]
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, coords_xy[s_gi])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == s_gi
        assert central_mock.seek_to_bout.call_count == 1

        # 9. Toggle back to PCA and verify PCA scatter real mouse click + remaining Mode 1-3 GUI links
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        QtWidgets.QApplication.processEvents()
        dlg.map_view_sim_btn.click()
        assert dlg._proj_method == "pca"
        dlg.scatter_canvas._render_now()
        pca_coords = rep.embedding.coords_pca_2d
        pca_target = row0_gi if dlg._selected_bout_idx != row0_gi else row1_gi
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, pca_coords[pca_target])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == pca_target
        assert central_mock.seek_to_bout.call_count == 1

        # Spacebar / Play Clip -> play_bout_clip; Prob scrub -> seek_to_frame_only;
        # Send Queue -> load_custom_search_queue; Label flip + Undo -> sync_external_video_labels.
        central_mock.play_bout_clip.reset_mock()
        dlg.keyPressEvent(
            QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "
            )
        )
        assert central_mock.play_bout_clip.call_count == 1

        dlg._set_inspector_view("prob")
        dlg.insp_canvas._render_now()
        rec_cur = records[dlg._selected_bout_idx]
        central_mock.seek_to_frame_only.reset_mock()
        _click_canvas_at_data(
            dlg.insp_canvas, (0.5 * (rec_cur.start_frame + rec_cur.end_frame), 0.5)
        )
        assert central_mock.seek_to_frame_only.call_count == 1

        central_mock.load_custom_search_queue.reset_mock()
        dlg.send_queue_action.trigger()
        assert central_mock.load_custom_search_queue.call_count == 1

        central_mock.sync_external_video_labels.reset_mock()
        dlg._on_secondary_action_2_clicked()
        assert central_mock.sync_external_video_labels.call_count >= 1
        dlg._on_undo_clicked()

        # 10. Mode 4 (Videos) connectivity: stale right-click + real scatter click + buttons + scrub + send
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        for _ in range(80):
            QtWidgets.QApplication.processEvents()
            if dlg._video_report is not None and dlg._video_worker is None:
                break
            time.sleep(0.02)
        assert dlg._video_report is not None and dlg.video_table.rowCount() >= 2
        dlg.scatter_canvas._render_now()

        ev_vtbl_right = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPointF(20.0, 10.0),
            QtCore.QPointF(20.0, 10.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(dlg.video_table.viewport(), ev_vtbl_right)
        assert dlg._video_table_mouse_press_btn == Qt.MouseButton.RightButton

        assert dlg._video_scatter_coords is not None
        assert len(dlg._video_scatter_names) >= 2
        vid_target_idx = 1 if dlg._selected_video_name == dlg._video_scatter_names[0] else 0
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, dlg._video_scatter_coords[vid_target_idx])
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_video_name == dlg._video_scatter_names[vid_target_idx]
        assert central_mock.seek_to_bout.call_count == 1

        # Re-click already-selected video dot still seeks JABS GUI
        central_mock.seek_to_bout.reset_mock()
        _click_canvas_at_data(dlg.scatter_canvas, dlg._video_scatter_coords[vid_target_idx])
        QtWidgets.QApplication.processEvents()
        assert central_mock.seek_to_bout.call_count == 1

        central_mock.play_bout_clip.reset_mock()
        dlg.play_clip_btn.click()
        assert central_mock.play_bout_clip.call_count == 1

        central_mock.seek_to_frame_only.reset_mock()
        dlg.insp_canvas._render_now()
        _click_canvas_at_data(dlg.insp_canvas, (90.0, 0.0))
        assert central_mock.seek_to_frame_only.call_count == 1

        central_mock.load_custom_search_queue.reset_mock()
        dlg.send_videos_btn.click()
        assert central_mock.load_custom_search_queue.call_count == 1
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()


def test_pr608_round2_ui_video_queue_cancel_spatial_race_all_mc_none_and_close_cache(
    tmp_path: Path,
) -> None:
    """Verify PR #608 round-2 UI fixes: queued video cancel, stale spatial race, All-MC None filter, and close cache."""
    import jabs.bale.spatial_localization as sl
    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=True)
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)

        # 1. All-Classes multiclass "Filter Class: None" maps to `neg` instead of resetting to `all`
        dlg._set_class_filter("class:None")
        assert dlg._selected_class_filters == {"neg"}
        assert "Filter (1)" in dlg.table_filter_btn.text()
        assert "None" in dlg.table_filter_btn.toolTip()
        assert not dlg.active_chips_bar.isHidden()
        chip_texts = [b.text() for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)]
        assert any("Class: None" in t for t in chip_texts)
        dlg._set_class_filter("all")

        # 2. `refresh_analysis()` cancels in-flight `_spatial_worker` & bumps `_spatial_request_id`
        old_req_id = dlg._spatial_request_id
        stale_worker = SimpleNamespace(req_id=old_req_id, cancel_event=threading.Event())
        dlg._spatial_worker = stale_worker  # type: ignore[assignment]
        dlg.refresh_analysis()
        assert stale_worker.cancel_event.is_set() is True
        assert dlg._spatial_worker is None
        assert dlg._spatial_request_id == old_req_id + 1
        # Wait for the new analysis worker started by refresh_analysis() to finish cleanly
        for _ in range(100):
            QtWidgets.QApplication.processEvents()
            if dlg._active_worker is None:
                break
            time.sleep(0.02)

        n_b = len(dlg._report.feature_matrix.records)
        stale_res = BoutSpatialResult(
            coords_xy=np.zeros((n_b, 2), dtype=np.float32),
            nose_xy=np.zeros((n_b, 2), dtype=np.float32),
            valid_mask=np.ones(n_b, dtype=bool),
        )
        dlg._on_spatial_finished(old_req_id, stale_res)
        assert dlg._report.spatial is None

        # 3. Cancelled `_VideoScreenerTask` drains `_queued_video_refresh` instead of getting stuck
        dlg.mode_videos_btn.setChecked(True)
        dlg._mode = "videos"
        dlg._video_report = None
        dlg._video_request_id = 10
        dummy_vworker = SimpleNamespace(req_id=10, cancel_event=threading.Event())
        dlg._video_worker = dummy_vworker  # type: ignore[assignment]
        dlg.refresh_video_summary(force=True)
        assert dummy_vworker.cancel_event.is_set() is True
        assert dlg._queued_video_refresh is True
        # Emit cancellation for req_id=10 -> must clear worker and immediately launch req_id=11
        dlg._on_video_summary_cancelled(10)
        assert dlg._queued_video_refresh is False
        assert dlg._video_request_id == 11
        for _ in range(100):
            QtWidgets.QApplication.processEvents()
            if dlg._video_worker is None and dlg._video_report is not None:
                break
            time.sleep(0.02)
        assert dlg._video_worker is None
        assert dlg._video_report is not None

        # 4. Seed spatial cache and verify `closeEvent` invokes `clear_spatial_cache()`
        sl._spatial_cache_put(
            ("dummy_pose.h5", 1, 2),
            sl._CachedVideoSpatial(
                s_offset=0,
                n_frames_total=10,
                body_xy=np.zeros((1, 10, 2), dtype=np.float32),
                nose_xy=np.zeros((1, 10, 2), dtype=np.float32),
            ),
        )
        assert len(sl._SPATIAL_VIDEO_CACHE) > 0
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()
        assert len(sl._SPATIAL_VIDEO_CACHE) == 0
        assert sl._SPATIAL_CACHE_BYTES == 0
    finally:
        if not dlg._is_closing:
            dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()


def test_click_bout_brings_jabs_main_window_to_front_without_stealing_keyboard_focus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clicking a bout or video raises JABS main window via Options toggle, while arrow/V/right-click do not."""
    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    report = run_bale(project, "Grooming", include_predictions=False, space="classifier")
    n_bouts = len(report.feature_matrix.records)
    report.spatial = BoutSpatialResult(
        coords_xy=np.column_stack(
            [
                np.linspace(120.0, 680.0, n_bouts, dtype=np.float32),
                np.linspace(140.0, 640.0, n_bouts, dtype=np.float32),
            ]
        ),
        nose_xy=np.column_stack(
            [
                np.linspace(130.0, 690.0, n_bouts, dtype=np.float32),
                np.linspace(140.0, 640.0, n_bouts, dtype=np.float32),
            ]
        ),
        valid_mask=np.ones(n_bouts, dtype=bool),
        frame_width=800.0,
        frame_height=800.0,
        normalized=False,
    )

    main_win = QtWidgets.QMainWindow()
    seek_calls: list[tuple[str, int, int]] = []
    play_calls: list[tuple[str, int, int, int]] = []
    scrub_calls: list[int] = []

    class _CentralWidgetStub(QtWidgets.QWidget):
        def __init__(self, parent: QtWidgets.QWidget) -> None:
            super().__init__(parent)
            self.loaded_video = Path("cage_00.mp4")
            self.behavior = "Grooming"
            self.controls = SimpleNamespace(current_identity_index=0)

        def seek_to_bout(
            self,
            video_name: str,
            identity: int,
            start_frame: int,
            end_frame: int | None = None,
            behavior: str | None = None,
            *,
            select_span: bool = True,
        ) -> None:
            del end_frame, behavior, select_span
            self.loaded_video = Path(video_name)
            self.controls.current_identity_index = int(identity)
            seek_calls.append((Path(video_name).name, int(identity), int(start_frame)))

        def play_bout_clip(
            self,
            video_name: str,
            identity: int,
            start_frame: int,
            end_frame: int,
            behavior: str | None = None,
            context_frames: int = 10,
        ) -> None:
            del behavior, context_frames
            play_calls.append(
                (Path(video_name).name, int(identity), int(start_frame), int(end_frame))
            )

        def seek_to_frame_only(self, frame_idx: int) -> None:
            scrub_calls.append(int(frame_idx))

        def load_custom_search_queue(self, *_a: object, **_kw: object) -> None:
            pass

        def sync_external_video_labels(self, *_a: object, **_kw: object) -> None:
            pass

    cw_stub = _CentralWidgetStub(main_win)
    main_win.setCentralWidget(cw_stub)
    main_win.show()

    raise_calls: list[str] = []
    activate_calls: list[str] = []
    show_normal_calls: list[str] = []
    monkeypatch.setattr(main_win, "raise_", lambda: raise_calls.append("raise"))
    monkeypatch.setattr(main_win, "activateWindow", lambda: activate_calls.append("activate"))
    monkeypatch.setattr(main_win, "showNormal", lambda: show_normal_calls.append("showNormal"))

    dlg = BaleDialog(project, central_widget=cw_stub)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=False)
        dlg.show()
        QtWidgets.QApplication.processEvents()
        assert dlg.bring_jabs_to_front_action.isChecked() is True
        assert raise_calls == []
        assert activate_calls == []

        def _flush_raise_timers() -> None:
            for _ in range(5):
                QtWidgets.QApplication.processEvents()
                time.sleep(0.01)

        def _click_canvas_at_data(
            canvas: QtWidgets.QWidget,
            data_xy: tuple[float, float] | np.ndarray,
        ) -> None:
            px, py = canvas.ax.transData.transform(data_xy)  # type: ignore[attr-defined]
            dpr = max(1.0, float(canvas.devicePixelRatioF()))
            pos = QtCore.QPointF(float(px) / dpr, float(canvas.height()) - float(py) / dpr)
            QtWidgets.QApplication.sendEvent(
                canvas,
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    pos,
                    pos,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
            QtWidgets.QApplication.sendEvent(
                canvas,
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonRelease,
                    pos,
                    pos,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )

        def _click_table_cell(tbl: QtWidgets.QTableWidget, row: int, col: int = 0) -> None:
            it = tbl.item(row, col)
            assert it is not None
            rect = tbl.visualItemRect(it)
            pos = QtCore.QPointF(rect.center())
            press = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(tbl.viewport(), press)
            QtWidgets.QApplication.sendEvent(tbl.viewport(), release)

        # 1. Left-clicking a new row in bout table seeks AND brings JABS main window to front
        raise_calls.clear()
        activate_calls.clear()
        seek_calls.clear()
        target_row = 1 if dlg.table.rowCount() > 1 else 0
        _click_table_cell(dlg.table, target_row, col=0)
        _flush_raise_timers()
        assert len(seek_calls) == 1
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1

        # 2. Re-clicking the already-selected row seeks AND brings JABS main window to front
        raise_calls.clear()
        activate_calls.clear()
        seek_calls.clear()
        _click_table_cell(dlg.table, target_row, col=0)
        _flush_raise_timers()
        assert len(seek_calls) == 1
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1

        # 3. Clicking a bout dot on PCA scatter AND Arena scatter brings JABS main window to front
        assert dlg.scatter_canvas._pick_global_indices is not None
        assert len(dlg.scatter_canvas._pick_global_indices) >= 2
        dot_row_indices = dlg.scatter_canvas._pick_global_indices
        cur_b = dlg._selected_bout_idx
        alt_local = 1 if int(dot_row_indices[0]) == cur_b else 0
        raise_calls.clear()
        activate_calls.clear()
        dlg.scatter_canvas._render_now()
        _click_canvas_at_data(dlg.scatter_canvas, dlg.scatter_canvas._pick_coords[alt_local])
        _flush_raise_timers()
        assert len(raise_calls) >= 1
        assert len(activate_calls) >= 1

        dlg.map_view_cage_btn.click()
        dlg.scatter_canvas._render_now()
        raise_calls.clear()
        activate_calls.clear()
        alt_arena = 0 if alt_local != 0 else 1
        _click_canvas_at_data(dlg.scatter_canvas, dlg.scatter_canvas._pick_coords[alt_arena])
        _flush_raise_timers()
        assert len(raise_calls) >= 1
        assert len(activate_calls) >= 1
        dlg.map_view_sim_btn.click()

        # 4. Play Clip & Probability trace scrub bring JABS main window to front
        raise_calls.clear()
        activate_calls.clear()
        dlg.play_clip_btn.click()
        _flush_raise_timers()
        assert len(play_calls) == 1
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1

        raise_calls.clear()
        activate_calls.clear()
        rec_cur = report.feature_matrix.records[dlg._selected_bout_idx]
        dlg._set_inspector_view("prob")
        dlg.insp_canvas._render_now()
        _click_canvas_at_data(
            dlg.insp_canvas, (0.5 * (rec_cur.start_frame + rec_cur.end_frame), 0.5)
        )
        _flush_raise_timers()
        assert len(scrub_calls) == 1
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1

        # 5. Minimized JABS main window restores with showNormal() before raise/activate
        monkeypatch.setattr(main_win, "isMinimized", lambda: True)
        raise_calls.clear()
        activate_calls.clear()
        show_normal_calls.clear()
        _click_table_cell(dlg.table, 0, col=0)
        _flush_raise_timers()
        assert show_normal_calls == ["showNormal"]
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1
        monkeypatch.setattr(main_win, "isMinimized", lambda: False)

        # 6. Keyboard arrow step, Col 4 Seen toggle, and Right-Click do NOT steal focus
        raise_calls.clear()
        activate_calls.clear()
        dlg._step_table_row(1)
        _flush_raise_timers()
        assert raise_calls == []
        assert activate_calls == []

        _click_table_cell(dlg.table, 0, col=4)
        _flush_raise_timers()
        assert raise_calls == []
        assert activate_calls == []

        it_r = dlg.table.item(1, 0)
        assert it_r is not None
        rpos = QtCore.QPointF(dlg.table.visualItemRect(it_r).center())
        QtWidgets.QApplication.sendEvent(
            dlg.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                rpos,
                rpos,
                Qt.MouseButton.RightButton,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            dlg.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                rpos,
                rpos,
                Qt.MouseButton.RightButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        _flush_raise_timers()
        assert raise_calls == []
        assert activate_calls == []

        # 7. Mode 4 (Videos): clicking a video row or dot brings JABS main window to front
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        for _ in range(80):
            QtWidgets.QApplication.processEvents()
            if dlg._video_report is not None and dlg._video_worker is None:
                break
            time.sleep(0.02)
        assert dlg.video_table.rowCount() >= 2
        dlg.scatter_canvas._render_now()

        raise_calls.clear()
        activate_calls.clear()
        _click_table_cell(dlg.video_table, 1, col=0)
        _flush_raise_timers()
        assert len(raise_calls) >= 1
        assert len(activate_calls) >= 1

        raise_calls.clear()
        activate_calls.clear()
        assert dlg.scatter_canvas._pick_coords is not None
        _click_canvas_at_data(dlg.scatter_canvas, dlg.scatter_canvas._pick_coords[0])
        _flush_raise_timers()
        assert len(raise_calls) >= 1
        assert len(activate_calls) >= 1

        play_calls.clear()
        raise_calls.clear()
        activate_calls.clear()
        dlg.play_clip_btn.click()
        _flush_raise_timers()
        assert len(play_calls) >= 1
        assert len(raise_calls) == 1
        assert len(activate_calls) == 1

        # 8. Unchecking "Bring JABS Window to Front on Click" suppresses raise/activate
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg.bring_jabs_to_front_action.setChecked(False)
        raise_calls.clear()
        activate_calls.clear()
        seek_calls.clear()
        target_end_row = 1 if dlg.table.rowCount() > 1 else 0
        _click_table_cell(dlg.table, target_end_row, col=0)
        _flush_raise_timers()
        assert len(seek_calls) == 1
        assert raise_calls == []
        assert activate_calls == []
    finally:
        if not dlg._is_closing:
            dlg.close()
        main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()


def test_bale_close_and_reopen_same_project_creates_fresh_dialog_without_warnings(
    tmp_path: Path,
) -> None:
    """PR #608 review: closing BALE and reopening for the same project creates a fresh live dialog with zero disconnect warnings."""
    from types import SimpleNamespace

    from jabs.ui.main_window.menu_handlers import MenuHandlers

    class _CentralStub(QtCore.QObject):
        labels_modified = QtCore.Signal()
        search_hit_loaded = QtCore.Signal()

        def __init__(self) -> None:
            super().__init__()
            self.behavior = "Grooming"

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    central_stub = _CentralStub()
    win = SimpleNamespace(
        _project=project,
        _central_widget=central_stub,
        _bale_dialog=None,
    )
    mh = MenuHandlers(win)

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", RuntimeWarning)

        # 1. Open first dialog and verify WA_DeleteOnClose is active
        mh.open_bale_dialog()
        dlg1 = win._bale_dialog
        assert dlg1 is not None
        assert dlg1.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose) is True
        assert dlg1._is_closing is False

        # 2. Close first dialog and flush DeferredDelete; MainWindow._bale_dialog must clear
        dlg1.close()
        assert dlg1._is_closing is True
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
        assert win._bale_dialog is None

        # 3. Reopen BALE for the SAME project -> must construct a fresh, non-closing dialog
        mh.open_bale_dialog()
        dlg2 = win._bale_dialog
        assert dlg2 is not None and dlg2 is not dlg1
        assert dlg2._is_closing is False

        # 4. Reopened dialog must accept analysis results and external central-widget signals
        rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        dlg2._on_analysis_finished(rep, included_preds=False)
        assert dlg2._report is rep
        assert dlg2.table.rowCount() > 0
        central_stub.labels_modified.emit()
        assert (
            "•" in dlg2.recalc_btn.text() and "Labels changed on disk" in dlg2.recalc_btn.toolTip()
        )

        # 5. Reopen BEFORE DeferredDelete runs (closing dlg2 -> immediate open_bale_dialog)
        dlg2.close()
        assert dlg2._is_closing is True
        mh.open_bale_dialog()
        dlg3 = win._bale_dialog
        assert dlg3 is not None and dlg3 is not dlg2
        assert dlg3._is_closing is False

        # 6. Close final dialog and flush cleanup
        dlg3.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
        assert win._bale_dialog is None

    disconnect_warnings = [
        w
        for w in caught_warnings
        if issubclass(w.category, RuntimeWarning)
        and ("disconnect" in str(w.message) or "_on_external_" in str(w.message))
    ]
    assert disconnect_warnings == [], (
        f"Unexpected signal disconnect warnings: {disconnect_warnings}"
    )


def test_pr608_round3_search_bar_reset_and_no_seek_typeerror_retry(
    tmp_path: Path,
) -> None:
    """PR #608 Round 3 (#4721974828, #4721974852): clear custom BALE search queue on project change; do not retry seek_to_bout on internal TypeError."""
    from jabs.bale import VideoSummaryRecord
    from jabs.bale.models import BoutRecord
    from jabs.behavior_search import CustomBoutListSearchQuery, SearchHit
    from jabs.ui.search_bar_widget import SearchBarWidget

    _ensure_qapp()
    proj1, _ = _build_synthetic_explorer_project(tmp_path / "p1")
    proj2, _ = _build_synthetic_explorer_project(tmp_path / "p2")

    bar = SearchBarWidget()
    bar.update_project(proj1)
    q = CustomBoutListSearchQuery(
        hits=(
            SearchHit(
                file="cage_00.mp4",
                identity="0",
                behavior="Grooming",
                start_frame=10,
                end_frame=30,
            ),
        ),
        description="BALE queue",
        preserve_rank_order=True,
    )
    bar.update_search(q)
    assert bar.behavior_search_query is q
    assert len(bar.search_results) == 1

    # Switching projects clears CustomBoutListSearchQuery so stale project hits never remain
    bar.update_project(proj2)
    assert bar.behavior_search_query is None
    assert bar.search_results == []
    assert not bar.isVisible()
    bar.close()

    # seek_to_bout TypeError must propagate without retrying a second seek
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.seek_to_bout.side_effect = TypeError("internal seek error")

    dlg = BaleDialog(proj1, central_widget=central_mock)
    try:
        rep = run_bale(proj1, "Grooming", include_predictions=False, space="classifier")
        dlg._on_analysis_finished(rep, included_preds=False)
        rec = BoutRecord(0, "labeled", "cage_00.mp4", 0, "Grooming", "Grooming", True, 50, 90, 41)
        with pytest.raises(TypeError, match="internal seek error"):
            dlg._seek_bout_in_main_window(rec, b_idx=0, mark_viewed=False)
        assert central_mock.seek_to_bout.call_count == 1

        central_mock.seek_to_bout.reset_mock()
        vrec = VideoSummaryRecord(video="cage_00.mp4", cage="cage_00")
        with pytest.raises(TypeError, match="internal seek error"):
            dlg._seek_video_in_main_window(vrec, frame_zero=True)
        assert central_mock.seek_to_bout.call_count == 1
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_pr608_round4_mc_single_video_edit_undo_stale_notice_and_queued_video_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #608 Round 4 (#4723578504, #4723578509, #4723578516): O(1)-video MC edit/undo, stale cache UI notice, and queued video scan across mode switch."""
    from types import SimpleNamespace

    from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
    from jabs.core.enums import CrossValidationGroupingStrategy
    from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
    from jabs.feature_extraction import FEATURE_VERSION
    from jabs.io.feature_cache.parquet import ParquetFeatureCacheWriter
    from jabs.project import VideoLabels

    _ensure_qapp()

    # 1. Multi-Class 2-video project: edit & undo must reload ONLY edited video (zero project.counts scans)
    mc_dir = tmp_path / "r4_mc_proj"
    for sub in ("annotations", "features", "predictions", "classifiers", "training_logs"):
        (mc_dir / "jabs" / sub).mkdir(parents=True, exist_ok=True)
    mc_videos = ["mc_v0.mp4", "mc_v1.mp4"]
    n_f = 160
    labels_by_vid: dict[str, VideoLabels] = {}
    for vid in mc_videos:
        stem = Path(vid).stem
        ParquetFeatureCacheWriter().write_per_frame(
            mc_dir / "jabs" / "features" / stem / "0",
            FeatureCacheMetadata(
                feature_version=FEATURE_VERSION,
                identity=0,
                num_frames=n_f,
                pose_hash="mc_r4",
                distance_scale_factor=None,
                avg_wall_length=None,
                cached_window_sizes=frozenset(),
            ),
            PerFrameCacheData(
                frame_valid=np.ones(n_f, dtype=np.uint8),
                features={f"f{k}": np.ones(n_f, dtype=np.float32) * (k + 1) for k in range(4)},
            ),
        )
        vl = VideoLabels(vid, n_f)
        vl.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR).label_behavior(0, 24)
        vl.get_track_labels("0", "Turn_Left").label_behavior(30, 54)
        vl.get_track_labels("0", "Turn_Right").label_behavior(65, 89)
        labels_by_vid[vid] = vl

        unfrag = {
            "0": {
                MULTICLASS_NONE_BEHAVIOR: [{"start": 0, "end": 24, "present": True}],
                "Turn_Left": [{"start": 30, "end": 54, "present": True}],
                "Turn_Right": [{"start": 65, "end": 89, "present": True}],
            }
        }
        (mc_dir / "jabs" / "annotations" / f"{stem}.json").write_text(
            json.dumps(
                {"file": vid, "num_frames": n_f, "labels": unfrag, "unfragmented_labels": unfrag}
            ),
            encoding="utf-8",
        )

    def _counts_for(
        vid: str, beh: str, _filter: object = None
    ) -> dict[int, dict[str, tuple[int, int]]]:
        vl = labels_by_vid[vid]
        pos_c = int(np.sum(vl.get_track_labels("0", beh).get_labels() > 0))
        return {0: {"fragmented_frame_counts": (pos_c, 0)}}

    mc_proj = MagicMock()
    mc_proj.label_mismatch.return_value = None
    mc_proj.dir = mc_dir
    mc_proj.project_paths.project_dir = mc_dir
    mc_proj.annotation_store = LocalAnnotationStore(Path(mc_dir) / "jabs" / "annotations")
    mc_proj.project_paths.annotations_dir = mc_dir / "jabs" / "annotations"
    mc_proj.project_paths.feature_dir = mc_dir / "jabs" / "features"
    mc_proj.project_paths.prediction_dir = mc_dir / "jabs" / "predictions"
    mc_proj.settings_manager.classifier_mode = ClassifierMode.MULTICLASS
    mc_proj.settings_manager.behavior_names = ["Turn_Left", "Turn_Right"]
    mc_proj.settings_manager.cv_grouping_strategy = CrossValidationGroupingStrategy.INDIVIDUAL
    mc_proj.settings_manager.cv_grouping_regex = ""
    mc_proj.settings_manager.is_video_excluded.return_value = False
    mc_proj.settings_manager.get_behavior.return_value = {
        "social": False,
        "segmentation": False,
        "window_size": 10,
    }
    mc_proj.video_manager.videos = mc_videos
    mc_proj.video_manager.load_video_labels.side_effect = lambda v, _pose=None: labels_by_vid[v]
    mc_proj.counts.side_effect = lambda beh, _label_filter=None: {
        vid: _counts_for(vid, beh) for vid in mc_videos
    }
    mc_proj.load_counts.side_effect = _counts_for
    mc_proj.save_annotations.side_effect = lambda vl, _pose=None: labels_by_vid.__setitem__(
        vl.filename, vl
    )
    pose_stub = MagicMock()
    pose_stub.num_frames = n_f
    pose_stub.hash = None
    pose_stub.identities = [0]
    pose_stub.identity_mask.return_value = np.ones(n_f, dtype=bool)
    mc_proj.load_pose_est.return_value = pose_stub

    central_mc = MagicMock()
    central_mc.behavior = "Turn_Left"
    dlg = BaleDialog(mc_proj, central_widget=central_mc)
    try:
        dlg._init_refresh_timer.stop()
        rep = run_bale(mc_proj, "Turn_Left", include_predictions=False, compute_mds=False)
        dlg._on_analysis_finished(rep, included_preds=False)
        QtWidgets.QApplication.processEvents()
        assert rep.mc_counts_by_behavior is not None

        # Select Turn_Left bout on mc_v0.mp4 and verify edit + undo never call project.counts()
        tl_row = next(
            r
            for r in range(dlg.table.rowCount())
            if rep.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ].video
            == "mc_v0.mp4"
            and rep.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ].is_positive
        )
        dlg.table.selectRow(tl_row)
        QtWidgets.QApplication.processEvents()

        mc_proj.counts.reset_mock()
        mc_proj.load_counts.reset_mock()
        dlg._on_secondary_action_2_clicked()
        assert mc_proj.counts.call_count == 0
        assert {c.args[0] for c in mc_proj.load_counts.call_args_list} == {"mc_v0.mp4"}

        mc_proj.counts.reset_mock()
        mc_proj.load_counts.reset_mock()
        dlg._on_undo_clicked()
        assert mc_proj.counts.call_count == 0
        assert {c.args[0] for c in mc_proj.load_counts.call_args_list} == {"mc_v0.mp4"}
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()

    # 2. Stale feature cache notice + queued video refresh preservation across mode switches
    stale_proj, stale_dir = _build_synthetic_explorer_project(tmp_path / "r4_stale_ui_proj")
    for pq_path in (stale_dir / "jabs" / "features").rglob("metadata.json"):
        meta = json.loads(pq_path.read_text(encoding="utf-8"))
        meta["feature_version"] = FEATURE_VERSION - 1
        pq_path.write_text(json.dumps(meta), encoding="utf-8")

    central_st = MagicMock()
    central_st.behavior = "Grooming"
    dlg2 = BaleDialog(stale_proj, central_widget=central_st)
    try:
        dlg2._init_refresh_timer.stop()
        stale_rep = run_bale(stale_proj, "Grooming", include_predictions=False, compute_mds=False)
        assert stale_rep.feature_matrix.skipped_stale_cache_tracks > 0
        assert len(stale_rep.feature_matrix.records) == 0

        dlg2._on_analysis_finished(stale_rep, included_preds=False)
        # Let the Cage Map worker started by the analysis finish before its result is
        # delivered, so its "no bouts mapped" fallback always runs before the checks below.
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()
        # Must remain in Audit mode (not silently bounce to Predict) and display stale-cache guidance
        assert dlg2._mode == "audit"
        assert "out-of-date features" in dlg2.status_summary_label.text()
        assert "Train or Classify" in dlg2.status_summary_label.text()
        ax_texts = [t.get_text() for t in dlg2.scatter_ax.texts]
        assert any("out-of-date features" in txt for txt in ax_texts)

        # Queued video scan preservation across mode switch (#4723578516)
        started_scans: list[bool] = []
        orig_refresh = dlg2.refresh_video_summary

        def _spy_refresh(*, force: bool = False) -> None:
            started_scans.append(bool(force))
            orig_refresh(force=force)

        monkeypatch.setattr(dlg2, "refresh_video_summary", _spy_refresh)
        dlg2._mode = "videos"
        dlg2._video_report_key = dlg2._active_video_scope_key()
        dlg2._video_report = SimpleNamespace(records=[], thresholds={})  # type: ignore[assignment]
        dlg2._video_request_id = 10
        dlg2._video_worker = SimpleNamespace(req_id=10, cancel_event=threading.Event())  # type: ignore[assignment]
        dlg2.refresh_video_summary(force=True)
        assert dlg2._queued_video_refresh is True

        # Switch away from Videos while scan cancels -> _queued_video_refresh MUST stay True
        dlg2._mode = "audit"
        started_scans.clear()
        dlg2._on_video_summary_cancelled(10)
        assert dlg2._queued_video_refresh is True
        assert started_scans == []

        # Switch back to Videos -> queued rescan executes immediately instead of showing stale report
        monkeypatch.setattr(
            dlg2._thread_pool,
            "start",
            lambda worker: None,
        )
        dlg2._on_mode_pill_clicked(3)
        assert len(started_scans) == 1
        assert dlg2._queued_video_refresh is False
    finally:
        dlg2.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_combinable_category_state_and_selection_filters_pca_and_arena(
    tmp_path: Path,
) -> None:
    """Verify multi-select combinations of Class, Status (Predicted/Label Edge/Reviewed/Flagged), and Selection."""
    from dataclasses import replace as dc_replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "comb_filter_proj", all_multiclass=True
    )
    records = list(base_rep.feature_matrix.records)
    n_bouts = len(records)
    assert n_bouts >= 6

    # Craft explicit Predict-mode categories matching all 4 disjoint status buckets across multiple classes:
    # 0: Reviewed (labeled), 1: Label Edge halo (predicted + is_label_halo),
    # 2: Flagged (predicted + confusion>=0.65), 3+: Predicted (unflagged standalone predicted)
    patched_records = []
    confusion = np.zeros(n_bouts, dtype=np.float32)
    for idx, rec in enumerate(records):
        if idx == 0:
            patched_records.append(
                dc_replace(rec, source="labeled", origin_source="labeled", is_label_halo=False)
            )
            confusion[idx] = 0.15
        elif idx == 1:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=True,
                )
            )
            confusion[idx] = 0.25
        elif idx == 2:
            patched_records.append(
                dc_replace(
                    rec,
                    behavior="Turn_Left",
                    class_name="Turn_Left",
                    is_positive=True,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior="Turn_Left",
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.85
        else:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.20

    rep = dc_replace(
        base_rep,
        feature_matrix=dc_replace(base_rep.feature_matrix, records=patched_records),
        diagnostics=dc_replace(base_rep.diagnostics, confusion_scores=confusion),
        spatial=BoutSpatialResult(
            coords_xy=np.linspace(120.0, 620.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            nose_xy=np.linspace(125.0, 625.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 110, dtype=np.uint8),
            static_objects={},
            elapsed_ms=1.5,
        ),
    )

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        all_idx = dlg.behavior_combo.findData("__ALL_MC__")
        assert all_idx >= 0
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(all_idx)
        dlg.behavior_combo.blockSignals(False)
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg.qf_all_btn.setChecked(True)
        dlg._on_queue_filter_pill_clicked(1)
        QtWidgets.QApplication.processEvents()

        # Predict eligible excludes index 0 if origin_source=="labeled", so also mark index 0 as reviewed predicted
        # by testing on a second predicted-reviewed bout if idx 0 is in backdrop; verify exact eligible set first
        elig = set(dlg._mode_eligible_indices())
        assert 1 in elig and 2 in elig and 3 in elig

        # Mark index 3 as Examined/Reviewed in-place -> now elig contains:
        # idx 1 = label_edge, idx 2 = flagged, idx 3 = reviewed, idx >=4 = predicted
        dlg._reviewed_bout_ids.add(patched_records[3].bout_id)
        dlg._refresh_category_filter_buttons()

        expected_flagged = {i for i in elig if dlg._bout_state_key(i) == "flagged"}
        expected_reviewed = {i for i in elig if dlg._bout_state_key(i) == "reviewed"}
        expected_halo = {i for i in elig if dlg._bout_state_key(i) == "label_edge"}
        expected_pred = {i for i in elig if dlg._bout_state_key(i) == "predicted"}
        assert expected_flagged == {2}
        assert expected_reviewed == {3}
        assert expected_halo == {1}
        assert len(expected_pred) >= 1

        # 1. Popup menu stay-open toggle: combine Flagged + Reviewed in PCA & Arena
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        popup = dlg.table_filter_btn.popup_widget()
        assert popup.isVisible()
        assert popup.width() >= 300
        assert popup.height() >= 180
        assert popup.height() >= dlg.table_filter_btn._panel_layout.sizeHint().height()
        two_sec_h = popup.height()
        assert dlg.table_filter_btn._checkboxes[("state", "flagged")].isChecked()
        dlg.table_filter_btn._only_buttons[("state", "flagged")].click()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == expected_flagged
        assert dlg.table.rowCount() == len(expected_flagged)

        # Toggle Reviewed ON alongside Flagged -> union {2, 3}
        dlg.table_filter_btn._checkboxes[("state", "reviewed")].setChecked(True)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (
            expected_flagged | expected_reviewed
        )
        assert dlg.table.rowCount() == len(expected_flagged | expected_reviewed)
        popup.hide()

        # Arena Spatial Map [A] shows exact same combined Reviewed + Flagged subset
        dlg._toggle_arena_map(True)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (
            expected_flagged | expected_reviewed
        )

        # 2. Hide only Label Edge (enable Predicted + Flagged + Reviewed) across Arena + PCA
        dlg._set_category_filters(states={"predicted", "flagged", "reviewed"}, redraw=True)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (elig - expected_halo)
        dlg._toggle_arena_map(False)
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (elig - expected_halo)

        # 3. Combine Multi-Class subset with Status subset (e.g., 2 classes intersect Status)
        dlg._on_filter_reset_all()
        cls_keys = sorted({dlg._bout_class_key(i) for i in elig})
        if len(cls_keys) >= 2:
            chosen_cls = {cls_keys[0], cls_keys[1]}
            dlg._set_category_filters(
                classes=chosen_cls,
                states={"flagged", "predicted"},
                redraw=True,
            )
            expected_combo = {
                i
                for i in elig
                if dlg._bout_class_key(i) in chosen_cls
                and dlg._bout_state_key(i) in {"flagged", "predicted"}
            }
            assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == expected_combo
            assert dlg.table.rowCount() == len(expected_combo)

        # 4. Selection Cohort toggle & live schema rebuild while popup is already visible
        dlg._on_filter_reset_all()
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        assert popup.isVisible()
        assert popup.height() == two_sec_h

        sel_cohort = sorted(elig)[:2]
        dlg._apply_custom_selection(sel_cohort, "Manual Cohort")
        QtWidgets.QApplication.processEvents()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == set(sel_cohort)

        assert popup.isVisible()
        assert ("selection", "selected") in dlg.table_filter_btn._checkboxes
        assert popup.height() > two_sec_h
        assert popup.height() >= 180
        assert popup.height() >= dlg.table_filter_btn._panel_layout.sizeHint().height()
        assert all(chk.isVisible() for chk in dlg.table_filter_btn._checkboxes.values())
        dlg.table_filter_btn._only_buttons[("selection", "unselected")].click()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == (elig - set(sel_cohort))

        # Show Both Selected & Unselected together (Selected wears blue ring overlay)
        dlg._on_filter_section_all("selection")
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == elig

        # Esc first clears custom cohort, then next Esc resets any active category filters
        dlg.table_filter_btn._only_buttons[("state", "flagged")].click()
        dlg.table_filter_btn.popup_widget().hide()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == expected_flagged
        ev_esc = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier, ""
        )
        dlg.keyPressEvent(ev_esc)
        assert not dlg._lasso_selected_indices
        assert dlg._selected_state_filters == {"flagged"}
        dlg.keyPressEvent(ev_esc)
        assert dlg._selected_state_filters is None
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == elig

        # Closing BaleDialog hides any open filter popup cleanly
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        assert popup.isVisible()
    finally:
        dlg.close()
        assert not popup.isVisible()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_scatter_legend_stays_outside_axes_when_zoomed_and_toggles(
    tmp_path: Path,
) -> None:
    """Verify the 2D map legend sits outside above axes on zoom/resize and respects visibility toggle."""
    from dataclasses import replace as dc_replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "legend_zoom_proj", all_multiclass=True
    )
    records = list(base_rep.feature_matrix.records)
    n_bouts = len(records)
    assert n_bouts >= 6

    patched_records = []
    confusion = np.zeros(n_bouts, dtype=np.float32)
    for idx, rec in enumerate(records):
        if idx == 0:
            patched_records.append(
                dc_replace(rec, source="labeled", origin_source="labeled", is_label_halo=False)
            )
            confusion[idx] = 0.15
        elif idx == 1:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=True,
                )
            )
            confusion[idx] = 0.25
        elif idx == 2:
            patched_records.append(
                dc_replace(
                    rec,
                    behavior="Turn_Left",
                    class_name="Turn_Left",
                    is_positive=True,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior="Turn_Left",
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.85
        else:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.20

    rep = dc_replace(
        base_rep,
        feature_matrix=dc_replace(base_rep.feature_matrix, records=patched_records),
        diagnostics=dc_replace(base_rep.diagnostics, confusion_scores=confusion),
        spatial=BoutSpatialResult(
            coords_xy=np.linspace(120.0, 620.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            nose_xy=np.linspace(125.0, 625.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 110, dtype=np.uint8),
            static_objects={},
            elapsed_ms=1.5,
        ),
    )

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        all_idx = dlg.behavior_combo.findData("__ALL_MC__")
        assert all_idx >= 0
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(all_idx)
        dlg.behavior_combo.blockSignals(False)
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg.qf_all_btn.setChecked(True)
        dlg._on_queue_filter_pill_clicked(1)

        # 1. PCA split canvas: legend must sit outside above axes and below title
        dlg.scatter_canvas.resize(640, 420)
        dlg.scatter_canvas._render_now()
        QtWidgets.QApplication.processEvents()
        leg_pca = dlg.scatter_ax.get_legend()
        assert leg_pca is not None and leg_pca.get_visible()
        renderer = dlg.scatter_fig.canvas.get_renderer()
        assert (
            leg_pca.get_window_extent(renderer).y0
            >= dlg.scatter_ax.get_window_extent(renderer).y1 - 1.0
        )
        assert (
            dlg.scatter_ax.title.get_window_extent(renderer).y0
            >= leg_pca.get_window_extent(renderer).y1 - 1.0
        )

        # 2. Zoomed Arena Spatial Map: legend stays outside above axes frame
        dlg._toggle_arena_map(True)
        zoom_bounds = ((120.0, 220.0), (220.0, 120.0))
        dlg._apply_scatter_zoom_limits(*zoom_bounds)
        dlg.scatter_canvas.resize(640, 420)
        dlg.scatter_canvas._render_now()
        QtWidgets.QApplication.processEvents()
        leg_arena = dlg.scatter_ax.get_legend()
        assert leg_arena is not None and leg_arena.get_visible()
        renderer = dlg.scatter_fig.canvas.get_renderer()
        assert (
            leg_arena.get_window_extent(renderer).y0
            >= dlg.scatter_ax.get_window_extent(renderer).y1 - 1.0
        )
        assert (
            dlg.scatter_ax.title.get_window_extent(renderer).y0
            >= leg_arena.get_window_extent(renderer).y1 - 1.0
        )

        # 3. Toggle legend off via Show 2D Map Legend action without losing zoom
        assert dlg.show_map_legend_action.isChecked()
        dlg.show_map_legend_action.setChecked(False)
        dlg.scatter_canvas._render_now()
        QtWidgets.QApplication.processEvents()
        assert dlg.scatter_ax.get_legend() is None
        assert dlg._scatter_view_limits == zoom_bounds

        # 4. Toggle legend back on and widen canvas -> reflows cleanly with multiple columns
        dlg.show_map_legend_action.setChecked(True)
        dlg.scatter_canvas.resize(1200, 520)
        dlg.scatter_canvas._render_now()
        QtWidgets.QApplication.processEvents()
        leg_wide = dlg.scatter_ax.get_legend()
        assert leg_wide is not None and leg_wide.get_visible()
        assert getattr(leg_wide, "_ncols", 1) >= 2
        renderer = dlg.scatter_fig.canvas.get_renderer()
        assert (
            leg_wide.get_window_extent(renderer).y0
            >= dlg.scatter_ax.get_window_extent(renderer).y1 - 1.0
        )
        assert (
            dlg.scatter_ax.title.get_window_extent(renderer).y0
            >= leg_wide.get_window_extent(renderer).y1 - 1.0
        )
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_review_filter_state_backdrop_and_context_menu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PR #627 fixes across filter state, backdrop, counts, and menus."""
    from dataclasses import replace as dc_replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "review_fixes_proj", all_multiclass=True
    )
    records = list(base_rep.feature_matrix.records)
    n_bouts = len(records)
    assert n_bouts >= 6

    # idx 0: labeled backdrop with stale is_label_halo=True -> _bout_is_label_halo False
    # idx 1: predicted label halo -> "label_edge"
    # idx 2: predicted flagged (Turn_Left) -> "flagged"
    # idx 3: predicted reviewed -> "reviewed"
    # idx 4+: predicted -> "predicted"
    patched_records = []
    confusion = np.zeros(n_bouts, dtype=np.float32)
    for idx, rec in enumerate(records):
        if idx == 0:
            patched_records.append(
                dc_replace(rec, source="labeled", origin_source="labeled", is_label_halo=True)
            )
            confusion[idx] = 0.10
        elif idx == 1:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=True,
                )
            )
            confusion[idx] = 0.25
        elif idx == 2:
            patched_records.append(
                dc_replace(
                    rec,
                    behavior="Turn_Left",
                    class_name="Turn_Left",
                    is_positive=True,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior="Turn_Left",
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.85
        else:
            patched_records.append(
                dc_replace(
                    rec,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior=rec.behavior,
                    is_label_halo=False,
                )
            )
            confusion[idx] = 0.20

    rep = dc_replace(
        base_rep,
        feature_matrix=dc_replace(base_rep.feature_matrix, records=patched_records),
        diagnostics=dc_replace(base_rep.diagnostics, confusion_scores=confusion),
        spatial=BoutSpatialResult(
            coords_xy=np.linspace(120.0, 620.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            nose_xy=np.linspace(125.0, 625.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 110, dtype=np.uint8),
            static_objects={},
            elapsed_ms=1.5,
        ),
    )

    import jabs.ui.bale.dialog as _bale_dialog_mod

    captured_menus: list[list[tuple[str, bool]]] = []
    _OrigQMenu = _bale_dialog_mod.QtWidgets.QMenu

    class _SpyMenu(_OrigQMenu):
        def exec(self, *_args: object, **_kwargs: object) -> None:
            captured_menus.append([(act.text(), act.isSeparator()) for act in self.actions()])
            return None

    monkeypatch.setattr(_bale_dialog_mod.QtWidgets, "QMenu", _SpyMenu)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        all_idx = dlg.behavior_combo.findData("__ALL_MC__")
        assert all_idx >= 0
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(all_idx)
        dlg.behavior_combo.blockSignals(False)
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg.qf_all_btn.setChecked(True)
        dlg._on_queue_filter_pill_clicked(1)
        QtWidgets.QApplication.processEvents()

        dlg._reviewed_bout_ids.add(patched_records[3].bout_id)
        elig = set(dlg._mode_eligible_indices())
        assert 0 not in elig

        # 1. _bout_state_key respects _bout_is_label_halo for origin_source=="labeled"
        assert not dlg._bout_is_label_halo(0)
        assert dlg._bout_state_key(0) == "reviewed"
        assert dlg._bout_is_label_halo(1)
        assert dlg._bout_state_key(1) == "label_edge"

        # 2. Unknown class keys reset to all & no fake "(0)" rows
        dlg._set_class_filter("pos")
        assert dlg._selected_class_filters is None
        dlg._set_class_filter("class:DoesNotExist")
        assert dlg._selected_class_filters is None
        avail_keys = {row["key"] for row in dlg._available_class_rows(list(elig))}
        assert "class:DoesNotExist" not in avail_keys

        # 3. _scatter_backdrop_indices clears whenever Status filter is active
        assert 0 in set(dlg._scatter_backdrop_indices())
        dlg._set_category_filters(states={"reviewed"}, redraw=True)
        assert dlg._scatter_backdrop_indices() == []
        dlg._set_category_filters(states={"label_edge"}, redraw=True)
        assert dlg._scatter_backdrop_indices() == []
        dlg._set_category_filters(states=None, redraw=True)
        assert 0 in set(dlg._scatter_backdrop_indices())

        # 4. Selection Cohort "Both" button enabled in default {"selected"} state
        sel_cohort = sorted(elig)[:2]
        dlg._apply_custom_selection(sel_cohort, "Manual Cohort")
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        sel_both_btn = dlg.table_filter_btn._section_all_buttons["selection"]
        assert sel_both_btn.isEnabled()
        sel_both_btn.click()
        assert dlg._selected_cohort_filters == {"selected", "unselected"}
        assert not sel_both_btn.isEnabled()
        assert set(dlg.scatter_canvas._pick_global_indices.tolist()) == elig
        dlg.table_filter_btn._only_buttons[("selection", "unselected")].click()
        assert sel_both_btn.isEnabled()
        dlg._on_filter_reset_all()
        dlg.table_filter_btn.popup_widget().hide()

        # 5. Sub-Types pos_only hides "neg" & unchecking rows keeps pos_only; explicit "neg" widens
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        scope_pos_idx = dlg.subtypes_scope_combo.findData("pos_only")
        assert scope_pos_idx >= 0
        dlg.subtypes_scope_combo.setCurrentIndex(scope_pos_idx)
        QtWidgets.QApplication.processEvents()
        assert dlg._effective_subtype_scope() == "pos_only"
        sub_keys = {row["key"] for row in dlg._available_class_rows(dlg._mode_eligible_indices())}
        assert "neg" not in sub_keys

        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        if ("class", "class:Turn_Left") in dlg.table_filter_btn._checkboxes:
            dlg.table_filter_btn._checkboxes[("class", "class:Turn_Left")].setChecked(False)
            assert dlg._effective_subtype_scope() == "pos_only"
        dlg.table_filter_btn.popup_widget().hide()

        dlg._set_class_filter("neg")
        assert dlg._effective_subtype_scope() == "all_labeled"

        # 6. Button, popup footer, and table count include search & queue filter (and auto-fallback)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg._on_filter_reset_all()
        dlg._on_queue_filter_pill_clicked(0)  # Needs Review
        dlg.table_filter_btn.open_popup()
        QtWidgets.QApplication.processEvents()
        spec_nr = dlg._build_category_filter_spec()
        assert spec_nr["n_shown"] == dlg.table.rowCount()
        assert dlg.table_filter_btn._footer_summary_label.text().startswith(
            f"Showing {dlg.table.rowCount()} / "
        )
        dlg.table_filter_btn.popup_widget().hide()

        dlg._on_queue_filter_pill_clicked(1)  # All
        target_vid = patched_records[2].video
        dlg.search_input.setText(target_vid)
        dlg._on_bout_search_applied()
        QtWidgets.QApplication.processEvents()
        spec_search = dlg._build_category_filter_spec()
        assert spec_search["n_shown"] == dlg.table.rowCount()
        assert f"Showing {dlg.table.rowCount()} /" in dlg.table_filter_btn.toolTip()
        assert not dlg.active_chips_bar.isHidden()
        search_chip_texts = [
            b.text() for b in dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
        ]
        assert any("Search:" in t for t in search_chip_texts)
        dlg.search_input.clear()
        dlg._on_bout_search_applied()

        # Auto-fallback switches queue filter from clean empty view and refreshes filter button counts
        dlg._reviewed_bout_ids.update(
            patched_records[i].bout_id for i in dlg._mode_eligible_indices()
        )
        dlg._queue_filter = "needs_review"
        dlg._populate_table(auto_fallback_if_clean=True)
        assert dlg._queue_filter == "all"
        spec_fb = dlg._build_category_filter_spec()
        assert spec_fb["n_shown"] == dlg.table.rowCount()
        assert f"Showing {spec_fb['n_shown']} /" in dlg.table_filter_btn.toolTip()

        # 7. Context menus: table never includes Show 2D Map Legend; empty scatter skips exec;
        # populated scatter with b_idx=None has no leading separator.
        captured_menus.clear()
        dlg._on_table_context_menu(QtCore.QPoint(5, 5))
        assert len(captured_menus) == 1
        table_actions = captured_menus[0]
        assert not table_actions[0][1]
        assert all("Show 2D Map Legend" not in txt for txt, _sep in table_actions)

        captured_menus.clear()
        dlg._on_scatter_context_menu(QtCore.QPoint(10, 10), -1)
        assert len(captured_menus) == 1
        scatter_actions = captured_menus[0]
        assert not scatter_actions[0][1]
        assert any("Show 2D Map Legend" in txt for txt, _sep in scatter_actions)

        # Empty scatter with no active zoom/selection/filter skips QMenu.exec
        captured_menus.clear()
        dlg._on_filter_reset_all()
        dlg.scatter_canvas._x_limits = None
        dlg.scatter_canvas._y_limits = None
        dlg._scatter_view_limits = None
        dlg._lasso_selected_indices = set()
        empty_rep = dc_replace(
            rep,
            feature_matrix=dc_replace(rep.feature_matrix, records=[]),
        )
        dlg._report = empty_rep
        dlg._on_scatter_context_menu(QtCore.QPoint(10, 10), -1)
        assert captured_menus == []
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_predict_scatter_legend_matches_reviewed_state_filter(tmp_path: Path) -> None:
    """Examined-but-unconfirmed predictions and label-edge halos render as Reviewed in scatter legends."""
    from dataclasses import replace as dc_replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "scatter_state_sync_proj", all_multiclass=True
    )
    records = list(base_rep.feature_matrix.records)
    n_bouts = len(records)
    assert n_bouts >= 6

    # Craft Predict-mode Turn_Left bouts across all status types:
    # idx 0: labeled context backdrop
    # idx 1: unreviewed label-edge halo prediction
    # idx 2: unreviewed flagged prediction (confusion >= 0.65)
    # idx 3: examined-but-unconfirmed standalone prediction (will be added to _reviewed_bout_ids)
    # idx 4+: unreviewed standalone prediction
    patched_records = []
    confusion = np.zeros(n_bouts, dtype=np.float32)
    for idx, rec in enumerate(records):
        if idx == 0:
            patched_records.append(
                dc_replace(rec, source="labeled", origin_source="labeled", is_label_halo=False)
            )
            confusion[idx] = 0.10
        else:
            patched_records.append(
                dc_replace(
                    rec,
                    behavior="Turn_Left",
                    class_name="Turn_Left",
                    is_positive=True,
                    source="predicted",
                    origin_source="predicted",
                    origin_behavior="Turn_Left",
                    is_label_halo=(idx == 1),
                )
            )
            confusion[idx] = 0.85 if idx == 2 else 0.20

    rep = dc_replace(
        base_rep,
        feature_matrix=dc_replace(base_rep.feature_matrix, records=patched_records),
        diagnostics=dc_replace(base_rep.diagnostics, confusion_scores=confusion),
        spatial=BoutSpatialResult(
            coords_xy=np.linspace(120.0, 620.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            nose_xy=np.linspace(125.0, 625.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 110, dtype=np.uint8),
            static_objects={},
            elapsed_ms=1.5,
        ),
    )

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        all_idx = dlg.behavior_combo.findData("__ALL_MC__")
        assert all_idx >= 0
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(all_idx)
        dlg.behavior_combo.blockSignals(False)
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg.qf_all_btn.setChecked(True)
        dlg._on_queue_filter_pill_clicked(1)
        QtWidgets.QApplication.processEvents()

        # Mark standalone prediction idx 3 as examined-but-unconfirmed (source stays "predicted")
        dlg._reviewed_bout_ids.add(patched_records[3].bout_id)

        # Filtering by Status=Reviewed in PCA and Arena must show Reviewed legend entry, never Predicted/Label Edge
        for is_arena in (False, True):
            dlg._toggle_arena_map(is_arena)
            dlg._set_category_filters(states={"reviewed"}, redraw=True)
            QtWidgets.QApplication.processEvents()

            assert list(dlg.scatter_canvas._pick_global_indices.tolist()) == [3]
            _handles, labels = dlg.scatter_ax.get_legend_handles_labels()
            assert "Reviewed Turn_Left (1)" in labels
            assert all(not lbl.startswith("Predicted ") for lbl in labels)
            assert all(not lbl.startswith("Label Edge ") for lbl in labels)

        # Marking the label-edge halo (idx 1) and flagged bout (idx 2) as reviewed moves both into Reviewed
        dlg._toggle_arena_map(False)
        dlg._reviewed_bout_ids.add(patched_records[1].bout_id)
        dlg._reviewed_bout_ids.add(patched_records[2].bout_id)
        dlg._set_category_filters(states=None, redraw=True)
        QtWidgets.QApplication.processEvents()

        _handles, labels_all = dlg.scatter_ax.get_legend_handles_labels()
        n_unrev = len(patched_records) - 4
        assert "Reviewed Turn_Left (3)" in labels_all
        assert all(not lbl.startswith("Label Edge ") for lbl in labels_all)
        assert all(not lbl.startswith("Flagged ") for lbl in labels_all)
        if n_unrev > 0:
            assert f"Predicted Turn_Left ({n_unrev})" in labels_all
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_v3_default_cage_map_and_similarity_fallback(tmp_path: Path) -> None:
    """BALE v3 defaults to Cage Map when spatial coordinates exist and falls back to Similarity when 0 are mapped."""
    from dataclasses import replace as dc_replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_cage_default", all_multiclass=False
    )
    n_bouts = len(base_rep.feature_matrix.records)

    # 1. With mapped spatial coordinates -> defaults to Cage Map ("spatial")
    rep_mapped = dc_replace(
        base_rep,
        spatial=BoutSpatialResult(
            coords_xy=np.linspace(120.0, 520.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            nose_xy=np.linspace(125.0, 525.0, num=n_bouts * 2, dtype=np.float32).reshape(
                n_bouts, 2
            ),
            valid_mask=np.ones(n_bouts, dtype=bool),
            frame_width=800.0,
            frame_height=600.0,
            normalized=False,
            reference_frame_gray=np.full((300, 400), 120, dtype=np.uint8),
            static_objects={},
            elapsed_ms=1.0,
        ),
    )
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        assert dlg._proj_method == "spatial"
        assert dlg.map_view_cage_btn.isChecked()
        dlg._on_analysis_finished(rep_mapped, included_preds=True)
        assert dlg._proj_method == "spatial"
        assert dlg.map_view_cage_btn.isChecked()
        assert dlg.scatter_ax.get_title().startswith("Cage Map (")

        # 2. With 0 mapped coordinates -> falls back cleanly to Similarity ("pca")
        rep_unmapped = dc_replace(
            base_rep,
            spatial=BoutSpatialResult(
                coords_xy=np.full((n_bouts, 2), np.nan, dtype=np.float32),
                nose_xy=np.full((n_bouts, 2), np.nan, dtype=np.float32),
                valid_mask=np.zeros(n_bouts, dtype=bool),
                frame_width=800.0,
                frame_height=600.0,
                normalized=False,
                reference_frame_gray=None,
                static_objects={},
                elapsed_ms=1.0,
            ),
        )
        dlg._on_analysis_finished(rep_unmapped, included_preds=True)
        assert dlg._proj_method == "pca"
        assert dlg.map_view_sim_btn.isChecked()

        # 3. Direct spatial=None draw with no active spatial worker -> falls back to pickable Similarity map
        rep_none_spatial = dc_replace(base_rep, spatial=None)
        dlg._report = rep_none_spatial
        dlg._proj_method = "spatial"
        dlg._spatial_worker = None
        dlg._draw_scatter()
        assert dlg._proj_method == "pca"
        assert dlg.map_view_sim_btn.isChecked()
        assert dlg.scatter_canvas._pick_global_indices is not None
        assert len(dlg.scatter_canvas._pick_global_indices) > 0
    finally:
        dlg.close()


def test_bale_v3_floating_map_overlays_nofocus_reset_autohide_and_non_overlap(
    tmp_path: Path,
) -> None:
    """Floating map overlays keep NoFocus, auto-hide Reset (0), and avoid pairwise intersection."""
    _ensure_qapp()
    proj, rep, cw = _build_mc_ui_test_harness(tmp_path / "bale_v3_overlays", all_multiclass=False)
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        overlays = (dlg.map_view_overlay, dlg.map_tools_overlay, dlg.map_legend_overlay)
        for ov in overlays:
            for btn in ov.findChildren(QtWidgets.QAbstractButton):
                assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        # Unzoomed -> map_reset_zoom_btn stays hidden; Zooming reveals it cleanly
        assert dlg.map_reset_zoom_btn.isHidden()
        dlg._on_scatter_zoom_box(-1.0, 1.0, -1.0, 1.0)
        QtWidgets.QApplication.processEvents()
        assert not dlg.map_reset_zoom_btn.isHidden()
        assert "0" in dlg.map_reset_zoom_btn.text()
        dlg.map_reset_zoom_btn.click()
        QtWidgets.QApplication.processEvents()
        assert dlg.map_reset_zoom_btn.isHidden()

        for w, h in ((1340, 820), (720, 680)):
            dlg.resize(w, h)
            QtWidgets.QApplication.processEvents()
            dlg._position_scatter_overlays()
            canvas_rect = dlg.scatter_canvas.rect()
            vis_geoms = [ov.geometry() for ov in overlays if ov.isVisible()]
            assert len(vis_geoms) == 3
            for g in vis_geoms:
                assert canvas_rect.contains(g), f"Overlay {g} outside {canvas_rect} at {w}x{h}"
            for i, g1 in enumerate(vis_geoms):
                for g2 in vis_geoms[i + 1 :]:
                    assert not g1.intersects(g2), f"Overlays intersect at {w}x{h}: {g1} vs {g2}"
    finally:
        dlg.close()


def test_bale_v3_collapsible_diagnosis_summary_and_details_drawer(tmp_path: Path) -> None:
    """Diagnosis card shows 1-line summary by default and toggles full Details drawer on demand."""
    _ensure_qapp()
    proj, rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_details_drawer", all_multiclass=False
    )
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        assert dlg._diagnosis_details_expanded is False
        assert dlg.diagnosis_lbl.isHidden()
        assert bool(dlg.diagnosis_summary_lbl.text().strip())
        assert dlg.diagnosis_details_btn.text() == "Details ▾"

        dlg.diagnosis_details_btn.click()
        QtWidgets.QApplication.processEvents()
        assert dlg._diagnosis_details_expanded is True
        assert not dlg.diagnosis_lbl.isHidden()
        assert dlg.diagnosis_details_btn.text() == "Hide ▴"

        dlg.diagnosis_details_btn.click()
        QtWidgets.QApplication.processEvents()
        assert dlg._diagnosis_details_expanded is False
        assert dlg.diagnosis_lbl.isHidden()
        assert dlg.diagnosis_details_btn.text() == "Details ▾"
    finally:
        dlg.close()


def test_bale_v3_five_column_table_seen_click_and_more_actions(tmp_path: Path) -> None:
    """5-column table toggles Seen on Col 4 click and More menu holds secondary bout actions."""
    _ensure_qapp()
    proj, rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_table_more", all_multiclass=False
    )
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg._on_queue_filter_pill_clicked(1)  # All
        QtWidgets.QApplication.processEvents()

        headers = [
            dlg.table.horizontalHeaderItem(c).text() for c in range(dlg.table.columnCount())
        ]
        assert headers == ["Status", "Label", "Clip", "Duration", "Seen"]

        b0 = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        rec0 = rep.feature_matrix.records[b0]
        assert dlg.table.item(0, 4).text() == "—"
        dlg._on_table_cell_clicked(0, 4)
        assert rec0.bout_id in dlg._reviewed_bout_ids
        assert dlg.table.item(0, 4).text() == "✓"
        dlg._on_table_cell_clicked(0, 4)
        assert rec0.bout_id not in dlg._reviewed_bout_ids
        assert dlg.table.item(0, 4).text() == "—"

        more_acts = dlg.more_actions_menu.actions()
        assert dlg.clear_label_action in more_acts
        assert dlg.split_bout_action in more_acts
        assert dlg.similar_bouts_action in more_acts
        assert dlg.send_queue_action in more_acts
    finally:
        dlg.close()


def test_bale_v3_queue_bar_focus_menu_and_dismissible_filter_chips(tmp_path: Path) -> None:
    """Queue bar shows To Do/Done/All, Focus menu has More slices submenu, and chips + Reset all work."""
    _ensure_qapp()
    proj, rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_queue_chips", all_multiclass=True
    )
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        assert "To Do (" in dlg.qf_needs_btn.text()
        assert "Done (" in dlg.qf_done_btn.text()
        assert "All (" in dlg.qf_all_btn.text()
        assert dlg.active_chips_bar.isHidden()

        dlg._populate_quick_select_menu()
        top_texts = [
            act.text() for act in dlg.quick_select_menu.actions() if not act.isSeparator()
        ]
        assert any("More slices" in t for t in top_texts)

        dlg._on_queue_filter_pill_clicked(1)  # All
        dlg.search_input.setText("Turn_Left")
        dlg._on_bout_search_applied()
        dlg._set_category_filters(states={"flagged"}, redraw=True)
        QtWidgets.QApplication.processEvents()

        assert not dlg.active_chips_bar.isHidden()
        chip_btns = dlg.active_chips_bar.findChildren(QtWidgets.QPushButton)
        assert len(chip_btns) >= 3  # Search chip + Status chip + Reset all
        for cb in chip_btns:
            assert cb.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert any(cb.text() == "Reset all" for cb in chip_btns)

        reset_btn = next(cb for cb in chip_btns if cb.text() == "Reset all")
        reset_btn.click()
        QtWidgets.QApplication.processEvents()
        assert dlg.search_input.text() == ""
        assert dlg._selected_state_filters is None
        assert dlg.active_chips_bar.isHidden()
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_v3_top_bar_settings_label_and_active_busy_spinner(tmp_path: Path) -> None:
    """Top bar shows 'Settings ▾' and an active rotating spinner on busy Computing/Mapping/Scanning."""
    _ensure_qapp()
    proj, rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_top_bar_busy", all_multiclass=False
    )
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        assert dlg.options_btn.text() == "Settings ▾"
        assert dlg.recalc_btn.icon().isNull()
        assert not dlg._busy_spinner_timer.isActive()

        # 1. Main analysis worker -> "Computing..." + rotating blue spinner
        dlg._active_worker = object()  # type: ignore[assignment]
        dlg._update_recalc_button_badge()
        assert dlg.recalc_btn.text() == "Computing…"
        assert not dlg.recalc_btn.isEnabled()
        assert not dlg.recalc_btn.icon().isNull()
        assert dlg._busy_spinner_timer.isActive()

        prev_frame = dlg._busy_spinner_frame
        dlg._on_busy_spinner_tick()
        assert dlg._busy_spinner_frame == (prev_frame + 1) % 12

        # Clearing worker restores idle button and stops spinner
        dlg._active_worker = None
        dlg._update_recalc_button_badge()
        assert not dlg._busy_spinner_timer.isActive()
        assert dlg.recalc_btn.icon().isNull()
        assert dlg.recalc_btn.isEnabled()

        # 2. Spatial worker -> "Mapping..." + active spinner
        dlg._proj_method = "spatial"
        dlg._spatial_worker = object()  # type: ignore[assignment]
        dlg._update_recalc_button_badge()
        assert dlg.recalc_btn.text() == "Mapping…"
        assert not dlg.recalc_btn.icon().isNull()
        assert dlg._busy_spinner_timer.isActive()
        dlg._spatial_worker = None

        # 3. Videos tab worker -> "Scanning..." + active spinner
        dlg._mode = "videos"
        dlg._video_worker = object()  # type: ignore[assignment]
        dlg._update_recalc_button_badge()
        assert dlg.recalc_btn.text() == "Scanning…"
        assert not dlg.recalc_btn.icon().isNull()
        assert dlg._busy_spinner_timer.isActive()
    finally:
        dlg.close()
        assert not dlg._busy_spinner_timer.isActive()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_v3_videos_table_seen_column_toggle_shortcut_and_persistence(tmp_path: Path) -> None:
    """Videos tab shows a persistent, clickable, sortable Seen (✓) column with V shortcut & auto-mark."""
    from jabs.bale import summarize_project_videos

    _ensure_qapp()
    proj, vid_dir = _build_synthetic_explorer_project(tmp_path / "bale_v3_videos_seen")
    vid_rep = summarize_project_videos(proj, "Grooming", include_all_multiclass=False)
    cw = MagicMock()
    cw.behavior = "Grooming"

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1280, 760)
        dlg.show()
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()

        assert dlg.video_table.columnCount() == 10
        assert dlg.video_table.horizontalHeaderItem(9).text() == "Seen"
        assert dlg.video_table.rowCount() >= 2
        for r in range(dlg.video_table.rowCount()):
            assert dlg.video_table.item(r, 9).text() == "—"

        # 1. Real mouse click on Col 9 of an unselected row (row 1) must NOT auto-seek or double-toggle
        def _click_table_cell(tbl: QtWidgets.QTableWidget, row: int, col: int = 0) -> None:
            it = tbl.item(row, col)
            assert it is not None
            tbl.scrollToItem(it)
            rect = tbl.visualItemRect(it)
            pos = QtCore.QPointF(rect.center())
            press = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            release = QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos,
                pos,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QtWidgets.QApplication.sendEvent(tbl.viewport(), press)
            QtWidgets.QApplication.sendEvent(tbl.viewport(), release)

        v1 = str(dlg.video_table.item(1, 0).data(Qt.ItemDataRole.UserRole))
        cw.seek_to_bout.reset_mock()
        _click_table_cell(dlg.video_table, 1, col=9)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 0
        assert dlg.video_table.item(1, 9).text() == "✓"
        assert dlg.video_seen_btn.text() == "↺ Unseen (V)"
        assert dlg._examined_store.is_video_seen(v1, "Grooming")

        # Clicking Col 9 again unmarks Seen cleanly
        _click_table_cell(dlg.video_table, 1, col=9)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.item(1, 9).text() == "—"
        assert dlg.video_seen_btn.text() == "✓ Seen (V)"
        assert not dlg._examined_store.is_video_seen(v1, "Grooming")

        # 2. Pressing 'V' in Videos mode toggles Seen without mutating bout undo history
        assert len(dlg._ui_undo_history) == 0
        ev_v = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier, "v"
        )
        dlg._dispatch_shortcut_key(ev_v)
        QtWidgets.QApplication.processEvents()
        assert len(dlg._ui_undo_history) == 0
        assert dlg.video_table.item(1, 9).text() == "✓"

        # 3. Clicking Col 9 header sorts Seen (✓) to top row
        dlg._on_video_table_header_clicked(9)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == v1
        assert dlg.video_table.item(0, 9).text() == "✓"

        # 4. Opening an unseen row in JABS auto-marks it Seen (✓) when auto_mark_viewed_action is on
        unseen_row = next(
            r
            for r in range(dlg.video_table.rowCount())
            if dlg.video_table.item(r, 9).text() == "—"
        )
        v_other = str(dlg.video_table.item(unseen_row, 0).data(Qt.ItemDataRole.UserRole))
        dlg.auto_mark_viewed_action.setChecked(True)
        dlg._select_video_by_name(v_other, seek_in_jabs=False)
        dlg._on_video_open_clicked()
        QtWidgets.QApplication.processEvents()
        row_other = dlg._find_video_table_row(v_other)
        assert row_other is not None
        assert dlg.video_table.item(row_other, 9).text() == "✓"

        # 5. Re-loading video summary restores persisted Seen checkmarks from disk
        saved_json = vid_dir / "jabs" / "session" / "bale_reviewed.json"
        assert saved_json.is_file()
        dlg._examined_store._videos.clear()
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        for v_chk in (v1, v_other):
            r_chk = dlg._find_video_table_row(v_chk)
            assert r_chk is not None
            assert dlg.video_table.item(r_chk, 9).text() == "✓"
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_v3_ui_polish_video_map_aspect_groups_default_and_plain_labels(
    tmp_path: Path,
) -> None:
    """Verify Video Map resets equal aspect, Groups defaults to Similarity, Cage Map count & plain labels."""
    from dataclasses import replace as dc_replace

    from jabs.bale import summarize_project_videos
    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    proj, base_rep, cw = _build_mc_ui_test_harness(
        tmp_path / "bale_v3_ui_polish", all_multiclass=False
    )
    n_tot = len(base_rep.feature_matrix.records)
    coords = np.column_stack(
        [
            np.linspace(100.0, 700.0, n_tot, dtype=np.float32),
            np.linspace(80.0, 520.0, n_tot, dtype=np.float32),
        ]
    )
    sp = BoutSpatialResult(
        coords_xy=coords,
        nose_xy=coords.copy(),
        valid_mask=np.ones(n_tot, dtype=bool),
        frame_width=800.0,
        frame_height=600.0,
        normalized=False,
        elapsed_ms=4.0,
    )
    rep = dc_replace(base_rep, spatial=sp)
    vid_rep = summarize_project_videos(proj, "Turn_Left", include_all_multiclass=False)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1340, 820)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        # Labels tab starts on Cage Map (equal aspect) with full-width card metadata below header row
        assert dlg._proj_method == "spatial"
        assert dlg.scatter_ax.get_aspect() in (1.0, "equal")
        assert dlg.card_meta_lbl.geometry().y() > dlg.play_clip_btn.geometry().y()

        # Switching to Groups defaults to Similarity (pca), Group naming, and Groups-specific footer
        dlg.mode_subtypes_btn.setChecked(True)
        dlg._on_mode_pill_clicked(2)
        QtWidgets.QApplication.processEvents()
        assert dlg._proj_method == "pca"
        assert "Z Keep" not in dlg.shortcut_hint_label.text()
        assert "Group " in dlg.insp_ax.get_title()

        # Toggling Cage Map inside Groups shows ONLY the Groups eligible pool count in the title
        n_groups_elig = len(dlg._mode_eligible_indices())
        dlg.map_view_cage_btn.click()
        QtWidgets.QApplication.processEvents()
        assert f"({n_groups_elig}/{n_groups_elig} mapped)" in dlg.scatter_ax.get_title()

        # Switching from Cage Map -> Videos resets scatter_ax aspect to 'auto' and shows plain labels
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()
        assert dlg.scatter_ax.get_aspect() == "auto"
        assert "Unusual Videos" in dlg.vf_outliers_btn.text()
        for r in range(dlg.video_table.rowCount()):
            scr_txt = dlg.video_table.item(r, 1).text()
            lbl_txt = dlg.video_table.item(r, 8).text()
            assert not scr_txt.startswith(("E1 ", "E2 ", "E3a", "E3b", "E4 ", "E5 "))
            assert "✓" not in lbl_txt
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_hashtag_and_comment_filtering_across_videos_and_bouts(tmp_path: Path) -> None:
    """Verify `#hashtag` & comment filtering, chips, inspector display, and hidden empty state."""
    from jabs.bale import UNTAGGED_FILTER_KEY, summarize_project_videos

    _ensure_qapp()

    # 1. Project WITHOUT annotations hides `Tags ▾` and keeps bout Filter popup unchanged
    proj_clean, _ = _build_synthetic_explorer_project(tmp_path / "no_tags")
    rep_clean = run_bale(proj_clean, "Grooming", include_predictions=True, compute_mds=False)
    vrep_clean = summarize_project_videos(proj_clean, "Grooming")
    cw_clean = MagicMock()
    cw_clean.behavior = "Grooming"

    dlg_clean = BaleDialog(proj_clean, central_widget=cw_clean)
    dlg_clean._init_refresh_timer.stop()
    try:
        dlg_clean._on_analysis_finished(rep_clean, included_preds=True)
        QtWidgets.QApplication.processEvents()
        clean_spec = dlg_clean._build_category_filter_spec()
        assert all(s["group"] != "tag" for s in clean_spec["sections"])

        dlg_clean.mode_videos_btn.setChecked(True)
        dlg_clean._on_mode_pill_clicked(3)
        dlg_clean._on_video_summary_finished(vrep_clean, dlg_clean._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        assert not dlg_clean.videos_tag_filter_btn.isVisible()
        assert not dlg_clean.video_clear_tags_btn.isVisible()
    finally:
        dlg_clean.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()

    # 2. Project WITH timeline annotations on labeled & unlabeled videos
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path / "with_tags")
    anno_dir = proj_dir / "jabs" / "annotations"

    d0 = json.loads((anno_dir / "cage_00.json").read_text())
    d0["annotations"] = [
        {
            "start": 52,
            "end": 88,
            "tag": "s1_huddle_sleep_fp",
            "color": "#B91C1C",
            "description": "Sleeping huddle overlap check",
            "identity": 0,
            "hashtags": ["s1_huddle_sleep_fp"],
        }
    ]
    (anno_dir / "cage_00.json").write_text(json.dumps(d0))

    d1 = json.loads((anno_dir / "cage_01.json").read_text())
    d1["annotations"] = [
        {
            "start": 405,
            "end": 455,
            "tag": "note",
            "color": "#6D28D9",
            "description": "Dyad ambiguity #s5_role_ambiguity",
            "identity": 0,
        }
    ]
    (anno_dir / "cage_01.json").write_text(json.dumps(d1))

    (anno_dir / "cage_unlabeled_tag.json").write_text(
        json.dumps(
            {
                "version": 1,
                "file": "cage_unlabeled_tag.mp4",
                "num_frames": 600,
                "labels": {},
                "unfragmented_labels": {},
                "annotations": [
                    {
                        "start": 120,
                        "end": 260,
                        "tag": "s7_cross_study_extreme",
                        "color": "#475569",
                        "description": "Unlabeled study 203 check",
                        "identity": 1,
                        "hashtags": ["s7_cross_study_extreme"],
                    }
                ],
            }
        )
    )

    rep = run_bale(proj, "Grooming", include_predictions=True, compute_mds=False)
    vrep = summarize_project_videos(proj, "Grooming")
    cw = MagicMock()
    cw.behavior = "Grooming"

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1360, 820)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        # Labels tab: Hashtags section present, overlap-scoped Any Tag / solo / untagged / search / reset work
        dlg._set_queue_filter("all", redraw=True)
        QtWidgets.QApplication.processEvents()
        bout_spec = dlg._build_category_filter_spec()
        tag_secs = [s for s in bout_spec["sections"] if s["group"] == "tag"]
        assert len(tag_secs) == 1
        s1_row = next(r for r in tag_secs[0]["rows"] if r["key"] == "s1_huddle_sleep_fp")
        assert s1_row["count"] == 1
        assert any(r["key"] == UNTAGGED_FILTER_KEY for r in tag_secs[0]["rows"])

        dlg._on_filter_section_extra("tag")
        QtWidgets.QApplication.processEvents()
        tagged_vids = {
            dlg._report.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ].video
            for r in range(dlg.table.rowCount())
        }
        assert tagged_vids == {"cage_00.mp4", "cage_01.mp4"}

        dlg._on_filter_item_soloed("tag", "s1_huddle_sleep_fp")
        QtWidgets.QApplication.processEvents()
        assert dlg.table.rowCount() == 1
        solo_rec = dlg._report.feature_matrix.records[
            int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        ]
        assert solo_rec.video == "cage_00.mp4"
        assert solo_rec.identity == 0
        assert solo_rec.start_frame <= 88 and solo_rec.end_frame >= 52
        assert dlg.card_tags_lbl.isVisible()
        assert "#s1_huddle_sleep_fp" in dlg.card_tags_lbl.text()

        # Sticky zero-match hashtag: class filter with 0 matches shows 0 rows & retains tag selection;
        # zero-count tag remains sticky at count 0 and checked in the Filter popup.
        dlg._set_category_filters(classes={"neg"}, redraw=True)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_tag_filters == {"s1_huddle_sleep_fp"}
        assert dlg.table.rowCount() == 0

        dlg._set_category_filters(classes=None, tags={"r2_remaining"}, redraw=True)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_tag_filters == {"r2_remaining"}
        assert dlg.table.rowCount() == 0
        zero_tag_sec = next(
            s for s in dlg._build_category_filter_spec()["sections"] if s["group"] == "tag"
        )
        r2_zero = next(r for r in zero_tag_sec["rows"] if r["key"] == "r2_remaining")
        assert r2_zero["count"] == 0 and r2_zero["checked"] is True

        dlg._set_category_filters(classes=None, tags={"s1_huddle_sleep_fp"}, redraw=True)
        QtWidgets.QApplication.processEvents()
        assert dlg.table.rowCount() == 1
        assert dlg._selected_tag_filters == {"s1_huddle_sleep_fp"}

        # Behavior switch preserves active tag selection
        dlg._on_behavior_combo_changed()
        assert dlg._selected_tag_filters == {"s1_huddle_sleep_fp"}
        dlg._selected_tag_filters = None

        # Non-overlapping bouts on the same tagged video remain eligible under UNTAGGED_FILTER_KEY
        dlg._on_filter_item_soloed("tag", UNTAGGED_FILTER_KEY)
        QtWidgets.QApplication.processEvents()
        untagged_c0 = [
            dlg._report.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ]
            for r in range(dlg.table.rowCount())
            if dlg._report.feature_matrix.records[
                int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            ].video
            == "cage_00.mp4"
        ]
        assert len(untagged_c0) >= 1
        assert all(
            not (r.identity == 0 and r.start_frame <= 88 and r.end_frame >= 52)
            for r in untagged_c0
        )

        dlg._on_filter_reset_all()
        QtWidgets.QApplication.processEvents()
        dlg.search_input.setText("#s5_role_ambiguity")
        dlg._flush_bout_search_if_pending()
        QtWidgets.QApplication.processEvents()
        assert dlg.table.rowCount() == 1
        hit_rec = dlg._report.feature_matrix.records[
            int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        ]
        assert hit_rec.video == "cage_01.mp4"
        assert hit_rec.identity == 0
        assert hit_rec.start_frame <= 455 and hit_rec.end_frame >= 405
        dlg.search_input.clear()
        dlg._flush_bout_search_if_pending()

        # Videos tab: Tags ▾ visible, Any Tag + Unlabeled Only + solo #tag + description search
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()

        assert dlg.videos_tag_filter_btn.isVisible()
        assert dlg.video_table.rowCount() == 7

        dlg._on_video_tag_section_extra("vtag")
        QtWidgets.QApplication.processEvents()
        assert dlg.video_clear_tags_btn.isVisible()
        assert dlg.video_clear_tags_btn.text() == "✕ Any Tag"
        assert {
            str(dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.video_table.rowCount())
        } == {"cage_00.mp4", "cage_01.mp4", "cage_unlabeled_tag.mp4"}

        # Combining Any Tag + Unlabeled Only shows ONLY cage_unlabeled_tag.mp4
        dlg.videos_unlabeled_btn.setChecked(True)
        QtWidgets.QApplication.processEvents()
        assert [
            str(dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.video_table.rowCount())
        ] == ["cage_unlabeled_tag.mp4"]
        assert "#s7_cross_study_extreme" in dlg.video_table.item(0, 0).text()
        assert dlg.card_tags_lbl.isVisible()
        assert "#s7_cross_study_extreme" in dlg.card_tags_lbl.text()

        # Clearing tag filter + disabling Unlabeled Only restores all 7 videos
        dlg.videos_unlabeled_btn.setChecked(False)
        dlg._on_video_tag_item_soloed("vtag", "s1_huddle_sleep_fp")
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.rowCount() == 1
        assert dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole) == "cage_00.mp4"
        assert dlg.video_clear_tags_btn.text() == "✕ #s1_huddle_sleep_fp"

        dlg.video_clear_tags_btn.click()
        QtWidgets.QApplication.processEvents()
        assert not dlg.video_clear_tags_btn.isVisible()
        assert dlg.video_table.rowCount() == 7

        dlg.video_search_input.setText("dyad ambiguity")
        dlg._flush_video_search_if_pending()
        QtWidgets.QApplication.processEvents()
        assert [
            str(dlg.video_table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.video_table.rowCount())
        ] == ["cage_01.mp4"]
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_look2_layout_svg_icons_unbiased_buttons_and_closest_bouts(tmp_path: Path) -> None:
    """Verify Look 2 two-column layout, SVG map icons, unbiased buttons, and up-to-10 Closest Bouts."""
    from dataclasses import replace as dc_replace

    from jabs.bale import summarize_project_videos
    from jabs.ui.bale import theme as bale_theme
    from jabs.ui.bale.dialog import MAX_CLOSEST_BOUTS

    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path)

    (proj_dir / "jabs" / "predictions" / "cage_00.h5").write_bytes(b"stub")
    preds_raw = np.zeros(600, dtype=np.int32)
    preds_post = np.zeros(600, dtype=np.int32)
    probs = np.full(600, 0.05, dtype=np.float32)
    preds_raw[490:536] = 1
    preds_post[490:536] = 1
    probs[490:536] = 0.62
    proj.prediction_manager.load_predictions.side_effect = lambda vid, _beh: (
        ({0: preds_raw}, {0: probs}, {0: preds_post}) if vid == "cage_00.mp4" else ({}, {}, {})
    )

    rep = run_bale(proj, "Grooming", include_predictions=True, space="classifier")
    vrep = summarize_project_videos(proj, "Grooming")

    cw = MagicMock()
    cw.behavior = "Grooming"
    cw.loaded_video = Path(proj_dir / "cage_00.mp4")

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1360, 840)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()

        # 1. Two-column full-height right inspection pane + Expand [M] restore
        assert dlg._upper_splitter.orientation() == Qt.Orientation.Horizontal
        assert dlg._upper_splitter.widget(0) is dlg._left_stone_pane
        assert dlg._upper_splitter.widget(1) is dlg._card_panel
        assert dlg._main_splitter.parent() is dlg._left_stone_pane
        assert dlg._card_panel.height() > dlg._main_splitter.widget(0).height()

        # 2. Monochrome SVG vector icons across all 7 map tool controls
        tool_btns = (
            dlg.drag_box_btn,
            dlg.drag_lasso_btn,
            dlg.drag_zoom_btn,
            dlg.map_zoom_out_btn,
            dlg.map_zoom_in_btn,
            dlg.map_reset_zoom_btn,
            dlg.expand_map_btn,
        )
        for btn in tool_btns:
            assert not btn.icon().isNull()
        assert dlg.drag_zoom_btn.text() == ""
        assert dlg.expand_map_btn.text() == ""
        assert dlg.map_reset_zoom_btn.isHidden()
        assert "0" in dlg.map_reset_zoom_btn.text()

        # 3. Unbiased equal-weight action buttons matching class dot icons
        assert dlg.primary_pos_btn.styleSheet() == dlg.secondary_neg_btn.styleSheet()
        assert not dlg.primary_pos_btn.icon().isNull()
        assert not dlg.secondary_neg_btn.icon().isNull()

        # 4. Closest Bouts panel displays up to MAX_CLOSEST_BOUTS (10), sorted by similarity
        assert MAX_CLOSEST_BOUTS == 10
        assert dlg.closest_bouts_panel.isVisible()
        assert dlg.closest_bouts_eyebrow_lbl.text() == "CLOSEST BOUTS"
        n_cb = dlg.closest_bouts_table.rowCount()
        assert n_cb == 10
        anchor_idx = dlg._selected_bout_idx
        assert anchor_idx is not None
        sims: list[int] = []
        neighbor_indices: list[int] = []
        for r in range(n_cb):
            it_cls = dlg.closest_bouts_table.item(r, 0)
            it_sim = dlg.closest_bouts_table.item(r, 3)
            assert it_cls is not None and it_sim is not None
            assert not it_cls.icon().isNull()
            gi = int(it_cls.data(Qt.ItemDataRole.UserRole))
            assert gi != anchor_idx
            neighbor_indices.append(gi)
            sims.append(int(it_sim.text().rstrip("%")))
        assert sims == sorted(sims, reverse=True)
        assert ("match " in dlg.closest_bouts_summary_lbl.text()) or (
            " are " in dlg.closest_bouts_summary_lbl.text()
        )

        # Single-clicking neighbors in Labels previews in JABS while keeping Closest Bouts pinned
        assert not dlg.recenter_closest_bouts_action.isChecked()
        target_neighbor = neighbor_indices[0]
        for nbr_row in (0, 1):
            exp_idx = neighbor_indices[nbr_row]
            exp_rec = dlg._report.feature_matrix.records[exp_idx]
            dlg._reviewed_bout_ids.discard(exp_rec.bout_id)
            cw.seek_to_bout.reset_mock()
            it_nbr = dlg.closest_bouts_table.item(nbr_row, 0)
            assert it_nbr is not None
            nbr_pos = QtCore.QPointF(dlg.closest_bouts_table.visualItemRect(it_nbr).center())
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonPress,
                    nbr_pos,
                    nbr_pos,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    QtCore.QEvent.Type.MouseButtonRelease,
                    nbr_pos,
                    nbr_pos,
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == anchor_idx
            assert [
                dlg.closest_bouts_panel.bout_idx_at_row(r)
                for r in range(dlg.closest_bouts_table.rowCount())
            ] == neighbor_indices
            assert cw.seek_to_bout.call_count == 1
            seek_args = cw.seek_to_bout.call_args.args
            assert seek_args[:4] == (
                exp_rec.video,
                exp_rec.identity,
                exp_rec.start_frame,
                exp_rec.end_frame,
            )
            assert exp_rec.bout_id not in dlg._reviewed_bout_ids
            assert "working bout unchanged" in dlg.status_summary_label.text()

        # Double-clicking row 0 (press, release, dblclick, release) selects and recenters
        cw.seek_to_bout.reset_mock()
        it_nbr0 = dlg.closest_bouts_table.item(0, 0)
        assert it_nbr0 is not None
        nbr0_pos = QtCore.QPointF(dlg.closest_bouts_table.visualItemRect(it_nbr0).center())
        for ev_type, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            (QtCore.QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    ev_type,
                    nbr0_pos,
                    nbr0_pos,
                    Qt.MouseButton.LeftButton,
                    buttons,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == target_neighbor
        assert cw.seek_to_bout.call_count >= 1
        recentered_indices = [
            dlg.closest_bouts_panel.bout_idx_at_row(r)
            for r in range(dlg.closest_bouts_table.rowCount())
        ]
        assert target_neighbor not in recentered_indices

        # Relabeling updates Closest Bouts summary/panel cleanly, and Undo restores it
        orig_cls = dlg._report.feature_matrix.records[target_neighbor].class_name
        dlg._on_label_not_behavior_c_clicked()
        QtWidgets.QApplication.processEvents()
        assert dlg.closest_bouts_table.rowCount() <= 10
        dlg._on_undo_clicked()
        QtWidgets.QApplication.processEvents()
        assert dlg._report.feature_matrix.records[target_neighbor].class_name == orig_cls

        # rf_proximity space scoring uses precomputed proximity matrix cleanly
        n_tot_recs = len(rep.feature_matrix.records)
        fake_prox = np.full((n_tot_recs, n_tot_recs), 0.25, dtype=np.float32)
        test_anchor = dlg._selected_bout_idx
        assert test_anchor is not None
        cand_other = next(gi for gi in dlg._mode_eligible_indices() if gi != test_anchor)
        fake_prox[test_anchor, cand_other] = 0.91
        orig_space_override = dlg._space_override
        orig_rf_prox = dlg._report.diagnostics.rf_proximity_matrix
        try:
            dlg._space_override = "rf_proximity"
            dlg._report = dc_replace(
                dlg._report,
                diagnostics=dc_replace(dlg._report.diagnostics, rf_proximity_matrix=fake_prox),
            )
            rf_items, _ = dlg._compute_closest_bouts(test_anchor, limit=10)
            assert rf_items[0] == (cand_other, 91)
        finally:
            dlg._space_override = orig_space_override
            dlg._report = dc_replace(
                dlg._report,
                diagnostics=dc_replace(dlg._report.diagnostics, rf_proximity_matrix=orig_rf_prox),
            )

        # Predictions mode shows CLOSEST LABELED BOUTS; clicking one compares in JABS without changing working bout
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        assert dlg._mode == "predict"
        assert dlg.closest_bouts_eyebrow_lbl.text() == "CLOSEST LABELED BOUTS"
        assert 1 <= dlg.closest_bouts_table.rowCount() <= 10
        pred_working_idx = dlg._selected_bout_idx
        assert pred_working_idx is not None
        ref_b_idx = int(dlg.closest_bouts_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        assert dlg._report.feature_matrix.records[ref_b_idx].source == "labeled"
        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_clicked(0, 1)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == pred_working_idx
        assert cw.seek_to_bout.call_count == 1
        assert "working bout unchanged" in dlg.status_summary_label.text()

        # 1-bout boundary disables Filter (N) and shows "No other bouts to compare"
        all_deleted = {
            r.bout_id
            for i, r in enumerate(dlg._report.feature_matrix.records)
            if i != pred_working_idx
        }
        orig_deleted = set(dlg._deleted_bout_ids)
        try:
            dlg._deleted_bout_ids.update(all_deleted)
            dlg._update_closest_bouts_panel(pred_working_idx)
            assert dlg.closest_bouts_table.rowCount() == 0
            assert dlg.closest_bouts_summary_lbl.text() == "No other bouts to compare"
            assert not dlg.closest_bouts_filter_btn.isEnabled()
        finally:
            dlg._deleted_bout_ids = orig_deleted
            dlg._update_closest_bouts_panel(pred_working_idx)

        # Videos mode hides Closest Bouts and eliminates the duplicate playback button
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        assert dlg.video_open_btn.parent() is dlg.video_action_bar
        assert not dlg.closest_bouts_panel.isVisible()
        assert dlg.video_open_btn.isHidden()
        assert not dlg.play_clip_btn.isHidden()
        assert "Open @ f" in dlg.play_clip_btn.text()
        cw.play_bout_clip.reset_mock()
        dlg.play_clip_btn.click()
        assert cw.play_bout_clip.call_count == 1
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
        assert len(bale_theme._SVG_ICON_CACHE) == 0
        assert len(bale_theme._DOT_ICON_CACHE) == 0


def test_bale_context_menu_copy_bout_and_video_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Copy Bout Info (table, scatter, Closest Bouts, lasso) and Copy Video Name."""
    import jabs.ui.bale.dialog as _bale_dialog_mod
    from jabs.bale import summarize_project_videos

    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path)
    rep = run_bale(proj, "Grooming", include_predictions=False, space="classifier")
    vrep = summarize_project_videos(proj, "Grooming")

    cw = MagicMock()
    cw.behavior = "Grooming"
    cw.loaded_video = Path(proj_dir / "cage_00.mp4")

    captured_actions: list[dict[str, QtGui.QAction]] = []
    _OrigQMenu = _bale_dialog_mod.QtWidgets.QMenu

    class _SpyMenu(_OrigQMenu):
        def exec(self, *_args: object, **_kwargs: object) -> None:
            captured_actions.append(
                {act.text(): act for act in self.actions() if not act.isSeparator()}
            )
            return None

    monkeypatch.setattr(_bale_dialog_mod.QtWidgets, "QMenu", _SpyMenu)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1360, 840)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=False)
        QtWidgets.QApplication.processEvents()

        clipboard = QtWidgets.QApplication.clipboard()
        assert clipboard is not None
        records = dlg._report.feature_matrix.records
        assert len(records) >= 2

        def _expected_tsv(b_idx: int) -> str:
            r = records[b_idx]
            anim_id = dlg._animal_display_text(r.video, r.identity).removeprefix("Animal ")
            return f"{r.video}\t{anim_id}\t{int(r.start_frame)}\t{int(r.end_frame)}"

        # 1. Bout table context menu copies single bout TSV info
        assert dlg.table.rowCount() >= 1
        row0_b_idx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        row0_pos = dlg.table.visualItemRect(dlg.table.item(0, 0)).center()
        captured_actions.clear()
        dlg._on_table_context_menu(row0_pos)
        assert len(captured_actions) == 1
        assert "Copy Bout Info" in captured_actions[0]
        clipboard.setText("")
        captured_actions[0]["Copy Bout Info"].trigger()
        assert clipboard.text() == _expected_tsv(row0_b_idx)
        assert "Copied bout info:" in dlg.status_summary_label.text()

        # 2. 2D scatter map context menu copies hit bout TSV info
        elig = dlg._mode_eligible_indices()
        assert len(elig) >= 2
        scatter_b_idx = elig[-1]
        captured_actions.clear()
        dlg._on_scatter_context_menu(QtCore.QPoint(20, 20), scatter_b_idx)
        assert len(captured_actions) == 1
        assert "Copy Bout Info" in captured_actions[0]
        clipboard.setText("")
        captured_actions[0]["Copy Bout Info"].trigger()
        assert clipboard.text() == _expected_tsv(scatter_b_idx)

        # 3. Closest Bouts table context menu copies neighbor info without changing working bout
        dlg._on_scatter_point_clicked(elig[0], seek_and_mark=True)
        QtWidgets.QApplication.processEvents()
        working_before = dlg._selected_bout_idx
        assert working_before is not None
        assert dlg.closest_bouts_table.rowCount() >= 1
        neighbor_b_idx = int(dlg.closest_bouts_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        cb_pos = dlg.closest_bouts_table.visualItemRect(
            dlg.closest_bouts_table.item(0, 0)
        ).center()
        captured_actions.clear()
        dlg._on_closest_bouts_context_menu(cb_pos)
        assert len(captured_actions) == 1
        assert "Copy Bout Info" in captured_actions[0]
        clipboard.setText("")
        captured_actions[0]["Copy Bout Info"].trigger()
        assert clipboard.text() == _expected_tsv(neighbor_b_idx)
        assert dlg._selected_bout_idx == working_before

        # 4. Multi-bout lasso selection excludes deleted bouts and copies TSV header + sorted rows
        lasso_idxs = [elig[1], elig[0]]
        if len(elig) >= 3:
            dlg._deleted_bout_ids.add(records[elig[2]].bout_id)
            dlg._lasso_selected_indices = {*lasso_idxs, elig[2]}
        else:
            dlg._lasso_selected_indices = set(lasso_idxs)
        captured_actions.clear()
        dlg._show_bout_context_menu(QtCore.QPoint(30, 30), elig[0], from_scatter=True)
        assert len(captured_actions) == 1
        assert "Copy Video Name" in captured_actions[0]
        multi_label = f"Copy Info for {len(lasso_idxs)} Selected Bouts"
        assert multi_label in captured_actions[0]
        clipboard.setText("")
        captured_actions[0][multi_label].trigger()
        sorted_recs = sorted(
            (records[idx] for idx in lasso_idxs),
            key=lambda r: (
                r.video,
                int(r.identity),
                int(r.start_frame),
                int(r.end_frame),
                int(r.bout_id),
            ),
        )
        expected_lines = ["video\tanimal_id\tstart_frame\tend_frame"]
        for r in sorted_recs:
            anim_id = dlg._animal_display_text(r.video, r.identity).removeprefix("Animal ")
            expected_lines.append(
                f"{r.video}\t{anim_id}\t{int(r.start_frame)}\t{int(r.end_frame)}"
            )
        assert clipboard.text() == "\n".join(expected_lines)
        dlg._deleted_bout_ids.clear()
        dlg._lasso_selected_indices.clear()

        # 4b. Inspection header & scrubbed canvas right-click menu copy bout info and frame
        dlg._scrubbed_frame = int(records[elig[0]].start_frame) + 2
        captured_actions.clear()
        dlg._on_inspection_panel_context_menu(QtCore.QPoint(50, 50))
        assert len(captured_actions) == 1
        assert "Copy Bout Info" in captured_actions[0]
        assert "Copy Video Name" in captured_actions[0]
        scrub_lbl = f"Copy Scrubbed Frame (f{dlg._scrubbed_frame})"
        assert scrub_lbl in captured_actions[0]
        clipboard.setText("")
        captured_actions[0][scrub_lbl].trigger()
        r0 = records[elig[0]]
        a0 = dlg._animal_display_text(r0.video, r0.identity).removeprefix("Animal ")
        assert (
            clipboard.text() == f"{r0.video}\t{a0}\t{dlg._scrubbed_frame}\t{dlg._scrubbed_frame}"
        )

        # 4c. Empty-space right-click on bout table omits per-item Copy Bout Info
        captured_actions.clear()
        dlg._on_table_context_menu(QtCore.QPoint(5, dlg.table.viewport().height() + 50))
        if captured_actions:
            assert "Copy Bout Info" not in captured_actions[0]
            assert "Copy Video Name" not in captured_actions[0]

        # 4d. Closest Bouts labeled reference row in Predictions mode keeps working bout safe
        rep_preds = run_bale(proj, "Grooming", include_predictions=True, space="classifier")
        dlg._on_analysis_finished(rep_preds, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        if dlg.closest_bouts_table.rowCount() >= 1:
            work_before = dlg._selected_bout_idx
            ref_pos = dlg.closest_bouts_table.visualItemRect(
                dlg.closest_bouts_table.item(0, 0)
            ).center()
            ref_idx = int(dlg.closest_bouts_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
            ref_rec = dlg._report.feature_matrix.records[ref_idx]
            captured_actions.clear()
            dlg._on_closest_bouts_context_menu(ref_pos)
            assert len(captured_actions) == 1
            assert f"Jump JABS to Reference Bout #{ref_rec.bout_id}" in captured_actions[0]
            assert "Copy Bout Info" in captured_actions[0]
            assert "Copy Video Name" in captured_actions[0]
            assert f"Mark Bout #{ref_rec.bout_id} as Seen (V)" not in captured_actions[0]
            assert dlg._selected_bout_idx == work_before

        # 5. Videos mode context menu: Copy Video Info, Copy All Video Bouts, Copy Video Name,
        # Play Focal Clip, Inspect Human Labels, Multi-video copy/seen, and Show 2D Map Legend
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.rowCount() >= 2
        vname = str(dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        vname2 = str(dlg.video_table.item(1, 0).data(Qt.ItemDataRole.UserRole))
        vrec = dlg._get_video_record(vname)
        assert vrec is not None

        captured_actions.clear()
        dlg._show_video_context_menu(QtCore.QPoint(40, 40), vname, from_scatter=True)
        assert len(captured_actions) == 1
        menu_map = captured_actions[0]
        assert "Copy Video Name" in menu_map
        assert "Copy Video Info" in menu_map
        assert "Play Focal Clip (Space)" in menu_map
        assert (
            f"Inspect Human Labels (+{vrec.label_pos_bouts} / -{vrec.label_neg_bouts})" in menu_map
        )
        assert "Show 2D Map Legend" in menu_map

        clipboard.setText("")
        menu_map["Copy Video Name"].trigger()
        assert clipboard.text() == vname

        clipboard.setText("")
        menu_map["Copy Video Info"].trigger()
        assert clipboard.text() == dlg._video_focal_tsv_row(vrec)
        assert "Copied video info:" in dlg.status_summary_label.text()

        spans = dlg._collect_video_panel_spans(vrec)
        if spans:
            all_bouts_lbl = f"Copy All Video Bouts ({len(spans)})"
            assert all_bouts_lbl in menu_map
            clipboard.setText("")
            menu_map[all_bouts_lbl].trigger()
            lines = clipboard.text().splitlines()
            assert lines[0] == "video\tanimal_id\tstart_frame\tend_frame\ttype"
            assert len(lines) == 1 + len(spans)

        # Multi-video lasso copy & batch Seen in Videos context menu
        dlg._video_lasso_selected = {vname2, vname}
        captured_actions.clear()
        dlg._show_video_context_menu(QtCore.QPoint(40, 40), vname, from_scatter=False)
        assert len(captured_actions) == 1
        assert "Copy Info for 2 Selected Videos" in captured_actions[0]
        assert "✓ Mark All 2 Selected Videos as Seen" in captured_actions[0]
        clipboard.setText("")
        captured_actions[0]["Copy Info for 2 Selected Videos"].trigger()
        vid_lines = clipboard.text().splitlines()
        assert vid_lines[0] == "video\tanimal_id\tstart_frame\tend_frame"
        assert len(vid_lines) == 3

        # Empty-space right-click in Videos table omits per-video Copy Video Info
        dlg._video_lasso_selected.clear()
        captured_actions.clear()
        dlg._on_video_table_context_menu(
            QtCore.QPoint(5, dlg.video_table.viewport().height() + 50)
        )
        if captured_actions:
            assert "Copy Video Info" not in captured_actions[0]
            assert "Copy Video Name" not in captured_actions[0]

        # Videos inspection header right-click menu
        dlg._video_scrubbed_frame = 42
        captured_actions.clear()
        dlg._on_inspection_panel_context_menu(QtCore.QPoint(55, 55))
        assert len(captured_actions) == 1
        assert "Copy Video Info" in captured_actions[0]
        assert "Copy Scrubbed Frame (f42)" in captured_actions[0]
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_video_ethogram_width_stable_across_redraws_and_narrow_panel(tmp_path: Path) -> None:
    """Verify Videos-mode ethogram keeps wide horizontal aspect across narrow panels and redraws."""
    from jabs.bale import VideoCommentAnnotation, VideoSummaryRecord, run_bale
    from jabs.bale.video_screener import VideoFocalEvent
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    project, _proj_dir = _build_synthetic_explorer_project(tmp_path / "ethogram_aspect")
    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = None
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        dlg.show()
        QtWidgets.QApplication.processEvents()

        bout_rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        dlg._on_analysis_finished(bout_rep, included_preds=False)

        rec = VideoSummaryRecord(
            video="cage_2495.mp4",
            cage="cage_2495",
            n_animals=4,
            max_track_frames=1800,
            track_spans={
                0: {},
                1: {"pred_pos": [(10, 420)]},
                2: {"pred_pos": [(500, 1020)], "label_pos": [(880, 1080)]},
                3: {"pred_pos": [(1100, 1520)]},
            },
            focal_events={
                "default": VideoFocalEvent(
                    identity=2, start_frame=881, end_frame=1080, reason="default"
                ),
            },
            comment_annotations=(
                VideoCommentAnnotation(
                    start=1210,
                    end=1262,
                    tag="#r7_mount_overlap",
                    hashtags=("r7_mount_overlap",),
                    description="Non-huddle active overlap",
                    identity=3,
                    color="#7C3AED",
                ),
            ),
            pred_bout_count=3,
            pred_pos_frames=1122,
            has_labels=True,
        )

        # Enter Videos mode so ethogram layout mirrors real narrow and standard right-column panel sizes
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._selected_video_name = rec.video

        for dlg_w, dlg_h in ((1160, 820), (960, 820)):
            dlg.resize(dlg_w, dlg_h)
            QtWidgets.QApplication.processEvents()
            for _ in range(4):
                dlg._draw_video_timeline_plot(rec)
                dlg.insp_canvas._render_now()

                ax_pos = dlg.insp_ax.get_position()
                assert ax_pos.width >= 0.65, (
                    f"Ethogram collapsed at dialog {dlg_w}x{dlg_h} "
                    f"(canvas {dlg.insp_canvas.width()}x{dlg.insp_canvas.height()}): {ax_pos}"
                )
                assert ax_pos.x1 >= 0.90
                leg = dlg.insp_ax.get_legend()
                assert leg is not None
                assert not leg.get_in_layout()

                renderer = dlg.insp_canvas._agg.get_renderer()
                leg_box = leg.get_window_extent(renderer).transformed(
                    dlg.insp_fig.transFigure.inverted()
                )
                assert leg_box.x0 >= -0.02
                assert leg_box.x1 <= 1.02
                assert leg_box.y0 >= ax_pos.y1 - 0.01
                assert leg_box.y1 <= 1.02

                QtWidgets.QApplication.processEvents()
                assert dlg.insp_canvas.maximumHeight() <= 320
                assert dlg.insp_canvas.height() <= 325
                assert not dlg.insp_ax.spines["left"].get_visible()
                assert all(lbl.get_fontweight() != "bold" for lbl in dlg.insp_ax.get_yticklabels())

        # Returning to bout inspection clears the Videos-mode legend state cleanly
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._selected_bout_idx = 0
        dlg._draw_inspector_plot()
        dlg.insp_canvas._render_now()

        assert dlg._insp_video_legend_active is False
        assert dlg.insp_canvas._top_pad_px == 0.0
        assert dlg.insp_ax.get_position().width >= 0.60
        assert dlg.insp_canvas.maximumHeight() > 1000
        assert not dlg._video_bottom_spacer.isVisible()
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_inspector_panels_and_buttons_no_clipping_on_narrow_window(tmp_path: Path) -> None:
    """Verify Motion, Groups, Path, Videos ethogram, and action buttons do not clip at 920x740."""
    from jabs.bale import (
        VideoCommentAnnotation,
        VideoSummaryRecord,
        run_bale,
        summarize_project_videos,
    )
    from jabs.bale.video_screener import VideoFocalEvent
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    project, proj_dir = _build_synthetic_explorer_project(tmp_path / "narrow_clip_audit")
    n_frames = 600
    pred_map = {}
    for v_name in project.video_manager.videos:
        r = np.zeros(n_frames, dtype=np.int32)
        p = np.full(n_frames, 0.92, dtype=np.float32)
        r[50:220] = 1
        p[50:80] = 0.54
        pred_map[v_name] = ({0: r}, {0: p}, {0: r.copy()})
        (proj_dir / "jabs" / "predictions" / f"{Path(v_name).stem}.h5").write_bytes(b"stub")
    project.prediction_manager.load_predictions.side_effect = lambda v, _b: pred_map.get(
        v, ({}, {}, {})
    )

    central_mock = MagicMock()
    central_mock.behavior = "Grooming"
    central_mock.loaded_video = None
    central_mock.pose_est = None

    dlg = BaleDialog(project, central_widget=central_mock)
    try:
        dlg.resize(920, 740)
        dlg.show()
        QtWidgets.QApplication.processEvents()

        bout_rep = run_bale(project, "Grooming", include_predictions=True, space="classifier")
        dlg._on_analysis_finished(bout_rep, included_preds=True)
        vid_rep = summarize_project_videos(project, "Grooming", include_all_multiclass=False)
        QtWidgets.QApplication.processEvents()

        # 1. Primary action buttons keep full width (never clip "(Z)" / "(C)")
        assert dlg.primary_pos_btn.width() >= dlg.primary_pos_btn.sizeHint().width() - 2
        assert dlg.secondary_neg_btn.width() >= dlg.secondary_neg_btn.sizeHint().width() - 2

        # 2. Motion (feat) inspector plot keeps >= 0.50 axes width and unclipped xlabel
        dlg.view_feat_btn.click()
        QtWidgets.QApplication.processEvents()
        dlg.insp_canvas._render_now()
        feat_pos = dlg.insp_ax.get_position()
        assert feat_pos.width >= 0.50
        rend = dlg.insp_canvas._agg.get_renderer()
        xl_box = dlg.insp_ax.xaxis.label.get_window_extent(rend).transformed(
            dlg.insp_fig.transFigure.inverted()
        )
        assert xl_box.x0 >= -0.02
        assert xl_box.x1 <= 1.02

        # 3. Path unavailable fallback turns axes off instead of showing empty 0..1 grid
        dlg.view_pose_btn.click()
        QtWidgets.QApplication.processEvents()
        dlg.insp_canvas._render_now()
        assert not dlg.insp_ax.axison

        # 4. Groups heatmap title stays within figure bounds at 920x740
        dlg.mode_subtypes_btn.click()
        QtWidgets.QApplication.processEvents()
        dlg.insp_canvas._render_now()
        rend = dlg.insp_canvas._agg.get_renderer()
        title_box = dlg.insp_ax.title.get_window_extent(rend).transformed(
            dlg.insp_fig.transFigure.inverted()
        )
        assert "Group " in dlg.insp_ax.get_title()
        assert title_box.x0 >= -0.02
        assert title_box.x1 <= 1.02

        # 5. Videos mode: Open @ f881 button never clips, 7-item ethogram & xlabel never clip
        stress_rec = VideoSummaryRecord(
            video="cage_2495.mp4",
            cage="cage_2495",
            n_animals=4,
            max_track_frames=1800,
            track_spans={
                0: {"low_conf_none": [(200, 350)]},
                1: {"pred_pos": [(10, 420)], "low_conf_pos": [(300, 400)]},
                2: {
                    "pred_pos": [(500, 1020)],
                    "label_pos": [(880, 1080)],
                    "label_neg": [(50, 180)],
                },
                3: {"pred_pos": [(1100, 1520)]},
            },
            focal_events={
                "default": VideoFocalEvent(
                    identity=2, start_frame=881, end_frame=1080, reason="default"
                ),
            },
            comment_annotations=(
                VideoCommentAnnotation(
                    start=1210,
                    end=1262,
                    tag="#r7_mount_overlap",
                    hashtags=("r7_mount_overlap",),
                    description="desc",
                    identity=3,
                    color="#7C3AED",
                ),
            ),
            pred_bout_count=4,
            pred_pos_frames=1122,
            has_labels=True,
        )
        vid_rep.records.append(stress_rec)
        dlg.mode_videos_btn.click()
        # that scans the videos in the background, and the report would replace this one
        for _ in range(250):
            QtWidgets.QApplication.processEvents()
            if dlg._video_worker is None:
                break
            time.sleep(0.02)
        assert dlg._video_worker is None
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        dlg._selected_video_name = stress_rec.video
        dlg._video_scrubbed_frame = 640
        dlg._update_video_inspector_card()
        QtWidgets.QApplication.processEvents()

        assert "Open @ f881" in dlg.play_clip_btn.text()
        assert dlg.play_clip_btn.width() >= dlg.play_clip_btn.sizeHint().width() - 2

        dlg._draw_video_timeline_plot(stress_rec)
        dlg.insp_canvas._render_now()
        eth_pos = dlg.insp_ax.get_position()
        assert eth_pos.width >= 0.65
        leg = dlg.insp_ax.get_legend()
        assert leg is not None
        rend = dlg.insp_canvas._agg.get_renderer()
        leg_box = leg.get_window_extent(rend).transformed(dlg.insp_fig.transFigure.inverted())
        xl_box = dlg.insp_ax.xaxis.label.get_window_extent(rend).transformed(
            dlg.insp_fig.transFigure.inverted()
        )
        assert leg_box.x0 >= -0.02
        assert leg_box.x1 <= 1.02
        assert leg_box.y0 >= eth_pos.y1 - 0.01
        assert xl_box.x0 >= -0.02
        assert xl_box.x1 <= 1.02
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_mpl_font_stack_cross_platform_and_zero_glyph_warnings() -> None:
    """Verify cross-platform OS font fallbacks exist without bundled fonts or glyph warnings."""
    import warnings

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from jabs.ui.bale.theme import BALE_MPL_RC

    stack = list(BALE_MPL_RC["font.sans-serif"])  # type: ignore[arg-type]
    assert "Helvetica Neue" in stack
    assert "Segoe UI" in stack
    assert "Liberation Sans" in stack
    assert stack[-1] == "DejaVu Sans"

    for rc_cfg in (
        BALE_MPL_RC,
        {**BALE_MPL_RC, "font.sans-serif": ["UninstalledOSFont", "DejaVu Sans"]},
    ):
        with warnings.catch_warnings(record=True) as caught, matplotlib.rc_context(rc_cfg):
            warnings.simplefilter("always")
            fig = Figure(figsize=(4.0, 2.5), dpi=100)
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            ax.set_title("Predictions Map (Predicted + Labeled)")
            ax.set_xlabel("Frame (0\u20131800 = 60s \u2022 click to scrub)")
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["\u203a Group 1 (n=12)", "Animal 0"])
            canvas.draw()
            bad = [
                str(w.message)
                for w in caught
                if "Glyph" in str(w.message) or "findfont" in str(w.message).lower()
            ]
            assert bad == [], f"Unexpected Matplotlib font/glyph warnings: {bad}"


def test_bale_v3_videos_todo_queue_auto_seen_on_click_label_and_leave_queue(
    tmp_path: Path,
) -> None:
    """Verify Videos tab auto-marks Seen on click/map/label edit and removes Seen rows from To Do."""
    from jabs.bale import summarize_project_videos

    def _click_table_cell(tbl: QtWidgets.QTableWidget, row: int, col: int = 0) -> None:
        it = tbl.item(row, col)
        assert it is not None
        tbl.scrollToItem(it)
        rect = tbl.visualItemRect(it)
        pos = QtCore.QPointF(rect.center())
        press = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonPress,
            pos,
            pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseButtonRelease,
            pos,
            pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QtWidgets.QApplication.sendEvent(tbl.viewport(), press)
        QtWidgets.QApplication.sendEvent(tbl.viewport(), release)

    _ensure_qapp()
    proj, vid_dir = _build_synthetic_explorer_project(tmp_path / "bale_v3_videos_todo")
    vid_rep = summarize_project_videos(proj, "Grooming", include_all_multiclass=False)
    n_total = len(vid_rep.records)
    assert n_total >= 5

    cw = MagicMock()
    cw.behavior = "Grooming"
    cw.loaded_video = None

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1280, 760)
        dlg.show()
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()

        # 1. To Do defaults to ON and matches total unseen count
        assert dlg.video_todo_btn.isChecked() is True
        assert dlg.video_todo_btn.text() == f"To Do ({n_total})"
        assert dlg.video_table.rowCount() == n_total

        # 2. Left-clicking row 0 opens it in JABS, marks Seen, decrements To Do, and pins while active
        v0 = str(dlg.video_table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        v1 = str(dlg.video_table.item(1, 0).data(Qt.ItemDataRole.UserRole))
        _click_table_cell(dlg.video_table, 0, col=0)
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count >= 1
        assert dlg._is_video_seen(v0)
        assert dlg._examined_store.is_video_seen(v0, "Grooming")
        assert dlg.video_table.item(0, 9).text() == "✓"
        assert dlg.video_todo_btn.text() == f"To Do ({n_total - 1})"
        assert dlg.video_table.rowCount() == n_total

        # 3. Left-clicking row 1 opens v1, marks v1 Seen, and prunes previously pinned v0
        _click_table_cell(dlg.video_table, 1, col=0)
        QtWidgets.QApplication.processEvents()
        assert dlg._is_video_seen(v1)
        assert dlg._find_video_table_row(v0) is None
        row_v1 = dlg._find_video_table_row(v1)
        assert row_v1 is not None
        assert dlg._selected_video_name == v1
        assert dlg.video_table.rowCount() == n_total - 1
        assert dlg.video_todo_btn.text() == f"To Do ({n_total - 2})"

        # 4. Keyboard step prunes v1 and moves to v2 WITHOUT auto-marking v2 Seen
        cw.seek_to_bout.reset_mock()
        dlg._step_table_row(1)
        QtWidgets.QApplication.processEvents()
        assert dlg._find_video_table_row(v1) is None
        assert dlg.video_table.rowCount() == n_total - 2
        v2 = str(dlg._selected_video_name)
        assert v2 not in (v0, v1)
        assert not dlg._is_video_seen(v2)
        row_v2 = dlg._find_video_table_row(v2)
        assert row_v2 is not None
        assert dlg.video_table.item(row_v2, 9).text() == "—"

        # 5. Editing labels in JABS auto-marks currently loaded video (v2) Seen and pins until leaving
        cw.loaded_video = vid_dir / v2
        dlg._on_external_jabs_labels_modified()
        for _ in range(80):
            QtWidgets.QApplication.processEvents()
            if dlg._video_worker is None:
                break
            time.sleep(0.02)
        assert dlg._is_video_seen(v2)
        row_v2_after = dlg._find_video_table_row(v2)
        assert row_v2_after is not None
        assert dlg.video_table.item(row_v2_after, 9).text() == "✓"
        assert dlg.video_todo_btn.text() == f"To Do ({n_total - 3})"

        # Step away from v2 -> v2 leaves To Do and next unseen v3 is selected (still unseen)
        dlg._step_table_row(1)
        QtWidgets.QApplication.processEvents()
        assert dlg._find_video_table_row(v2) is None
        v3 = str(dlg._selected_video_name)
        assert not dlg._is_video_seen(v3)
        assert dlg.video_table.rowCount() == n_total - 3

        # 6. Pressing 'V' explicitly removes v3 immediately without seeking/marking next row v4
        cw.seek_to_bout.reset_mock()
        ev_v = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.NoModifier, "v"
        )
        dlg._dispatch_shortcut_key(ev_v)
        QtWidgets.QApplication.processEvents()
        assert dlg._is_video_seen(v3)
        assert dlg._find_video_table_row(v3) is None
        assert cw.seek_to_bout.call_count == 0
        assert dlg.video_table.rowCount() == n_total - 4
        v4 = str(dlg._selected_video_name)
        assert not dlg._is_video_seen(v4)

        # Clicking Col 9 on unseen row v4 removes it immediately and clears/advances cleanly
        row_v4 = dlg._find_video_table_row(v4)
        assert row_v4 is not None
        _click_table_cell(dlg.video_table, row_v4, col=9)
        QtWidgets.QApplication.processEvents()
        assert dlg._is_video_seen(v4)
        assert dlg._find_video_table_row(v4) is None
        assert dlg.video_table.rowCount() == n_total - 5

        # 7. Map dot click auto-marks Seen when auto_mark_viewed_action is ON, and respects opt-out
        unseen_left = [r.video for r in vid_rep.records if not dlg._is_video_seen(r.video)]
        if unseen_left:
            target_v = unseen_left[0]
            s_idx = dlg._video_scatter_names.index(target_v)
            dlg.auto_mark_viewed_action.setChecked(False)
            dlg._on_scatter_point_clicked(s_idx, seek_and_mark=True)
            QtWidgets.QApplication.processEvents()
            assert not dlg._is_video_seen(target_v)

            dlg.auto_mark_viewed_action.setChecked(True)
            dlg._on_scatter_point_clicked(s_idx, seek_and_mark=True)
            QtWidgets.QApplication.processEvents()
            assert dlg._is_video_seen(target_v)

        # 8. Unchecking To Do brings all Seen videos back; checking hides them again
        dlg.video_todo_btn.setChecked(False)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.rowCount() == n_total
        dlg.video_todo_btn.setChecked(True)
        QtWidgets.QApplication.processEvents()
        remaining_unseen = sum(1 for r in vid_rep.records if not dlg._is_video_seen(r.video))
        assert dlg.video_table.rowCount() == remaining_unseen

        # 8b. Clicking dimmed Seen dot on 2D Map clears table selection; V unmarks & restores row
        dlg._on_scatter_point_clicked(dlg._video_scatter_names.index(v0), seek_and_mark=False)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_video_name == v0
        assert len(dlg.video_table.selectedItems()) == 0
        dlg._toggle_video_seen(v0)
        QtWidgets.QApplication.processEvents()
        assert not dlg._is_video_seen(v0)
        assert dlg._find_video_table_row(v0) is not None
        assert dlg._selected_video_name == v0

        # 8c. Scrubbing Mode 4 timeline with non-Path loaded_video never raises TypeError;
        # live JABS label edit marks Seen even when auto_mark_viewed_action is unchecked
        cw.loaded_video = MagicMock()
        dlg.auto_mark_viewed_action.setChecked(False)
        dlg._on_video_timeline_frame_clicked(30.0)
        assert not dlg._is_video_seen(v0)
        cw.loaded_video = vid_dir / v0
        dlg._on_external_jabs_labels_modified()
        for _ in range(80):
            QtWidgets.QApplication.processEvents()
            if dlg._video_worker is None:
                break
            time.sleep(0.02)
        assert dlg._is_video_seen(v0)
        dlg.auto_mark_viewed_action.setChecked(True)

        # 8d. Clicking Col 9 on last unseen row v0 while v1 is opened/pinned drops BOTH cleanly
        dlg._toggle_video_seen(v0)
        dlg._toggle_video_seen(v1)
        for r in vid_rep.records:
            if r.video not in (v0, v1):
                dlg._examined_store.mark_video(r.video, "Grooming")
        dlg._populate_video_table(redraw_scatter_on_change=False)
        assert dlg.video_table.rowCount() == 2
        row_v1_8d = dlg._find_video_table_row(v1)
        assert row_v1_8d is not None
        _click_table_cell(dlg.video_table, row_v1_8d, col=0)
        QtWidgets.QApplication.processEvents()
        row_v0_8d = dlg._find_video_table_row(v0)
        assert row_v0_8d is not None
        _click_table_cell(dlg.video_table, row_v0_8d, col=9)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_table.rowCount() == 0

        # 9. Boxing a dimmed Seen dot on 2D Video Map while To Do is ON relaxes To Do to show it
        rec_v0 = dlg._get_video_record(v0)
        assert rec_v0 is not None
        bx0 = float(rec_v0.active_bouts(dlg._video_source))
        by0 = float(rec_v0.active_pct(dlg._video_source))
        dlg._on_video_scatter_box_selected(bx0 - 0.1, bx0 + 0.1, by0 - 0.1, by0 + 0.1)
        QtWidgets.QApplication.processEvents()
        assert dlg.video_todo_btn.isChecked() is False
        assert "(included Seen videos)" in dlg.status_summary_label.text()
        assert dlg._find_video_table_row(v0) is not None
        dlg._on_clear_video_map_selection()

        # 10. Reloading a 100%-Seen project auto-unchecks To Do instead of showing a blank table
        for r in vid_rep.records:
            dlg._examined_store.mark_video(r.video, "Grooming")
        dlg._pinned_todo_video_names.clear()
        dlg._video_unseen_only = True
        dlg.video_todo_btn.setChecked(True)
        dlg._on_video_summary_finished(vid_rep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        assert dlg.video_todo_btn.isChecked() is False
        assert dlg.video_table.rowCount() == n_total
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_scatter_trackpad_pinch_zoom_in_and_out(tmp_path: Path) -> None:
    """Verify trackpad pinch-to-zoom works on BALE 2D maps and ignores invalid or inspector events."""
    from jabs.bale import run_bale
    from jabs.ui.bale.dialog import BaleDialog

    def _pinch_event(
        pos: QtCore.QPoint,
        value: float,
        gesture_type: QtCore.Qt.NativeGestureType | None = None,
    ) -> QtGui.QNativeGestureEvent:
        g_type = (
            QtCore.Qt.NativeGestureType.ZoomNativeGesture if gesture_type is None else gesture_type
        )
        pt = QtCore.QPointF(pos)
        return QtGui.QNativeGestureEvent(
            g_type,
            QtGui.QPointingDevice.primaryPointingDevice(),
            0,
            pt,
            pt,
            pt,
            value,
            QtCore.QPointF(0.0, 0.0),
            0,
        )

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path / "bale_pinch")
    dlg = BaleDialog(project)
    dlg._init_refresh_timer.stop()
    try:
        rep = run_bale(project, "Grooming", include_predictions=False, space="classifier")
        dlg._on_analysis_finished(rep, included_preds=False)
        dlg.resize(1100, 760)
        dlg.show()
        dlg.map_view_sim_btn.click()
        QtWidgets.QApplication.processEvents()
        dlg.scatter_canvas._render_now()
        dlg.insp_canvas._render_now()

        x0_def, x1_def = dlg.scatter_ax.get_xlim()
        y0_def, y1_def = dlg.scatter_ax.get_ylim()
        span_x_def = abs(float(x1_def) - float(x0_def))
        span_y_def = abs(float(y1_def) - float(y0_def))
        center = dlg.scatter_canvas.rect().center()

        # Begin + Zoom in (+0.25) shrinks axis bounds and sets _scatter_view_limits
        ev_begin = _pinch_event(center, 0.0, QtCore.Qt.NativeGestureType.BeginNativeGesture)
        QtWidgets.QApplication.sendEvent(dlg.scatter_canvas, ev_begin)
        assert ev_begin.isAccepted()

        ev_in = _pinch_event(center, 0.25)
        QtWidgets.QApplication.sendEvent(dlg.scatter_canvas, ev_in)
        assert ev_in.isAccepted()
        assert dlg._scatter_view_limits is not None
        x0_in, x1_in = dlg.scatter_ax.get_xlim()
        y0_in, y1_in = dlg.scatter_ax.get_ylim()
        assert abs(float(x1_in) - float(x0_in)) < span_x_def * 0.90
        assert abs(float(y1_in) - float(y0_in)) < span_y_def * 0.90

        # Invalid / zero / NaN / non-zoom native gestures leave zoomed limits unchanged
        for bad_ev in (
            _pinch_event(center, 0.0),
            _pinch_event(center, float("nan")),
            _pinch_event(center, 0.4, QtCore.Qt.NativeGestureType.RotateNativeGesture),
        ):
            QtWidgets.QApplication.sendEvent(dlg.scatter_canvas, bad_ev)
            assert not bad_ev.isAccepted()
            assert dlg.scatter_ax.get_xlim() == pytest.approx((x0_in, x1_in))

        # Inspector canvas (_interactive_scatter=False) ignores scatter zoom gestures
        ev_insp = _pinch_event(dlg.insp_canvas.rect().center(), 0.4)
        QtWidgets.QApplication.sendEvent(dlg.insp_canvas, ev_insp)
        assert dlg.scatter_ax.get_xlim() == pytest.approx((x0_in, x1_in))

        # Pinching back in (-0.35) zooms out / resets back toward default limits
        ev_out = _pinch_event(center, -0.35)
        QtWidgets.QApplication.sendEvent(dlg.scatter_canvas, ev_out)
        assert ev_out.isAccepted()
        x0_out, x1_out = dlg.scatter_ax.get_xlim()
        assert abs(float(x1_out) - float(x0_out)) > abs(float(x1_in) - float(x0_in))

        ev_end = _pinch_event(center, 0.0, QtCore.Qt.NativeGestureType.EndNativeGesture)
        QtWidgets.QApplication.sendEvent(dlg.scatter_canvas, ev_end)
        assert ev_end.isAccepted()
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_auto_advance_on_external_jabs_edit_and_settings_hover_tooltips(
    tmp_path: Path,
) -> None:
    """Verify external JABS edits honor Auto-Advance and Settings/Focus/More menus show help popovers."""
    import time

    from jabs.project import VideoLabels
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "ext_auto_adv", all_multiclass=False)
    recs = report.feature_matrix.records
    live_labels = VideoLabels("cage1.top.mp4", 220)
    live_labels.get_track_labels("0", "Turn_Left").label_behavior(
        recs[0].start_frame, recs[0].end_frame
    )
    live_labels.get_track_labels("0", "Turn_Right").label_behavior(
        recs[1].start_frame, recs[1].end_frame
    )
    live_labels.get_track_labels("0", "None").label_behavior(
        recs[2].start_frame, recs[2].end_frame
    )
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.labels = live_labels

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)

        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        assert dlg._auto_advance_delay_ms == dlg._AUTO_ADVANCE_DELAY_MS == 400
        dlg._auto_advance_delay_ms = 60
        dlg.auto_advance_action.setChecked(True)
        dlg.auto_seek_action.setChecked(True)
        cw.seek_to_bout.reset_mock()

        # 1. External JABS GUI label edit on bout #3 dwells briefly so the updated ethogram is visible,
        #    then advances to the next bout & seeks JABS player
        live_labels.get_track_labels("0", "Turn_Left").label_behavior(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == 3
        assert cw.seek_to_bout.call_count == 0
        assert dlg._auto_advance_timer.isActive() is True
        assert "advancing to next bout" in dlg.status_summary_label.text()

        deadline = time.monotonic() + 0.6
        while dlg._auto_advance_timer.isActive() and time.monotonic() < deadline:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.005)
        QtWidgets.QApplication.processEvents()

        nxt_idx = dlg._selected_bout_idx
        assert nxt_idx is not None and nxt_idx != 3
        assert cw.seek_to_bout.call_count == 1
        seek_args = cw.seek_to_bout.call_args[0]
        assert seek_args[2] == recs[nxt_idx].start_frame
        assert "advanced to next bout" in dlg.status_summary_label.text()

        # 2. Turning Auto-Advance OFF keeps selection on the externally labeled bout
        dlg.auto_advance_action.setChecked(False)
        cw.seek_to_bout.reset_mock()
        live_labels.get_track_labels("0", "Turn_Left").label_behavior(
            recs[nxt_idx].start_frame, recs[nxt_idx].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        for _ in range(4):
            QtWidgets.QApplication.processEvents()
            time.sleep(0.02)
        assert dlg._selected_bout_idx == nxt_idx
        assert cw.seek_to_bout.call_count == 0
        assert dlg._auto_advance_timer.isActive() is False

        # 3. Manual row selection during the dwell cancels a queued in-BALE auto-advance
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._set_queue_filter("all")
        row_b0 = dlg._find_table_row_for_bout(0)
        row_b2 = dlg._find_table_row_for_bout(2)
        assert row_b0 is not None and row_b2 is not None
        dlg.table.selectRow(row_b0)
        dlg._auto_advance_delay_ms = 120
        dlg.auto_advance_action.setChecked(True)
        cw.seek_to_bout.reset_mock()
        ev_1 = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier, "1"
        )
        dlg.keyPressEvent(ev_1)
        assert dlg._selected_bout_idx == 0
        assert dlg._auto_advance_timer.isActive() is True
        dlg.table.selectRow(row_b2)
        assert dlg._auto_advance_timer.isActive() is False
        assert dlg._selected_bout_idx == 2
        cw.seek_to_bout.reset_mock()
        time.sleep(0.16)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == 2
        assert cw.seek_to_bout.call_count == 0
        dlg.auto_advance_action.setChecked(False)

        # 3. Settings, Focus, and More menus disable native tooltips and show non-overlapping popovers
        assert dlg._options_menu is not None
        assert "To Do / Done" in dlg.sync_plot_to_queue_tab_action.text()
        dlg._populate_quick_select_menu()
        menus_to_check: list[QtWidgets.QMenu] = [
            dlg._options_menu,
            dlg.quick_select_menu,
            dlg.more_actions_menu,
        ]
        seen_menus: set[int] = set()
        while menus_to_check:
            cur_menu = menus_to_check.pop(0)
            if id(cur_menu) in seen_menus:
                continue
            seen_menus.add(id(cur_menu))
            assert cur_menu.toolTipsVisible() is False
            assert bool(cur_menu.property("_bale_help_attached")) is True
            for act in cur_menu.actions():
                if act.isSeparator():
                    continue
                sub = act.menu()
                if sub is not None:
                    menus_to_check.append(sub)
                plain = act.text().replace("&", "").strip()
                tip = act.toolTip().strip()
                assert tip, f"Missing menu tooltip for {plain!r}"
                assert tip != plain, f"Redundant menu tooltip for {plain!r}"

        # Place menus inside screen bounds so offscreen geometry checks reflect real placement
        dlg._options_menu.move(420, 120)
        dlg._options_menu.resize(dlg._options_menu.sizeHint())
        dlg._options_menu.hovered.emit(dlg.auto_advance_action)
        assert dlg._menu_help_show_timer.isActive() is True

        dlg._show_pending_menu_help()
        QtWidgets.QApplication.processEvents()
        pop = dlg._menu_help_popover
        assert pop.isVisible() is True
        assert "Auto-Advance to Next Bout After Edit" in pop.title_label.text()
        assert "JABS window" in pop.body_label.text()
        assert pop.width() <= 284
        assert (
            pop.height()
            >= pop.title_label.heightForWidth(252) + pop.body_label.heightForWidth(252) + 20
        )
        assert pop.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents) is True

        opt_rect = QtCore.QRect(
            dlg._options_menu.mapToGlobal(QtCore.QPoint(0, 0)),
            dlg._options_menu.size(),
        )
        assert not pop.geometry().intersects(opt_rect)

        # Hovering another action while popover is already open updates immediately
        dlg._options_menu.hovered.emit(dlg.auto_seek_action)
        assert "Auto-Seek JABS Player on Selection" in pop.title_label.text()

        # Verify Focus menu contextual help popover as well
        long_act = next(
            act for act in dlg.quick_select_menu.actions() if "Long Bouts (>5.0 s)" in act.text()
        )
        dlg.quick_select_menu.move(360, 180)
        dlg.quick_select_menu.resize(dlg.quick_select_menu.sizeHint())
        dlg.quick_select_menu.hovered.emit(long_act)
        if not pop.isVisible():
            dlg._show_pending_menu_help()
        QtWidgets.QApplication.processEvents()
        assert pop.isVisible() is True
        assert "Long Bouts (>5.0 s)" in pop.title_label.text()
        assert "5.0 seconds" in pop.body_label.text()
        assert pop.width() <= 284
        focus_rect = QtCore.QRect(
            dlg.quick_select_menu.mapToGlobal(QtCore.QPoint(0, 0)),
            dlg.quick_select_menu.size(),
        )
        assert not pop.geometry().intersects(focus_rect)

        dlg.quick_select_menu.aboutToHide.emit()
        assert not pop.isVisible()
        assert not dlg._menu_help_show_timer.isActive()
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_auto_advance_clear_x_same_label_revisit_and_annotation_guard(
    tmp_path: Path,
) -> None:
    """Verify Auto-Advance triggers on `X` clears and same-label revisits, not on comment edits."""
    import time

    from jabs.project import TimelineAnnotations, VideoLabels
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(
        tmp_path / "ext_clear_revisit", all_multiclass=False
    )
    recs = report.feature_matrix.records
    live_labels = VideoLabels("cage1.top.mp4", 220)
    live_labels.get_track_labels("0", "Turn_Left").label_behavior(
        recs[0].start_frame, recs[0].end_frame
    )
    live_labels.get_track_labels("0", "Turn_Right").label_behavior(
        recs[1].start_frame, recs[1].end_frame
    )
    live_labels.get_track_labels("0", "None").label_behavior(
        recs[2].start_frame, recs[2].end_frame
    )
    proj.video_manager.load_video_labels.side_effect = lambda *_a, **_kw: live_labels
    proj.load_pose_est.side_effect = lambda *_a, **_kw: SimpleNamespace(num_frames=220)
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.labels = live_labels
    cw.pose_est = SimpleNamespace(num_frames=220)
    cw.controls = SimpleNamespace(current_identity_index=0)
    cw.last_edited_range = None
    cw.last_edit_seq = 0

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()

    def _wait_dwell() -> None:
        deadline = time.monotonic() + 0.6
        while dlg._auto_advance_timer.isActive() and time.monotonic() < deadline:
            QtWidgets.QApplication.processEvents()
            time.sleep(0.005)
        QtWidgets.QApplication.processEvents()

    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg._auto_advance_delay_ms = 40
        dlg.auto_advance_action.setChecked(True)
        dlg.auto_seek_action.setChecked(True)

        # 1. External JABS [X] clear on a previously promoted predicted bout reverts & advances
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        live_labels.get_track_labels("0", "Turn_Left").label_behavior(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        _wait_dwell()
        nxt_idx = dlg._selected_bout_idx
        assert nxt_idx is not None and nxt_idx != 3

        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        cw.seek_to_bout.reset_mock()
        live_labels.get_track_labels("0", "Turn_Left").clear_labels(
            recs[3].start_frame, recs[3].end_frame
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[3].source == "predicted"
        assert dlg._auto_advance_timer.isActive() is True
        _wait_dwell()
        assert dlg._selected_bout_idx == nxt_idx
        assert cw.seek_to_bout.call_count == 1

        # 2. External JABS [X] on an already-unlabeled predicted bout marks No Label & advances
        dlg._reviewed_bout_ids.discard(recs[3].bout_id)
        row_b3 = dlg._find_table_row_for_bout(3)
        assert row_b3 is not None
        dlg.table.selectRow(row_b3)
        cw.seek_to_bout.reset_mock()
        cw.last_edit_seq += 1
        cw.last_edited_range = (0, "Turn_Left", recs[3].start_frame, recs[3].end_frame)
        dlg._on_external_jabs_labels_modified()
        assert dlg._auto_advance_timer.isActive() is True
        _wait_dwell()
        assert recs[3].bout_id in dlg._unlabeled_bout_ids
        assert dlg._selected_bout_idx == nxt_idx
        assert cw.seek_to_bout.call_count == 1

        # 3. External JABS same-label revisit on a labeled bout confirms (first) & steps (second)
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._set_queue_filter("all", redraw=True)
        table_order = [
            int(dlg.table.item(r, 0).data(Qt.ItemDataRole.UserRole))
            for r in range(dlg.table.rowCount())
        ]
        assert len(table_order) >= 2
        first_bi, second_bi = table_order[0], table_order[1]
        dlg.table.selectRow(0)
        cw.seek_to_bout.reset_mock()
        cw.last_edit_seq += 1
        cw.last_edited_range = (
            int(recs[first_bi].identity),
            str(recs[first_bi].behavior or report.behavior),
            recs[first_bi].start_frame,
            recs[first_bi].end_frame,
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[first_bi].bout_id in dlg._reviewed_bout_ids
        assert dlg._auto_advance_timer.isActive() is True
        _wait_dwell()
        assert dlg._selected_bout_idx == second_bi
        assert cw.seek_to_bout.call_count == 1

        dlg.table.selectRow(0)
        cw.seek_to_bout.reset_mock()
        cw.last_edit_seq += 1
        cw.last_edited_range = (
            int(recs[first_bi].identity),
            str(recs[first_bi].behavior or report.behavior),
            recs[first_bi].start_frame,
            recs[first_bi].end_frame,
        )
        dlg._on_external_jabs_labels_modified()
        assert dlg._auto_advance_timer.isActive() is True
        _wait_dwell()
        assert dlg._selected_bout_idx == second_bi
        assert cw.seek_to_bout.call_count == 1

        # 4. In-BALE [X] clear removes labeled bout and advances after the dwell
        dlg.table.selectRow(0)
        cw.seek_to_bout.reset_mock()
        ev_x = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_X, Qt.KeyboardModifier.NoModifier, "x"
        )
        dlg.keyPressEvent(ev_x)
        assert recs[first_bi].bout_id in dlg._deleted_bout_ids
        assert dlg._auto_advance_timer.isActive() is True
        _wait_dwell()
        assert dlg._selected_bout_idx == second_bi
        assert cw.seek_to_bout.call_count == 1

        # 5. Adding a timeline comment/annotation does not trigger false auto-advance
        cw.seek_to_bout.reset_mock()
        live_labels.add_annotation(
            TimelineAnnotations.Annotation(
                start=recs[second_bi].start_frame,
                end=recs[second_bi].end_frame,
                tag="note",
                color="#6D28D9",
                description="Boundary check",
                identity_index=0,
            )
        )
        dlg._on_external_jabs_labels_modified()
        QtWidgets.QApplication.processEvents()
        assert dlg._auto_advance_timer.isActive() is False
        assert dlg._selected_bout_idx == second_bi
        assert cw.seek_to_bout.call_count == 0
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_audit_parity_height_clamp_shortcuts_and_sync_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify height-clamp reset, restricted map box/lasso, Enter/Esc, legend sync, and rescan state."""
    from jabs.bale import summarize_project_videos
    from jabs.ui.bale.dialog import BaleDialog

    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path / "bale_audit_fixes")
    rep = run_bale(proj, "Grooming", include_predictions=False, space="classifier")
    vrep = summarize_project_videos(proj, "Grooming")

    cw = MagicMock()
    cw.behavior = "Grooming"
    cw.loaded_video = Path(proj_dir / "cage_00.mp4")

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1340, 820)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=False)
        QtWidgets.QApplication.processEvents()

        # 1. Box & Lasso selection with Restrict 2D Map to Active Queue Tab excludes hidden Done bouts
        elig = dlg._mode_eligible_indices()
        assert len(elig) >= 3
        hidden_done_idx = elig[0]
        hidden_rec = rep.feature_matrix.records[hidden_done_idx]
        dlg._reviewed_bout_ids.add(hidden_rec.bout_id)
        dlg.sync_plot_to_queue_tab_action.setChecked(True)
        dlg._set_queue_filter("needs_review", redraw=True)
        dlg._on_scatter_box_selected(-1e6, 1e6, -1e6, 1e6, additive=False)
        assert hidden_done_idx not in dlg._lasso_selected_indices
        poly_all = np.array([[-1e6, -1e6], [1e6, -1e6], [1e6, 1e6], [-1e6, 1e6]])
        dlg._on_scatter_lasso_selected(poly_all, additive=False)
        assert hidden_done_idx not in dlg._lasso_selected_indices
        dlg._on_clear_box_filter()
        dlg.sync_plot_to_queue_tab_action.setChecked(False)
        dlg._reviewed_bout_ids.discard(hidden_rec.bout_id)

        # 2. Enter in bout mode opens bout in JABS even when Auto-Seek is unchecked
        dlg.auto_seek_action.setChecked(False)
        dlg._set_queue_filter("all", redraw=True)
        cw.seek_to_bout.reset_mock()
        ev_enter = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier
        )
        assert dlg._dispatch_shortcut_key(ev_enter) is True
        assert cw.seek_to_bout.call_count == 1
        dlg.auto_seek_action.setChecked(True)

        # 3. Show 2D Map Legend toggle syncs Settings checkmark
        dlg.show_map_legend_action.setChecked(True)
        dlg._on_show_map_legend_toggled(False)
        assert dlg.show_map_legend_action.isChecked() is False
        dlg._on_show_map_legend_toggled(True)
        assert dlg.show_map_legend_action.isChecked() is True

        # 4. Esc in Videos mode preserves bout-mode category filters
        dlg._set_class_filter("pos", redraw=False)
        assert dlg._has_active_category_filter()
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        ev_esc = QtGui.QKeyEvent(
            QtCore.QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier
        )
        dlg._dispatch_shortcut_key(ev_esc)
        assert dlg._has_active_category_filter()
        assert dlg.insp_canvas.maximumHeight() < 1000

        # 5. Same-key Videos rescan clears _video_labels_dirty and preserves lasso + zoom
        v0 = vrep.records[0].video
        dlg._video_lasso_selected = {v0}
        dlg._scatter_view_limits = ((-0.5, 5.0), (-1.0, 20.0))
        dlg._video_labels_dirty = True
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        assert dlg._video_labels_dirty is False
        assert dlg._video_lasso_selected == {v0}
        assert dlg._scatter_view_limits == ((-0.5, 5.0), (-1.0, 20.0))

        # 6. Changing behavior while on Videos then inspecting bouts triggers refresh & preserves video filter
        monkeypatch.setattr(dlg, "refresh_analysis", lambda *a, **k: None)
        dlg._analysis_needed_on_bout_mode = True
        dlg._pending_select_video_after_refresh = None
        dlg._on_video_inspect_bouts_clicked("audit", v0)
        assert dlg._pending_select_video_after_refresh == v0

        # 7. Switching Videos -> Predictions while refresh is pending immediately clears height clamp
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        assert dlg.insp_canvas.maximumHeight() < 1000
        dlg._report_includes_predictions = False
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        assert dlg._insp_video_legend_active is False
        assert dlg.insp_canvas.maximumHeight() >= 100_000

        # 8. Dialog QSS scopes controls under #baleRoot so styles never leak into child dialogs
        from jabs.ui.bale.theme import DIALOG_QSS, DIALOG_WINDOW_QSS

        assert dlg.objectName() == "baleDialog"
        assert dlg._bale_root.objectName() == "baleRoot"
        assert "QDialog {" not in DIALOG_QSS
        assert "\nQComboBox" not in DIALOG_QSS
        assert "QDialog#baleDialog" in DIALOG_WINDOW_QSS

        # 9. Multi-animal Videos ethogram click copies the clicked lane identity, not focal.identity
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        dlg._select_video_by_name(v0, seek_in_jabs=False)
        dlg._insp_video_idents = [0, 1, 2]
        focal_ident = (
            dlg._get_video_record(v0)
            .focal_event_for(
                dlg._video_preset,
                dlg._video_source,
                active_tags=dlg._selected_video_tag_filters,
            )
            .identity
        )
        alt_lane = 2 if focal_ident != 2 else 1
        dlg._on_video_timeline_frame_clicked(321.0, y_val=float(alt_lane))
        dlg._copy_scrubbed_frame_info()
        copied_txt = QtWidgets.QApplication.clipboard().text()
        assert copied_txt == f"{v0}\t{dlg._insp_video_idents[alt_lane]}\t321\t321"
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_batch_labeling_safeguards_all_entrypoints_and_single_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify safeguarded batch labeling across map, table, and More menu with 1-step Undo."""
    from types import SimpleNamespace

    import jabs.ui.bale.dialog as _bale_dialog_mod
    from jabs.project import VideoLabels
    from jabs.ui.bale.dialog import BaleDialog, _BatchLabelConfirmDialog

    captured_menus: list[list[str]] = []
    _OrigQMenu = _bale_dialog_mod.QtWidgets.QMenu

    class _SpyMenu(_OrigQMenu):
        def exec(self, *_args: object, **_kwargs: object) -> None:
            captured_menus.append([act.text() for act in self.actions() if act.text()])
            return None

    monkeypatch.setattr(_bale_dialog_mod.QtWidgets, "QMenu", _SpyMenu)

    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path / "batch_ui")
    # Also attach predictions for two videos so mixed prediction + manual cohorts exist
    rep = run_bale(proj, "Grooming", include_predictions=True, space="classifier")
    from jabs.bale import BoutRecord

    recs = rep.feature_matrix.records
    n_orig = len(recs)
    preds_extra = [
        BoutRecord(
            9001, "predicted", "cage_00.mp4", 0, "Grooming", "Grooming", True, 480, 510, 31
        ),
        BoutRecord(
            9002, "predicted", "cage_00.mp4", 1, "Grooming", "Grooming", True, 480, 510, 31
        ),
        BoutRecord(
            9003, "predicted", "cage_01.mp4", 0, "Grooming", "Grooming", True, 500, 530, 31
        ),
    ]
    for p_rec in preds_extra:
        recs.append(p_rec)
    # Pad report arrays so indexing stays consistent across new predicted bouts
    extra_n = len(preds_extra)
    rep.feature_matrix.X_bout = np.vstack(
        [
            rep.feature_matrix.X_bout,
            np.zeros(
                (extra_n, rep.feature_matrix.X_bout.shape[1]),
                dtype=rep.feature_matrix.X_bout.dtype,
            ),
        ]
    )
    rep.diagnostics.confusion_scores = np.concatenate(
        [rep.diagnostics.confusion_scores, np.array([0.82, 0.78, 0.75])]
    )
    rep.diagnostics.oof_mean_probs = np.concatenate(
        [rep.diagnostics.oof_mean_probs, np.full(extra_n, 0.5)]
    )
    rep.diagnostics.knn_disagreement = np.concatenate(
        [rep.diagnostics.knn_disagreement, np.full(extra_n, 0.5)]
    )
    rep.diagnostics.ood_scores = np.concatenate([rep.diagnostics.ood_scores, np.zeros(extra_n)])
    rep.diagnostics.outlier_scores = np.concatenate(
        [rep.diagnostics.outlier_scores, np.zeros(extra_n)]
    )
    rep.diagnostics.outlier_votes = np.concatenate(
        [rep.diagnostics.outlier_votes, np.zeros(extra_n, dtype=int)]
    )
    rep.diagnostics.lof_scores = np.concatenate([rep.diagnostics.lof_scores, np.zeros(extra_n)])
    rep.diagnostics.isoforest_scores = np.concatenate(
        [rep.diagnostics.isoforest_scores, np.zeros(extra_n)]
    )
    rep.diagnostics.transition_scores = np.concatenate(
        [rep.diagnostics.transition_scores, np.zeros(extra_n)]
    )
    rep.diagnostics.suggested_trim_bounds.extend([None] * extra_n)
    rep.diagnostics.suggested_split_frame.extend([None] * extra_n)
    if rep.diagnostics.oof_top_class:
        rep.diagnostics.oof_top_class.extend(["Grooming"] * extra_n)
    if rep.diagnostics.knn_majority_class:
        rep.diagnostics.knn_majority_class.extend(["Grooming"] * extra_n)
    rep.embedding.coords_pca_2d = np.vstack([rep.embedding.coords_pca_2d, np.zeros((extra_n, 2))])
    rep.embedding.cluster_labels = np.concatenate(
        [rep.embedding.cluster_labels, np.zeros(extra_n, dtype=int)]
    )
    rep.embedding.top_z_diffs_per_bout.extend([[] for _ in range(extra_n)])
    if rep.spatial is not None:
        rep.spatial.coords_xy = np.vstack([rep.spatial.coords_xy, np.full((extra_n, 2), 100.0)])
        rep.spatial.valid_mask = np.concatenate(
            [rep.spatial.valid_mask, np.ones(extra_n, dtype=bool)]
        )

    labels_by_vid = {v: VideoLabels(v, 600) for v in proj.video_manager.videos}
    for r in recs[:n_orig]:
        if r.is_positive:
            labels_by_vid[r.video].get_track_labels(str(r.identity), "Grooming").label_behavior(
                r.start_frame, r.end_frame
            )
        else:
            labels_by_vid[r.video].get_track_labels(
                str(r.identity), "Grooming"
            ).label_not_behavior(r.start_frame, r.end_frame)

    save_calls: list[str] = []
    proj.video_manager.load_video_labels.side_effect = lambda v, _p=None: labels_by_vid[v]
    proj.load_pose_est.side_effect = lambda *_a, **_kw: SimpleNamespace(num_frames=600)
    proj.save_annotations.side_effect = lambda vl, _p=None: save_calls.append(vl.filename)

    cw = SimpleNamespace(
        behavior="Grooming",
        loaded_video=None,
        seek_to_bout=MagicMock(),
        load_custom_search_queue=MagicMock(),
        sync_external_video_labels=MagicMock(),
    )

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        assert (
            dlg.table.selectionMode()
            == QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        dlg._on_analysis_finished(rep, included_preds=True)
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg._set_queue_filter("all", redraw=True)
        QtWidgets.QApplication.processEvents()

        # 1. Mixed safeguard confirmation: protects manual label by default
        mixed_idxs = [
            0,
            n_orig,
            n_orig + 1,
            n_orig + 2,
        ]  # 1 manual + 3 predictions across 2 videos
        dlg._reviewed_bout_ids.add(recs[n_orig].bout_id)  # 1 spot-checked bout
        confirm_mixed = _BatchLabelConfirmDialog(
            dlg,
            action="set_not_behavior",
            target_behavior="Grooming",
            source_label="Map Lasso",
            records=recs,
            candidate_indices=mixed_idxs,
            reviewed_bout_ids=dlg._reviewed_bout_ids,
            unlabeled_bout_ids=dlg._unlabeled_bout_ids,
            deleted_bout_ids=dlg._deleted_bout_ids,
            evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                idxs, action="set_not_behavior", target_behavior="Grooming"
            ),
        )
        confirm_mixed.show()
        assert confirm_mixed.include_manual_checkbox.isVisible() is True
        assert confirm_mixed.include_manual_checkbox.isChecked() is False
        assert confirm_mixed.effective_indices() == [n_orig, n_orig + 1, n_orig + 2]
        assert confirm_mixed.apply_btn.isEnabled() is True
        assert "3 bout(s) across 2 video(s)" in confirm_mixed.summary_label.text()
        assert "Spot-checked so far: 1 of 3" in confirm_mixed.summary_label.text()
        assert "Protected: 1 existing manual label(s)" in confirm_mixed.summary_label.text()
        confirm_mixed.include_manual_checkbox.setChecked(True)
        assert confirm_mixed.effective_indices() == mixed_idxs
        confirm_mixed.close()

        # 2. Spatial/Map lasso + filter narrowing + scatter context menu + once-per-video Undo
        pred_idxs = [n_orig, n_orig + 1, n_orig + 2]
        dlg._apply_custom_selection(pred_idxs, "Map Lasso", preserve_order=True)
        QtWidgets.QApplication.processEvents()

        resolved, res_lbl = dlg._resolve_batch_target_bouts(prefer_visible_fallback=False)
        assert resolved == pred_idxs
        assert res_lbl == "Map Lasso"
        chip_btns = dlg.active_chips_bar.findChildren(QtWidgets.QToolButton)
        assert any("Batch Label (3)" in b.text() for b in chip_btns)

        # Narrowing lasso via search obeys active filter in batch target resolution
        dlg.search_input.setText(recs[n_orig].video)
        QtWidgets.QApplication.processEvents()
        narrowed, narrowed_lbl = dlg._resolve_batch_target_bouts(prefer_visible_fallback=False)
        assert len(narrowed) < len(pred_idxs)
        assert all(recs[i].video == recs[n_orig].video for i in narrowed)
        assert "Filtered" in narrowed_lbl
        dlg.search_input.clear()
        QtWidgets.QApplication.processEvents()

        # Scatter context menu exposes Batch Label submenu for lasso targets
        captured_menus.clear()
        dlg._on_scatter_context_menu(QtCore.QPoint(10, 10), pred_idxs[0])
        assert captured_menus
        assert any("Batch Label 3 Selected Bouts" in t for t in captured_menus[-1])

        dlg._refresh_more_batch_menu()
        assert dlg.batch_label_menu.isEnabled() is True
        assert "3 Bouts" in dlg.batch_label_menu.menuAction().text()

        # Apply to the 3 predictions -> saves once per unique video (2 calls, not 3)
        save_calls.clear()
        cw.sync_external_video_labels.reset_mock()
        dlg._execute_batch_label_action(pred_idxs, "set_not_behavior", target_behavior="Grooming")
        assert save_calls == ["cage_00.mp4", "cage_01.mp4"]
        assert cw.sync_external_video_labels.call_count == 2
        assert all(recs[i].source == "labeled" and not recs[i].is_positive for i in pred_idxs)
        assert recs[0].is_positive is True  # manual label remained protected!
        assert len(dlg._ui_undo_history) == 1

        # Single-step Undo reverts all 3 bouts and writes each video once
        save_calls.clear()
        dlg._on_undo_clicked()
        assert save_calls == ["cage_00.mp4", "cage_01.mp4"]
        assert all(recs[i].source == "predicted" for i in pred_idxs)
        assert len(dlg._ui_undo_history) == 0

        # 3. Labels mode: More visible fallback & multi-row table highlight + context menu
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._on_clear_box_filter()
        dlg._set_queue_filter("all", redraw=True)
        vis_targets, vis_lbl = dlg._resolve_batch_target_bouts(prefer_visible_fallback=True)
        assert len(vis_targets) >= 2
        assert vis_lbl == "Visible Filtered Bouts"
        dlg._refresh_more_batch_menu()
        assert dlg.batch_label_menu.isEnabled() is True
        assert "Visible Filtered Bouts" in dlg.batch_label_menu.menuAction().text()

        sel_model = dlg.table.selectionModel()
        assert sel_model is not None
        row_flags = (
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows
        )
        sel_model.clearSelection()
        sel_model.select(dlg.table.model().index(0, 0), row_flags)
        sel_model.select(dlg.table.model().index(1, 0), row_flags)
        QtWidgets.QApplication.processEvents()
        tbl_targets, tbl_lbl = dlg._resolve_batch_target_bouts(prefer_visible_fallback=False)
        assert len(tbl_targets) == 2
        assert "Highlighted Table Rows" in tbl_lbl

        # Right-clicking inside 2-row highlight preserves multi-selection and shows Batch Label
        row1_pos = dlg.table.visualItemRect(dlg.table.item(1, 0)).center()
        assert dlg.table.rowAt(row1_pos.y()) in {0, 1}
        captured_menus.clear()
        dlg._on_table_context_menu(row1_pos)
        assert len(dlg._selected_table_bout_indices()) == 2
        assert captured_menus
        assert any("Batch Label 2 Selected Bouts" in t for t in captured_menus[-1])

        # 4. Clear-label safeguard: predictions disabled; manual needs opt-in + CV warning
        pred_only_clear = _BatchLabelConfirmDialog(
            dlg,
            action="clear_label",
            target_behavior="Grooming",
            source_label="Predictions",
            records=recs,
            candidate_indices=[n_orig, n_orig + 1],
            reviewed_bout_ids=dlg._reviewed_bout_ids,
            unlabeled_bout_ids=dlg._unlabeled_bout_ids,
            deleted_bout_ids=dlg._deleted_bout_ids,
            evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                idxs, action="clear_label", target_behavior="Grooming"
            ),
        )
        assert pred_only_clear.apply_btn.isEnabled() is False
        assert "None of the selected bouts" in pred_only_clear.summary_label.text()
        pred_only_clear.close()

        manual_idxs = list(range(14))
        manual_clear = _BatchLabelConfirmDialog(
            dlg,
            action="clear_label",
            target_behavior="Grooming",
            source_label="Table Highlight",
            records=recs,
            candidate_indices=manual_idxs,
            reviewed_bout_ids=dlg._reviewed_bout_ids,
            unlabeled_bout_ids=dlg._unlabeled_bout_ids,
            deleted_bout_ids=dlg._deleted_bout_ids,
            evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                idxs, action="clear_label", target_behavior="Grooming"
            ),
        )
        manual_clear.show()
        assert manual_clear.apply_btn.isEnabled() is False
        assert manual_clear.cv_warning_label.isVisible() is True
        manual_clear.include_manual_checkbox.setChecked(True)
        assert manual_clear.apply_btn.isEnabled() is True
        assert manual_clear.effective_indices() == manual_idxs
        assert "overwriting" not in manual_clear.summary_label.text().lower()
        manual_clear.close()

        # Mixed clear_label wording explicitly states predictions remain unchanged
        mixed_clear = _BatchLabelConfirmDialog(
            dlg,
            action="clear_label",
            target_behavior="Grooming",
            source_label="Mixed Selection",
            records=recs,
            candidate_indices=[0, n_orig],
            reviewed_bout_ids=dlg._reviewed_bout_ids,
            unlabeled_bout_ids=dlg._unlabeled_bout_ids,
            deleted_bout_ids=dlg._deleted_bout_ids,
            evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                idxs, action="clear_label", target_behavior="Grooming"
            ),
        )
        mixed_clear.show()
        mixed_clear.include_manual_checkbox.setChecked(True)
        assert "overwriting" not in mixed_clear.summary_label.text().lower()
        assert "prediction(s) will be left unchanged" in mixed_clear.summary_label.text()
        mixed_clear.close()

        # Multi-Class negative batch label wording uses "None (Not-Behavior)"
        rep.is_multiclass = True
        try:
            assert dlg._batch_negative_label("Grooming") == "None (Not-Behavior)"
            mc_neg_dlg = _BatchLabelConfirmDialog(
                dlg,
                action="set_not_behavior",
                target_behavior="Grooming",
                neg_label=dlg._batch_negative_label("Grooming"),
                source_label="Predictions",
                records=recs,
                candidate_indices=[n_orig, n_orig + 1],
                reviewed_bout_ids=dlg._reviewed_bout_ids,
                unlabeled_bout_ids=dlg._unlabeled_bout_ids,
                deleted_bout_ids=dlg._deleted_bout_ids,
                evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                    idxs, action="set_not_behavior", target_behavior="Grooming"
                ),
            )
            assert "None (Not-Behavior)" in mc_neg_dlg.windowTitle()
            mc_neg_dlg.close()
        finally:
            rep.is_multiclass = False

        # Executing clear_label on two manual bouts in cage_00 writes once and undoes cleanly
        orig_sources = (recs[0].source, recs[1].source)
        orig_pos = (recs[0].is_positive, recs[1].is_positive)
        save_calls.clear()
        cw.sync_external_video_labels.reset_mock()
        dlg._execute_batch_label_action([0, 1], "clear_label", target_behavior="Grooming")
        assert len(save_calls) == 1
        assert save_calls == ["cage_00.mp4"]
        assert cw.sync_external_video_labels.call_count == 1
        assert recs[0].bout_id in dlg._deleted_bout_ids
        assert recs[1].bout_id in dlg._deleted_bout_ids
        assert len(dlg._ui_undo_history) == 1

        save_calls.clear()
        dlg._on_undo_clicked()
        assert save_calls == ["cage_00.mp4"]
        assert recs[0].bout_id not in dlg._deleted_bout_ids
        assert recs[1].bout_id not in dlg._deleted_bout_ids
        assert (recs[0].source, recs[1].source) == orig_sources
        assert (recs[0].is_positive, recs[1].is_positive) == orig_pos
        assert len(dlg._ui_undo_history) == 0

        # 5. Same-cardinality row switch (rows 0,1 -> rows 2,3) & sort-collapse chip sync
        sel_model.clearSelection()
        sel_model.select(dlg.table.model().index(2, 0), row_flags)
        sel_model.select(dlg.table.model().index(3, 0), row_flags)
        QtWidgets.QApplication.processEvents()
        row2_bi = int(dlg.table.item(2, 0).data(Qt.ItemDataRole.UserRole))
        row3_bi = int(dlg.table.item(3, 0).data(Qt.ItemDataRole.UserRole))
        # Trigger dynamic Batch Label chip menu via aboutToShow to verify live targets
        chip_tools = [
            b
            for b in dlg.active_chips_bar.findChildren(QtWidgets.QToolButton)
            if "Batch Label" in b.text()
        ]
        assert chip_tools and chip_tools[0].menu() is not None
        chip_tools[0].menu().aboutToShow.emit()
        tbl_targets2, _ = dlg._resolve_batch_target_bouts(prefer_visible_fallback=False)
        assert tbl_targets2 == [row2_bi, row3_bi]

        # Column sort collapses multi-row highlight and clears stale Batch Label chip
        dlg._on_table_header_clicked(0)
        QtWidgets.QApplication.processEvents()
        assert len(dlg._selected_table_bout_indices()) <= 1
        assert not any(
            "Batch Label" in b.text()
            for b in dlg.active_chips_bar.findChildren(QtWidgets.QToolButton)
        )

        # 5b. Drag/multi-row selection cancels pending JABS window raise and stays on BALE
        bring_calls: list[str] = []
        monkeypatch.setattr(
            dlg, "_bring_main_window_to_front", lambda: bring_calls.append("raised")
        )
        sel_model.clearSelection()
        cw.seek_to_bout.reset_mock()
        dlg._table_mouse_press_btn = Qt.MouseButton.LeftButton
        sel_model.select(dlg.table.model().index(0, 0), row_flags)
        assert dlg._pending_bring_main_window_to_front is False
        assert cw.seek_to_bout.call_count == 0
        sel_model.select(dlg.table.model().index(1, 0), row_flags)
        sel_model.select(dlg.table.model().index(2, 0), row_flags)
        assert dlg._pending_bring_main_window_to_front is False
        dlg._flush_bring_main_window_to_front()
        cw.seek_to_bout.reset_mock()
        dlg._on_table_cell_clicked(2, 0)
        assert bring_calls == []
        assert cw.seek_to_bout.call_count == 0
        # Single-row click still seeks and raises JABS cleanly
        dlg._clear_table_multi_selection()
        dlg._suppress_auto_seek = True
        dlg.table.selectRow(0)
        dlg._suppress_auto_seek = False
        dlg._on_table_cell_clicked(0, 0)
        dlg._flush_bring_main_window_to_front()
        assert cw.seek_to_bout.call_count == 1
        assert len(bring_calls) == 1

        # 6. End-to-end _prompt_and_apply_batch_label + auto-advance cancel + Done->To Do Undo
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        dlg._set_queue_filter("all", redraw=True)
        dlg._reviewed_bout_ids.discard(recs[n_orig].bout_id)
        dlg._auto_advance_timer.start(1000)

        monkeypatch.setattr(
            _BatchLabelConfirmDialog,
            "exec",
            lambda _s: QtWidgets.QDialog.DialogCode.Accepted,
        )
        save_calls.clear()
        dlg._prompt_and_apply_batch_label(
            [0, n_orig, n_orig + 1],
            "set_not_behavior",
            source_label="Focus",
        )
        assert dlg._auto_advance_timer.isActive() is False
        assert recs[0].is_positive is True  # manual bout skipped by default
        assert recs[n_orig].source == "labeled" and recs[n_orig].is_positive is False
        assert recs[n_orig + 1].source == "labeled" and recs[n_orig + 1].is_positive is False
        # Viewing Done tab and pressing Undo switches back to To Do so unreviewed bouts remain visible
        dlg._set_queue_filter("reviewed", redraw=True)
        dlg._on_undo_clicked()
        assert dlg._queue_filter == "needs_review"
        assert recs[n_orig].source == "predicted"

        # 7. Videos mode disables batch targets and hides batch chips
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        assert dlg._resolve_batch_target_bouts(prefer_visible_fallback=True) == ([], "")
        dlg._refresh_more_batch_menu()
        assert dlg.batch_label_menu.isEnabled() is False
        assert dlg.active_chips_bar.isVisible() is False
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_theme_tokens_severity_styles_and_widget_factories(tmp_path: Path) -> None:
    """Verify theme parity, semantic severity lookup, and PR 2 widget helpers."""
    _ensure_qapp()
    assert THEME_MPL_RC is PLOT_STYLE_MPL_RC
    for sev_key, style in ISSUE_SEVERITY_STYLES.items():
        qss = diagnosis_banner_qss(sev_key)
        assert style.accent_hex in qss
        assert style.bg_hex in qss

    badge_warn = cv_badge_qss("warn")
    assert ISSUE_SEVERITY_STYLES["warn"].text_hex in badge_warn
    assert ISSUE_SEVERITY_STYLES["ok"].bg_hex in cv_badge_qss("ok")

    pill = make_sub_pill("Demo", tooltip="Tip", checked=True)
    assert pill.objectName() == "subPill"
    assert pill.isCheckable() is True
    assert pill.isChecked() is True

    icon = make_monochrome_svg_icon("zoom_in", size=14)
    assert not icon.isNull()

    proj, _ = _build_synthetic_explorer_project(tmp_path / "theme_proj")
    rep = run_bale(proj, "Grooming", include_predictions=False, compute_mds=False)
    dlg = BaleDialog(proj, central_widget=MagicMock())
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(rep, included_preds=False)
        QtWidgets.QApplication.processEvents()
        assert dlg.objectName() == "baleDialog"
        assert dlg._bale_root.objectName() == "baleRoot"
        _badge, _fix, _diag, severity = dlg._describe_bout_issue(0)
        assert severity in ISSUE_SEVERITY_STYLES
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_batch_partial_save_failure_syncs_undo_and_shows_dialog(tmp_path: Path) -> None:
    """Partial batch disk failure syncs UI/backend undo stacks and alerts the user."""
    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path / "partial_batch")
    rep = run_bale(proj, "Grooming", include_predictions=False, space="classifier")
    recs = rep.feature_matrix.records

    # Find 1 baseline bout in cage_02 plus 1 bout each in cage_00 and cage_01
    b_base = next(i for i, r in enumerate(recs) if r.video == "cage_02.mp4")
    b_v1 = next(i for i, r in enumerate(recs) if r.video == "cage_00.mp4")
    b_v2 = next(i for i, r in enumerate(recs) if r.video == "cage_01.mp4")
    orig_v1_pos = recs[b_v1].is_positive
    orig_v2_pos = recs[b_v2].is_positive
    target_v1_action = "set_not_behavior" if orig_v1_pos else "set_behavior"
    target_v2_pos = target_v1_action != "set_behavior"

    # Align recs[b_v2] to match the opposite polarity so batch flips BOTH videos when succeeding
    labels_by_vid = {v: VideoLabels(v, 600) for v in proj.video_manager.videos}
    for r in recs:
        tl = labels_by_vid[r.video].get_track_labels(str(r.identity), "Grooming")
        if r.is_positive:
            tl.label_behavior(r.start_frame, r.end_frame)
        else:
            tl.label_not_behavior(r.start_frame, r.end_frame)

    proj.video_manager.load_video_labels.side_effect = lambda v, _p=None: labels_by_vid[v]
    proj.load_pose_est.side_effect = lambda *_a, **_kw: SimpleNamespace(num_frames=600)
    saved_vids: list[str] = []
    fail_on: set[str] = set()

    def _save_side_effect(vl: VideoLabels, _pose: object = None) -> None:
        vname = Path(str(vl.filename)).name
        if vname in fail_on:
            raise OSError(f"simulated disk error saving {vname}")
        saved_vids.append(vname)

    proj.save_annotations.side_effect = _save_side_effect
    cw = SimpleNamespace(
        behavior="Grooming",
        loaded_video=None,
        seek_to_bout=MagicMock(),
        load_custom_search_queue=MagicMock(),
        sync_external_video_labels=MagicMock(),
    )

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(rep, included_preds=False)
        dlg._set_queue_filter("all", redraw=True)

        # 1. Seed one prior single-bout edit in Undo history (must stay untouched by failed batch Undo)
        row_base = dlg._find_table_row_for_bout(b_base)
        assert row_base is not None
        dlg.table.selectRow(row_base)
        dlg._execute_guarded_edit("flip", target_is_positive=(not recs[b_base].is_positive))
        assert len(dlg._ui_undo_history) == 1
        base_pos_after_edit = recs[b_base].is_positive

        # 2. Failure on FIRST video -> error dialog shown, undo history & records unchanged
        fail_on = {recs[b_v1].video}
        with (
            patch("jabs.ui.bale.dialog.MessageDialog.error") as mock_err,
            patch("jabs.ui.bale.dialog.MessageDialog.warning") as mock_warn,
        ):
            dlg._execute_batch_label_action(
                [b_v1, b_v2], target_v1_action, target_behavior="Grooming"
            )
        assert mock_err.call_count == 1
        assert mock_warn.call_count == 0
        assert len(dlg._ui_undo_history) == 1
        assert recs[b_v1].is_positive is orig_v1_pos

        # 3. Partial failure on SECOND video -> warning dialog, partial UI undo synced 1:1 with backend
        fail_on = {recs[b_v2].video}
        saved_vids.clear()
        with (
            patch("jabs.ui.bale.dialog.MessageDialog.error") as mock_err2,
            patch("jabs.ui.bale.dialog.MessageDialog.warning") as mock_warn2,
        ):
            dlg._execute_batch_label_action(
                [b_v1, b_v2], target_v1_action, target_behavior="Grooming"
            )
        assert mock_err2.call_count == 0
        assert mock_warn2.call_count == 1
        assert saved_vids == [recs[b_v1].video]
        assert len(dlg._ui_undo_history) == 2
        assert recs[b_v1].is_positive is (target_v1_action == "set_behavior")
        assert recs[b_v2].is_positive is orig_v2_pos

        # Pressing Undo reverts ONLY the partial batch (v1), keeping earlier b_base edit intact!
        fail_on.clear()
        dlg._on_undo_clicked()
        assert len(dlg._ui_undo_history) == 1
        assert recs[b_v1].is_positive is orig_v1_pos
        assert recs[b_base].is_positive is base_pos_after_edit
        assert target_v2_pos != (target_v1_action == "set_behavior") or orig_v2_pos is not None
    finally:
        dlg.close()


def test_bale_external_edit_requires_frame_overlap_and_known_identity(tmp_path: Path) -> None:
    """External edits only confirm/advance on matching behavior, identity, frames, and new seq."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "ext_overlap", all_multiclass=False)
    recs = report.feature_matrix.records
    live_labels = VideoLabels("cage1.top.mp4", 220)
    live_labels.get_track_labels("0", "Turn_Left").label_behavior(
        recs[0].start_frame, recs[0].end_frame
    )
    live_labels.get_track_labels("0", "Turn_Right").label_behavior(
        recs[1].start_frame, recs[1].end_frame
    )
    live_labels.get_track_labels("0", "None").label_behavior(
        recs[2].start_frame, recs[2].end_frame
    )
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.labels = live_labels
    cw.controls = SimpleNamespace(current_identity_index=0)
    cw.last_edited_range = None
    cw.last_edit_seq = 0

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg._auto_advance_delay_ms = 40
        dlg.auto_advance_action.setChecked(True)
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        dlg._set_queue_filter("all", redraw=True)
        row_b0 = dlg._find_table_row_for_bout(0)
        assert row_b0 is not None
        dlg.table.selectRow(row_b0)
        dlg._reviewed_bout_ids.discard(recs[0].bout_id)

        # 1. Unknown identity / no recorded edit range -> must NOT mark bout confirmed or advance
        cw.last_edited_range = None
        dlg._on_external_jabs_labels_modified()
        assert recs[0].bout_id not in dlg._reviewed_bout_ids
        assert dlg._auto_advance_timer.isActive() is False

        # 2. Same animal and behavior, non-overlapping frames -> must NOT mark bout confirmed or advance
        cw.last_edit_seq += 1
        cw.last_edited_range = (
            int(recs[0].identity),
            str(report.behavior),
            recs[0].end_frame + 20,
            recs[0].end_frame + 30,
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[0].bout_id not in dlg._reviewed_bout_ids
        assert dlg._auto_advance_timer.isActive() is False

        # 3. Same animal & overlapping frames, DIFFERENT behavior -> must NOT mark confirmed/cleared
        cw.last_edit_seq += 1
        cw.last_edited_range = (
            int(recs[0].identity),
            "Rearing",
            recs[0].start_frame,
            recs[0].start_frame + 5,
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[0].bout_id not in dlg._reviewed_bout_ids
        assert recs[0].bout_id not in dlg._unlabeled_bout_ids
        assert dlg._auto_advance_timer.isActive() is False

        # 4. Matching animal, behavior, AND overlapping frame span -> marks confirmed & arms advance
        cw.last_edit_seq += 1
        cw.last_edited_range = (
            int(recs[0].identity),
            str(report.behavior),
            recs[0].start_frame,
            recs[0].start_frame + 5,
        )
        dlg._on_external_jabs_labels_modified()
        assert recs[0].bout_id in dlg._reviewed_bout_ids
        assert dlg._auto_advance_timer.isActive() is True

        # 5. Stale consumed edit (last_edit_seq unchanged) -> must NOT re-trigger later sync
        dlg._cancel_pending_auto_advance()
        dlg._reviewed_bout_ids.discard(recs[0].bout_id)
        dlg._on_external_jabs_labels_modified()
        assert recs[0].bout_id not in dlg._reviewed_bout_ids
        assert dlg._auto_advance_timer.isActive() is False

        # 6. Multi-class All-MC report: in-project DIFFERENT behavior ("Turn_Right" over "Turn_Left")
        mc_proj, mc_rep, mc_cw = _build_mc_ui_test_harness(
            tmp_path / "ext_overlap_mc", all_multiclass=True
        )
        mc_recs = mc_rep.feature_matrix.records
        mc_live = VideoLabels("cage1.top.mp4", 220)
        mc_live.get_track_labels("0", "Turn_Left").label_behavior(
            mc_recs[0].start_frame, mc_recs[0].end_frame
        )
        mc_cw.loaded_video = mc_proj.dir / "cage1.top.mp4"
        mc_cw.labels = mc_live
        mc_cw.controls = SimpleNamespace(current_identity_index=0)
        mc_cw.last_edited_range = None
        mc_cw.last_edit_seq = 0
        mc_dlg = BaleDialog(mc_proj, central_widget=mc_cw)
        mc_dlg._init_refresh_timer.stop()
        try:
            mc_dlg._on_analysis_finished(mc_rep, included_preds=True)
            mc_dlg._auto_advance_delay_ms = 40
            mc_dlg.auto_advance_action.setChecked(True)
            mc_dlg.mode_audit_btn.setChecked(True)
            mc_dlg._on_mode_pill_clicked(0)
            mc_dlg._set_queue_filter("all", redraw=True)
            tl_idx = next(i for i, r in enumerate(mc_recs) if r.behavior == "Turn_Left")
            row_tl = mc_dlg._find_table_row_for_bout(tl_idx)
            assert row_tl is not None
            mc_dlg.table.selectRow(row_tl)
            mc_dlg._reviewed_bout_ids.discard(mc_recs[tl_idx].bout_id)

            mc_cw.last_edit_seq += 1
            mc_cw.last_edited_range = (
                int(mc_recs[tl_idx].identity),
                "Turn_Right",
                mc_recs[tl_idx].start_frame,
                mc_recs[tl_idx].end_frame,
            )
            mc_dlg._on_external_jabs_labels_modified()
            assert mc_recs[tl_idx].bout_id not in mc_dlg._reviewed_bout_ids
            assert mc_dlg._auto_advance_timer.isActive() is False
        finally:
            mc_dlg.close()
    finally:
        dlg.close()


def test_bale_focus_menu_does_not_leak_submenus_or_help_entries(tmp_path: Path) -> None:
    """Rebuilding Focus menu detaches and deletes old submenus without growing controller list."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "focus_leak")
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg._populate_quick_select_menu()
        baseline_count = len(dlg._menu_help._attached_menus)
        for _ in range(5):
            dlg._populate_quick_select_menu()
            QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            QtWidgets.QApplication.processEvents()
        assert len(dlg._menu_help._attached_menus) == baseline_count

        # Verify explicit detach removes a menu and clears attachment property
        extra_menu = QtWidgets.QMenu(dlg)
        dlg._menu_help.attach(extra_menu)
        assert extra_menu in dlg._menu_help._attached_menus
        dlg._menu_help.detach(extra_menu)
        assert extra_menu not in dlg._menu_help._attached_menus
        assert extra_menu.property("_bale_help_attached") is False
    finally:
        dlg.close()


def test_bale_durations_use_actual_video_fps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Batch confirm dialog and BALE bout card convert frames using actual video fps."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "fps_60")
    vid_file = tmp_path / "fps_60" / "cage1.top.mp4"
    vid_file.parent.mkdir(parents=True, exist_ok=True)
    vid_file.write_bytes(b"stub")
    proj.video_manager.video_path = lambda _v: vid_file
    monkeypatch.setattr("jabs.bale.bout_ops.get_fps_and_nframes", lambda _p: (60, 600))
    proj.load_pose_est.reset_mock()
    recs = report.feature_matrix.records
    recs[0].duration_frames = 30  # 0.5s at 60 fps (vs 1.0s if hardcoded / 30.0)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        row_b0 = dlg._find_table_row_for_bout(0)
        assert row_b0 is not None
        dlg.table.selectRow(row_b0)
        assert "0.5s / 30f" in dlg.card_meta_lbl.text()
        assert proj.load_pose_est.call_count == 0

        confirm_60 = BatchLabelConfirmDialog(
            dlg,
            action="set_behavior",
            target_behavior="Turn_Left",
            source_label="Table Selection",
            records=[
                BoutRecord(
                    99, "predicted", "cage1.top.mp4", 0, "Turn_Left", "Turn_Left", True, 0, 59, 60
                )
            ],
            candidate_indices=[0],
            reviewed_bout_ids=set(),
            unlabeled_bout_ids=set(),
            deleted_bout_ids=set(),
            evaluate_impact_fn=lambda idxs: dlg._evaluate_batch_cv_impact(
                idxs, action="set_behavior", target_behavior="Turn_Left"
            ),
            fps_for_video=dlg._video_fps,
        )
        try:
            assert "1.0 s total" in confirm_60.summary_label.text()
        finally:
            confirm_60.close()
    finally:
        dlg.close()


@pytest.mark.parametrize(
    ("with_bouts", "message_shown"),
    [(True, True), (False, False)],
    ids=["bouts-but-none-mapped", "no-bouts"],
)
def test_cage_map_fallback_message_needs_bouts(
    tmp_path: Path, with_bouts: bool, message_shown: bool
) -> None:
    """An empty Cage Map falls back to Similarity; only with bouts does it replace the status."""
    from dataclasses import replace

    from jabs.bale.models import BoutSpatialResult

    _ensure_qapp()
    project, _ = _build_synthetic_explorer_project(tmp_path)
    rep = run_bale(project, "Grooming", include_predictions=False, compute_mds=False)
    dlg = BaleDialog(project, central_widget=MagicMock())
    try:
        dlg._init_refresh_timer.stop()
        dlg._on_analysis_finished(rep, included_preds=False)
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.processEvents()
        assert dlg._report is not None
        if not with_bouts:
            dlg._report.feature_matrix = replace(dlg._report.feature_matrix, records=[])
        n = len(dlg._report.feature_matrix.records)
        dlg._report.spatial = None
        dlg._proj_method = "spatial"
        dlg.status_summary_label.setText("previous status")
        unmapped = BoutSpatialResult(
            coords_xy=np.full((n, 2), np.nan, dtype=np.float32),
            nose_xy=np.full((n, 2), np.nan, dtype=np.float32),
            valid_mask=np.zeros(n, dtype=bool),
        )

        dlg._on_spatial_finished(dlg._spatial_request_id, unmapped)

        assert dlg._proj_method != "spatial"
        status = dlg.status_summary_label.text()
        if message_shown:
            assert status == "Arena coordinates unavailable - showing Similarity map"
        else:
            assert status == "previous status"
    finally:
        dlg.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bale_undo_clicked_keeps_ui_and_disk_stacks_in_sync_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failed or partially-saved BALE Undo keeps _ui_undo_history synchronized with _undo_stack."""
    from dataclasses import replace as dc_replace

    from jabs.bale.relabel_guard import (
        BaleUndoStack,
        BatchEditSnapshot,
        BoutEditSnapshot,
    )
    from jabs.ui.dialogs.message_dialog import MessageDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "undo_sync")
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        assert dlg._report is not None
        recs = dlg._report.feature_matrix.records
        recs[0].video = "v0.mp4"
        recs[1].video = "v1.mp4"
        rec0_orig = dc_replace(recs[0])
        rec1_orig = dc_replace(recs[1])

        snap0 = BoutEditSnapshot(
            description="flip v0",
            video="v0.mp4",
            identity=0,
            blocks_by_behavior_before={},
            blocks_by_behavior_after={},
            touched_spans=[(10, 20)],
            span_slices_before={},
            span_slices_after={},
        )
        snap1 = dc_replace(snap0, description="flip v1", video="v1.mp4")

        def _make_item(b_idx: int, rec_b: BoutRecord) -> dict[str, object]:
            return {
                "b_idx": b_idx,
                "rec_before": dc_replace(rec_b),
                "was_reviewed": False,
                "was_examined_only": False,
                "was_pinned": False,
                "was_deleted": False,
                "was_unlabeled": False,
                "prev_note": None,
                "prev_examined_entry": None,
                "prev_trim": None,
                "prev_split": None,
            }

        stack = BaleUndoStack()
        stack.push(
            BatchEditSnapshot(
                description="batch",
                snapshots=[snap0, snap1],
                videos_written=["v0.mp4", "v1.mp4"],
            )
        )
        dlg._undo_stack = stack
        dlg._ui_undo_history.append(
            {
                "disk_mutated": True,
                "is_batch": True,
                "selected_before": 0,
                "touched_videos": ["v0.mp4", "v1.mp4"],
                "items": [_make_item(0, rec0_orig), _make_item(1, rec1_orig)],
            }
        )
        recs[0].class_name = "Turn_Right"
        recs[1].class_name = "Turn_Right"

        def _partial_restore_batch(
            _proj: object,
            snapshots: object,
            *,
            use_before: bool = True,
            verify_expected: bool = False,
            on_video_labels_saved: object = None,
        ) -> None:
            _ = (use_before, verify_expected)
            for snap_item in snapshots:  # type: ignore[attr-defined]
                if snap_item.video == "v1.mp4":
                    raise RuntimeError("disk write error")
                if callable(on_video_labels_saved):
                    on_video_labels_saved(snap_item.video, SimpleNamespace())

        err_msgs: list[str] = []
        monkeypatch.setattr(
            "jabs.bale.relabel_guard._restore_batch_snapshot_state", _partial_restore_batch
        )
        monkeypatch.setattr(
            MessageDialog,
            "error",
            staticmethod(lambda _parent, title="", message="": err_msgs.append(str(message))),
        )

        dlg._on_undo_clicked()
        assert len(err_msgs) == 1
        assert len(dlg._undo_stack._undo_stack) == 1
        assert len(dlg._ui_undo_history) == 1
        remaining_items = dlg._ui_undo_history[-1]["items"]
        assert len(remaining_items) == 1
        assert remaining_items[0]["rec_before"].video == "v1.mp4"
        assert dlg._report.feature_matrix.records[0].class_name == rec0_orig.class_name
        assert dlg._report.feature_matrix.records[1].class_name == "Turn_Right"
    finally:
        dlg.close()


def test_bale_undo_blocked_on_external_conflict_clears_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """UndoConflictError in BALE clears stale history, disables Undo, and warns the user."""
    from jabs.bale.relabel_guard import UndoConflictError
    from jabs.ui.dialogs.message_dialog import MessageDialog

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "undo_conflict")
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        dlg._ui_undo_history.append({"b_idx": 0, "disk_mutated": True})
        dlg._update_undo_button()
        assert dlg.undo_btn.isEnabled() is True

        def _raise_conflict(*_a: object, **_kw: object) -> None:
            raise UndoConflictError("Labels changed in another window.")

        warn_titles: list[str] = []
        monkeypatch.setattr(dlg._undo_stack, "undo", _raise_conflict)
        monkeypatch.setattr(
            MessageDialog,
            "warning",
            staticmethod(lambda _parent, title="", message="": warn_titles.append(str(title))),
        )

        dlg._on_undo_clicked()
        assert warn_titles == ["Undo Blocked"]
        assert dlg._ui_undo_history == []
        assert dlg.undo_btn.isEnabled() is False
    finally:
        dlg.close()


def test_closest_bouts_pinned_preview_and_recenter_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify pinned preview default, double-click, context menu, and opt-in recenter toggle."""
    import jabs.ui.bale.dialog as _bale_dialog_mod
    from jabs.bale import summarize_project_videos

    _ensure_qapp()
    proj, proj_dir = _build_synthetic_explorer_project(tmp_path)
    (proj_dir / "jabs" / "predictions" / "cage_00.h5").write_bytes(b"stub")
    preds_raw = np.zeros(600, dtype=np.int32)
    preds_post = np.zeros(600, dtype=np.int32)
    probs = np.full(600, 0.05, dtype=np.float32)
    preds_raw[490:536] = 1
    preds_post[490:536] = 1
    probs[490:536] = 0.62
    proj.prediction_manager.load_predictions.side_effect = lambda vid, _beh: (
        ({0: preds_raw}, {0: probs}, {0: preds_post}) if vid == "cage_00.mp4" else ({}, {}, {})
    )

    rep = run_bale(proj, "Grooming", include_predictions=True, space="classifier")
    vrep = summarize_project_videos(proj, "Grooming")

    win_events: list[str] = []

    class _SpyMainWindow(QtWidgets.QWidget):
        def raise_(self) -> None:
            win_events.append("raise_")

        def activateWindow(self) -> None:
            win_events.append("activateWindow")

    spy_main_win = _SpyMainWindow()
    cw = MagicMock()
    cw.behavior = "Grooming"
    cw.loaded_video = Path(proj_dir / "cage_00.mp4")
    cw.window.return_value = spy_main_win

    captured_actions: list[dict[str, QtGui.QAction]] = []
    _OrigQMenu = _bale_dialog_mod.QtWidgets.QMenu

    class _SpyMenu(_OrigQMenu):
        def exec(self, *_args: object, **_kwargs: object) -> None:
            captured_actions.append({a.text(): a for a in self.actions() if a.text()})

    monkeypatch.setattr(_bale_dialog_mod.QtWidgets, "QMenu", _SpyMenu)

    def _current_neighbor_indices(dialog: BaleDialog) -> list[int]:
        out: list[int] = []
        for r in range(dialog.closest_bouts_table.rowCount()):
            idx = dialog.closest_bouts_panel.bout_idx_at_row(r)
            assert idx is not None
            out.append(idx)
        return out

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1360, 840)
        dlg.show()
        dlg._on_analysis_finished(rep, included_preds=True)
        QtWidgets.QApplication.processEvents()
        records = dlg._report.feature_matrix.records

        # Toggle defaults off and is enabled on bout tabs, disabled on Videos
        assert dlg.recenter_closest_bouts_action.isChecked() is False
        dlg._sync_options_menu_state()
        assert dlg.recenter_closest_bouts_action.isEnabled() is True

        # 1. Default single-click across rows 0, 1, 2 in Labels and Groups keeps list pinned
        for mode_btn, mode_id in ((dlg.mode_audit_btn, 0), (dlg.mode_subtypes_btn, 2)):
            mode_btn.setChecked(True)
            dlg._on_mode_pill_clicked(mode_id)
            QtWidgets.QApplication.processEvents()
            anchor = dlg._selected_bout_idx
            assert anchor is not None
            initial_nbrs = _current_neighbor_indices(dlg)
            assert len(initial_nbrs) >= 3
            it0 = dlg.closest_bouts_table.item(0, 0)
            assert it0 is not None
            assert "click to preview in JABS" in it0.toolTip()
            for r in (0, 1, 2):
                nbr_idx = initial_nbrs[r]
                dlg._reviewed_bout_ids.discard(records[nbr_idx].bout_id)
                cw.seek_to_bout.reset_mock()
                dlg._on_closest_bout_clicked(r, 1)
                QtWidgets.QApplication.processEvents()
                assert dlg._selected_bout_idx == anchor
                assert _current_neighbor_indices(dlg) == initial_nbrs
                assert cw.seek_to_bout.call_count == 1
                assert records[nbr_idx].bout_id not in dlg._reviewed_bout_ids

        # 1b. Single-click defers raising JABS until doubleClickInterval so click 2 reaches BALE
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        QtWidgets.QApplication.processEvents()
        win_events.clear()
        dlg._pending_bring_main_window_to_front = False
        cw.seek_to_bout.reset_mock()
        it_prev = dlg.closest_bouts_table.item(0, 0)
        assert it_prev is not None
        prev_pos = QtCore.QPointF(dlg.closest_bouts_table.visualItemRect(it_prev).center())
        for ev_type, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    ev_type,
                    prev_pos,
                    prev_pos,
                    Qt.MouseButton.LeftButton,
                    buttons,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 1
        assert dlg._closest_preview_raise_timer.isActive() is True
        assert win_events == []

        # Firing the deferred preview timer raises JABS after the double-click window passes
        dlg._on_closest_preview_raise_timeout()
        QtWidgets.QApplication.processEvents()
        assert "raise_" in win_events
        assert "activateWindow" in win_events

        # Double-clicking while the preview raise timer is active cancels it, recenters, and raises
        win_events.clear()
        dlg._pending_bring_main_window_to_front = False
        cw.seek_to_bout.reset_mock()
        it_dbl = dlg.closest_bouts_table.item(0, 0)
        assert it_dbl is not None
        dbl_target_idx = dlg.closest_bouts_panel.bout_idx_at_row(0)
        assert dbl_target_idx is not None
        dbl_pos = QtCore.QPointF(dlg.closest_bouts_table.visualItemRect(it_dbl).center())
        for ev_type, buttons in (
            (QtCore.QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    ev_type,
                    dbl_pos,
                    dbl_pos,
                    Qt.MouseButton.LeftButton,
                    buttons,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QtWidgets.QApplication.processEvents()
        assert dlg._closest_preview_raise_timer.isActive() is True
        assert win_events == []
        for ev_type, buttons in (
            (QtCore.QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QtWidgets.QApplication.sendEvent(
                dlg.closest_bouts_table.viewport(),
                QtGui.QMouseEvent(
                    ev_type,
                    dbl_pos,
                    dbl_pos,
                    Qt.MouseButton.LeftButton,
                    buttons,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        QtWidgets.QApplication.processEvents()
        assert dlg._closest_preview_raise_timer.isActive() is False
        assert dlg._selected_bout_idx == dbl_target_idx
        assert "raise_" in win_events
        assert "activateWindow" in win_events

        # 2. Context menu exposes "Select and Recenter on Bout #<id>" only in Closest Bouts
        dlg.mode_audit_btn.setChecked(True)
        dlg._on_mode_pill_clicked(0)
        QtWidgets.QApplication.processEvents()
        anchor_before = dlg._selected_bout_idx
        nbrs_before = _current_neighbor_indices(dlg)
        target_idx = nbrs_before[0]
        target_id = records[target_idx].bout_id
        expected_recenter_lbl = f"Select and Recenter on Bout #{target_id}"

        captured_actions.clear()
        cb_pos = dlg.closest_bouts_table.visualItemRect(
            dlg.closest_bouts_table.item(0, 0)
        ).center()
        dlg._on_closest_bouts_context_menu(cb_pos)
        assert len(captured_actions) == 1
        assert expected_recenter_lbl in captured_actions[0]
        captured_actions[0][expected_recenter_lbl].trigger()
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == target_idx
        assert target_idx != anchor_before
        assert target_idx not in _current_neighbor_indices(dlg)

        # Normal main-table row context menu does NOT show Select and Recenter
        captured_actions.clear()
        main_pos = dlg.table.visualItemRect(dlg.table.item(0, 0)).center()
        dlg._on_table_context_menu(main_pos)
        assert len(captured_actions) == 1
        assert not any(lbl.startswith("Select and Recenter") for lbl in captured_actions[0])

        # 3. Deleted bout safety: recenter, double-click, and context menu no-op cleanly
        safe_anchor = dlg._selected_bout_idx
        safe_nbrs = _current_neighbor_indices(dlg)
        dead_idx = safe_nbrs[0]
        dead_id = records[dead_idx].bout_id
        dlg._deleted_bout_ids.add(dead_id)
        try:
            cw.seek_to_bout.reset_mock()
            captured_actions.clear()
            dead_pos = dlg.closest_bouts_table.visualItemRect(
                dlg.closest_bouts_table.item(0, 0)
            ).center()
            dlg._recenter_on_closest_bout(dead_idx)
            dlg._on_closest_bout_idx_double_clicked(dead_idx)
            dlg._on_closest_bouts_context_menu(dead_pos)
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == safe_anchor
            assert _current_neighbor_indices(dlg) == safe_nbrs
            assert cw.seek_to_bout.call_count == 0
            assert captured_actions == []
        finally:
            dlg._deleted_bout_ids.discard(dead_id)

        # 4. Opt-in Settings toggle updates tooltips and makes single-click recenter
        # without double-jumping A -> B -> C when double-clicked
        dlg.recenter_closest_bouts_action.setChecked(True)
        QtWidgets.QApplication.processEvents()
        for mode_btn, mode_id in ((dlg.mode_audit_btn, 0), (dlg.mode_subtypes_btn, 2)):
            mode_btn.setChecked(True)
            dlg._on_mode_pill_clicked(mode_id)
            QtWidgets.QApplication.processEvents()
            it0 = dlg.closest_bouts_table.item(0, 0)
            assert it0 is not None
            assert "click to select and recenter" in it0.toolTip()
            nbrs_opt = _current_neighbor_indices(dlg)
            pick_idx = nbrs_opt[0]
            cw.seek_to_bout.reset_mock()
            pos_opt = QtCore.QPointF(dlg.closest_bouts_table.visualItemRect(it0).center())
            for ev_type, buttons in (
                (QtCore.QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
                (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            ):
                QtWidgets.QApplication.sendEvent(
                    dlg.closest_bouts_table.viewport(),
                    QtGui.QMouseEvent(
                        ev_type,
                        pos_opt,
                        pos_opt,
                        Qt.MouseButton.LeftButton,
                        buttons,
                        Qt.KeyboardModifier.NoModifier,
                    ),
                )
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == pick_idx
            for ev_type, buttons in (
                (QtCore.QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
                (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            ):
                QtWidgets.QApplication.sendEvent(
                    dlg.closest_bouts_table.viewport(),
                    QtGui.QMouseEvent(
                        ev_type,
                        pos_opt,
                        pos_opt,
                        Qt.MouseButton.LeftButton,
                        buttons,
                        Qt.KeyboardModifier.NoModifier,
                    ),
                )
            QtWidgets.QApplication.processEvents()
            assert dlg._selected_bout_idx == pick_idx
            assert pick_idx not in _current_neighbor_indices(dlg)
            assert cw.seek_to_bout.call_count == 1

        # 5. Even with toggle ON, Predictions labeled reference rows never switch working bout
        dlg.mode_predict_btn.setChecked(True)
        dlg._on_mode_pill_clicked(1)
        QtWidgets.QApplication.processEvents()
        dlg._sync_options_menu_state()
        assert dlg.recenter_closest_bouts_action.isEnabled() is True
        assert dlg.closest_bouts_table.rowCount() >= 1
        pred_anchor = dlg._selected_bout_idx
        pred_nbrs = _current_neighbor_indices(dlg)
        ref_idx = pred_nbrs[0]
        assert records[ref_idx].source == "labeled"
        it_ref = dlg.closest_bouts_table.item(0, 0)
        assert it_ref is not None
        assert "click to compare in JABS" in it_ref.toolTip()

        captured_actions.clear()
        ref_pos = dlg.closest_bouts_table.visualItemRect(it_ref).center()
        dlg._on_closest_bouts_context_menu(ref_pos)
        assert len(captured_actions) == 1
        assert not any(lbl.startswith("Select and Recenter") for lbl in captured_actions[0])

        cw.seek_to_bout.reset_mock()
        dlg._on_closest_bout_idx_clicked(ref_idx)
        dlg._on_closest_bout_idx_double_clicked(ref_idx)
        QtWidgets.QApplication.processEvents()
        assert dlg._selected_bout_idx == pred_anchor
        assert _current_neighbor_indices(dlg) == pred_nbrs
        assert cw.seek_to_bout.call_count == 2
        assert records[ref_idx].bout_id not in dlg._reviewed_bout_ids

        # 5b. Cleared manual labels (_unlabeled_bout_ids) are excluded from Predictions refs
        # and stale rows suppress both click actions and context menus
        ref_id = records[ref_idx].bout_id
        dlg._unlabeled_bout_ids.add(ref_id)
        try:
            captured_actions.clear()
            cw.seek_to_bout.reset_mock()
            dlg._on_closest_bouts_context_menu(ref_pos)
            dlg._show_closest_ref_context_menu(QtCore.QPoint(10, 10), ref_idx)
            dlg._on_closest_bout_idx_clicked(ref_idx)
            dlg._on_closest_bout_idx_double_clicked(ref_idx)
            assert captured_actions == []
            assert cw.seek_to_bout.call_count == 0
            dlg._update_closest_bouts_panel(pred_anchor)
            assert ref_idx not in _current_neighbor_indices(dlg)
        finally:
            dlg._unlabeled_bout_ids.discard(ref_id)

        # 6. Videos mode disables recenter_closest_bouts_action
        dlg.mode_videos_btn.setChecked(True)
        dlg._on_mode_pill_clicked(3)
        dlg._on_video_summary_finished(vrep, dlg._active_video_scope_key())
        QtWidgets.QApplication.processEvents()
        dlg._sync_options_menu_state()
        assert dlg.recenter_closest_bouts_action.isEnabled() is False
    finally:
        dlg.close()
        spy_main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.fixture
def closest_bouts_parity_harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[SimpleNamespace]:
    """Provide a shown BALE dialog configured with predicted and multi-behavior labeled bouts."""
    import jabs.ui.bale.dialog as _bale_dialog_mod

    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path / "closest_parity")
    cw.behavior = "Turn_Left"
    win_events: list[str] = []

    class _SpyMainWindow(QtWidgets.QWidget):
        def raise_(self) -> None:
            win_events.append("raise_")

        def activateWindow(self) -> None:
            win_events.append("activateWindow")

    spy_main_win = _SpyMainWindow()
    cw.window = lambda: spy_main_win

    captured_actions: list[dict[str, QtGui.QAction]] = []
    _OrigQMenu = _bale_dialog_mod.QtWidgets.QMenu

    class _SpyMenu(_OrigQMenu):
        def exec(self, *_args: object, **_kwargs: object) -> None:
            captured_actions.append({a.text(): a for a in self.actions() if a.text()})

    monkeypatch.setattr(_bale_dialog_mod.QtWidgets, "QMenu", _SpyMenu)

    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg.resize(1360, 840)
        dlg.show()
        dlg._on_analysis_finished(report, included_preds=True)
        QtWidgets.QApplication.processEvents()
        recs = list(dlg._report.feature_matrix.records)

        pred_idx = next(i for i, r in enumerate(recs) if r.source == "predicted")
        labeled_idxs = [i for i, r in enumerate(recs) if r.source == "labeled"]
        assert len(labeled_idxs) >= 2
        other_beh = next(
            b for b in proj.settings_manager.behavior_names if b != recs[labeled_idxs[0]].behavior
        )
        promoted_idx = labeled_idxs[0]
        other_beh_idx = labeled_idxs[1]
        recs[promoted_idx] = dc_replace(
            recs[promoted_idx], origin_source="predicted", source="labeled"
        )
        recs[other_beh_idx] = dc_replace(
            recs[other_beh_idx],
            origin_source="labeled",
            source="labeled",
            behavior=other_beh,
            class_name=other_beh,
        )
        dlg._report = dc_replace(
            dlg._report,
            feature_matrix=dc_replace(dlg._report.feature_matrix, records=recs),
        )
        yield SimpleNamespace(
            proj=proj,
            report=report,
            cw=cw,
            dlg=dlg,
            win_events=win_events,
            captured_actions=captured_actions,
            pred_idx=pred_idx,
            labeled_idxs=labeled_idxs,
            promoted_idx=promoted_idx,
            other_beh=other_beh,
            other_beh_idx=other_beh_idx,
        )
    finally:
        dlg.close()
        spy_main_win.close()
        QtCore.QThreadPool.globalInstance().waitForDone(5_000)
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_closest_bouts_labeled_ref_filter_parity(
    closest_bouts_parity_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify labeled-reference validation parity across modes, behaviors, and empty sets."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    cw = h.cw
    recs = dlg._report.feature_matrix.records
    pred_idx = h.pred_idx
    promoted_idx = h.promoted_idx
    other_beh_idx = h.other_beh_idx
    other_beh = h.other_beh
    labeled_idxs = h.labeled_idxs

    # Outside Predictions mode (audit & subtypes), ineligible refs fail validation
    for mode_btn, mode_id in ((dlg.mode_audit_btn, 0), (dlg.mode_subtypes_btn, 2)):
        mode_btn.setChecked(True)
        dlg._on_mode_pill_clicked(mode_id)
        QtWidgets.QApplication.processEvents()
        assert pred_idx not in set(dlg._mode_eligible_indices())
        assert dlg._validate_closest_bout_row(pred_idx) is None
        orig_elig = dlg._mode_eligible_indices
        monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda idx=other_beh_idx: [idx])
        try:
            assert dlg._validate_closest_bout_row(promoted_idx) is None
            cw.seek_to_bout.reset_mock()
            h.captured_actions.clear()
            dlg._on_closest_bout_idx_clicked(promoted_idx)
            dlg._show_closest_ref_context_menu(QtCore.QPoint(10, 10), promoted_idx)
            assert cw.seek_to_bout.call_count == 0
            assert h.captured_actions == []
        finally:
            monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig)

    # In Predictions mode, origin_source="predicted" and out-of-scope MC behavior rejected
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_mode_pill_clicked(1)
    QtWidgets.QApplication.processEvents()
    beh_idx_first = dlg.behavior_combo.findData(recs[labeled_idxs[0]].behavior)
    if beh_idx_first >= 0:
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(beh_idx_first)
        dlg.behavior_combo.blockSignals(False)
    assert dlg._is_closest_labeled_ref(recs[promoted_idx]) is False
    cb_idxs, _ = dlg._compute_closest_bouts(pred_idx, limit=10)
    assert promoted_idx not in [gi for gi, _ in cb_idxs]
    orig_elig_pred = dlg._mode_eligible_indices
    monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda: [pred_idx])
    try:
        assert dlg._validate_closest_bout_row(promoted_idx) is None
    finally:
        monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig_pred)

    # Switching behavior_combo immediately rejects stale refs from prior behavior
    assert dlg._validate_closest_bout_row(other_beh_idx) is None
    beh_idx_other = dlg.behavior_combo.findData(other_beh)
    assert beh_idx_other >= 0
    none_idx = next(i for i, r in enumerate(recs) if r.class_name == "None")
    recs_with_none = list(recs)
    recs_with_none[none_idx] = dc_replace(recs[none_idx], behavior="None")
    disk_none_ref = dc_replace(
        recs[none_idx],
        behavior=recs[labeled_idxs[0]].behavior,
        class_name="None",
    )
    orig_report = dlg._report
    try:
        dlg._report = dc_replace(
            orig_report,
            include_all_multiclass=False,
            behavior=recs[labeled_idxs[0]].behavior,
            feature_matrix=dc_replace(orig_report.feature_matrix, records=recs_with_none),
        )
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(beh_idx_other)
        dlg.behavior_combo.blockSignals(False)
        assert dlg._is_closest_labeled_ref(recs_with_none[other_beh_idx]) is False
        assert dlg._is_closest_labeled_ref(recs_with_none[none_idx]) is False
        assert dlg._is_closest_labeled_ref(disk_none_ref) is False

        dlg._report = dc_replace(
            orig_report,
            include_all_multiclass=True,
            behavior=recs[labeled_idxs[0]].behavior,
            feature_matrix=dc_replace(orig_report.feature_matrix, records=recs_with_none),
        )
        assert dlg._is_closest_labeled_ref(recs_with_none[other_beh_idx]) is True
        assert dlg._is_closest_labeled_ref(recs_with_none[none_idx]) is True
        assert dlg._is_closest_labeled_ref(disk_none_ref) is True

        dlg._report = dc_replace(
            orig_report,
            is_multiclass=False,
            include_all_multiclass=False,
            behavior=recs[labeled_idxs[0]].behavior,
        )
        bin_ref = dc_replace(
            recs[other_beh_idx],
            origin_source="labeled",
            source="labeled",
            behavior=recs[labeled_idxs[0]].behavior,
            origin_behavior=recs[labeled_idxs[0]].behavior,
        )
        assert dlg._is_closest_labeled_ref(bin_ref) is False
    finally:
        dlg._report = orig_report
        dlg.behavior_combo.blockSignals(True)
        dlg.behavior_combo.setCurrentIndex(beh_idx_first)
        dlg.behavior_combo.blockSignals(False)
    assert dlg._validate_closest_bout_row(other_beh_idx) is None

    # Empty-eligible Predictions state keeps Similar Preds (15) disabled
    orig_elig_empty = dlg._mode_eligible_indices
    monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda: [])
    try:
        dlg._update_closest_bouts_panel(pred_idx)
        assert dlg.closest_bouts_filter_btn.isEnabled() is False
        assert dlg.closest_bouts_filter_btn.text() == "Similar Preds (15)"
    finally:
        monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig_empty)


def test_closest_bouts_preview_raise_guards(
    closest_bouts_parity_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify raise guards for popups, deactivation, search focus, multi-select, and failed seek."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    cw = h.cw
    win_events = h.win_events
    recs = dlg._report.feature_matrix.records
    pred_idx = h.pred_idx

    dlg._closest_preview_raise_timer.stop()
    dummy_popup = QtWidgets.QWidget()
    try:
        monkeypatch.setattr(
            QtWidgets.QApplication, "activePopupWidget", staticmethod(lambda: dummy_popup)
        )
        win_events.clear()
        dlg._on_closest_preview_raise_timeout()
        assert win_events == []
    finally:
        dummy_popup.close()

    dummy_modal = QtWidgets.QWidget()
    try:
        monkeypatch.setattr(
            QtWidgets.QApplication, "activePopupWidget", staticmethod(lambda: None)
        )
        monkeypatch.setattr(
            QtWidgets.QApplication, "activeModalWidget", staticmethod(lambda: dummy_modal)
        )
        win_events.clear()
        dlg._on_closest_preview_raise_timeout()
        assert win_events == []
    finally:
        dummy_modal.close()
    monkeypatch.setattr(QtWidgets.QApplication, "activeModalWidget", staticmethod(lambda: None))

    # Suppress raise when preview key is cleared or a QLineEdit holds focus after click
    dlg._previewed_closest_bout_key = None
    win_events.clear()
    dlg._on_closest_preview_raise_timeout()
    assert win_events == []

    dlg._previewed_closest_bout_key = dlg._bout_preview_key(recs[pred_idx])
    orig_focus_widget = dlg.focusWidget
    monkeypatch.setattr(dlg, "focusWidget", lambda: dlg.search_input)
    try:
        win_events.clear()
        dlg._on_closest_preview_raise_timeout()
        assert win_events == []
    finally:
        monkeypatch.setattr(dlg, "focusWidget", orig_focus_widget)

    # Search box focus held BEFORE clicking Closest Bouts is cleared so preview still raises JABS
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    QtWidgets.QApplication.processEvents()
    assert dlg.table.rowCount() >= 2
    row_a_idx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
    row_b_idx = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
    dlg._selected_bout_idx = row_a_idx
    dlg.search_input.setFocus(Qt.FocusReason.OtherFocusReason)
    QtWidgets.QApplication.processEvents()
    win_events.clear()
    dlg._on_closest_bout_idx_clicked(row_b_idx)
    assert dlg.search_input.hasFocus() is False
    assert dlg._previewed_closest_bout_key == dlg._bout_preview_key(recs[row_b_idx])
    assert dlg._closest_preview_raise_timer.isActive() is True
    dlg._on_closest_preview_raise_timeout()
    QtWidgets.QApplication.processEvents()
    assert "raise_" in win_events
    assert "activateWindow" in win_events

    # Multi-selection in main table is preserved AND does not suppress explicit preview raise
    dlg.table.clearSelection()
    sel_model = dlg.table.selectionModel()
    for r in (0, 1):
        sel_model.select(
            dlg.table.model().index(r, 0),
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows,
        )
    QtWidgets.QApplication.processEvents()
    assert len(dlg._selected_table_bout_indices()) == 2
    win_events.clear()
    dlg._on_closest_bout_idx_clicked(row_b_idx)
    dlg._on_closest_preview_raise_timeout()
    QtWidgets.QApplication.processEvents()
    assert len(dlg._selected_table_bout_indices()) == 2
    assert "raise_" in win_events
    assert "activateWindow" in win_events

    # Failed seek from JABS leaves preview marker unset, timer stopped, and no "Previewing" status
    dlg._previewed_closest_bout_key = None
    dlg._closest_preview_raise_timer.stop()
    dlg.status_summary_label.setText("Ready")
    cw.seek_to_bout.return_value = False
    try:
        dlg._preview_closest_bout(row_b_idx, is_eligible=True)
        assert dlg._previewed_closest_bout_key is None
        assert dlg._closest_preview_raise_timer.isActive() is False
        assert not dlg.status_summary_label.text().startswith("Previewing Bout #")
    finally:
        cw.seek_to_bout.return_value = True

    # Real Qt deactivation cancels the timer via ActivationChange (no synthetic changeEvent call)
    other_win = QtWidgets.QDialog()
    try:
        dlg.activateWindow()
        QtWidgets.QApplication.processEvents()
        assert dlg.isActiveWindow() is True
        dlg._closest_preview_raise_timer.start(500)
        other_win.show()
        other_win.activateWindow()
        QtWidgets.QApplication.processEvents()
        assert dlg.isActiveWindow() is False
        assert dlg._closest_preview_raise_timer.isActive() is False
    finally:
        other_win.close()

    # Cancel timer on menus, nearest select, behavior change, typing, controls, and direct seeks
    orig_refresh = dlg.refresh_analysis
    monkeypatch.setattr(dlg, "refresh_analysis", lambda: None)
    try:
        for cancel_fn in (
            lambda: dlg._on_table_context_menu(QtCore.QPoint(5, 5)),
            lambda: dlg._on_scatter_context_menu(QtCore.QPoint(5, 5), -1),
            lambda: dlg._select_nearest_similar_bouts(5),
            lambda: dlg._on_behavior_combo_changed(),
            lambda: dlg._on_bout_search_text_changed("a"),
            lambda: dlg._toggle_diagnosis_details(True),
            lambda: dlg._on_inspector_view_pill_clicked(1),
            lambda: dlg._reset_scatter_zoom(),
            lambda: dlg._toggle_expand_map(True),
            lambda: dlg._seek_bout_in_main_window(
                dlg._report.feature_matrix.records[0], mark_viewed=False
            ),
        ):
            dlg._closest_preview_raise_timer.start(500)
            assert dlg._closest_preview_raise_timer.isActive() is True
            cancel_fn()
            assert dlg._closest_preview_raise_timer.isActive() is False
        dlg._toggle_expand_map(False)
        dlg.search_input.setText("")
    finally:
        monkeypatch.setattr(dlg, "refresh_analysis", orig_refresh)


def test_closest_bouts_unselected_seen_toggle_and_undo(
    closest_bouts_parity_harness: SimpleNamespace,
) -> None:
    """Verify toggling Seen on unselected or off-table neighbors preserves working state."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    cw = h.cw

    dlg._on_clear_box_filter()
    dlg._on_filter_reset_all()
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    QtWidgets.QApplication.processEvents()
    dlg.auto_advance_action.setChecked(True)
    dlg.auto_mark_viewed_action.setChecked(True)
    assert dlg.table.rowCount() >= 2
    row_a_idx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
    row_b_idx = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
    row_c_idx = h.other_beh_idx
    recs = dlg._report.feature_matrix.records
    for idx in (row_a_idx, row_b_idx, row_c_idx):
        dlg._reviewed_bout_ids.discard(recs[idx].bout_id)

    dlg._selected_bout_idx = row_a_idx
    dlg.table.blockSignals(True)
    dlg.table.clearSelection()
    sel_model = dlg.table.selectionModel()
    for r in (0, 1):
        sel_model.select(
            dlg.table.model().index(r, 0),
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows,
        )
    dlg.table.blockSignals(False)
    assert dlg._selected_bout_idx == row_a_idx
    assert len(dlg._selected_table_bout_indices()) == 2

    # Visible unselected neighbor B: preserves multi-selection, no seek, no auto-advance
    cw.seek_to_bout.reset_mock()
    dlg._toggle_bout_examined(row_b_idx)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert len(dlg._selected_table_bout_indices()) == 2
    assert recs[row_b_idx].bout_id in dlg._reviewed_bout_ids
    assert recs[row_a_idx].bout_id not in dlg._reviewed_bout_ids
    assert cw.seek_to_bout.call_count == 0
    assert dlg._auto_advance_timer.isActive() is False

    # Undoing unselected neighbor Seen toggle keeps working bout, multi-sel, tab, and JABS
    queue_tab_before = dlg._queue_filter
    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert len(dlg._selected_table_bout_indices()) == 2
    assert recs[row_b_idx].bout_id not in dlg._reviewed_bout_ids
    assert dlg._queue_filter == queue_tab_before
    assert cw.seek_to_bout.call_count == 0

    # Done/To Do membership sync when toggling Seen on unselected neighbor
    dlg._reviewed_bout_ids.add(recs[row_a_idx].bout_id)
    dlg._reviewed_bout_ids.add(recs[row_b_idx].bout_id)
    dlg._pinned_needs_review_bout_ids.clear()
    dlg._set_queue_filter("reviewed")
    dlg._selected_bout_idx = row_a_idx
    QtWidgets.QApplication.processEvents()
    assert dlg._find_table_row_for_bout(row_b_idx) is not None
    dlg._toggle_bout_examined(row_b_idx)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg._queue_filter == "reviewed"
    assert dlg._find_table_row_for_bout(row_b_idx) is None
    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg._queue_filter == "reviewed"
    assert dlg._find_table_row_for_bout(row_b_idx) is not None

    # Off-table working bout preserves inspector plot & _scrubbed_frame
    dlg._reviewed_bout_ids.discard(recs[row_a_idx].bout_id)
    dlg._reviewed_bout_ids.add(recs[row_b_idx].bout_id)
    dlg._pinned_needs_review_bout_ids.clear()
    dlg._set_queue_filter("reviewed")
    QtWidgets.QApplication.processEvents()
    assert dlg._find_table_row_for_bout(row_a_idx) is None
    assert dlg._find_table_row_for_bout(row_b_idx) is not None
    dlg._on_scatter_point_clicked(row_a_idx, seek_and_mark=False)
    scrub_target = int(recs[row_a_idx].start_frame) + 2
    dlg._scrubbed_frame = scrub_target
    dlg._draw_inspector_plot()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg.insp_ax.axison is True
    assert len(dlg.insp_ax.lines) > 0
    dlg._toggle_bout_examined(row_b_idx)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg._scrubbed_frame == scrub_target
    assert dlg.insp_ax.axison is True
    assert len(dlg.insp_ax.lines) > 0
    assert dlg._find_table_row_for_bout(row_b_idx) is None
    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg._scrubbed_frame == scrub_target
    assert dlg.insp_ax.axison is True
    assert len(dlg.insp_ax.lines) > 0
    assert dlg._find_table_row_for_bout(row_b_idx) is not None

    # To Do tab restores previously-Seen off-table flagged neighbor when unmarked
    dlg._report.diagnostics.confusion_scores[row_a_idx] = 0.80
    dlg._report.diagnostics.confusion_scores[row_b_idx] = 0.85
    dlg._pinned_needs_review_bout_ids.clear()
    dlg._set_queue_filter("needs_review")
    dlg._selected_bout_idx = row_a_idx
    QtWidgets.QApplication.processEvents()
    assert dlg._find_table_row_for_bout(row_b_idx) is None
    dlg._toggle_bout_examined(row_b_idx)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert dlg._find_table_row_for_bout(row_b_idx) is not None
    dlg._reviewed_bout_ids.discard(recs[row_a_idx].bout_id)
    dlg._reviewed_bout_ids.discard(recs[row_b_idx].bout_id)

    # Marking an off-table clean neighbor Seen on To Do keeps it out of To Do and matches badge
    recs_mut = list(dlg._report.feature_matrix.records)
    recs_mut[row_b_idx] = dc_replace(recs_mut[row_b_idx], is_label_halo=False)
    dlg._report = dc_replace(
        dlg._report,
        feature_matrix=dc_replace(dlg._report.feature_matrix, records=recs_mut),
    )
    recs = dlg._report.feature_matrix.records
    dlg._report.diagnostics.confusion_scores[row_a_idx] = 0.80
    dlg._report.diagnostics.confusion_scores[row_b_idx] = 0.0
    dlg._reviewed_bout_ids.discard(recs[row_a_idx].bout_id)
    dlg._reviewed_bout_ids.discard(recs[row_b_idx].bout_id)
    dlg._pinned_needs_review_bout_ids.clear()
    dlg._set_queue_filter("needs_review")
    dlg._selected_bout_idx = row_a_idx
    QtWidgets.QApplication.processEvents()
    assert dlg._find_table_row_for_bout(row_b_idx) is None
    todo_rows_before = dlg.table.rowCount()
    dlg._toggle_bout_examined(row_b_idx)
    QtWidgets.QApplication.processEvents()
    assert recs[row_b_idx].bout_id in dlg._reviewed_bout_ids
    assert recs[row_b_idx].bout_id not in dlg._pinned_needs_review_bout_ids
    assert dlg._find_table_row_for_bout(row_b_idx) is None
    assert dlg.table.rowCount() == todo_rows_before
    dlg._reviewed_bout_ids.discard(recs[row_b_idx].bout_id)

    # Same guard in Predictions mode for an off-table Label Edge halo neighbor on To Do
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_mode_pill_clicked(1)
    QtWidgets.QApplication.processEvents()
    pred_idx = h.pred_idx
    recs_mut = list(dlg._report.feature_matrix.records)
    recs_mut[pred_idx] = dc_replace(recs_mut[pred_idx], is_label_halo=True)
    dlg._report = dc_replace(
        dlg._report,
        feature_matrix=dc_replace(dlg._report.feature_matrix, records=recs_mut),
    )
    recs = dlg._report.feature_matrix.records
    dlg._report.diagnostics.confusion_scores[pred_idx] = 0.85
    dlg._reviewed_bout_ids.discard(recs[pred_idx].bout_id)
    dlg._pinned_needs_review_bout_ids.clear()
    dlg._set_queue_filter("needs_review")
    QtWidgets.QApplication.processEvents()
    assert dlg._find_table_row_for_bout(pred_idx) is None
    pred_todo_rows_before = dlg.table.rowCount()
    dlg._toggle_bout_examined(pred_idx)
    QtWidgets.QApplication.processEvents()
    assert recs[pred_idx].bout_id in dlg._reviewed_bout_ids
    assert recs[pred_idx].bout_id not in dlg._pinned_needs_review_bout_ids
    assert dlg._find_table_row_for_bout(pred_idx) is None
    assert dlg.table.rowCount() == pred_todo_rows_before
    dlg._reviewed_bout_ids.discard(recs[pred_idx].bout_id)
    recs_mut = list(dlg._report.feature_matrix.records)
    recs_mut[pred_idx] = dc_replace(recs_mut[pred_idx], is_label_halo=False)
    dlg._report = dc_replace(
        dlg._report,
        feature_matrix=dc_replace(dlg._report.feature_matrix, records=recs_mut),
    )
    recs = dlg._report.feature_matrix.records
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    QtWidgets.QApplication.processEvents()

    # Filtered-out unselected neighbor C: no jump back to A, no auto-advance, A unseen
    dlg._queue_filter = "all"
    dlg.table.setRowCount(0)
    dlg._selected_bout_idx = row_a_idx
    cw.seek_to_bout.reset_mock()
    dlg._toggle_bout_examined(row_c_idx)
    QtWidgets.QApplication.processEvents()
    assert dlg._selected_bout_idx == row_a_idx
    assert recs[row_c_idx].bout_id in dlg._reviewed_bout_ids
    assert recs[row_a_idx].bout_id not in dlg._reviewed_bout_ids
    assert cw.seek_to_bout.call_count == 0
    assert dlg._auto_advance_timer.isActive() is False


def test_closest_ref_context_menu_select_similar_keeps_all_k_eligible_predictions(
    closest_bouts_parity_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify selecting nearest predictions from an ineligible labeled reference selects full k."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_mode_pill_clicked(1)
    QtWidgets.QApplication.processEvents()

    fm = dlg._report.feature_matrix
    diag = dlg._report.diagnostics
    emb = dlg._report.embedding
    recs = list(fm.records)
    ref_idx = h.labeled_idxs[1]
    base_pred = recs[h.pred_idx]
    orig_len = len(recs)
    max_id = max(r.bout_id for r in recs)
    n_extra = 16
    extra_recs = [
        dc_replace(
            base_pred,
            bout_id=max_id + 1 + i,
            start_frame=1000 + i * 20,
            end_frame=1010 + i * 20,
            origin_source="predicted",
            source="predicted",
        )
        for i in range(n_extra)
    ]
    all_recs = recs + extra_recs
    all_pred_idxs = [h.pred_idx, *range(orig_len, orig_len + n_extra)]
    n_tot = len(all_recs)
    rng = np.random.default_rng(7)
    feat_x = rng.normal(size=(n_tot, max(1, fm.X_bout.shape[1]))).astype(np.float32)

    def _pad_arr(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([arr, np.repeat(arr[h.pred_idx : h.pred_idx + 1], n_extra, axis=0)])

    def _pad_list(items: list[object]) -> list[object]:
        if not items:
            return []
        return [*items, *([items[h.pred_idx]] * n_extra)]

    new_diag = dc_replace(
        diag,
        confusion_scores=_pad_arr(diag.confusion_scores),
        oof_mean_probs=_pad_arr(diag.oof_mean_probs),
        knn_disagreement=_pad_arr(diag.knn_disagreement),
        ood_scores=_pad_arr(diag.ood_scores),
        transition_scores=_pad_arr(diag.transition_scores),
        suggested_trim_bounds=_pad_list(diag.suggested_trim_bounds),
        suggested_split_frame=_pad_list(diag.suggested_split_frame),
        outlier_scores=_pad_arr(diag.outlier_scores),
        outlier_votes=_pad_arr(diag.outlier_votes),
        lof_scores=_pad_arr(diag.lof_scores),
        isoforest_scores=_pad_arr(diag.isoforest_scores),
        oof_top_class=_pad_list(diag.oof_top_class),
        knn_majority_class=_pad_list(diag.knn_majority_class),
        rf_proximity_matrix=None,
    )
    new_emb = dc_replace(
        emb,
        coords_pca_2d=_pad_arr(emb.coords_pca_2d),
        coords_tsne_2d=None,
        coords_mds_2d=None,
        cluster_labels=_pad_arr(emb.cluster_labels),
        top_z_diffs_per_bout=_pad_list(emb.top_z_diffs_per_bout),
    )
    dlg._report = dc_replace(
        dlg._report,
        feature_matrix=dc_replace(fm, records=all_recs, X_bout=feat_x),
        diagnostics=new_diag,
        embedding=new_emb,
    )
    dlg._repr_matrix_cache = None
    orig_elig = dlg._mode_eligible_indices
    orig_is_ref = dlg._is_closest_labeled_ref
    monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda: all_pred_idxs)
    monkeypatch.setattr(
        dlg, "_is_closest_labeled_ref", lambda r: r.bout_id == recs[ref_idx].bout_id
    )
    try:
        h.captured_actions.clear()
        dlg._show_closest_ref_context_menu(QtCore.QPoint(10, 10), ref_idx)
        assert h.captured_actions
        sim_key = f"Select 15 Nearest Similar Predictions to #{recs[ref_idx].bout_id}"
        assert sim_key in h.captured_actions[-1]
        h.captured_actions[-1][sim_key].trigger()
        QtWidgets.QApplication.processEvents()
        assert len(dlg._lasso_selected_indices) == 15
        assert ref_idx not in dlg._lasso_selected_indices
        assert dlg._custom_selection_label == f"15 Similar to #{recs[ref_idx].bout_id}"
        # Edge case k=1 still selects 1 eligible prediction (never 0)
        dlg._select_nearest_similar_bouts(1, ref_idx)
        assert len(dlg._lasso_selected_indices) == 1
        assert ref_idx not in dlg._lasso_selected_indices
        assert dlg._custom_selection_label == f"1 Similar to #{recs[ref_idx].bout_id}"
        # Edge case len(eligible) < k selects all 3 eligible predictions with matching label
        monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda: all_pred_idxs[:3])
        dlg._select_nearest_similar_bouts(15, ref_idx)
        assert len(dlg._lasso_selected_indices) == 3
        assert ref_idx not in dlg._lasso_selected_indices
        assert dlg._custom_selection_label == f"3 Similar to #{recs[ref_idx].bout_id}"
    finally:
        monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig)
        monkeypatch.setattr(dlg, "_is_closest_labeled_ref", orig_is_ref)


def test_closest_bouts_same_track_preview_snap_back(
    closest_bouts_parity_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify same-track preview snap-back, non-seeking persistence, Auto-Seek off, and ref jump."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    cw = h.cw
    proj = h.proj

    dlg._on_filter_reset_all()
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    QtWidgets.QApplication.processEvents()
    dlg.auto_advance_action.setChecked(False)
    dlg.auto_seek_action.setChecked(True)
    assert dlg.table.rowCount() >= 2
    row_a_idx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
    row_b_idx = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
    recs = dlg._report.feature_matrix.records
    rec_a = recs[row_a_idx]
    rec_b = recs[row_b_idx]
    key_b = dlg._bout_preview_key(rec_b)
    assert rec_a.video == rec_b.video and int(rec_a.identity) == int(rec_b.identity)
    cw.loaded_video = Path(proj.dir) / rec_a.video
    cw.controls = SimpleNamespace(current_identity_index=int(rec_a.identity))
    dlg._selected_bout_idx = row_a_idx

    # Edit working bout after preview snaps JABS back
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    cw.seek_to_bout.reset_mock()
    dlg._reviewed_bout_ids.discard(rec_a.bout_id)
    dlg._on_toggle_examined_v_clicked()
    QtWidgets.QApplication.processEvents()
    assert cw.seek_to_bout.call_count == 1
    assert cw.seek_to_bout.call_args.args[:4] == (
        rec_a.video,
        rec_a.identity,
        rec_a.start_frame,
        rec_a.end_frame,
    )
    assert dlg._previewed_closest_bout_key is None

    # Undo also snaps JABS back and clears preview
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    cw.seek_to_bout.reset_mock()
    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()
    assert cw.seek_to_bout.call_count == 1
    assert cw.seek_to_bout.call_args.args[:4] == (
        rec_a.video,
        rec_a.identity,
        rec_a.start_frame,
        rec_a.end_frame,
    )
    assert dlg._previewed_closest_bout_key is None

    # Probability-curve click snaps JABS back
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    assert dlg._closest_preview_raise_timer.isActive() is True
    cw.seek_to_bout.reset_mock()
    dlg._inspector_view = "prob"
    dlg._on_prob_curve_frame_clicked(float(rec_a.start_frame + 2))
    QtWidgets.QApplication.processEvents()
    assert cw.seek_to_bout.call_count == 1
    assert cw.seek_to_bout.call_args.args[:4] == (
        rec_a.video,
        rec_a.identity,
        rec_a.start_frame,
        rec_a.end_frame,
    )
    assert dlg._previewed_closest_bout_key is None
    assert dlg._closest_preview_raise_timer.isActive() is False

    # Play clip clears preview state and deferred raise timer
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    assert dlg._closest_preview_raise_timer.isActive() is True
    dlg._on_play_clip_clicked()
    assert dlg._previewed_closest_bout_key is None
    assert dlg._closest_preview_raise_timer.isActive() is False

    # Suppressed table reselection (e.g. queue tab switch / search) keeps preview marker until seek
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    dlg._suppress_auto_seek = True
    try:
        dlg._on_table_selection_changed()
    finally:
        dlg._suppress_auto_seek = False
    assert dlg._previewed_closest_bout_key == key_b
    cw.seek_to_bout.reset_mock()
    dlg._on_toggle_examined_v_clicked()
    QtWidgets.QApplication.processEvents()
    assert cw.seek_to_bout.call_count == 1
    assert cw.seek_to_bout.call_args.args[:4] == (
        rec_a.video,
        rec_a.identity,
        rec_a.start_frame,
        rec_a.end_frame,
    )
    assert dlg._previewed_closest_bout_key is None

    # Recalculation (_on_analysis_finished) preserves preview key so editing still snaps back
    dlg._preview_closest_bout(row_b_idx, is_eligible=True)
    assert dlg._previewed_closest_bout_key == key_b
    dlg._suppress_auto_seek = True
    try:
        dlg._on_analysis_finished(h.report, included_preds=True)
        QtWidgets.QApplication.processEvents()
    finally:
        dlg._suppress_auto_seek = False
    assert dlg._previewed_closest_bout_key == key_b
    recalc_recs = dlg._report.feature_matrix.records
    recalc_a_idx = next(
        i
        for i, r in enumerate(recalc_recs)
        if dlg._bout_preview_key(r) == dlg._bout_preview_key(rec_a)
    )
    dlg._selected_bout_idx = recalc_a_idx
    cw.seek_to_bout.reset_mock()
    dlg._reviewed_bout_ids.discard(recalc_recs[recalc_a_idx].bout_id)
    dlg._on_toggle_examined_v_clicked()
    QtWidgets.QApplication.processEvents()
    assert cw.seek_to_bout.call_count == 1
    assert cw.seek_to_bout.call_args.args[:4] == (
        rec_a.video,
        rec_a.identity,
        rec_a.start_frame,
        rec_a.end_frame,
    )
    assert dlg._previewed_closest_bout_key is None

    # Explicit Closest Bouts preview still seeks when Auto-Seek is off and tooltip states this
    assert "Closest Bouts preview clicks" in dlg.auto_seek_action.toolTip()
    dlg.auto_seek_action.setChecked(False)
    cw.seek_to_bout.reset_mock()
    dlg._selected_bout_idx = recalc_a_idx
    recalc_b_idx = next(i for i, r in enumerate(recalc_recs) if dlg._bout_preview_key(r) == key_b)
    dlg._on_closest_bout_idx_clicked(recalc_b_idx)
    assert cw.seek_to_bout.call_count == 1
    assert dlg._selected_bout_idx == recalc_a_idx
    assert dlg._previewed_closest_bout_key == key_b
    dlg.auto_seek_action.setChecked(True)

    # "Jump JABS to Reference Bout" records preview key so editing snaps JABS back
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_mode_pill_clicked(1)
    QtWidgets.QApplication.processEvents()
    orig_elig = dlg._mode_eligible_indices
    orig_is_ref = dlg._is_closest_labeled_ref
    pred_recs = dlg._report.feature_matrix.records
    ref_rec = pred_recs[recalc_b_idx]
    work_rec = pred_recs[recalc_a_idx]
    monkeypatch.setattr(dlg, "_mode_eligible_indices", lambda: [recalc_a_idx])
    monkeypatch.setattr(dlg, "_is_closest_labeled_ref", lambda r: r.bout_id == ref_rec.bout_id)
    try:
        dlg._selected_bout_idx = recalc_a_idx
        cw.seek_to_bout.reset_mock()
        dlg._jump_to_closest_ref_bout(recalc_b_idx)
        assert dlg._previewed_closest_bout_key == dlg._bout_preview_key(ref_rec)
        assert cw.seek_to_bout.call_count == 1
        cw.seek_to_bout.reset_mock()
        dlg._reviewed_bout_ids.discard(work_rec.bout_id)
        dlg._on_toggle_examined_v_clicked()
        QtWidgets.QApplication.processEvents()
        assert cw.seek_to_bout.call_count == 1
        assert cw.seek_to_bout.call_args.args[:4] == (
            work_rec.video,
            work_rec.identity,
            work_rec.start_frame,
            work_rec.end_frame,
        )
        assert dlg._previewed_closest_bout_key is None
    finally:
        monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig)
        monkeypatch.setattr(dlg, "_is_closest_labeled_ref", orig_is_ref)


def test_closest_bouts_off_table_recenter_clears_multi_select(
    closest_bouts_parity_harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify off-table recentering clears stale multi-select state and raises JABS."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    win_events = h.win_events

    dlg._on_filter_reset_all()
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    QtWidgets.QApplication.processEvents()
    assert dlg.table.rowCount() >= 2
    row_a_idx = int(dlg.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
    row_b_idx = int(dlg.table.item(1, 0).data(Qt.ItemDataRole.UserRole))
    sel_model = dlg.table.selectionModel()
    dlg.table.clearSelection()
    for r in (0, 1):
        sel_model.select(
            dlg.table.model().index(r, 0),
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows,
        )
    QtWidgets.QApplication.processEvents()
    assert dlg._last_table_multi_sel_count == 2
    dlg._last_table_multi_sel_rows = (0, 1)
    off_table_idx = h.other_beh_idx
    orig_elig_off = dlg._mode_eligible_indices
    monkeypatch.setattr(
        dlg, "_mode_eligible_indices", lambda: [row_a_idx, row_b_idx, off_table_idx]
    )
    win_events.clear()
    dlg._pending_bring_main_window_to_front = False
    try:
        dlg._recenter_on_closest_bout(off_table_idx)
        QtWidgets.QApplication.processEvents()
    finally:
        monkeypatch.setattr(dlg, "_mode_eligible_indices", orig_elig_off)
    assert dlg._selected_bout_idx == off_table_idx
    assert dlg._last_table_multi_sel_count == 0
    assert dlg._last_table_multi_sel_rows == ()
    assert "raise_" in win_events
    assert "activateWindow" in win_events


def _show_todo_with_one_bout(h: SimpleNamespace) -> tuple[int, int]:
    """Open To Do listing a single bout, and return its index and that of one it leaves out."""
    dlg = h.dlg
    dlg._on_filter_reset_all()
    dlg.mode_audit_btn.setChecked(True)
    dlg._on_mode_pill_clicked(0)
    dlg.qf_all_btn.click()
    todo_idx, clean_idx = (
        int(dlg.table.item(row, 0).data(Qt.ItemDataRole.UserRole)) for row in (0, 1)
    )
    dlg._report.diagnostics.confusion_scores[:] = 0.0
    dlg._report.diagnostics.confusion_scores[todo_idx] = 0.8
    records = dlg._report.feature_matrix.records
    for idx in (todo_idx, clean_idx):
        dlg._reviewed_bout_ids.discard(records[idx].bout_id)
    h.cw.loaded_video = Path(h.proj.dir) / records[clean_idx].video
    h.cw.controls = SimpleNamespace(current_identity_index=int(records[clean_idx].identity))
    dlg.qf_needs_btn.click()
    QtWidgets.QApplication.processEvents()
    assert _table_bouts(dlg) == [todo_idx]
    return todo_idx, clean_idx


def _table_bouts(dlg: BaleDialog) -> list[int]:
    """Return the bout index of each row in the bout table."""
    return [
        int(dlg.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        for row in range(dlg.table.rowCount())
    ]


@pytest.mark.parametrize("auto_mark", [True, False], ids=["auto-mark-seen", "no-auto-mark"])
def test_toggling_seen_keeps_a_working_bout_that_to_do_does_not_list(
    closest_bouts_parity_harness: SimpleNamespace, auto_mark: bool
) -> None:
    """Moving to a listed bout would edit one that JABS isn't showing on the next key press."""
    dlg = closest_bouts_parity_harness.dlg
    todo_idx, clean_idx = _show_todo_with_one_bout(closest_bouts_parity_harness)
    dlg.auto_mark_viewed_action.setChecked(auto_mark)
    bout_id = dlg._report.feature_matrix.records[clean_idx].bout_id
    dlg._on_scatter_point_clicked(clean_idx)
    title = dlg.card_title_lbl.text()

    seen = auto_mark
    for _ in range(2):
        assert (bout_id in dlg._reviewed_bout_ids) == seen
        dlg._on_toggle_examined_v_clicked()
        QtWidgets.QApplication.processEvents()
        seen = not seen
        assert dlg._selected_bout_idx == clean_idx
        assert dlg.card_title_lbl.text() == title
        assert _table_bouts(dlg) == [todo_idx]
        assert not dlg.table.selectedItems()
    assert (bout_id in dlg._reviewed_bout_ids) == seen


def test_marking_a_map_selection_seen_adds_nothing_to_to_do(
    closest_bouts_parity_harness: SimpleNamespace,
) -> None:
    """Only bouts that needed review stay listed in To Do after they are marked Seen."""
    dlg = closest_bouts_parity_harness.dlg
    todo_idx, clean_idx = _show_todo_with_one_bout(closest_bouts_parity_harness)
    dlg._apply_custom_selection([todo_idx, clean_idx], "Map Selection")
    assert _table_bouts(dlg) == [todo_idx, clean_idx]

    dlg._mark_cohort_examined([todo_idx, clean_idx])
    dlg._on_clear_box_filter()

    records = dlg._report.feature_matrix.records
    assert {records[i].bout_id for i in (todo_idx, clean_idx)} <= dlg._reviewed_bout_ids
    assert _table_bouts(dlg) == [todo_idx]


def test_undoing_seen_keeps_a_working_bout_that_to_do_does_not_list(
    closest_bouts_parity_harness: SimpleNamespace,
) -> None:
    """Undo stays on the bout JABS shows, as marking it Seen does."""
    dlg = closest_bouts_parity_harness.dlg
    todo_idx, clean_idx = _show_todo_with_one_bout(closest_bouts_parity_harness)
    dlg.auto_mark_viewed_action.setChecked(False)
    bout_id = dlg._report.feature_matrix.records[clean_idx].bout_id
    dlg._on_scatter_point_clicked(clean_idx)
    title = dlg.card_title_lbl.text()
    dlg._on_toggle_examined_v_clicked()
    assert bout_id in dlg._reviewed_bout_ids

    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()

    assert bout_id not in dlg._reviewed_bout_ids
    assert dlg._selected_bout_idx == clean_idx
    assert dlg.card_title_lbl.text() == title
    assert _table_bouts(dlg) == [todo_idx]


def test_undo_that_goes_to_an_unlisted_bout_updates_everything_that_follows_it(
    closest_bouts_parity_harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Class picker, scrub line, Bout Visualizer and JABS follow, or the next key press is wrong."""
    dlg = closest_bouts_parity_harness.dlg
    todo_idx, clean_idx = _show_todo_with_one_bout(closest_bouts_parity_harness)
    dlg.auto_mark_viewed_action.setChecked(False)
    clean = dlg._report.feature_matrix.records[clean_idx]
    dlg._on_scatter_point_clicked(clean_idx)
    class_name = dlg.target_pos_combo.currentData()
    dlg._on_toggle_examined_v_clicked()
    dlg._on_scatter_point_clicked(todo_idx)
    other = next(
        i
        for i in range(dlg.target_pos_combo.count())
        if dlg.target_pos_combo.itemData(i) != class_name
    )
    dlg.target_pos_combo.setCurrentIndex(other)
    dlg._scrubbed_frame = 9050
    focused: list[tuple[str, int, int, int]] = []
    dlg.bout_focus_changed.connect(lambda *bout: focused.append(bout))
    # JABS is on the right animal, but shows the other bout
    monkeypatch.setattr(dlg, "_is_main_window_on_bout_track", lambda rec: True)
    seek = closest_bouts_parity_harness.cw.seek_to_bout
    seek.reset_mock()

    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()

    assert dlg._selected_bout_idx == clean_idx
    assert dlg.target_pos_combo.currentData() == class_name == clean.class_name
    assert dlg._scrubbed_frame is None
    assert focused[-1] == (clean.video, clean.identity, clean.start_frame, clean.end_frame)
    assert seek.call_args.args[:3] == (clean.video, clean.identity, clean.start_frame)


def test_undo_after_switching_mode_does_not_select_a_bout_of_the_other_mode(
    closest_bouts_parity_harness: SimpleNamespace,
) -> None:
    """Predictions refuses to select a hand-labeled bout, so undo must not either."""
    dlg = closest_bouts_parity_harness.dlg
    _, clean_idx = _show_todo_with_one_bout(closest_bouts_parity_harness)
    records = dlg._report.feature_matrix.records
    records[clean_idx] = dc_replace(records[clean_idx], origin_source="labeled", source="labeled")
    dlg.auto_mark_viewed_action.setChecked(False)
    dlg._on_scatter_point_clicked(clean_idx)
    dlg._on_toggle_examined_v_clicked()
    dlg.mode_predict_btn.setChecked(True)
    dlg._on_mode_pill_clicked(1)
    QtWidgets.QApplication.processEvents()
    assert clean_idx not in dlg._mode_eligible_indices()

    dlg._on_undo_clicked()
    QtWidgets.QApplication.processEvents()

    assert dlg._selected_bout_idx != clean_idx


@pytest.mark.parametrize("opened", [True, False], ids=["opened-a-row", "picked-by-selection"])
def test_clearing_a_map_selection_returns_to_the_bout_from_before_it(
    closest_bouts_parity_harness: SimpleNamespace, opened: bool
) -> None:
    """To Do lists the working bout only as part of the selection, so BALE and JABS go back."""
    h = closest_bouts_parity_harness
    dlg = h.dlg
    todo_idx, clean_idx = _show_todo_with_one_bout(h)
    dlg.auto_mark_viewed_action.setChecked(False)
    dlg._on_scatter_point_clicked(todo_idx)
    if opened:
        dlg._apply_custom_selection([todo_idx, clean_idx], "Map Selection")
        dlg._select_and_scroll_row(dlg.table, dlg._find_table_row_for_bout(clean_idx))
        dlg._mark_cohort_examined([todo_idx, clean_idx])
    else:
        dlg._apply_custom_selection([clean_idx], "Map Selection")
    assert dlg._selected_bout_idx == clean_idx
    h.cw.seek_to_bout.reset_mock()

    dlg._on_clear_box_filter()
    QtWidgets.QApplication.processEvents()

    todo = dlg._report.feature_matrix.records[todo_idx]
    assert dlg._selected_bout_idx == todo_idx
    assert {item.row() for item in dlg.table.selectedItems()} == {0}
    assert _table_bouts(dlg) == [todo_idx]
    assert h.cw.seek_to_bout.call_args.args[:3] == (todo.video, todo.identity, todo.start_frame)


def test_readiness_badge_leaves_out_unconfirmed_ai_labels_after_an_edit() -> None:
    """A video's counts are read again as training reads them, like the first counts."""
    project = SimpleNamespace(
        settings_manager=SimpleNamespace(
            is_video_excluded=lambda _video: False,
            cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
            cv_grouping_regex="",
        ),
        load_counts=MagicMock(return_value={0: {"fragmented_frame_counts": (10, 0)}}),
        training_label_filter=object(),
    )
    report = SimpleNamespace(is_multiclass=False, behavior="groom", cv_track_counts={})
    dialog = SimpleNamespace(
        _project=project, _report=report, _update_cv_badge_from_counts=MagicMock()
    )

    BaleDialog._refresh_cv_badge_from_project(dialog, {"a.avi"})

    project.load_counts.assert_called_once_with("a.avi", "groom", project.training_label_filter)
    assert report.cv_track_counts == {("a.avi", 0): (10, 0)}


@pytest.mark.parametrize("while_analyzing", [False, True])
def test_bale_offers_to_rescore_when_another_program_changes_labels(
    tmp_path: Path, while_analyzing: bool
) -> None:
    """Nobody has looked at those labels, so they review no bout and mark no video as Seen."""
    _ensure_qapp()
    proj, report, cw = _build_mc_ui_test_harness(tmp_path, all_multiclass=False)
    prediction = report.feature_matrix.records[3]
    cw.loaded_video = proj.dir / "cage1.top.mp4"
    cw.labels = VideoLabels("cage1.top.mp4", 220)
    dlg = BaleDialog(proj, central_widget=cw)
    dlg._init_refresh_timer.stop()
    try:
        dlg._on_analysis_finished(report, included_preds=True)
        assert "•" not in dlg.recalc_btn.text()
        dlg.auto_advance_action.setChecked(True)
        dlg.table.selectRow(dlg._find_table_row_for_bout(3) or 0)
        cw.labels.get_track_labels("0", "Turn_Left").label_behavior(
            prediction.start_frame, prediction.end_frame
        )
        dlg._active_worker = MagicMock() if while_analyzing else None
        before, reviewed = dc_replace(prediction), set(dlg._reviewed_bout_ids)

        with patch.object(dlg, "_refresh_cv_badge_from_project") as counts:
            dlg._on_outside_labels_loaded("cage1.top.mp4")

        counts.assert_called_once_with({"cage1.top.mp4"})
        assert "Another program changed" in dlg.status_summary_label.text()
        assert while_analyzing or "•" in dlg.recalc_btn.text()
        assert prediction == before
        assert dlg._reviewed_bout_ids == reviewed
        assert not dlg._auto_advance_timer.isActive()
        with patch.object(dlg, "_mark_loaded_jabs_video_seen") as seen:
            mode, dlg._mode = dlg._mode, "videos"
            dlg._on_outside_labels_loaded("cage1.top.mp4")
            dlg._mode = mode
        seen.assert_not_called()

        # an analysis that was running can have read the labels before they changed
        dlg._on_analysis_finished(report, included_preds=True)
        assert ("•" in dlg.recalc_btn.text()) is while_analyzing
    finally:
        dlg.close()
