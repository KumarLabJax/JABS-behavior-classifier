"""Keyboard shortcut dispatcher for Bout-Visualizer (BV)."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import BufferWindowConfig

from .controls import ZOOM_OPTIONS

if TYPE_CHECKING:
    from .dialog import BoutContinuumDialog


def _step_zoom(dialog: BoutContinuumDialog, delta: int) -> None:
    """Step tile zoom up or down along ``ZOOM_OPTIONS``."""
    cur_zoom = dialog.view_state.zoom
    cur_idx = min(range(len(ZOOM_OPTIONS)), key=lambda i: abs(ZOOM_OPTIONS[i] - cur_zoom))
    nxt_idx = min(max(0, cur_idx + delta), len(ZOOM_OPTIONS) - 1)
    dialog._set_zoom(ZOOM_OPTIONS[nxt_idx])


def _toggle_flag(dialog: BoutContinuumDialog) -> None:
    """Flag or unflag either the multi-selection batch or the single focused tile."""
    state = dialog.view_state
    if len(state.selected_slots) >= 2:
        any_unflagged = any(
            dialog._buffers_by_slot[s].sample.bout_index not in state.flagged_bouts
            for s in state.selected_slots
            if s in dialog._buffers_by_slot
        )
        dialog._on_batch_flag(any_unflagged)
        return
    dialog._on_tile_flag_toggled(state.selected_slot)


def _toggle_alignment(dialog: BoutContinuumDialog) -> None:
    """Toggle between 12 o'clock onset anchoring and per-frame spine-locked alignment."""
    nxt = "spine_locked" if dialog.view_state.alignment_mode == "onset_12h" else "onset_12h"
    dialog.controls_bar.set_alignment_mode(nxt)


def _toggle_sync(dialog: BoutContinuumDialog) -> None:
    """Toggle temporal alignment between peak impulse and bout onset."""
    nxt = "onset" if dialog.view_state.sync_mode == "peak_motion" else "peak_motion"
    dialog.controls_bar.set_sync_mode(nxt)


_KeyHandler = Callable[["BoutContinuumDialog"], None]
_KEY_ACTIONS: MappingProxyType[int, _KeyHandler] = MappingProxyType(
    {
        Qt.Key.Key_Escape: lambda dlg: dlg._clear_multi_selection(),
        Qt.Key.Key_Space: lambda dlg: dlg._playback_ctrl.toggle_play(),
        Qt.Key.Key_Left: lambda dlg: dlg._step_frames(-1),
        Qt.Key.Key_Right: lambda dlg: dlg._step_frames(1),
        Qt.Key.Key_PageUp: lambda dlg: dlg._step_review_page(-1),
        Qt.Key.Key_BracketLeft: lambda dlg: dlg._step_review_page(-1),
        Qt.Key.Key_PageDown: lambda dlg: dlg._step_review_page(1),
        Qt.Key.Key_BracketRight: lambda dlg: dlg._step_review_page(1),
        Qt.Key.Key_B: lambda dlg: dlg._set_blind_mode(not dlg.view_state.blind_mode),
        Qt.Key.Key_S: _toggle_alignment,
        Qt.Key.Key_T: _toggle_sync,
        Qt.Key.Key_N: lambda dlg: dlg._on_tile_neighbors_requested(dlg.view_state.selected_slot),
        Qt.Key.Key_R: lambda dlg: dlg._apply_state_refresh(
            resample_seed=dlg.view_state.resample_seed + 1
        ),
        Qt.Key.Key_F: _toggle_flag,
        Qt.Key.Key_Plus: lambda dlg: _step_zoom(dlg, 1),
        Qt.Key.Key_Equal: lambda dlg: _step_zoom(dlg, 1),
        Qt.Key.Key_Minus: lambda dlg: _step_zoom(dlg, -1),
        Qt.Key.Key_0: lambda dlg: dlg._set_zoom(1.0),
        Qt.Key.Key_Return: lambda dlg: dlg._on_tile_double_clicked(dlg.view_state.selected_slot),
        Qt.Key.Key_Enter: lambda dlg: dlg._on_tile_double_clicked(dlg.view_state.selected_slot),
    }
)


def handle_continuum_key_press(dialog: BoutContinuumDialog, event: QtGui.QKeyEvent) -> bool:
    """Dispatch Bout-Visualizer keyboard shortcuts cleanly outside active spinboxes.

    Args:
        dialog: Active :class:`BoutContinuumDialog` window.
        event: Incoming Qt key press event.

    Returns:
        ``True`` if the key event was handled and accepted, else ``False``.
    """
    if isinstance(dialog.focusWidget(), QtWidgets.QAbstractSpinBox):
        return False

    if event.matches(QtGui.QKeySequence.StandardKey.Undo):
        dialog._on_history_step(redo=False)
        event.accept()
        return True
    if event.matches(QtGui.QKeySequence.StandardKey.Redo):
        dialog._on_history_step(redo=True)
        event.accept()
        return True
    if event.matches(QtGui.QKeySequence.StandardKey.SelectAll):
        dialog._select_all_visible()
        event.accept()
        return True

    key = event.key()
    if key == Qt.Key.Key_A:
        if not event.isAutoRepeat():
            dialog._set_arena_peek(True)
        event.accept()
        return True

    handler = _KEY_ACTIONS.get(key)
    if handler is None:
        return False
    handler(dialog)
    event.accept()
    return True


def emit_show_in_bale(dialog: BoutContinuumDialog, slot_index: int) -> None:
    """Emit ``show_in_bale_requested`` with the selected slot bout location.

    Args:
        dialog: Active :class:`BoutContinuumDialog` window.
        slot_index: Zero-based tile slot index whose bout should be highlighted in BALE.
    """
    buf = dialog._buffers_by_slot.get(slot_index)
    if buf is None:
        return
    rec = buf.sample.record
    dialog.show_in_bale_requested.emit(
        rec.video, int(rec.identity), int(rec.start_frame), int(rec.end_frame)
    )


def wire_dialog_signals(dialog: BoutContinuumDialog) -> None:
    """Connect controls bar, tile grid, playback bar, and controller signals.

    Args:
        dialog: Owning :class:`BoutContinuumDialog` with child panels instantiated.
    """
    bar = dialog._controls_bar
    bar.classes_changed.connect(lambda _a, _b: dialog._on_behavior_scope_changed(reset_page=False))
    bar.view_mode_changed.connect(dialog._on_view_mode_changed)
    bar.grid_shape_changed.connect(lambda _r, _c: dialog._refresh_selection_and_clips())
    bar.focus_band_changed.connect(
        lambda v: dialog._apply_state_refresh(
            focus_band=v if v in ("border_zone", "full_spectrum", "all_classes_tour") else None
        )
    )
    bar.alignment_changed.connect(
        lambda v: dialog._apply_state_refresh(
            alignment_mode=v if v in ("onset_12h", "spine_locked") else None
        )
    )
    bar.sync_changed.connect(
        lambda v: dialog._apply_state_refresh(
            sync_mode=v if v in ("peak_motion", "onset") else None
        )
    )
    bar.scope_changed.connect(dialog._on_scope_changed)
    bar.filter_changed.connect(dialog._on_filter_changed)
    bar.lens_changed.connect(lambda v: dialog._on_metric_changed(lens_key=v))
    bar.order_changed.connect(lambda v: dialog._on_metric_changed(order_method=v))
    bar.review_behavior_changed.connect(
        lambda _b: dialog._on_behavior_scope_changed(reset_page=True)
    )
    bar.review_density_changed.connect(lambda _v: dialog._apply_state_refresh(review_page=0))
    bar.fixed_tile_size_toggled.connect(
        lambda fixed: (
            dialog._grid_panel.set_fixed_tile_size(fixed)
            if dialog._state.view_mode == "review"
            else None
        )
    )
    bar.order_reversed_toggled.connect(
        lambda checked: dialog._apply_state_refresh(review_descending=bool(checked), review_page=0)
    )
    bar.matched_twins_toggled.connect(
        lambda checked: dialog._apply_state_refresh(
            paired_order="matched_twins" if checked else "shared_axis"
        )
    )
    bar.buffer_window_changed.connect(
        lambda pre, post: dialog._apply_state_refresh(
            window_cfg=BufferWindowConfig(pre_seconds=pre, post_seconds=post)
        )
    )
    bar.zoom_changed.connect(dialog._set_zoom)
    bar.blind_toggled.connect(dialog._set_blind_mode)
    bar.arena_peek_toggled.connect(dialog._set_arena_peek)
    bar.resample_requested.connect(
        lambda: dialog._apply_state_refresh(resample_seed=dialog._state.resample_seed + 1)
    )
    bar.refresh_requested.connect(lambda: dialog._load_cohort_async(force_reload=True))

    grid = dialog._grid_panel
    grid.row_behaviors_changed.connect(
        lambda _rows: dialog._on_behavior_scope_changed(reset_page=False)
    )
    grid.tile_clicked_with_modifiers.connect(dialog._on_tile_clicked)
    grid.tile_double_clicked.connect(dialog._on_tile_double_clicked)
    grid.tile_show_in_bale_requested.connect(lambda slot: emit_show_in_bale(dialog, slot))
    grid.tile_neighbors_requested.connect(dialog._on_tile_neighbors_requested)
    grid.tile_flag_toggled.connect(dialog._on_tile_flag_toggled)
    grid.tile_copy_info_requested.connect(
        lambda slot: dialog._copy_clip_info([slot], video_only=False)
    )
    grid.tile_copy_video_name_requested.connect(
        lambda slot: dialog._copy_clip_info([slot], video_only=True)
    )
    grid.tile_relabel_requested.connect(lambda slot, cls: dialog._on_tile_edit([slot], cls))
    grid.tile_delete_requested.connect(lambda slot: dialog._on_tile_edit([slot], None))
    grid.batch_relabel_requested.connect(
        lambda cls: dialog._on_tile_edit(sorted(dialog._state.selected_slots), cls)
    )
    grid.batch_delete_requested.connect(
        lambda: dialog._on_tile_edit(sorted(dialog._state.selected_slots), None)
    )
    grid.batch_flag_requested.connect(dialog._on_batch_flag)
    grid.batch_copy_info_requested.connect(
        lambda: dialog._copy_clip_info(sorted(dialog._state.selected_slots), video_only=False)
    )
    grid.batch_copy_videos_requested.connect(
        lambda: dialog._copy_clip_info(sorted(dialog._state.selected_slots), video_only=True)
    )
    grid.select_all_requested.connect(dialog._select_all_visible)
    grid.clear_selection_requested.connect(dialog._clear_multi_selection)
    grid.undo_requested.connect(lambda: dialog._on_history_step(redo=False))
    grid.redo_requested.connect(lambda: dialog._on_history_step(redo=True))

    pbar = dialog._playback_bar
    dialog._playback_ctrl.playing_changed.connect(pbar.set_playing)
    pbar.play_toggled.connect(dialog._playback_ctrl.toggle_play)
    pbar.step_requested.connect(dialog._step_frames)
    pbar.speed_changed.connect(dialog._playback_ctrl.set_speed)
    pbar.scrub_fraction_moved.connect(dialog._playback_ctrl.scrub_fraction)
    pbar.undo_requested.connect(lambda: dialog._on_history_step(redo=False))
    pbar.redo_requested.connect(lambda: dialog._on_history_step(redo=True))
    pbar.relabel_requested.connect(
        lambda cls: dialog._on_tile_edit(sorted(dialog._state.selected_slots), cls)
    )
    pbar.clear_label_requested.connect(
        lambda: dialog._on_tile_edit(sorted(dialog._state.selected_slots), None)
    )
    pbar.flag_requested.connect(lambda: dialog._on_tile_flag_toggled(dialog._state.selected_slot))
    pbar.neighbors_requested.connect(
        lambda: dialog._on_tile_neighbors_requested(dialog._state.selected_slot)
    )
    pbar.back_from_neighbors_requested.connect(dialog._exit_neighbors_mode)
    pbar.prev_page_requested.connect(lambda: dialog._step_review_page(-1))
    pbar.next_page_requested.connect(lambda: dialog._step_review_page(1))
    pbar.jump_requested.connect(
        lambda: dialog._on_tile_double_clicked(dialog._state.selected_slot)
    )
