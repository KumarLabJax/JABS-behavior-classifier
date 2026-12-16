"""Keyboard shortcut dispatcher and signal wiring for Bout-Visualizer (BV)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import BufferWindowConfig

from .controls import ContinuumControlsBar
from .grid_panel import ContinuumGridPanel
from .playback_bar import ContinuumPlaybackBar
from .playback_controller import PlaybackController

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContinuumKeyHandlers:
    """Public callback bundle decoupling key bindings from ``BoutContinuumDialog``."""

    undo: Callable[[], None]
    redo: Callable[[], None]
    select_all: Callable[[], None]
    clear_selection: Callable[[], None]
    set_arena_peek: Callable[[bool], None]
    toggle_play: Callable[[], None]
    step_frames: Callable[[int], None]
    step_page: Callable[[int], None]
    toggle_blind: Callable[[], None]
    toggle_alignment: Callable[[], None]
    toggle_sync: Callable[[], None]
    show_neighbors: Callable[[], None]
    resample: Callable[[], None]
    toggle_flag: Callable[[], None]
    step_zoom: Callable[[int], None]
    reset_zoom: Callable[[], None]
    jump_to_selected: Callable[[], None]


@dataclass(frozen=True)
class ContinuumSignalHandlers:
    """Public callback bundle decoupling signal wiring from ``BoutContinuumDialog``."""

    on_behavior_scope_changed: Callable[[bool], None]
    on_view_mode_changed: Callable[[str], None]
    refresh_selection_and_clips: Callable[[], None]
    apply_state_refresh: Callable[..., None]
    on_scope_changed: Callable[[str], None]
    on_filter_changed: Callable[[str], None]
    on_metric_changed: Callable[[str | None, str | None], None]
    on_fixed_tile_size_toggled: Callable[[bool], None]
    on_resample_requested: Callable[[], None]
    on_refresh_requested: Callable[[], None]
    on_tile_clicked: Callable[[int, int], None]
    on_tile_double_clicked: Callable[[int], None]
    on_show_in_bale: Callable[[int], None]
    on_tile_neighbors: Callable[[int], None]
    on_tile_flag: Callable[[int], None]
    on_zoom_changed: Callable[[float], None]
    on_blind_toggled: Callable[[bool], None]
    on_arena_peek_toggled: Callable[[bool], None]
    copy_clip_info: Callable[[list[int], bool], None]
    on_tile_edit: Callable[[list[int], str | None], None]
    batch_slots: Callable[[], list[int]]
    on_batch_flag: Callable[[bool], None]
    select_all_visible: Callable[[], None]
    clear_multi_selection: Callable[[], None]
    on_history_step: Callable[[bool], None]
    toggle_play: Callable[[], None]
    step_frames: Callable[[int], None]
    set_speed: Callable[[float], None]
    scrub_fraction: Callable[[float], None]
    selected_slot: Callable[[], int]
    exit_neighbors_mode: Callable[[], None]
    step_review_page: Callable[[int], None]


_KeyHandler = Callable[[ContinuumKeyHandlers], None]
_KEY_ACTIONS: MappingProxyType[int, _KeyHandler] = MappingProxyType(
    {
        Qt.Key.Key_Escape: lambda h: h.clear_selection(),
        Qt.Key.Key_Space: lambda h: h.toggle_play(),
        Qt.Key.Key_Left: lambda h: h.step_frames(-1),
        Qt.Key.Key_Right: lambda h: h.step_frames(1),
        Qt.Key.Key_PageUp: lambda h: h.step_page(-1),
        Qt.Key.Key_BracketLeft: lambda h: h.step_page(-1),
        Qt.Key.Key_PageDown: lambda h: h.step_page(1),
        Qt.Key.Key_BracketRight: lambda h: h.step_page(1),
        Qt.Key.Key_B: lambda h: h.toggle_blind(),
        Qt.Key.Key_S: lambda h: h.toggle_alignment(),
        Qt.Key.Key_T: lambda h: h.toggle_sync(),
        Qt.Key.Key_N: lambda h: h.show_neighbors(),
        Qt.Key.Key_R: lambda h: h.resample(),
        Qt.Key.Key_F: lambda h: h.toggle_flag(),
        Qt.Key.Key_Plus: lambda h: h.step_zoom(1),
        Qt.Key.Key_Equal: lambda h: h.step_zoom(1),
        Qt.Key.Key_Minus: lambda h: h.step_zoom(-1),
        Qt.Key.Key_0: lambda h: h.reset_zoom(),
        Qt.Key.Key_Return: lambda h: h.jump_to_selected(),
        Qt.Key.Key_Enter: lambda h: h.jump_to_selected(),
    }
)


def handle_continuum_key_press(
    focus_widget: QtWidgets.QWidget | None,
    handlers: ContinuumKeyHandlers,
    event: QtGui.QKeyEvent,
) -> bool:
    """Dispatch Bout-Visualizer keyboard shortcuts cleanly outside active spinboxes.

    Args:
        focus_widget: Currently focused child widget inside the dialog, if any.
        handlers: Public callback bundle for executing shortcut actions.
        event: Incoming Qt key press event.

    Returns:
        ``True`` if the key event was handled and accepted, else ``False``.
    """
    if isinstance(focus_widget, QtWidgets.QAbstractSpinBox):
        return False

    if event.matches(QtGui.QKeySequence.StandardKey.Undo):
        handlers.undo()
        event.accept()
        return True
    if event.matches(QtGui.QKeySequence.StandardKey.Redo):
        handlers.redo()
        event.accept()
        return True
    if event.matches(QtGui.QKeySequence.StandardKey.SelectAll):
        handlers.select_all()
        event.accept()
        return True

    key = event.key()
    if key == Qt.Key.Key_A:
        if not event.isAutoRepeat():
            handlers.set_arena_peek(True)
        event.accept()
        return True

    handler = _KEY_ACTIONS.get(key)
    if handler is None:
        return False
    handler(handlers)
    event.accept()
    return True


def wire_dialog_signals(
    controls_bar: ContinuumControlsBar,
    grid_panel: ContinuumGridPanel,
    playback_bar: ContinuumPlaybackBar,
    playback_ctrl: PlaybackController,
    handlers: ContinuumSignalHandlers,
) -> None:
    """Connect controls bar, tile grid, playback bar, and controller signals.

    Args:
        controls_bar: Top toolbar widget.
        grid_panel: Tile grid container widget.
        playback_bar: Bottom playback and Review pager strip.
        playback_ctrl: Synchronized playback timer controller.
        handlers: Public callback bundle invoked by panel signals.
    """
    controls_bar.classes_changed.connect(lambda _a, _b: handlers.on_behavior_scope_changed(False))
    controls_bar.view_mode_changed.connect(handlers.on_view_mode_changed)
    controls_bar.grid_shape_changed.connect(lambda _r, _c: handlers.refresh_selection_and_clips())
    controls_bar.focus_band_changed.connect(
        lambda v: handlers.apply_state_refresh(
            focus_band=v if v in ("border_zone", "full_spectrum", "all_classes_tour") else None
        )
    )
    controls_bar.alignment_changed.connect(
        lambda v: handlers.apply_state_refresh(
            alignment_mode=v if v in ("onset_12h", "spine_locked") else None
        )
    )
    controls_bar.sync_changed.connect(
        lambda v: handlers.apply_state_refresh(
            sync_mode=v if v in ("peak_motion", "onset") else None
        )
    )
    controls_bar.scope_changed.connect(handlers.on_scope_changed)
    controls_bar.filter_changed.connect(handlers.on_filter_changed)
    controls_bar.lens_changed.connect(lambda v: handlers.on_metric_changed(v, None))
    controls_bar.order_changed.connect(lambda v: handlers.on_metric_changed(None, v))
    controls_bar.review_behavior_changed.connect(
        lambda _b: handlers.on_behavior_scope_changed(True)
    )
    controls_bar.review_density_changed.connect(
        lambda _v: handlers.apply_state_refresh(review_page=0)
    )
    controls_bar.fixed_tile_size_toggled.connect(handlers.on_fixed_tile_size_toggled)
    controls_bar.order_reversed_toggled.connect(
        lambda checked: handlers.apply_state_refresh(
            review_descending=bool(checked), review_page=0
        )
    )
    controls_bar.matched_twins_toggled.connect(
        lambda checked: handlers.apply_state_refresh(
            paired_order="matched_twins" if checked else "shared_axis"
        )
    )
    controls_bar.buffer_window_changed.connect(
        lambda pre, post: handlers.apply_state_refresh(
            window_cfg=BufferWindowConfig(pre_seconds=pre, post_seconds=post)
        )
    )
    controls_bar.zoom_changed.connect(handlers.on_zoom_changed)
    controls_bar.blind_toggled.connect(handlers.on_blind_toggled)
    controls_bar.arena_peek_toggled.connect(handlers.on_arena_peek_toggled)
    controls_bar.resample_requested.connect(handlers.on_resample_requested)
    controls_bar.refresh_requested.connect(handlers.on_refresh_requested)

    grid_panel.row_behaviors_changed.connect(
        lambda _rows: handlers.on_behavior_scope_changed(False)
    )
    grid_panel.tile_clicked_with_modifiers.connect(handlers.on_tile_clicked)
    grid_panel.tile_double_clicked.connect(handlers.on_tile_double_clicked)
    grid_panel.tile_show_in_bale_requested.connect(handlers.on_show_in_bale)
    grid_panel.tile_neighbors_requested.connect(handlers.on_tile_neighbors)
    grid_panel.tile_flag_toggled.connect(handlers.on_tile_flag)
    grid_panel.tile_copy_info_requested.connect(
        lambda slot: handlers.copy_clip_info([slot], False)
    )
    grid_panel.tile_copy_video_name_requested.connect(
        lambda slot: handlers.copy_clip_info([slot], True)
    )
    grid_panel.tile_relabel_requested.connect(lambda slot, cls: handlers.on_tile_edit([slot], cls))
    grid_panel.tile_delete_requested.connect(lambda slot: handlers.on_tile_edit([slot], None))
    grid_panel.batch_relabel_requested.connect(
        lambda cls: handlers.on_tile_edit(handlers.batch_slots(), cls)
    )
    grid_panel.batch_delete_requested.connect(
        lambda: handlers.on_tile_edit(handlers.batch_slots(), None)
    )
    grid_panel.batch_flag_requested.connect(handlers.on_batch_flag)
    grid_panel.batch_copy_info_requested.connect(
        lambda: handlers.copy_clip_info(handlers.batch_slots(), False)
    )
    grid_panel.batch_copy_videos_requested.connect(
        lambda: handlers.copy_clip_info(handlers.batch_slots(), True)
    )
    grid_panel.select_all_requested.connect(handlers.select_all_visible)
    grid_panel.clear_selection_requested.connect(handlers.clear_multi_selection)
    grid_panel.undo_requested.connect(lambda: handlers.on_history_step(False))
    grid_panel.redo_requested.connect(lambda: handlers.on_history_step(True))

    playback_ctrl.playing_changed.connect(playback_bar.set_playing)
    playback_bar.play_toggled.connect(handlers.toggle_play)
    playback_bar.step_requested.connect(handlers.step_frames)
    playback_bar.speed_changed.connect(handlers.set_speed)
    playback_bar.scrub_fraction_moved.connect(handlers.scrub_fraction)
    playback_bar.undo_requested.connect(lambda: handlers.on_history_step(False))
    playback_bar.redo_requested.connect(lambda: handlers.on_history_step(True))
    playback_bar.relabel_requested.connect(
        lambda cls: handlers.on_tile_edit(handlers.batch_slots(), cls)
    )
    playback_bar.clear_label_requested.connect(
        lambda: handlers.on_tile_edit(handlers.batch_slots(), None)
    )
    playback_bar.flag_requested.connect(lambda: handlers.on_tile_flag(handlers.selected_slot()))
    playback_bar.neighbors_requested.connect(
        lambda: handlers.on_tile_neighbors(handlers.selected_slot())
    )
    playback_bar.back_from_neighbors_requested.connect(handlers.exit_neighbors_mode)
    playback_bar.prev_page_requested.connect(lambda: handlers.step_review_page(-1))
    playback_bar.next_page_requested.connect(lambda: handlers.step_review_page(1))
    playback_bar.jump_requested.connect(
        lambda: handlers.on_tile_double_clicked(handlers.selected_slot())
    )
