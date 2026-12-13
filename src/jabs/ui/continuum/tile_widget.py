"""Self-contained video tile widget for the Bout-Visualizer (BV) comparison grid."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import TileFrameBuffer

from .theme import quiet_class_color
from .tile_painter import (
    HEADER_H,
    HOVER_BORDER_COLOR,
    IDLE_BORDER_COLOR,
    SELECT_BORDER_COLOR,
    TEXT_MUTED,
    TILE_PAD,
    TILE_WELL_BG,
    TRACK_H,
    VIDEO_FRAME_BORDER,
    ZOOM_MAX,
    ZOOM_MIN,
    compute_zoom_source_rect,
    paint_header_left_zone,
    paint_header_right_zone,
    paint_timeline_track,
    short_cage_label,
)

logger = logging.getLogger(__name__)
__all__ = ["BoutTileWidget", "compute_zoom_source_rect", "quiet_class_color"]


def _playhead_x_for_bounds(
    offset_sec: float,
    track_rect: QtCore.QRect,
    t_min: float,
    t_max: float,
) -> int:
    """Compute integer playhead x position inside ``track_rect``."""
    span = max(t_max - t_min, 1e-4)
    frac = min(max((offset_sec - t_min) / span, 0.0), 1.0)
    return track_rect.left() + round(frac * track_rect.width())


class BoutTileWidget(QtWidgets.QWidget):
    """Self-contained stimulus tile rendering one aligned bout and its timeline track."""

    clicked = QtCore.Signal(int)
    clicked_with_modifiers = QtCore.Signal(int, int)
    double_clicked = QtCore.Signal(int)
    neighbors_requested = QtCore.Signal(int)
    flag_toggled = QtCore.Signal(int)
    jump_requested = QtCore.Signal(int)
    show_in_bale_requested = QtCore.Signal(int)
    copy_info_requested = QtCore.Signal(int)
    copy_video_name_requested = QtCore.Signal(int)
    relabel_requested = QtCore.Signal(int, str)
    delete_requested = QtCore.Signal(int)
    batch_relabel_requested = QtCore.Signal(str)
    batch_delete_requested = QtCore.Signal()
    batch_flag_requested = QtCore.Signal(bool)
    batch_copy_info_requested = QtCore.Signal()
    batch_copy_videos_requested = QtCore.Signal()
    select_all_requested = QtCore.Signal()
    clear_selection_requested = QtCore.Signal()
    undo_requested = QtCore.Signal()
    redo_requested = QtCore.Signal()

    def __init__(self, slot_index: int, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize an empty stimulus tile for grid position ``slot_index``.

        Args:
            slot_index: Zero-based grid slot index.
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self._slot_index = int(slot_index)
        self._buffer: TileFrameBuffer | None = None
        self._class_color = QtGui.QColor("#9CA3AF")
        self._blind = False
        self._arena_peek = False
        self._selected = False
        self._flagged = False
        self._deleted = False
        self._loading = False
        self._hovered = False
        self._show_class_badge = True
        self._row_behavior = ""
        self._zoom = 1.0
        self._relabel_targets: list[str] = []
        self._can_undo = False
        self._can_redo = False
        self._batch_selected_count = 0
        self._batch_manual_count = 0
        self._batch_any_unflagged = True
        self._offset_sec = 0.0
        self._global_min_rel_sec: float | None = None
        self._global_max_rel_sec: float | None = None
        self._frame_idx = 0
        self._image_dirty = False
        self._last_playhead_x = -1
        self._current_qimage: QtGui.QImage | None = None

        self.setMinimumSize(124, 148)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

    @property
    def slot_index(self) -> int:
        """Zero-based grid slot index."""
        return self._slot_index

    @property
    def buffer(self) -> TileFrameBuffer | None:
        """Active pre-cropped frame buffer, or ``None`` when empty."""
        return self._buffer

    @property
    def zoom(self) -> float:
        """Current zoom multiplier applied to the egocentric crop."""
        return self._zoom

    @property
    def is_loading(self) -> bool:
        """Return ``True`` when the empty tile displays the pending loading state."""
        return self._loading

    @property
    def show_class_badge(self) -> bool:
        """Return ``True`` when class dot/name badges are shown unconditionally."""
        return self._show_class_badge

    @property
    def row_behavior(self) -> str:
        """Assigned row behavior name used to suppress duplicate per-tile badges."""
        return self._row_behavior

    def set_fixed_display_size(
        self,
        fixed: bool,
        *,
        width_px: int = 220,
        height_px: int = 246,
    ) -> None:
        """Toggle between responsive fit-to-window sizing and fixed scrollable size.

        Args:
            fixed: ``True`` to enforce fixed minimum size inside a scroll container.
            width_px: Fixed tile width in pixels when ``fixed`` is ``True``.
            height_px: Fixed tile height in pixels when ``fixed`` is ``True``.
        """
        if fixed:
            self.setMinimumSize(int(width_px), int(height_px))
            self.setMaximumSize(int(width_px), int(height_px))
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Fixed,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
        else:
            self.setMinimumSize(124, 148)
            self.setMaximumSize(16777215, 16777215)
            self.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Expanding,
            )
        self.updateGeometry()

    def set_buffer(self, buffer: TileFrameBuffer | None, class_color: QtGui.QColor) -> None:
        """Assign a new bout buffer and class color to this tile.

        Args:
            buffer: Pre-cropped ``TileFrameBuffer`` or ``None`` to clear.
            class_color: Display color for the bout's class in Reveal mode.
        """
        self._buffer = buffer
        self._loading = False
        self._class_color = QtGui.QColor(class_color)
        self._frame_idx = 0
        self._last_playhead_x = -1
        self._refresh_current_image()
        self.update()

    def set_loading(self, loading: bool) -> None:
        """Mark empty tile as actively decoding clips in the background.

        Args:
            loading: True while background workers are still decoding this slot.
        """
        new_val = bool(loading) and self._buffer is None
        if self._loading != new_val:
            self._loading = new_val
            self.update()

    def update_class_visual(self, class_color: QtGui.QColor, *, deleted: bool = False) -> None:
        """Update class color and cleared state in place without altering frames.

        Args:
            class_color: Updated display color for the bout's class.
            deleted: Whether this manual bout was cleared from disk.
        """
        self._class_color = QtGui.QColor(class_color)
        self._deleted = bool(deleted)
        self.update()

    def clear_buffer(self) -> None:
        """Release the frame buffer and cached QImage immediately."""
        self._buffer = None
        self._current_qimage = None
        self._frame_idx = 0
        self._image_dirty = False
        self._deleted = False
        self._last_playhead_x = -1
        self.update()

    def set_relabel_options(
        self,
        targets: list[str],
        *,
        can_undo: bool,
        can_redo: bool,
    ) -> None:
        """Configure right-click relabel targets and Undo/Redo availability.

        Args:
            targets: Ordered class labels shown in the Relabel submenu.
            can_undo: Whether Undo is currently enabled.
            can_redo: Whether Redo is currently enabled.
        """
        self._relabel_targets = list(targets)
        self._can_undo = bool(can_undo)
        self._can_redo = bool(can_redo)

    def set_zoom(self, zoom: float) -> None:
        """Update global zoom multiplier with zero video re-decoding.

        Args:
            zoom: Global zoom multiplier clamped to ``[0.75, 3.0]``.
        """
        clamped = min(max(float(zoom), ZOOM_MIN), ZOOM_MAX)
        if abs(self._zoom - clamped) > 1e-6:
            self._zoom = clamped
            if not self.visibleRegion().isEmpty():
                self.update()

    def set_blind(self, blind: bool) -> None:
        """Toggle Blind mode (hides class colors and behavior labels).

        Args:
            blind: Whether to hide class labels and colors.
        """
        if self._blind != bool(blind):
            self._blind = bool(blind)
            self.update()

    def set_arena_peek(self, active: bool) -> None:
        """Switch between egocentric RGB crop and wider grayscale arena context.

        Args:
            active: Whether to show the wider unrotated grayscale arena crop.
        """
        if self._arena_peek != bool(active):
            self._arena_peek = bool(active)
            self._refresh_current_image()
            self.update()

    def set_selected(self, selected: bool) -> None:
        """Highlight or unhighlight the tile selection border.

        Args:
            selected: Whether this tile is currently selected.
        """
        if self._selected != bool(selected):
            self._selected = bool(selected)
            self.update()

    def set_flagged(self, flagged: bool) -> None:
        """Set or clear the observer's personal ambiguity flag on this tile.

        Args:
            flagged: Whether to show the personal border-case flag indicator.
        """
        if self._flagged != bool(flagged):
            self._flagged = bool(flagged)
            self.update()

    def set_row_context(self, *, show_class_badge: bool, row_behavior: str = "") -> None:
        """Control whether redundant per-tile class indicators are hidden in row/review modes.

        Args:
            show_class_badge: ``True`` in Continuum/Neighbors modes, ``False`` otherwise.
            row_behavior: Active behavior name assigned to this tile's row/view, if any.
        """
        new_show = bool(show_class_badge)
        new_beh = str(row_behavior)
        if self._show_class_badge != new_show or self._row_behavior != new_beh:
            self._show_class_badge = new_show
            self._row_behavior = new_beh
            self.update()

    def set_batch_menu_context(
        self,
        *,
        selected_count: int,
        manual_count: int,
        any_unflagged: bool,
    ) -> None:
        """Supply active multi-selection metadata used when right-clicking selected tiles.

        Args:
            selected_count: Number of currently selected tiles.
            manual_count: Number of selected tiles with manual labels.
            any_unflagged: Whether at least one selected tile is unflagged.
        """
        self._batch_selected_count = int(selected_count)
        self._batch_manual_count = int(manual_count)
        self._batch_any_unflagged = bool(any_unflagged)

    def _crop_rect(self) -> QtCore.QRect:
        """Compute video well geometry matching ``paintEvent``."""
        inner = self.rect().adjusted(1, 1, -1, -1)
        hdr_bottom = inner.top() + HEADER_H - 1
        track_top = inner.bottom() - TRACK_H - 3
        crop_top = hdr_bottom + 2
        crop_bottom = track_top - 3
        return QtCore.QRect(
            inner.left() + TILE_PAD,
            crop_top,
            max(10, inner.width() - 2 * TILE_PAD),
            max(10, crop_bottom - crop_top),
        )

    @staticmethod
    def _video_target_rect(crop_rect: QtCore.QRect) -> QtCore.QRect:
        """Compute centered square video rect inside ``crop_rect``."""
        side = min(crop_rect.width(), crop_rect.height())
        return QtCore.QRect(
            crop_rect.left() + (crop_rect.width() - side) // 2,
            crop_rect.top() + (crop_rect.height() - side) // 2,
            side,
            side,
        )

    def _track_rect(self) -> QtCore.QRect:
        """Compute bottom timeline geometry aligned horizontally to the square video."""
        inner = self.rect().adjusted(1, 1, -1, -1)
        target = self._video_target_rect(self._crop_rect())
        width = max(44, min(inner.width() - 2 * TILE_PAD, target.width()))
        left = target.left() + (target.width() - width) // 2
        return QtCore.QRect(left, inner.bottom() - TRACK_H - 2, width, TRACK_H)

    def set_time_bounds(self, min_rel_sec: float, max_rel_sec: float) -> None:
        """Set shared timeline bounds across all tiles for aligned playheads and spans.

        Args:
            min_rel_sec: Minimum relative timestamp across the displayed grid.
            max_rel_sec: Maximum relative timestamp across the displayed grid.
        """
        self._global_min_rel_sec = float(min_rel_sec)
        self._global_max_rel_sec = float(max_rel_sec)
        self._last_playhead_x = -1
        if not self.visibleRegion().isEmpty():
            self.update(self._track_rect().adjusted(-2, -2, 2, 2))

    def _playhead_x_for(self, offset_sec: float, track_rect: QtCore.QRect) -> int:
        """Compute integer playhead x coordinate inside ``track_rect``."""
        if (
            self._global_min_rel_sec is not None
            and self._global_max_rel_sec is not None
            and self._global_max_rel_sec > self._global_min_rel_sec
        ):
            t_min, t_max = self._global_min_rel_sec, self._global_max_rel_sec
        elif self._buffer is not None and len(self._buffer.relative_time_sec) >= 2:
            t_min = float(self._buffer.relative_time_sec[0])
            t_max = float(self._buffer.relative_time_sec[-1])
        else:
            return track_rect.left()
        return _playhead_x_for_bounds(offset_sec, track_rect, t_min, t_max)

    def set_time_offset(self, offset_sec: float) -> None:
        """Update synchronized physical time offset using dirty-rect and visibility gating.

        Args:
            offset_sec: Physical time offset in seconds relative to bout anchor.
        """
        self._offset_sec = float(offset_sec)
        if self._buffer is None or len(self._buffer.relative_time_sec) == 0:
            if self._current_qimage is not None:
                self._current_qimage = None
                self.update()
            return

        rel = self._buffer.relative_time_sec
        pos = int(np.searchsorted(rel, self._offset_sec))
        if pos <= 0:
            new_idx = 0
        elif pos >= len(rel):
            new_idx = len(rel) - 1
        else:
            prev_d = abs(self._offset_sec - float(rel[pos - 1]))
            next_d = abs(float(rel[pos]) - self._offset_sec)
            new_idx = pos - 1 if prev_d <= next_d else pos

        frame_changed = new_idx != self._frame_idx or self._current_qimage is None
        if frame_changed:
            self._frame_idx = new_idx
            self._image_dirty = True

        if self.visibleRegion().isEmpty():
            return

        if frame_changed:
            self._refresh_current_image()
            self.update()
            return

        track_rect = self._track_rect()
        new_xp = self._playhead_x_for(self._offset_sec, track_rect)
        if new_xp != self._last_playhead_x:
            self.update(track_rect.adjusted(-2, -2, 2, 2))

    def _refresh_current_image(self) -> None:
        """Build a QImage view over the active frame buffer."""
        self._image_dirty = False
        if self._buffer is None:
            self._current_qimage = None
            return
        frames = self._buffer.arena_gray if self._arena_peek else self._buffer.egocentric_rgb
        if len(frames) == 0:
            self._current_qimage = None
            return

        idx = min(max(0, self._frame_idx), len(frames) - 1)
        arr = frames[idx]
        h, w = arr.shape[:2]
        fmt = (
            QtGui.QImage.Format.Format_Grayscale8
            if self._arena_peek
            else QtGui.QImage.Format.Format_RGB888
        )
        self._current_qimage = QtGui.QImage(arr.data, w, h, int(arr.strides[0]), fmt)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Select this tile on primary mouse press, forwarding keyboard modifiers."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._slot_index)
            self.clicked_with_modifiers.emit(self._slot_index, int(event.modifiers().value))
        super().mousePressEvent(event)

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        """Subtly brighten idle border on pointer hover."""
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Restore resting hairline border when pointer leaves."""
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        """Jump to this bout in JABS on left double-click."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit(self._slot_index)
        super().mouseDoubleClickEvent(event)

    def _build_context_menu(
        self,
    ) -> tuple[QtWidgets.QMenu, Callable[[QtGui.QAction | None], None]]:
        """Construct the right-click single-bout or multi-bout batch context menu."""
        assert self._buffer is not None
        rec = self._buffer.sample.record
        menu = QtWidgets.QMenu(self)
        relabel_actions: dict[QtGui.QAction, str] = {}
        actions_map: dict[QtGui.QAction, Callable[[], None]] = {}
        in_batch = self._selected and self._batch_selected_count >= 2

        if in_batch:
            n_sel = self._batch_selected_count
            rel_menu = QtWidgets.QMenu(f"Relabel / Promote {n_sel} Selected Bouts As", menu)
            menu.addMenu(rel_menu)
            for target_cls in self._relabel_targets:
                act = rel_menu.addAction(target_cls)
                relabel_actions[act] = target_cls
            if not self._relabel_targets:
                rel_menu.setEnabled(False)

            n_man = self._batch_manual_count
            act_del = menu.addAction(f"Clear Manual Labels ({n_man} of {n_sel} Selected)")
            act_del.setEnabled(n_man > 0)
            actions_map[act_del] = self.batch_delete_requested.emit
            menu.addSeparator()
            act_undo = menu.addAction("Undo")
            act_undo.setEnabled(self._can_undo)
            act_redo = menu.addAction("Redo")
            act_redo.setEnabled(self._can_redo)
            actions_map[act_undo] = self.undo_requested.emit
            actions_map[act_redo] = self.redo_requested.emit
            menu.addSeparator()
            flag_lbl = (
                f"Flag {n_sel} Selected Bouts (F)"
                if self._batch_any_unflagged
                else f"Clear Flag on {n_sel} Selected (F)"
            )
            act_flag = menu.addAction(flag_lbl)
            actions_map[act_flag] = lambda flag_on=self._batch_any_unflagged: (
                self.batch_flag_requested.emit(flag_on)
            )
            menu.addSeparator()
            act_copy = menu.addAction(f"Copy Info for {n_sel} Selected Bouts")
            act_vids = menu.addAction(f"Copy Video Names ({n_sel} Selected)")
            actions_map[act_copy] = self.batch_copy_info_requested.emit
            actions_map[act_vids] = self.batch_copy_videos_requested.emit
            menu.addSeparator()
            act_all = menu.addAction("Select All on Page (Cmd+A)")
            act_clr = menu.addAction("Clear Selection (Esc)")
            actions_map[act_all] = self.select_all_requested.emit
            actions_map[act_clr] = self.clear_selection_requested.emit
        else:
            is_manual = rec.source == "labeled" and not self._deleted
            rel_menu = QtWidgets.QMenu("Relabel Behavior As", menu)
            menu.addMenu(rel_menu)
            for target_cls in self._relabel_targets:
                act = rel_menu.addAction(target_cls)
                if not self._blind:
                    act.setCheckable(True)
                    act.setChecked(is_manual and target_cls == rec.class_name)
                relabel_actions[act] = target_cls
            if not self._relabel_targets:
                rel_menu.setEnabled(False)

            act_delete = menu.addAction("Clear Manual Label")
            act_delete.setEnabled(is_manual)
            menu.addSeparator()
            act_undo = menu.addAction("Undo")
            act_undo.setEnabled(self._can_undo)
            act_redo = menu.addAction("Redo")
            act_redo.setEnabled(self._can_redo)
            menu.addSeparator()
            act_jump = menu.addAction("Jump to Bout in JABS (Enter)")
            act_bale = menu.addAction("Show in BALE")
            act_neigh = menu.addAction("Show Nearest Neighbors (N)")
            flag_text = "Clear Flag (F)" if self._flagged else "Flag Border Case (F)"
            act_flag = menu.addAction(flag_text)
            menu.addSeparator()
            act_copy_info = menu.addAction("Copy Bout Info")
            act_copy_video = menu.addAction("Copy Video Name")
            menu.addSeparator()
            act_all = menu.addAction("Select All on Page (Cmd+A)")
            actions_map.update(
                {
                    act_delete: lambda: self.delete_requested.emit(self._slot_index),
                    act_undo: self.undo_requested.emit,
                    act_redo: self.redo_requested.emit,
                    act_jump: lambda: self.jump_requested.emit(self._slot_index),
                    act_bale: lambda: self.show_in_bale_requested.emit(self._slot_index),
                    act_neigh: lambda: self.neighbors_requested.emit(self._slot_index),
                    act_flag: lambda: self.flag_toggled.emit(self._slot_index),
                    act_copy_info: lambda: self.copy_info_requested.emit(self._slot_index),
                    act_copy_video: lambda: self.copy_video_name_requested.emit(self._slot_index),
                    act_all: self.select_all_requested.emit,
                }
            )

        def _dispatch(chosen: QtGui.QAction | None) -> None:
            """Invoke the selected relabel or navigation menu callback."""
            if chosen is None or self._buffer is None:
                return
            if chosen in relabel_actions:
                target_cls = relabel_actions[chosen]
                if in_batch:
                    self.batch_relabel_requested.emit(target_cls)
                else:
                    self.relabel_requested.emit(self._slot_index, target_cls)
            elif chosen in actions_map:
                actions_map[chosen]()

        return menu, _dispatch

    def _show_context_menu(self, pos: QtCore.QPoint) -> None:
        """Open right-click Relabel, Clear, Undo/Redo, Copy, and Navigation menu."""
        if self._buffer is None:
            return
        menu, dispatch = self._build_context_menu()
        try:
            chosen = menu.exec(self.mapToGlobal(pos))
        finally:
            menu.deleteLater()
        dispatch(chosen)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Paint visible regions of the tile, skipping image blits on playhead-only ticks."""
        if self._image_dirty:
            self._refresh_current_image()

        dirty = event.rect()
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        inner = rect.adjusted(1, 1, -1, -1)

        hdr_rect = QtCore.QRect(inner.left(), inner.top(), inner.width(), HEADER_H)
        track_rect = self._track_rect()
        crop_rect = self._crop_rect()

        if dirty.intersects(crop_rect) or dirty == rect:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(TILE_WELL_BG)
            painter.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 3.0, 3.0)
            self._paint_video_crop(painter, crop_rect)

        if dirty.intersects(hdr_rect) or dirty == rect:
            painter.fillRect(hdr_rect, TILE_WELL_BG)
            self._paint_header(painter, hdr_rect)

        if dirty.intersects(track_rect.adjusted(-2, -2, 2, 2)) or dirty == rect:
            xp = paint_timeline_track(
                painter,
                track_rect,
                buffer=self._buffer,
                class_color=self._class_color,
                blind=self._blind,
                deleted=self._deleted,
                offset_sec=self._offset_sec,
                x_for_offset=self._playhead_x_for,
            )
            if xp is not None:
                self._last_playhead_x = xp

        if self._selected:
            painter.setPen(QtGui.QPen(SELECT_BORDER_COLOR, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(1, 1, -2, -2), 3.0, 3.0)
        else:
            border_color = HOVER_BORDER_COLOR if self._hovered else IDLE_BORDER_COLOR
            painter.setPen(QtGui.QPen(border_color, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 3.0, 3.0)

        painter.end()

    def _paint_header(self, painter: QtGui.QPainter, hdr_rect: QtCore.QRect) -> None:
        """Draw rank, bout duration, cage ID, and non-overlapping class/source cues."""
        font = QtGui.QFont(painter.font())
        font.setPointSizeF(9.0 if hdr_rect.width() < 165 else 9.5)
        painter.setFont(font)

        if self._buffer is None:
            painter.setPen(TEXT_MUTED)
            painter.drawText(
                hdr_rect.adjusted(6, 0, -6, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "--",
            )
            return

        sample = self._buffer.sample
        rec = sample.record
        relabeled_away = bool(self._row_behavior) and rec.class_name != self._row_behavior
        show_badge = (not self._blind) and (
            self._show_class_badge or self._deleted or relabeled_away
        )
        cls_tag = "Cleared" if self._deleted else rec.class_name
        dot_color = (
            TEXT_MUTED
            if self._deleted
            else quiet_class_color(self._class_color, surface=TILE_WELL_BG)
        )
        right_limit_x = paint_header_right_zone(
            painter,
            hdr_rect,
            flagged=self._flagged,
            show_pred_pill=(not self._blind and not self._deleted and rec.source == "predicted"),
            show_badge=show_badge,
            class_tag=cls_tag,
            dot_color=dot_color,
            deleted=self._deleted,
        )
        dur_sec = rec.duration_frames / max(self._buffer.actual_fps, 1.0)
        paint_header_left_zone(
            painter,
            hdr_rect,
            right_limit_x=right_limit_x,
            rank=sample.rank,
            dur_sec=dur_sec,
            cage_str=short_cage_label(rec.video),
            identity=rec.identity,
        )

    def _paint_video_crop(self, painter: QtGui.QPainter, crop_rect: QtCore.QRect) -> None:
        """Render the current centered animal image using instant QRectF zoom."""
        if self._current_qimage is None:
            painter.setPen(TEXT_MUTED)
            msg = "Loading..." if self._loading else "No bout"
            painter.drawText(crop_rect, Qt.AlignmentFlag.AlignCenter, msg)
            return

        sq = self._video_target_rect(crop_rect)
        target = QtCore.QRectF(
            float(sq.left()), float(sq.top()), float(sq.width()), float(sq.height())
        )
        img_w = self._current_qimage.width()
        img_h = self._current_qimage.height()
        if self._arena_peek:
            src_rect = QtCore.QRectF(0.0, 0.0, float(img_w), float(img_h))
        else:
            src_rect = compute_zoom_source_rect(img_w, img_h, self._zoom)

        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(target, self._current_qimage, src_rect)
        painter.setPen(QtGui.QPen(VIDEO_FRAME_BORDER, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(sq.adjusted(0, 0, -1, -1))
