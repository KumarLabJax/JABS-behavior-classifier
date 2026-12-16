"""Dynamic Y x X scrollable tile grid and row-behavior selector strip for BV."""

from __future__ import annotations

import logging
from collections.abc import Callable
from collections.abc import Set as AbstractSet

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import ALL_BEHAVIORS_KEY, TileFrameBuffer

from .row_tab import VerticalRowTab, default_row_color
from .tile_widget import BoutTileWidget

logger = logging.getLogger(__name__)
__all__ = ["ContinuumGridPanel", "VerticalRowTab"]


class ContinuumGridPanel(QtWidgets.QWidget):
    """Scrollable Y x X tile grid with an optional left Y-axis behavior selector strip."""

    row_behaviors_changed = QtCore.Signal(list)
    tile_clicked = QtCore.Signal(int)
    tile_clicked_with_modifiers = QtCore.Signal(int, int)
    tile_double_clicked = QtCore.Signal(int)
    tile_show_in_bale_requested = QtCore.Signal(int)
    tile_neighbors_requested = QtCore.Signal(int)
    tile_flag_toggled = QtCore.Signal(int)
    tile_copy_info_requested = QtCore.Signal(int)
    tile_copy_video_name_requested = QtCore.Signal(int)
    tile_relabel_requested = QtCore.Signal(int, str)
    tile_delete_requested = QtCore.Signal(int)
    batch_relabel_requested = QtCore.Signal(str)
    batch_delete_requested = QtCore.Signal()
    batch_flag_requested = QtCore.Signal(bool)
    batch_copy_info_requested = QtCore.Signal()
    batch_copy_videos_requested = QtCore.Signal()
    select_all_requested = QtCore.Signal()
    clear_selection_requested = QtCore.Signal()
    undo_requested = QtCore.Signal()
    redo_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize the grid container with default 2x5 layout.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._n_rows = 2
        self._n_cols = 5
        self._show_row_selectors = False
        self._show_class_badges = True
        self._active_single_behavior = ""
        self._fixed_tile_size = False
        self._available_classes: list[str] = []
        self._class_counts: dict[str, int] = {}
        self._color_for_class: Callable[[str], QtGui.QColor] = default_row_color
        self._row_behaviors: list[str] = []
        self._tiles: list[BoutTileWidget] = []
        self._row_tabs: list[VerticalRowTab] = []
        self._zoom = 1.0
        self._blind = False
        self._arena_peek = False
        self._relabel_targets: list[str] = []
        self._can_undo = False
        self._can_redo = False

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(4)

        self._axis_banner = QtWidgets.QLabel("Loading cohort...", self)
        self._axis_banner.setObjectName("continuumAxisBanner")
        self._axis_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self._axis_banner)

        self._scroll = QtWidgets.QScrollArea(self)
        self._scroll.setObjectName("continuumScrollArea")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

        self._grid_host = QtWidgets.QWidget(self._scroll)
        self._grid_layout = QtWidgets.QGridLayout(self._grid_host)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(4)

        self._scroll.setWidget(self._grid_host)
        root.addWidget(self._scroll, 1)

        self._rebuild_grid(2, 5)

    @property
    def n_rows(self) -> int:
        """Current number of rows on the Y axis."""
        return self._n_rows

    @property
    def n_cols(self) -> int:
        """Current number of clips per row on the X axis."""
        return self._n_cols

    @property
    def tiles(self) -> list[BoutTileWidget]:
        """Return active tile widgets in row-major order."""
        return list(self._tiles)

    @property
    def row_tabs(self) -> list[VerticalRowTab]:
        """Return vertical row selector tabs in top-to-bottom row order."""
        return list(self._row_tabs)

    @property
    def is_fixed_tile_size(self) -> bool:
        """Return ``True`` when tiles use fixed scrollable dimensions."""
        return self._fixed_tile_size

    def row_behaviors(self) -> list[str]:
        """Return ordered Y-axis class names currently chosen in the row selectors.

        Returns:
            List of ``n_rows`` behavior names.
        """
        return list(self._row_behaviors[: self._n_rows])

    def set_axis_banner(self, text: str) -> None:
        """Set the directional transition banner text above the grid.

        Args:
            text: Concise banner description.
        """
        self._axis_banner.setText(text)

    def set_axis_banner_visible(self, visible: bool) -> None:
        """Show or hide the top directional axis banner above the grid.

        Args:
            visible: ``True`` to display the directional header strip.
        """
        self._axis_banner.setVisible(bool(visible))

    def set_fixed_tile_size(self, fixed: bool) -> None:
        """Toggle fixed scrollable tile size vs responsive fit-to-window scaling.

        Args:
            fixed: ``True`` to lock tiles to ``220 x 246`` px inside the scroll area.
        """
        eff_fixed = bool(fixed)
        if self._fixed_tile_size == eff_fixed:
            return
        self._fixed_tile_size = eff_fixed
        for tile in self._tiles:
            tile.set_fixed_display_size(self._fixed_tile_size)
        self._grid_host.adjustSize()

    def set_review_context(self, *, active: bool, behavior: str = "") -> None:
        """Suppress redundant behavior badges across single-behavior Review tiles.

        Args:
            active: ``True`` when Review Mode is active.
            behavior: Selected behavior under review, or ``ALL_BEHAVIORS_KEY`` when mixed.
        """
        is_mixed_all = bool(active) and behavior == ALL_BEHAVIORS_KEY
        self._show_class_badges = (not bool(active)) or is_mixed_all
        self._active_single_behavior = "" if is_mixed_all else (str(behavior) if active else "")
        self._refresh_tile_row_contexts()

    def set_row_selectors_visible(self, visible: bool) -> None:
        """Show vertical row selectors and hide top banner when in Behavior Grid mode.

        Args:
            visible: ``True`` in Behavior Grid mode, ``False`` in Review/Continuum/Neighbors.
        """
        self._show_row_selectors = bool(visible)
        self._axis_banner.setVisible(not self._show_row_selectors)
        for tab in self._row_tabs:
            tab.setVisible(self._show_row_selectors)
        self._refresh_row_tab_visuals()

    def set_available_classes(self, classes: list[str]) -> None:
        """Update available class choices for all row behavior selectors.

        Args:
            classes: Ordered list of available behavior names.
        """
        self._available_classes = list(classes)
        self._sync_row_tabs()

    def set_class_metadata(
        self,
        class_counts: dict[str, int],
        color_for_class: Callable[[str], QtGui.QColor],
    ) -> None:
        """Provide cohort class counts and accent colors for vertical row rails.

        Args:
            class_counts: Map of class name to available bout count.
            color_for_class: Lookup returning dark-safe ``QColor`` for a class name.
        """
        self._class_counts = dict(class_counts)
        self._color_for_class = color_for_class
        self._refresh_row_tab_visuals()

    def set_grid_shape(self, n_rows: int, n_cols: int) -> None:
        """Rebuild the grid when ``(n_rows, n_cols)`` changes.

        Args:
            n_rows: Number of rows on the Y axis (``1..6``).
            n_cols: Number of clip columns on the X axis (``2..16``).
        """
        eff_r = min(max(1, int(n_rows)), 6)
        eff_c = min(max(2, int(n_cols)), 16)
        if eff_r == self._n_rows and eff_c == self._n_cols:
            return
        self._rebuild_grid(eff_r, eff_c)

    def select_row_behavior(self, row: int, behavior: str) -> None:
        """Programmatically select a behavior for ``row`` and emit row update.

        Args:
            row: Zero-based row index.
            behavior: Target behavior class name.
        """
        self._on_row_behavior_selected(row, behavior)

    def _rebuild_grid(self, n_rows: int, n_cols: int) -> None:
        """Safely tear down and recreate tile widgets and column-0 vertical row tabs."""
        self.setUpdatesEnabled(False)
        try:
            for tile in self._tiles:
                tile.clear_buffer()
                tile.hide()
                self._grid_layout.removeWidget(tile)
                tile.setParent(None)
                tile.deleteLater()
            self._tiles.clear()

            for tab in self._row_tabs:
                tab.hide()
                self._grid_layout.removeWidget(tab)
                tab.setParent(None)
                tab.deleteLater()
            self._row_tabs.clear()

            for col in range(max(1, self._n_cols + 1)):
                self._grid_layout.setColumnStretch(col, 0)
            for row in range(self._n_rows):
                self._grid_layout.setRowStretch(row, 0)

            self._n_rows = n_rows
            self._n_cols = n_cols

            self._grid_layout.setColumnStretch(0, 0)
            for c in range(n_cols):
                self._grid_layout.setColumnStretch(c + 1, 1)

            for r in range(n_rows):
                self._grid_layout.setRowStretch(r, 1)
                tab = VerticalRowTab(r, self._grid_host)
                tab.setVisible(self._show_row_selectors)
                tab.behavior_selected.connect(self._on_row_behavior_selected)
                self._row_tabs.append(tab)
                self._grid_layout.addWidget(tab, r, 0)

                for c in range(n_cols):
                    slot = r * n_cols + c
                    tile = BoutTileWidget(slot, self._grid_host)
                    tile.set_fixed_display_size(self._fixed_tile_size)
                    tile.set_zoom(self._zoom)
                    tile.set_blind(self._blind)
                    tile.set_arena_peek(self._arena_peek)
                    tile.set_relabel_options(
                        self._relabel_targets,
                        can_undo=self._can_undo,
                        can_redo=self._can_redo,
                    )
                    tile.clicked.connect(self.tile_clicked)
                    tile.clicked_with_modifiers.connect(self.tile_clicked_with_modifiers)
                    tile.double_clicked.connect(self.tile_double_clicked)
                    tile.neighbors_requested.connect(self.tile_neighbors_requested)
                    tile.flag_toggled.connect(self.tile_flag_toggled)
                    tile.jump_requested.connect(self.tile_double_clicked)
                    tile.show_in_bale_requested.connect(self.tile_show_in_bale_requested)
                    tile.copy_info_requested.connect(self.tile_copy_info_requested)
                    tile.copy_video_name_requested.connect(self.tile_copy_video_name_requested)
                    tile.relabel_requested.connect(self.tile_relabel_requested)
                    tile.delete_requested.connect(self.tile_delete_requested)
                    tile.batch_relabel_requested.connect(self.batch_relabel_requested)
                    tile.batch_delete_requested.connect(self.batch_delete_requested)
                    tile.batch_flag_requested.connect(self.batch_flag_requested)
                    tile.batch_copy_info_requested.connect(self.batch_copy_info_requested)
                    tile.batch_copy_videos_requested.connect(self.batch_copy_videos_requested)
                    tile.select_all_requested.connect(self.select_all_requested)
                    tile.clear_selection_requested.connect(self.clear_selection_requested)
                    tile.undo_requested.connect(self.undo_requested)
                    tile.redo_requested.connect(self.redo_requested)
                    self._tiles.append(tile)
                    self._grid_layout.addWidget(tile, r, c + 1)

            self._sync_row_tabs()
        finally:
            self.setUpdatesEnabled(True)

    def _sync_row_tabs(self) -> None:
        """Assign defaults for row behaviors and update vertical row tabs cleanly."""
        classes = self._available_classes
        new_rows: list[str] = []
        for r in range(self._n_rows):
            prev = self._row_behaviors[r] if r < len(self._row_behaviors) else None
            chosen = ""
            if classes:
                chosen = prev if prev in classes else classes[r % len(classes)]
            new_rows.append(chosen)
        self._row_behaviors = new_rows
        self._refresh_row_tab_visuals()

    def _refresh_tile_row_contexts(self) -> None:
        """Push active badge visibility context to every tile widget."""
        if self._show_row_selectors:
            for r in range(self._n_rows):
                beh = self._row_behaviors[r] if r < len(self._row_behaviors) else ""
                start_slot = r * self._n_cols
                for c in range(self._n_cols):
                    slot = start_slot + c
                    if 0 <= slot < len(self._tiles):
                        self._tiles[slot].set_row_context(
                            show_class_badge=False,
                            row_behavior=beh,
                        )
            return
        for tile in self._tiles:
            tile.set_row_context(
                show_class_badge=self._show_class_badges,
                row_behavior=self._active_single_behavior,
            )

    def _refresh_row_tab_visuals(self) -> None:
        """Update accent colors, non-overlapping slice tags, and menus on vertical rails."""
        totals: dict[str, int] = {}
        for beh in self._row_behaviors:
            if beh:
                totals[beh] = totals.get(beh, 0) + 1
        seen: dict[str, int] = {}
        for r, tab in enumerate(self._row_tabs):
            beh = self._row_behaviors[r] if r < len(self._row_behaviors) else ""
            occ = seen.get(beh, 0)
            seen[beh] = occ + 1
            if beh and totals.get(beh, 0) > 1:
                start_idx = occ * self._n_cols + 1
                end_idx = (occ + 1) * self._n_cols
                total_cnt = self._class_counts.get(beh)
                if total_cnt is not None and total_cnt > 0:
                    slice_txt = (
                        "0" if start_idx > total_cnt else f"{start_idx}-{min(end_idx, total_cnt)}"
                    )
                else:
                    slice_txt = f"{start_idx}-{end_idx}"
            else:
                slice_txt = ""
            tab.set_row_data(
                behavior_name=beh,
                slice_suffix=slice_txt,
                accent_color=self._color_for_class(beh) if beh else default_row_color(""),
                available_classes=self._available_classes,
                class_counts=self._class_counts,
                color_for_class=self._color_for_class,
                blind=self._blind,
            )
        self._refresh_tile_row_contexts()

    def _on_row_behavior_selected(self, row: int, behavior: str) -> None:
        """Update chosen behavior for ``row`` and emit full row behavior list."""
        if 0 <= row < len(self._row_tabs):
            while len(self._row_behaviors) < len(self._row_tabs):
                self._row_behaviors.append("")
            self._row_behaviors[row] = behavior
            self._refresh_row_tab_visuals()
            self.row_behaviors_changed.emit(self.row_behaviors())

    def set_all_loading(self, loading: bool) -> None:
        """Toggle pending loading indicator across all empty tiles.

        Args:
            loading: True while background workers are decoding tiles.
        """
        for tile in self._tiles:
            tile.set_loading(loading)

    def apply_partial_buffers(
        self,
        buffers: list[TileFrameBuffer],
        *,
        color_for_class: Callable[[str], QtGui.QColor],
        flagged_bouts: AbstractSet[int],
        deleted_bouts: AbstractSet[int],
    ) -> dict[int, TileFrameBuffer]:
        """Bind a completed batch of tile buffers in place without clearing sibling tiles.

        Args:
            buffers: Newly decoded ``TileFrameBuffer`` items ready for display.
            color_for_class: Lookup returning ``QColor`` for a class name.
            flagged_bouts: Set of user-flagged ``bout_index`` values.
            deleted_bouts: Set of deleted manual ``bout_id`` values.

        Returns:
            Dictionary mapping updated tile ``slot_index`` to ``TileFrameBuffer``.
        """
        by_slot: dict[int, TileFrameBuffer] = {}
        for buf in buffers:
            r = buf.sample.grid_row
            c = buf.sample.grid_col
            if not (0 <= r < self._n_rows and 0 <= c < self._n_cols):
                continue
            slot = r * self._n_cols + c
            if 0 <= slot < len(self._tiles):
                tile = self._tiles[slot]
                rec = buf.sample.record
                tile.set_buffer(buf, color_for_class(rec.class_name))
                tile.set_flagged(buf.sample.bout_index in flagged_bouts)
                tile.update_class_visual(
                    color_for_class(rec.class_name),
                    deleted=rec.bout_id in deleted_bouts,
                )
                by_slot[slot] = buf
        return by_slot

    def apply_buffers(
        self,
        buffers: list[TileFrameBuffer],
        *,
        color_for_class: Callable[[str], QtGui.QColor],
        flagged_bouts: AbstractSet[int],
        deleted_bouts: AbstractSet[int],
    ) -> dict[int, TileFrameBuffer]:
        """Place extracted buffers by ``(grid_row, grid_col)`` and return slot mapping.

        Args:
            buffers: Extracted ``TileFrameBuffer`` list.
            color_for_class: Lookup returning ``QColor`` for a class name.
            flagged_bouts: Set of user-flagged ``bout_index`` values.
            deleted_bouts: Set of deleted manual ``bout_id`` values.

        Returns:
            Dictionary mapping active tile ``slot_index`` to ``TileFrameBuffer``.
        """
        for tile in self._tiles:
            tile.clear_buffer()

        return self.apply_partial_buffers(
            buffers,
            color_for_class=color_for_class,
            flagged_bouts=flagged_bouts,
            deleted_bouts=deleted_bouts,
        )

    def set_relabel_options(
        self,
        targets: list[str],
        *,
        can_undo: bool,
        can_redo: bool,
    ) -> None:
        """Update right-click relabel targets and Undo/Redo state across all tiles.

        Args:
            targets: Ordered class names available for relabeling.
            can_undo: Whether Undo is available.
            can_redo: Whether Redo is available.
        """
        self._relabel_targets = list(targets)
        self._can_undo = bool(can_undo)
        self._can_redo = bool(can_redo)
        for tile in self._tiles:
            tile.set_relabel_options(targets, can_undo=can_undo, can_redo=can_redo)

    def set_time_bounds(self, min_rel_sec: float, max_rel_sec: float) -> None:
        """Broadcast shared timeline bounds so playheads and t=0 align across tiles.

        Args:
            min_rel_sec: Minimum relative time offset in seconds.
            max_rel_sec: Maximum relative time offset in seconds.
        """
        for tile in self._tiles:
            tile.set_time_bounds(min_rel_sec, max_rel_sec)

    def set_selection_state(
        self,
        selected_slots: AbstractSet[int],
        *,
        manual_count: int = 0,
        any_unflagged: bool = True,
    ) -> None:
        """Apply multi-selection borders and batch right-click context across all tiles.

        Args:
            selected_slots: Active selected slot indices.
            manual_count: Count of selected tiles currently carrying manual labels.
            any_unflagged: Whether any selected tile lacks a border-case flag.
        """
        sel_set = frozenset(selected_slots)
        n_sel = len(sel_set)
        for slot, tile in enumerate(self._tiles):
            tile.set_selected(slot in sel_set and tile.buffer is not None)
            tile.set_batch_menu_context(
                selected_count=n_sel,
                manual_count=manual_count,
                any_unflagged=any_unflagged,
            )

    def set_time_offset(self, offset_sec: float, selected_slots: AbstractSet[int] | int) -> None:
        """Broadcast physical playhead offset and selection highlights across tiles.

        Args:
            offset_sec: Physical time offset in seconds relative to bout anchor.
            selected_slots: Active selected slot index or set of slot indices.
        """
        sel_set = (
            {selected_slots}
            if (isinstance(selected_slots, int) and selected_slots >= 0)
            else (frozenset() if isinstance(selected_slots, int) else frozenset(selected_slots))
        )
        for slot, tile in enumerate(self._tiles):
            tile.set_selected(slot in sel_set and tile.buffer is not None)
            tile.set_time_offset(offset_sec)

    def set_zoom(self, zoom: float) -> None:
        """Apply global zoom multiplier across all tiles immediately.

        Args:
            zoom: Global zoom multiplier in ``[0.75, 3.0]``.
        """
        self._zoom = float(zoom)
        for tile in self._tiles:
            tile.set_zoom(self._zoom)

    def set_blind(self, blind: bool) -> None:
        """Toggle Blind mode across all tiles and vertical row tabs.

        Args:
            blind: Whether to hide class labels and colors.
        """
        self._blind = bool(blind)
        self._refresh_row_tab_visuals()
        for tile in self._tiles:
            tile.set_blind(self._blind)

    def set_arena_peek(self, active: bool) -> None:
        """Toggle Arena Context Peek across all tiles.

        Args:
            active: Whether to show wider grayscale arena context.
        """
        self._arena_peek = bool(active)
        for tile in self._tiles:
            tile.set_arena_peek(self._arena_peek)

    def find_slot_for_bout_id(self, bout_id: int) -> int | None:
        """Return tile slot currently holding ``bout_id``, or ``None``.

        Args:
            bout_id: Unique ``BoutRecord.bout_id`` to locate.

        Returns:
            Matching slot index, or ``None`` if not currently displayed.
        """
        for slot, tile in enumerate(self._tiles):
            if tile.buffer is not None and tile.buffer.sample.record.bout_id == bout_id:
                return slot
        return None

    def clear_all(self) -> None:
        """Release all tile frame buffers immediately."""
        for tile in self._tiles:
            tile.clear_buffer()
