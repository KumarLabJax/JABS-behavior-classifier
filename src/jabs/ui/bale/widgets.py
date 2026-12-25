"""Modular UI subcomponents and layout helpers for the BALE explorer dialog."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.ui.bale.theme import (
    BORDER_HAIRLINE,
    BORDER_INNER,
    CHIP_BTN_QSS,
    CLOSEST_BOUTS_PANEL_QSS,
    CLOSEST_BOUTS_TABLE_QSS,
    DETAILS_BTN_QSS,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    OVERLAY_CARD_QSS,
    OVERLAY_ICON_QSS,
    OVERLAY_SEG_QSS,
    PLAY_CLIP_QUIET_CSS,
    PLUM_TAG_TEXT,
    RESET_CHIP_BTN_QSS,
    SECONDARY_ACTION_BTN_QSS,
    SETTINGS_BTN_QSS,
    TRIAGE_CARD_PANEL_QSS,
    UNBIASED_ACTION_BTN_QSS,
    IssueSeverity,
    diagnosis_banner_qss,
    make_chip_button,
    make_color_dot_icon,
    make_monochrome_svg_icon,
    make_overlay_icon_button,
    make_sub_pill,
)

logger = logging.getLogger(__name__)


class ElidedLabel(QtWidgets.QLabel):
    """Single-line label that elides gracefully on narrow windows without locking width."""

    def __init__(
        self,
        text: str = "",
        parent: QtWidgets.QWidget | None = None,
        *,
        elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
    ) -> None:
        """Initialize the elided label preserving full text and tooltip access."""
        super().__init__(parent)
        self._full_text: str = str(text)
        self._explicit_tooltip: str = ""
        self._elide_mode = elide_mode
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.setMinimumWidth(0)
        self._sync_tooltip()

    def text(self) -> str:
        """Return full un-elided text so callers and tests always read complete content."""
        return self._full_text

    def setText(self, text: str) -> None:
        """Store full text, refresh tooltip, and repaint elided to current width."""
        self._full_text = str(text)
        self._sync_tooltip()
        self.updateGeometry()
        self.update()

    def setToolTip(self, tip: str) -> None:
        """Override automatic hover tooltip with an explicit caller tooltip."""
        self._explicit_tooltip = str(tip)
        super().setToolTip(self._explicit_tooltip or self._full_text)

    def _sync_tooltip(self) -> None:
        """Sync the automatic full-text tooltip unless an explicit tooltip is set."""
        if not self._explicit_tooltip:
            super().setToolTip(self._full_text)

    def minimumSizeHint(self) -> QtCore.QSize:
        """Allow shrinking down to 0 px width so long strings never lock window resize."""
        h = max(16, self.fontMetrics().height() + 4)
        return QtCore.QSize(0, h)

    def sizeHint(self) -> QtCore.QSize:
        """Provide a compact preferred width hint while keeping natural text height."""
        fm = self.fontMetrics()
        w = min(260, fm.horizontalAdvance(self._full_text) + 6)
        h = max(18, fm.height() + 4)
        return QtCore.QSize(w, h)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """Render elided single-line text using the active Qt style and stylesheet palette."""
        painter = QtGui.QPainter(self)
        opt = QtWidgets.QStyleOption()
        opt.initFrom(self)
        self.style().drawPrimitive(QtWidgets.QStyle.PrimitiveElement.PE_Widget, opt, painter, self)
        cr = self.contentsRect()
        if cr.width() <= 0 or cr.height() <= 0 or not self._full_text:
            painter.end()
            return
        elided = self.fontMetrics().elidedText(self._full_text, self._elide_mode, cr.width())
        align = int(self.alignment() | Qt.AlignmentFlag.AlignVCenter)
        self.style().drawItemText(
            painter,
            cr,
            align,
            self.palette(),
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )
        painter.end()


def _item_effective_size(item: QtWidgets.QLayoutItem) -> QtCore.QSize:
    """Return the effective size hint for an item, preserving minimum widths."""
    sh = item.sizeHint()
    w_obj = item.widget()
    if w_obj is not None:
        min_w = w_obj.minimumWidth()
        max_w = w_obj.maximumWidth()
        w = max(sh.width(), min_w)
        if 0 < max_w < 16777215:
            w = min(w, max_w)
        h = max(sh.height(), w_obj.minimumHeight())
        return QtCore.QSize(w, h)
    return sh


class FlowLayout(QtWidgets.QLayout):
    """Cross-platform responsive wrapping layout so toolbars wrap cleanly on narrow windows."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        h_spacing: int = 6,
        v_spacing: int = 4,
    ) -> None:
        """Initialize the wrapping flow layout with horizontal and vertical gaps."""
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h_spacing = int(h_spacing)
        self._v_spacing = int(v_spacing)

    def addItem(self, item: QtWidgets.QLayoutItem) -> None:
        """Append a layout item to the wrapping flow."""
        self._items.append(item)

    def count(self) -> int:
        """Return total number of tracked items."""
        return len(self._items)

    def itemAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        """Return item at ``index`` or ``None`` if out of bounds."""
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QtWidgets.QLayoutItem | None:
        """Remove and return item at ``index``."""
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:
        """Flow layouts grow vertically as needed rather than forcing horizontal expansion."""
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        """Enable height-for-width recalculation as the parent window resizes horizontally."""
        return True

    def heightForWidth(self, width: int) -> int:
        """Compute total wrapped height for ``width`` pixels."""
        return self._do_layout(QtCore.QRect(0, 0, max(1, int(width)), 0), test_only=True)

    def setGeometry(self, rect: QtCore.QRect) -> None:
        """Lay out all visible children inside ``rect``."""
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QtCore.QSize:
        """Return compact preferred size without locking dialog minimum width."""
        margins = self.contentsMargins()
        visible = self._visible_items()
        if not visible:
            return QtCore.QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        total_w = 0
        max_h = 0
        for i, item in enumerate(visible):
            sz = _item_effective_size(item)
            total_w += sz.width() + (self._h_spacing if i > 0 else 0)
            max_h = max(max_h, sz.height())
        return QtCore.QSize(
            min(total_w, 640) + margins.left() + margins.right(),
            max_h + margins.top() + margins.bottom(),
        )

    def minimumSize(self) -> QtCore.QSize:
        """Return only the widest single visible child so horizontal resizing is never blocked."""
        margins = self.contentsMargins()
        max_w = 0
        max_h = 0
        for item in self._visible_items():
            w_obj = item.widget()
            if isinstance(w_obj, ElidedLabel):
                sz = item.minimumSize()
            else:
                sz = item.minimumSize()
                if sz.width() <= 0 or sz.height() <= 0:
                    sh = item.sizeHint()
                    sz = QtCore.QSize(max(sz.width(), sh.width()), max(sz.height(), sh.height()))
            max_w = max(max_w, min(sz.width(), 220))
            max_h = max(max_h, sz.height())
        return QtCore.QSize(
            max_w + margins.left() + margins.right(),
            max_h + margins.top() + margins.bottom(),
        )

    def _visible_items(self) -> list[QtWidgets.QLayoutItem]:
        """Return layout items whose child widgets or spacers are currently visible."""
        out: list[QtWidgets.QLayoutItem] = []
        for item in self._items:
            w_obj = item.widget()
            if w_obj is not None and w_obj.isHidden():
                continue
            out.append(item)
        return out

    def _do_layout(self, rect: QtCore.QRect, *, test_only: bool) -> int:
        """Arrange visible flow items inside rect and return total layout height."""
        margins = self.contentsMargins()
        eff = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        avail_w = max(1, eff.width())
        visible = self._visible_items()
        if not visible:
            return margins.top() + margins.bottom()

        rows: list[list[tuple[QtWidgets.QLayoutItem, int, int]]] = []
        curr_row: list[tuple[QtWidgets.QLayoutItem, int, int]] = []
        curr_x = 0

        for item in visible:
            w_obj = item.widget()
            sz = _item_effective_size(item)
            iw = sz.width()
            ih = max(1, sz.height())
            if isinstance(w_obj, ElidedLabel):
                rem = avail_w - curr_x - (self._h_spacing if curr_row else 0)
                if curr_row and rem < 140:
                    rows.append(curr_row)
                    curr_row = []
                    curr_x = 0
                    rem = avail_w
                iw = max(60, rem)
            else:
                iw = min(iw, avail_w)
                next_x = curr_x + (self._h_spacing if curr_row else 0) + iw
                if curr_row and next_x > avail_w:
                    rows.append(curr_row)
                    curr_row = []
                    curr_x = 0
            curr_row.append((item, iw, ih))
            curr_x += (self._h_spacing if len(curr_row) > 1 else 0) + iw

        if curr_row:
            rows.append(curr_row)

        y = eff.y()
        for r_idx, row in enumerate(rows):
            if r_idx > 0:
                y += self._v_spacing
            row_h = max(ih for _, _, ih in row)
            if not test_only:
                x = eff.x()
                for item, iw, ih in row:
                    item_y = y + (row_h - ih) // 2
                    item.setGeometry(QtCore.QRect(x, item_y, iw, ih))
                    x += iw + self._h_spacing
            y += row_h

        return (y - eff.y()) + margins.top() + margins.bottom()


@dataclass(frozen=True)
class ClosestBoutRowDisplay:
    """Display fields for one row in :class:`ClosestBoutsPanel`."""

    bout_idx: int
    class_name: str
    class_hex: str
    class_tooltip: str
    clip_text: str
    clip_tooltip: str
    duration_text: str
    similarity_text: str


class ClosestBoutsPanel(QtWidgets.QFrame):
    """Bottom-right comparison table listing the kinematically nearest bouts."""

    bout_clicked = QtCore.Signal(int)
    bout_double_clicked = QtCore.Signal(int)
    filter_similar_clicked = QtCore.Signal()
    context_menu_requested = QtCore.Signal(QtCore.QPoint)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the Closest Bouts header controls and 4-column neighbor table."""
        super().__init__(parent)
        self.setObjectName("closestBoutsPanel")
        self.setStyleSheet(CLOSEST_BOUTS_PANEL_QSS)

        cb_lay = QtWidgets.QVBoxLayout(self)
        cb_lay.setContentsMargins(10, 6, 10, 6)
        cb_lay.setSpacing(4)

        cb_hdr = QtWidgets.QHBoxLayout()
        cb_hdr.setSpacing(6)

        self.eyebrow_lbl = QtWidgets.QLabel("CLOSEST BOUTS")
        self.eyebrow_lbl.setStyleSheet(
            f"font-size: 10.5px; font-weight: 600; color: {INK_MUTED}; letter-spacing: 0.4px;"
        )
        cb_hdr.addWidget(self.eyebrow_lbl)

        self.summary_lbl = ElidedLabel("Select a bout to compare")
        self.summary_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.summary_lbl.setStyleSheet(f"font-size: 11px; color: {INK_MUTED};")
        cb_hdr.addWidget(self.summary_lbl, 1)

        self.filter_btn = QtWidgets.QPushButton("Filter (N)")
        self.filter_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.filter_btn.setStyleSheet(DETAILS_BTN_QSS)
        self.filter_btn.setToolTip(
            "Filter the main table to the nearest kinematically similar bouts [N]"
        )
        self.filter_btn.setEnabled(False)
        self.filter_btn.clicked.connect(self.filter_similar_clicked.emit)
        cb_hdr.addWidget(self.filter_btn)
        cb_lay.addLayout(cb_hdr)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setMinimumHeight(130)
        self.table.setStyleSheet(CLOSEST_BOUTS_TABLE_QSS)
        cb_col_hdr = self.table.horizontalHeader()
        cb_col_hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        cb_col_hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        cb_col_hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        cb_col_hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self._last_click_button: Qt.MouseButton | None = None
        self._last_dblclick_button: Qt.MouseButton | None = None
        self._last_left_press_bout_idx: int | None = None
        self._suppress_next_release: bool = False
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.context_menu_requested.emit)
        self.table.viewport().installEventFilter(self)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        cb_lay.addWidget(self.table, 1)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Track mouse buttons and block non-left or replaced-row double-click sequences."""
        if watched is self.table.viewport() and isinstance(event, QtGui.QMouseEvent):
            etype = event.type()
            btn = event.button()
            if etype == QtCore.QEvent.Type.MouseButtonPress:
                self._suppress_next_release = False
                self._last_click_button = btn
                if btn == Qt.MouseButton.LeftButton:
                    row = self.table.rowAt(int(event.position().y()))
                    self._last_left_press_bout_idx = (
                        self.bout_idx_at_row(row) if row >= 0 else None
                    )
                else:
                    self._last_left_press_bout_idx = None
            elif etype == QtCore.QEvent.Type.MouseButtonDblClick:
                self._last_dblclick_button = btn
                row = self.table.rowAt(int(event.position().y()))
                curr_idx = self.bout_idx_at_row(row) if row >= 0 else None
                if btn != Qt.MouseButton.LeftButton or (
                    self._last_left_press_bout_idx is not None
                    and curr_idx != self._last_left_press_bout_idx
                ):
                    self._last_dblclick_button = None
                    self._last_left_press_bout_idx = None
                    self._suppress_next_release = True
                    return True
            elif etype == QtCore.QEvent.Type.MouseButtonRelease and self._suppress_next_release:
                self._suppress_next_release = False
                return True
        return super().eventFilter(watched, event)

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        """Emit bout_clicked for a left-clicked closest-bout row when an index is stored."""
        btn = self._last_click_button
        self._last_click_button = None
        if btn not in (None, Qt.MouseButton.LeftButton):
            return
        b_idx = self.bout_idx_at_row(row)
        if b_idx is not None:
            self.bout_clicked.emit(b_idx)

    def _on_cell_double_clicked(self, row: int, _col: int) -> None:
        """Emit bout_double_clicked for a left double-click on the same pressed bout."""
        btn = self._last_dblclick_button
        press_idx = self._last_left_press_bout_idx
        self._last_dblclick_button = None
        self._last_left_press_bout_idx = None
        if btn not in (None, Qt.MouseButton.LeftButton):
            return
        b_idx = self.bout_idx_at_row(row)
        if b_idx is None:
            return
        if press_idx is not None and b_idx != press_idx:
            return
        self.bout_double_clicked.emit(b_idx)

    def bout_idx_at_row(self, row: int) -> int | None:
        """Return stored global bout index for ``row``, or ``None`` if absent.

        Args:
            row: Zero-based row index inside the closest-bouts table.

        Returns:
            Global report bout index stored on column 0, or ``None`` if unset.
        """
        item = self.table.item(row, 0)
        if item is None:
            return None
        raw_idx = item.data(Qt.ItemDataRole.UserRole)
        return int(raw_idx) if raw_idx is not None else None

    def set_empty(
        self,
        *,
        eyebrow: str = "CLOSEST BOUTS",
        summary: str = "Select a bout to compare",
        filter_text: str | None = None,
        filter_tooltip: str | None = None,
        filter_enabled: bool = False,
    ) -> None:
        """Clear neighbor rows and display an empty/status message.

        Args:
            eyebrow: Section header label above the table.
            summary: Concise status text summarizing why no neighbors are shown.
            filter_text: Optional updated label for the quick-filter button.
            filter_tooltip: Optional updated hover tooltip for the quick-filter button.
            filter_enabled: Whether the quick-filter button remains clickable.
        """
        self.eyebrow_lbl.setText(eyebrow)
        self.summary_lbl.setText(summary)
        if filter_text is not None:
            self.filter_btn.setText(filter_text)
        if filter_tooltip is not None:
            self.filter_btn.setToolTip(filter_tooltip)
        self.filter_btn.setEnabled(filter_enabled)
        self.table.setRowCount(0)

    def set_neighbors(
        self,
        rows: Sequence[ClosestBoutRowDisplay],
        *,
        eyebrow: str,
        summary: str,
        filter_text: str,
        filter_tooltip: str,
        filter_enabled: bool,
    ) -> None:
        """Populate the 4-column closest-bouts table from prepared display records.

        Args:
            rows: Sequence of formatted nearest-neighbor row descriptors.
            eyebrow: Section header label above the table.
            summary: Plain-English summary line describing neighbor class matches.
            filter_text: Caption for the nearest-bouts filter button.
            filter_tooltip: Hover tooltip for the nearest-bouts filter button.
            filter_enabled: Whether clicking the filter button is enabled.
        """
        self.eyebrow_lbl.setText(eyebrow)
        self.summary_lbl.setText(summary)
        self.filter_btn.setText(filter_text)
        self.filter_btn.setToolTip(filter_tooltip)
        self.filter_btn.setEnabled(filter_enabled)

        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(0)
            self.table.setRowCount(len(rows))
            for row_i, row in enumerate(rows):
                it_cls = QtWidgets.QTableWidgetItem(row.class_name)
                it_cls.setData(Qt.ItemDataRole.UserRole, int(row.bout_idx))
                it_cls.setIcon(make_color_dot_icon(row.class_hex, size=7))
                it_cls.setForeground(QtGui.QColor(row.class_hex))
                cfont = it_cls.font()
                cfont.setWeight(QtGui.QFont.Weight.Medium)
                it_cls.setFont(cfont)
                it_cls.setToolTip(row.class_tooltip)
                self.table.setItem(row_i, 0, it_cls)

                it_clip = QtWidgets.QTableWidgetItem(row.clip_text)
                it_clip.setForeground(QtGui.QColor(INK_SECONDARY))
                it_clip.setToolTip(row.clip_tooltip)
                self.table.setItem(row_i, 1, it_clip)

                it_dur = QtWidgets.QTableWidgetItem(row.duration_text)
                it_dur.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                it_dur.setForeground(QtGui.QColor(INK_MUTED))
                self.table.setItem(row_i, 2, it_dur)

                it_sim = QtWidgets.QTableWidgetItem(row.similarity_text)
                it_sim.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                it_sim.setForeground(QtGui.QColor(INK_PRIMARY))
                sfont = it_sim.font()
                sfont.setWeight(QtGui.QFont.Weight.Medium)
                it_sim.setFont(sfont)
                self.table.setItem(row_i, 3, it_sim)
        finally:
            self.table.setUpdatesEnabled(True)
            self.table.blockSignals(False)


class MapOverlayToolbar(QtCore.QObject):
    """Floating monochrome map view, selection/zoom tools, and legend overlays."""

    view_mode_clicked = QtCore.Signal(int)
    drag_mode_clicked = QtCore.Signal(int)
    zoom_out_clicked = QtCore.Signal()
    zoom_in_clicked = QtCore.Signal()
    reset_zoom_clicked = QtCore.Signal()
    expand_clicked = QtCore.Signal()
    legend_toggled = QtCore.Signal(bool)

    def __init__(
        self,
        canvas: QtWidgets.QWidget,
        *,
        show_legend: bool = False,
        parent: QtCore.QObject | None = None,
    ) -> None:
        """Create the view toggle, drag/zoom toolbar, and legend pill over ``canvas``."""
        super().__init__(parent or canvas)
        self._canvas = canvas

        # Top-Left Overlay: Cage Map vs. Similarity View Toggle
        self.view_overlay = QtWidgets.QFrame(canvas)
        self.view_overlay.setStyleSheet(OVERLAY_CARD_QSS)
        view_lay = QtWidgets.QHBoxLayout(self.view_overlay)
        view_lay.setContentsMargins(3, 2, 3, 2)
        view_lay.setSpacing(2)

        self.view_group = QtWidgets.QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.cage_btn = QtWidgets.QPushButton("Cage Map")
        self.cage_btn.setCheckable(True)
        self.cage_btn.setChecked(True)
        self.cage_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cage_btn.setStyleSheet(OVERLAY_SEG_QSS)
        self.cage_btn.setToolTip("Plot each bout where the mouse was located inside the cage [A]")
        self.sim_btn = QtWidgets.QPushButton("Similarity")
        self.sim_btn.setCheckable(True)
        self.sim_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sim_btn.setStyleSheet(OVERLAY_SEG_QSS)
        self.sim_btn.setToolTip("Plot bouts grouped by movement similarity across the project [A]")
        self.view_group.addButton(self.cage_btn, 0)
        self.view_group.addButton(self.sim_btn, 1)
        self.view_group.idClicked.connect(self.view_mode_clicked.emit)
        view_lay.addWidget(self.cage_btn)
        view_lay.addWidget(self.sim_btn)

        # Top-Right Overlay: Monochrome Vector Map Tools
        self.tools_overlay = QtWidgets.QFrame(canvas)
        self.tools_overlay.setStyleSheet(OVERLAY_CARD_QSS)
        tools_lay = QtWidgets.QHBoxLayout(self.tools_overlay)
        tools_lay.setContentsMargins(4, 2, 4, 2)
        tools_lay.setSpacing(2)

        self.drag_mode_group = QtWidgets.QButtonGroup(self)
        self.drag_mode_group.setExclusive(True)

        self.drag_box_btn = make_overlay_icon_button(
            "box",
            tooltip="Box Select: drag a rectangle to filter bouts (hold Shift to add)",
            checkable=True,
            checked=True,
        )
        self.drag_lasso_btn = make_overlay_icon_button(
            "lasso",
            tooltip="Lasso Select: draw freehand around a pocket of bouts (hold Shift to add)",
            checkable=True,
        )
        self.drag_zoom_btn = make_overlay_icon_button(
            "zoom",
            tooltip="Zoom Box: drag a rectangle to zoom in (or scroll wheel / right-drag pan)",
            checkable=True,
        )
        self.drag_mode_group.addButton(self.drag_box_btn, 0)
        self.drag_mode_group.addButton(self.drag_lasso_btn, 1)
        self.drag_mode_group.addButton(self.drag_zoom_btn, 2)
        self.drag_mode_group.idClicked.connect(self.drag_mode_clicked.emit)
        tools_lay.addWidget(self.drag_box_btn)
        tools_lay.addWidget(self.drag_lasso_btn)
        tools_lay.addWidget(self.drag_zoom_btn)

        sep_1 = QtWidgets.QFrame()
        sep_1.setFixedSize(1, 13)
        sep_1.setStyleSheet(f"background-color: {BORDER_HAIRLINE}; border: none;")
        tools_lay.addWidget(sep_1)

        icon_sz = QtCore.QSize(14, 14)
        self.zoom_out_btn = QtWidgets.QPushButton("")
        self.zoom_out_btn.setIcon(make_monochrome_svg_icon("zoom_out", checked_color=None))
        self.zoom_out_btn.setIconSize(icon_sz)
        self.zoom_out_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_out_btn.setStyleSheet(OVERLAY_ICON_QSS)
        self.zoom_out_btn.setToolTip("Zoom out [-]")
        self.zoom_out_btn.clicked.connect(self.zoom_out_clicked.emit)

        self.zoom_in_btn = QtWidgets.QPushButton("")
        self.zoom_in_btn.setIcon(make_monochrome_svg_icon("zoom_in", checked_color=None))
        self.zoom_in_btn.setIconSize(icon_sz)
        self.zoom_in_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_in_btn.setStyleSheet(OVERLAY_ICON_QSS)
        self.zoom_in_btn.setToolTip("Zoom in [+]")
        self.zoom_in_btn.clicked.connect(self.zoom_in_clicked.emit)

        self.reset_zoom_btn = QtWidgets.QPushButton("0")
        self.reset_zoom_btn.setIcon(make_monochrome_svg_icon("reset", checked_color=None))
        self.reset_zoom_btn.setIconSize(icon_sz)
        self.reset_zoom_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_zoom_btn.setEnabled(False)
        self.reset_zoom_btn.setVisible(False)
        self.reset_zoom_btn.setStyleSheet(OVERLAY_SEG_QSS)
        self.reset_zoom_btn.setToolTip(
            "Reset zoom to show the whole map [0 or double-click background]"
        )
        self.reset_zoom_btn.clicked.connect(self.reset_zoom_clicked.emit)

        sep_2 = QtWidgets.QFrame()
        sep_2.setFixedSize(1, 13)
        sep_2.setStyleSheet(f"background-color: {BORDER_HAIRLINE}; border: none;")

        self.expand_btn = make_overlay_icon_button(
            "expand",
            tooltip="Expand map to full width or restore split view [M]",
            checkable=True,
        )
        self.expand_btn.clicked.connect(self.expand_clicked.emit)

        tools_lay.addWidget(self.zoom_out_btn)
        tools_lay.addWidget(self.zoom_in_btn)
        tools_lay.addWidget(self.reset_zoom_btn)
        tools_lay.addWidget(sep_2)
        tools_lay.addWidget(self.expand_btn)

        # Top-Right Overlay: Subtle Legend Toggle Pill
        self.legend_overlay = QtWidgets.QFrame(canvas)
        self.legend_overlay.setStyleSheet(OVERLAY_CARD_QSS)
        leg_lay = QtWidgets.QHBoxLayout(self.legend_overlay)
        leg_lay.setContentsMargins(3, 2, 3, 2)
        leg_lay.setSpacing(0)
        self.legend_toggle_btn = QtWidgets.QPushButton("Legend")
        self.legend_toggle_btn.setCheckable(True)
        self.legend_toggle_btn.setChecked(show_legend)
        self.legend_toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.legend_toggle_btn.setStyleSheet(OVERLAY_SEG_QSS)
        self.legend_toggle_btn.setToolTip(
            "Show or hide the point color & shape key above the plot"
        )
        self.legend_toggle_btn.toggled.connect(self.legend_toggled.emit)
        leg_lay.addWidget(self.legend_toggle_btn)

    def reposition(self, *, show_view_toggle: bool) -> None:
        """Position all floating map overlays cleanly without overlap inside the canvas.

        Args:
            show_view_toggle: Whether to display the ``Map`` / ``Similarity`` overlay pill.
        """
        w = max(1, int(self._canvas.width()))
        h = max(1, int(self._canvas.height()))
        self.view_overlay.setVisible(show_view_toggle)
        self.view_overlay.adjustSize()
        self.legend_overlay.adjustSize()
        self.tools_overlay.adjustSize()

        vx, vy = 8, 6
        self.view_overlay.move(vx, vy)
        vw = self.view_overlay.width() if show_view_toggle else 0

        lw = self.legend_overlay.width()
        lx = max(8, w - lw - 8)
        self.legend_overlay.move(lx, 6)

        tw = self.tools_overlay.width()
        th = self.tools_overlay.height()
        tx_top = lx - tw - 6
        min_left = (vx + vw + 8) if show_view_toggle else 8
        if tx_top >= min_left:
            self.tools_overlay.move(tx_top, 6)
        else:
            self.tools_overlay.move(max(8, w - tw - 8), max(40, h - th - 6))

        self.view_overlay.raise_()
        self.legend_overlay.raise_()
        self.tools_overlay.raise_()


class ActiveFilterChipsBar(QtWidgets.QWidget):
    """Horizontal wrapping bar rendering dismissible active cohort and filter chips."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize the dismissible filter chips strip."""
        super().__init__(parent)
        self.setVisible(False)
        self.flow_layout = FlowLayout(self, h_spacing=6, v_spacing=3)
        self.flow_layout.setContentsMargins(0, 0, 0, 0)

    def set_chips(
        self,
        chips: Sequence[tuple[str, str, Callable[[], None]]],
        *,
        trailing_widgets: Sequence[QtWidgets.QWidget] = (),
        reset_callback: Callable[[], None] | None = None,
    ) -> None:
        """Replace rendered chip widgets and hide the bar when no filters are active.

        Args:
            chips: Sequence of ``(label, tooltip, clear_callback)`` filter chips.
            trailing_widgets: Optional widgets appended after the filter chips.
            reset_callback: Optional callback wired to a trailing ``Reset All`` button.
        """
        while self.flow_layout.count():
            item = self.flow_layout.takeAt(0)
            if item is not None:
                w = item.widget()
                if w is not None:
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()

        if not chips and not trailing_widgets:
            self.setVisible(False)
            return

        for label_txt, tip_txt, cb in chips:
            btn = make_chip_button(label_txt, tooltip=tip_txt, qss=CHIP_BTN_QSS)
            btn.clicked.connect(lambda _c=False, fn=cb: fn())
            self.flow_layout.addWidget(btn)

        for extra_w in trailing_widgets:
            self.flow_layout.addWidget(extra_w)

        if len(chips) > 1 and reset_callback is not None:
            reset_btn = make_chip_button(
                "Reset all",
                tooltip="Clear all active selection, category, and search filters",
                qss=RESET_CHIP_BTN_QSS,
            )
            reset_btn.clicked.connect(lambda _c=False, fn=reset_callback: fn())
            self.flow_layout.addWidget(reset_btn)

        self.setVisible(True)


class BoutInspectorCard(QtWidgets.QFrame):
    """Right-hand inspection card holding header, diagnosis banner, actions, and views."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build all static inspection header, diagnosis, action, and view controls."""
        super().__init__(parent)
        self.setObjectName("triageCardPanel")
        self.setMinimumWidth(260)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        self.setStyleSheet(TRIAGE_CARD_PANEL_QSS)

        self.card_vbox = QtWidgets.QVBoxLayout(self)
        self.card_vbox.setContentsMargins(16, 12, 16, 10)
        self.card_vbox.setSpacing(6)

        self.card_eyebrow_lbl = QtWidgets.QLabel("INSPECTION")
        self.card_eyebrow_lbl.setStyleSheet(
            f"font-size: 10.5px; font-weight: 600; color: {INK_MUTED}; letter-spacing: 0.5px;"
        )
        self.card_vbox.addWidget(self.card_eyebrow_lbl)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr_row.setSpacing(8)
        self.card_title_lbl = ElidedLabel("Select a bout to inspect")
        self.card_title_lbl.setStyleSheet(
            f"font-size: 14.5px; font-weight: 600; color: {INK_PRIMARY};"
        )
        hdr_row.addWidget(self.card_title_lbl, 1)

        self.play_clip_btn = QtWidgets.QPushButton("▶ Play (Space)")
        self.play_clip_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.play_clip_btn.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.play_clip_btn.setStyleSheet(PLAY_CLIP_QUIET_CSS)
        self.play_clip_btn.setToolTip(
            "Play or pause this clip (±10 context frames) in JABS [Space]"
        )
        hdr_row.addWidget(self.play_clip_btn)
        self.card_vbox.addLayout(hdr_row)

        self.card_meta_lbl = ElidedLabel("Click any row below or dot on the 2D map")
        self.card_meta_lbl.setStyleSheet(f"font-size: 12px; color: {INK_SECONDARY};")
        self.card_vbox.addWidget(self.card_meta_lbl)

        self.card_tags_lbl = ElidedLabel("")
        self.card_tags_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 500; color: {PLUM_TAG_TEXT};"
        )
        self.card_tags_lbl.setVisible(False)
        self.card_vbox.addWidget(self.card_tags_lbl)

        # Row 2: Crisp 1-Line Plain-English Diagnosis + Collapsible Details
        self.diagnosis_frame = QtWidgets.QFrame()
        self.diagnosis_frame.setMinimumWidth(0)
        self.diagnosis_frame.setStyleSheet(diagnosis_banner_qss("neutral"))
        diag_lay = QtWidgets.QVBoxLayout(self.diagnosis_frame)
        diag_lay.setContentsMargins(10, 5, 8, 5)
        diag_lay.setSpacing(3)

        diag_hdr_row = QtWidgets.QHBoxLayout()
        diag_hdr_row.setSpacing(6)
        self.diagnosis_summary_lbl = QtWidgets.QLabel("Select a bout to inspect.")
        self.diagnosis_summary_lbl.setWordWrap(True)
        self.diagnosis_summary_lbl.setMinimumWidth(0)
        self.diagnosis_summary_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {INK_PRIMARY}; "
            "border: none; background: transparent;"
        )
        diag_hdr_row.addWidget(self.diagnosis_summary_lbl, 1)

        self.diagnosis_details_btn = QtWidgets.QPushButton("Details ▾")
        self.diagnosis_details_btn.setCheckable(True)
        self.diagnosis_details_btn.setChecked(False)
        self.diagnosis_details_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.diagnosis_details_btn.setStyleSheet(DETAILS_BTN_QSS)
        self.diagnosis_details_btn.setToolTip(
            "Show or hide detailed probability and movement numbers"
        )
        diag_hdr_row.addWidget(self.diagnosis_details_btn, 0, Qt.AlignmentFlag.AlignTop)
        diag_lay.addLayout(diag_hdr_row)

        self.diagnosis_lbl = QtWidgets.QLabel("Loading bout diagnostics...")
        self.diagnosis_lbl.setWordWrap(True)
        self.diagnosis_lbl.setMinimumWidth(0)
        self.diagnosis_lbl.setVisible(False)
        self.diagnosis_lbl.setStyleSheet(
            f"font-size: 11.5px; color: {INK_SECONDARY}; border: none; background: transparent;"
        )
        diag_lay.addWidget(self.diagnosis_lbl)
        self.card_vbox.addWidget(self.diagnosis_frame)

        # Row 3: Equal-Weight Action Buttons + Secondary More Menu
        self.bout_act_container = QtWidgets.QWidget()
        self.bout_act_container.setObjectName("boutActContainer")
        self.bout_act_container.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        self.bout_act_container.setStyleSheet(
            "QWidget#boutActContainer { background: transparent; border: none; }"
        )
        act_vbox = QtWidgets.QVBoxLayout(self.bout_act_container)
        act_vbox.setContentsMargins(0, 2, 0, 2)
        act_vbox.setSpacing(6)

        mc_assign_row = QtWidgets.QHBoxLayout()
        mc_assign_row.setSpacing(6)
        self.mc_target_lbl = QtWidgets.QLabel("Assign:")
        self.mc_target_lbl.setStyleSheet(
            f"font-weight: 600; color: {INK_SECONDARY}; font-size: 11.5px;"
        )
        self.mc_target_lbl.setToolTip(
            "Target class saved when pressing [Z] / [1] Confirm or Switch on this bout "
            "(use top 'Behavior:' dropdown to filter the bout list)"
        )
        self.target_pos_combo = QtWidgets.QComboBox()
        self.target_pos_combo.setMinimumWidth(95)
        self.target_pos_combo.setMaximumWidth(210)
        self.target_pos_combo.setMinimumContentsLength(8)
        self.target_pos_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.target_pos_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.target_pos_combo.setToolTip(
            "Target class saved when pressing [Z] / [1] Confirm or Switch on this bout "
            "(use top 'Behavior:' dropdown to filter the bout list)"
        )
        mc_assign_row.addWidget(self.mc_target_lbl)
        mc_assign_row.addWidget(self.target_pos_combo, 1)
        act_vbox.addLayout(mc_assign_row)

        primary_pair_row = FlowLayout(h_spacing=6, v_spacing=4)
        primary_pair_row.setContentsMargins(0, 0, 0, 0)

        self.primary_pos_btn = QtWidgets.QPushButton("✓ Keep (Z)")
        self.primary_pos_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.primary_pos_btn.setIconSize(QtCore.QSize(8, 8))
        self.primary_pos_btn.setStyleSheet(UNBIASED_ACTION_BTN_QSS)
        self.primary_pos_btn.setToolTip("Confirm or label this bout as Behavior [Z or 1]")
        primary_pair_row.addWidget(self.primary_pos_btn)

        self.secondary_neg_btn = QtWidgets.QPushButton("✗ Not-Behavior (C)")
        self.secondary_neg_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.secondary_neg_btn.setIconSize(QtCore.QSize(8, 8))
        self.secondary_neg_btn.setStyleSheet(UNBIASED_ACTION_BTN_QSS)
        self.secondary_neg_btn.setToolTip("Mark this bout as Not-Behavior [C or 2]")
        primary_pair_row.addWidget(self.secondary_neg_btn)
        act_vbox.addLayout(primary_pair_row)

        sec_act_row = FlowLayout(h_spacing=6, v_spacing=4)
        sec_act_row.setContentsMargins(0, 0, 0, 0)

        self.trim_btn = QtWidgets.QPushButton("Trim (T)")
        self.trim_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.trim_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.trim_btn.setToolTip("Adjust start and end frames of this bout in the video [T]")
        sec_act_row.addWidget(self.trim_btn)

        self.examine_btn = QtWidgets.QPushButton("✓ Seen (V)")
        self.examine_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.examine_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.examine_btn.setToolTip(
            "Marked automatically when played in JABS - click or press [V] to toggle"
        )
        sec_act_row.addWidget(self.examine_btn)

        self.more_actions_btn = QtWidgets.QToolButton()
        self.more_actions_btn.setText("More ▾")
        self.more_actions_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more_actions_btn.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.more_actions_btn.setStyleSheet(SETTINGS_BTN_QSS)
        self.more_actions_btn.setToolTip(
            "Secondary actions: clear label (X), split merged bout, find similar (N), "
            "or send to JABS"
        )
        self.more_actions_menu = QtWidgets.QMenu(self)
        self.clear_label_action = self.more_actions_menu.addAction("○ Clear Label (X / Del)")
        self.clear_label_action.setToolTip(
            "Removes the human label from this bout so it becomes unlabeled again "
            "without deleting the video."
        )
        self.split_bout_action = self.more_actions_menu.addAction("✂ Split Chimeric Bout")
        self.split_bout_action.setToolTip(
            "Splits one long or merged bout into two separate bouts at the weakest internal dip."
        )
        self.more_actions_menu.addSeparator()
        self.similar_bouts_action = self.more_actions_menu.addAction("Find 15 Similar (N)")
        self.similar_bouts_action.setToolTip(
            "Filters the table and 2D map to the 15 bouts whose posture and movement "
            "best match this bout."
        )
        self.send_queue_action = self.more_actions_menu.addAction("Send List to JABS Player")
        self.send_queue_action.setToolTip(
            "Sends the currently filtered bout list to the main JABS Search panel for playback."
        )
        self.more_actions_menu.addSeparator()
        self.batch_label_menu = self.more_actions_menu.addMenu("Batch Label Selected / Visible")
        self.batch_label_menu.menuAction().setToolTip(
            "Bulk-label highlighted table rows, lassoed map bouts, or visible filtered bouts "
            "with manual-label protection, spot-check confirmation, and 1-step Undo."
        )
        self.batch_mark_pos_action = self.batch_label_menu.addAction("Mark as Behavior...")
        self.batch_mark_pos_action.setToolTip(
            "Marks eligible selected or visible bouts as Behavior (protects manual labels by "
            "default) with confirmation and single-step Undo."
        )
        self.batch_mark_neg_action = self.batch_label_menu.addAction("Mark as Not-Behavior...")
        self.batch_mark_neg_action.setToolTip(
            "Marks eligible selected or visible bouts as Not-Behavior / None (protects manual "
            "labels by default) with confirmation and single-step Undo."
        )
        self.batch_clear_action = self.batch_label_menu.addAction("Remove Manual Labels...")
        self.batch_clear_action.setToolTip(
            "Clears manual labels from selected or visible bouts (requires explicit "
            "confirmation) with single-step Undo."
        )
        self.more_actions_btn.setMenu(self.more_actions_menu)
        sec_act_row.addWidget(self.more_actions_btn)
        act_vbox.addLayout(sec_act_row)
        self.card_vbox.addWidget(self.bout_act_container)

        # Row 3b: Whole-Video Quick Navigation Bar (Visible ONLY in 4. Videos mode)
        self.video_action_bar = QtWidgets.QWidget()
        self.video_action_bar.setObjectName("videoActionBar")
        self.video_action_bar.setStyleSheet(
            "QWidget#videoActionBar { background: transparent; border: none; }"
        )
        vact_row = FlowLayout(self.video_action_bar, h_spacing=6, v_spacing=4)
        vact_row.setContentsMargins(0, 2, 0, 2)

        self.video_open_btn = QtWidgets.QPushButton("Open [Enter]", self.video_action_bar)
        self.video_open_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_open_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.video_open_btn.setToolTip(
            "Load this video in the JABS Player at its focal event "
            "(or frame 0 if zero-behavior) [Enter]"
        )
        self.video_open_btn.setVisible(False)

        self.video_open_start_btn = QtWidgets.QPushButton("Start")
        self.video_open_start_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_open_start_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.video_open_start_btn.setToolTip(
            "Open this video in JABS right at frame 0 to scan from the beginning"
        )
        vact_row.addWidget(self.video_open_start_btn)

        self.video_inspect_preds_btn = QtWidgets.QPushButton("Predictions")
        self.video_inspect_preds_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_inspect_preds_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.video_inspect_preds_btn.setToolTip(
            "Switch to Predictions tab pre-filtered to this exact video"
        )
        vact_row.addWidget(self.video_inspect_preds_btn)

        self.video_inspect_labels_btn = QtWidgets.QPushButton("Labels")
        self.video_inspect_labels_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_inspect_labels_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.video_inspect_labels_btn.setToolTip(
            "Switch to Labels tab pre-filtered to this exact video"
        )
        vact_row.addWidget(self.video_inspect_labels_btn)

        self.video_seen_btn = QtWidgets.QPushButton("✓ Seen (V)")
        self.video_seen_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.video_seen_btn.setStyleSheet(SECONDARY_ACTION_BTN_QSS)
        self.video_seen_btn.setToolTip("Mark or unmark this video as Seen (✓) [V]")
        vact_row.addWidget(self.video_seen_btn)
        self.video_action_bar.setVisible(False)
        self.card_vbox.addWidget(self.video_action_bar)

        # Hairline-Underlined Inspector View Switcher
        self.bout_plot_hdr_container = QtWidgets.QWidget()
        self.bout_plot_hdr_container.setObjectName("boutPlotHdrContainer")
        self.bout_plot_hdr_container.setStyleSheet(
            f"QWidget#boutPlotHdrContainer {{ background: transparent; border: none; "
            f"border-bottom: 1px solid {BORDER_INNER}; }}"
        )
        plot_hdr = FlowLayout(self.bout_plot_hdr_container, h_spacing=8, v_spacing=2)
        plot_hdr.setContentsMargins(0, 4, 0, 0)
        self.view_group = QtWidgets.QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_prob_btn = make_sub_pill(
            "Timeline",
            tooltip=(
                "Frame-by-frame model confidence - click any frame on the curve to "
                "jump the JABS player"
            ),
            checked=True,
        )
        self.view_feat_btn = make_sub_pill(
            "Motion",
            tooltip="Top movement features driving this bout",
        )
        self.view_pose_btn = make_sub_pill(
            "Path",
            tooltip="Mouse path inside the cage during this bout",
        )
        self.view_clusters_btn = make_sub_pill(
            "Groups",
            tooltip=(
                "Compare movement profiles across behavior groups; click a row to "
                "select that group"
            ),
        )
        self.view_clusters_btn.setVisible(False)

        self.view_group.addButton(self.view_prob_btn, 0)
        self.view_group.addButton(self.view_feat_btn, 1)
        self.view_group.addButton(self.view_pose_btn, 2)
        self.view_group.addButton(self.view_clusters_btn, 3)

        plot_hdr.addWidget(self.view_clusters_btn)
        plot_hdr.addWidget(self.view_prob_btn)
        plot_hdr.addWidget(self.view_feat_btn)
        plot_hdr.addWidget(self.view_pose_btn)
        self.card_vbox.addWidget(self.bout_plot_hdr_container)

    def set_diagnosis_severity(self, severity: IssueSeverity) -> None:
        """Apply semantic banner styling to the diagnosis frame.

        Args:
            severity: Semantic severity key controlling background and accent border colors.
        """
        self.diagnosis_frame.setStyleSheet(diagnosis_banner_qss(severity))

    def set_plot_canvas(self, canvas: QtWidgets.QWidget, *, stretch: int = 8) -> None:
        """Append the inspector Matplotlib canvas directly beneath the view tabs.

        Args:
            canvas: Interactive canvas widget placed inside the triage card.
            stretch: Vertical layout stretch factor assigned to the canvas.
        """
        self.card_vbox.addWidget(canvas, stretch)

    def add_bottom_widget(self, widget: QtWidgets.QWidget, *, stretch: int = 11) -> None:
        """Append a panel (e.g., Closest Bouts or spacer) to the card bottom.

        Args:
            widget: Child panel added below the inspector canvas.
            stretch: Vertical layout stretch factor assigned to the widget.
        """
        self.card_vbox.addWidget(widget, stretch)
