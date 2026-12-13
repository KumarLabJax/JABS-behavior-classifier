"""Compact 28 px vertical row selector rail with muted accent bar and bout count."""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .theme import quiet_class_color

logger = logging.getLogger(__name__)

TAB_WIDTH = 28
_TAB_BG = QtGui.QColor("#2B2B2B")
_TAB_BG_HOVER = QtGui.QColor("#343434")
_TAB_BORDER = QtGui.QColor("#363636")
_TAB_TEXT = QtGui.QColor("#C8C8C8")
_TAB_MUTED = QtGui.QColor("#848484")
_TAB_BLIND_BAR = QtGui.QColor("#525252")


def default_row_color(_cls_name: str) -> QtGui.QColor:
    """Return fallback neutral gray accent before project class colors arrive.

    Args:
        _cls_name: Unused behavior class name.

    Returns:
        Neutral slate ``QColor`` accent.
    """
    return QtGui.QColor("#737373")


class VerticalRowTab(QtWidgets.QAbstractButton):
    """Compact 28 px vertical row selector with rotated label and class picker menu."""

    behavior_selected = QtCore.Signal(int, str)

    def __init__(self, row_index: int, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize a vertical row selector tab for row ``row_index``.

        Args:
            row_index: Zero-based row position along the Y axis.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self._row_index = int(row_index)
        self._behavior_name = ""
        self._slice_suffix = ""
        self._accent_color = QtGui.QColor("#64748B")
        self._available_classes: list[str] = []
        self._class_counts: dict[str, int] = {}
        self._color_for_class: Callable[[str], QtGui.QColor] = default_row_color
        self._blind = False
        self._hovered = False

        self.setFixedWidth(TAB_WIDTH)
        self.setMinimumHeight(96)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.clicked.connect(self._open_behavior_menu)

    @property
    def behavior_name(self) -> str:
        """Currently selected behavior name for this row."""
        return self._behavior_name

    @property
    def slice_suffix(self) -> str:
        """Non-overlapping slice range text shown when duplicate rows share a class."""
        return self._slice_suffix

    def display_label(self) -> str:
        """Return rotated vertical rail label including bout counts when available.

        Returns:
            Formatted behavior label with total count or slice-of-total indicator.
        """
        if self._blind:
            base = f"Row {self._row_index + 1}"
            return f"{base}  {self._slice_suffix}" if self._slice_suffix else base
        if not self._behavior_name:
            return "--"
        cnt = self._class_counts.get(self._behavior_name)
        if self._slice_suffix:
            if cnt is not None:
                return f"{self._behavior_name}  {self._slice_suffix}/{cnt}"
            return f"{self._behavior_name}  {self._slice_suffix}"
        if cnt is not None:
            return f"{self._behavior_name} ({cnt})"
        return self._behavior_name

    def set_row_data(
        self,
        *,
        behavior_name: str,
        slice_suffix: str,
        accent_color: QtGui.QColor,
        available_classes: list[str],
        class_counts: dict[str, int],
        color_for_class: Callable[[str], QtGui.QColor],
        blind: bool,
    ) -> None:
        """Update displayed behavior, accent bar, slice range, and popup choices.

        Args:
            behavior_name: Assigned behavior class name for this row.
            slice_suffix: Slice range string (e.g. ``"1-5"``) when rows duplicate a class.
            accent_color: Raw JABS behavior ``QColor`` for this class.
            available_classes: Ordered list of selectable class names.
            class_counts: Map of class name to available bout count in the active source.
            color_for_class: Lookup returning raw JABS ``QColor`` for menu swatches.
            blind: Whether Blind label-hiding mode is active.
        """
        self._behavior_name = behavior_name
        self._slice_suffix = slice_suffix
        self._accent_color = QtGui.QColor(accent_color)
        self._available_classes = list(available_classes)
        self._class_counts = dict(class_counts)
        self._color_for_class = color_for_class
        self._blind = bool(blind)
        if self._blind:
            self.setToolTip(f"Row {self._row_index + 1} (Blind mode)")
        else:
            cnt = self._class_counts.get(behavior_name)
            if slice_suffix and cnt is not None:
                note = f" (showing {slice_suffix} of {cnt} bouts)"
            elif cnt is not None:
                note = f" ({cnt} bouts total)"
            elif slice_suffix:
                note = f" ({slice_suffix})"
            else:
                note = ""
            self.setToolTip(
                f"Row {self._row_index + 1}: {behavior_name or 'Unset'}{note} - click to change"
            )
        self.update()

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        """Highlight vertical rail on pointer hover.

        Args:
            event: Incoming Qt pointer enter event.
        """
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Restore resting rail appearance when pointer leaves.

        Args:
            event: Incoming Qt pointer leave event.
        """
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def _open_behavior_menu(self) -> None:
        """Open dark class selector menu anchored cleanly to the right of the tab."""
        if self._blind or not self._available_classes:
            return
        menu = QtWidgets.QMenu(self)
        actions: dict[QtGui.QAction, str] = {}
        try:
            for cls_name in self._available_classes:
                cnt = self._class_counts.get(cls_name)
                label = f"{cls_name}  ({cnt})" if cnt is not None else cls_name
                pix = QtGui.QPixmap(8, 8)
                pix.fill(self._color_for_class(cls_name))
                act = menu.addAction(QtGui.QIcon(pix), label)
                act.setCheckable(True)
                act.setChecked(cls_name == self._behavior_name)
                actions[act] = cls_name
            chosen = menu.exec(self.mapToGlobal(QtCore.QPoint(self.width() + 2, 0)))
        finally:
            menu.deleteLater()
        if chosen is not None and chosen in actions:
            self.behavior_selected.emit(self._row_index, actions[chosen])

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """Draw calm dark rail with slim accent stripe, two-tone rotated label, and chevron.

        Args:
            _event: Qt paint event covering the vertical rail region.
        """
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        bg = _TAB_BG_HOVER if self._hovered else _TAB_BG
        painter.setPen(QtGui.QPen(_TAB_BORDER, 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 3.0, 3.0)

        stripe_color = (
            _TAB_BLIND_BAR if self._blind else quiet_class_color(self._accent_color, surface=bg)
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(stripe_color)
        painter.drawRoundedRect(QtCore.QRect(2, 8, 2, max(6, rect.height() - 16)), 1.0, 1.0)

        cx = rect.width() // 2 + 1
        cy = rect.height() - 8
        chev = QtGui.QPolygon(
            [
                QtCore.QPoint(cx - 2, cy - 1),
                QtCore.QPoint(cx + 3, cy - 1),
                QtCore.QPoint(cx, cy + 2),
            ]
        )
        painter.setBrush(_TAB_TEXT if self._hovered else QtGui.QColor("#606570"))
        painter.drawPolygon(chev)

        display_name = self.display_label()
        painter.save()
        painter.translate(0, rect.height() - 16)
        painter.rotate(-90.0)
        avail_len = max(16, rect.height() - 22)
        font = QtGui.QFont(painter.font())
        font.setPointSize(10)
        font.setWeight(QtGui.QFont.Weight.Medium)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        band_y = 4
        band_h = rect.width() - 5

        cnt = self._class_counts.get(self._behavior_name)
        suffix = ""
        if self._behavior_name and self._slice_suffix:
            suffix = (
                f"  {self._slice_suffix}/{cnt}" if cnt is not None else f"  {self._slice_suffix}"
            )
        elif self._behavior_name and cnt is not None:
            suffix = f" ({cnt})"

        full_w = fm.horizontalAdvance(display_name)
        if not self._blind and self._behavior_name and suffix and full_w <= avail_len:
            name_w = fm.horizontalAdvance(self._behavior_name)
            suf_w = fm.horizontalAdvance(suffix)
            start_x = max(0, (avail_len - (name_w + suf_w)) // 2)
            painter.setPen(_TAB_TEXT)
            painter.drawText(
                QtCore.QRect(start_x, band_y, name_w + 1, band_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._behavior_name,
            )
            painter.setPen(_TAB_MUTED)
            painter.drawText(
                QtCore.QRect(start_x + name_w, band_y, suf_w + 2, band_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                suffix,
            )
        else:
            elided = fm.elidedText(display_name, Qt.TextElideMode.ElideMiddle, avail_len)
            painter.setPen(_TAB_TEXT if self._behavior_name else _TAB_MUTED)
            painter.drawText(
                QtCore.QRect(0, band_y, avail_len, band_h), Qt.AlignmentFlag.AlignCenter, elided
            )
        painter.restore()
        painter.end()
