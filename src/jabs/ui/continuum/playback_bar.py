"""Bottom transport, Review Mode pager, Undo/Redo, and selected-bout bar for BV."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .theme import quiet_class_color

logger = logging.getLogger(__name__)

DEFAULT_PLAYBACK_SPEED: float = 0.25
SPEED_OPTIONS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0)
_SCRUB_STEPS = 1000
_CHEVRON_COLOR = QtGui.QColor("#8D9199")
_CHEVRON_DISABLED_COLOR = QtGui.QColor("#52565E")


class FlatComboBox(QtWidgets.QComboBox):
    """Borderless-at-rest darkroom combo box painting one crisp anti-aliased chevron."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize a borderless darkroom combo box with uniform ``QListView`` popup.

        Args:
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        view = QtWidgets.QListView(self)
        view.setUniformItemSizes(True)
        self.setView(view)
        self.currentTextChanged.connect(lambda _t: self.updateGeometry())

    def sizeHint(self) -> QtCore.QSize:
        """Size the closed combo tightly to its active label plus chevron room."""
        base = super().sizeHint()
        text_w = self.fontMetrics().horizontalAdvance(self.currentText() or "")
        return QtCore.QSize(min(max(text_w + 30, 56), self.maximumWidth()), base.height())

    def minimumSizeHint(self) -> QtCore.QSize:
        """Keep minimum width snug to active label without shrinking past chevron."""
        return self.sizeHint()

    def showPopup(self) -> None:
        """Ensure popup menu stays wide enough for the longest dropdown option."""
        view = self.view()
        if view is not None:
            fm = self.fontMetrics()
            max_item_w = max(
                (fm.horizontalAdvance(self.itemText(i)) for i in range(self.count())),
                default=120,
            )
            view.setMinimumWidth(max(self.width(), max_item_w + 36))
        super().showPopup()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the combo label and one right-aligned 1.3 px hairline chevron."""
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            cx = float(self.width()) - 10.5
            cy = float(self.height()) * 0.5
            path = QtGui.QPainterPath()
            path.moveTo(cx - 3.5, cy - 1.5)
            path.lineTo(cx, cy + 2.2)
            path.lineTo(cx + 3.5, cy - 1.5)
            color = _CHEVRON_COLOR if self.isEnabled() else _CHEVRON_DISABLED_COLOR
            painter.setPen(
                QtGui.QPen(
                    color,
                    1.35,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        finally:
            painter.end()


class FlatMenuButton(QtWidgets.QPushButton):
    """Borderless-at-rest darkroom menu button painting one crisp right chevron."""

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize a flat action-menu trigger button matching ``FlatComboBox``.

        Args:
            text: Closed-state button label.
            parent: Optional parent Qt widget.
        """
        super().__init__(text, parent)
        self.setObjectName("continuumFlatMenuBtn")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QtCore.QSize:
        """Size compactly to the closed label plus right chevron padding."""
        base = super().sizeHint()
        text_w = self.fontMetrics().horizontalAdvance(self.text() or "")
        return QtCore.QSize(min(max(text_w + 30, 68), 116), base.height())

    def minimumSizeHint(self) -> QtCore.QSize:
        """Preserve compact chevron clearance without excess width."""
        return self.sizeHint()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw the flat label and one right-aligned 1.35 px hairline chevron."""
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            cx = float(self.width()) - 10.5
            cy = float(self.height()) * 0.5
            path = QtGui.QPainterPath()
            path.moveTo(cx - 3.5, cy - 1.5)
            path.lineTo(cx, cy + 2.2)
            path.lineTo(cx + 3.5, cy - 1.5)
            color = _CHEVRON_COLOR if self.isEnabled() else _CHEVRON_DISABLED_COLOR
            painter.setPen(
                QtGui.QPen(
                    color,
                    1.35,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        finally:
            painter.end()


def _make_color_dot_icon(color: QtGui.QColor, diameter: int = 6) -> QtGui.QIcon:
    """Render an anti-aliased muted class dot icon centered in a 12x12 px frame."""
    pm = QtGui.QPixmap(12, 12)
    pm.fill(Qt.GlobalColor.transparent)
    draw_color = QtGui.QColor(color)
    needs_ring = draw_color.lightnessF() < 0.40
    if draw_color.lightnessF() < 0.34:
        draw_color = draw_color.lighter(135)
    painter = QtGui.QPainter(pm)
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        pen = (
            QtGui.QPen(QtGui.QColor(210, 214, 222, 120), 0.9)
            if needs_ring
            else QtGui.QPen(Qt.PenStyle.NoPen)
        )
        painter.setPen(pen)
        painter.setBrush(draw_color)
        offset = (12.0 - float(diameter)) * 0.5
        painter.drawEllipse(QtCore.QRectF(offset, offset, float(diameter), float(diameter)))
    finally:
        painter.end()
    return QtGui.QIcon(pm)


def make_combo(parent: QtWidgets.QWidget) -> FlatComboBox:
    """Create a focus-free flat combo box with an explicit QListView for macOS dark mode.

    Args:
        parent: Parent Qt widget.

    Returns:
        Configured :class:`FlatComboBox` ready for Nordic darkroom styling.
    """
    return FlatComboBox(parent)


class _ElidingLabel(QtWidgets.QLabel):
    """Single-line status label that elides overflow gracefully with full tooltip."""

    def setText(self, text: str) -> None:
        """Update label text and mirror full string into the hover tooltip.

        Args:
            text: Full status summary string.
        """
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Draw left-aligned text, eliding only long video names before whole-line fallback."""
        _ = event
        painter = QtGui.QPainter(self)
        try:
            painter.setPen(self.palette().windowText().color())
            painter.setFont(self.font())
            fm = self.fontMetrics()
            max_w = max(0, self.width() - 2)
            raw = self.text()
            rendered = raw
            if fm.horizontalAdvance(raw) > max_w:
                parts = raw.split(" | ")
                vid_idx = next(
                    (
                        i
                        for i, p in enumerate(parts)
                        if p.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
                    ),
                    -1,
                )
                if vid_idx >= 0 and len(parts) >= 3:
                    rest = parts.copy()
                    rest[vid_idx] = ""
                    avail_vid = max_w - fm.horizontalAdvance(" | ".join(rest))
                    if avail_vid >= 36:
                        parts[vid_idx] = fm.elidedText(
                            parts[vid_idx], Qt.TextElideMode.ElideMiddle, avail_vid
                        )
                        rendered = " | ".join(parts)
                if fm.horizontalAdvance(rendered) > max_w:
                    rendered = fm.elidedText(rendered, Qt.TextElideMode.ElideRight, max_w)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                rendered,
            )
        finally:
            painter.end()


def make_field_label(text: str, parent: QtWidgets.QWidget) -> QtWidgets.QLabel:
    """Create a quiet secondary caption label for compact control groups.

    Args:
        text: Short label text.
        parent: Parent Qt widget.

    Returns:
        Styled ``QLabel`` with objectName ``"continuumFieldLabel"``.
    """
    lbl = QtWidgets.QLabel(text, parent)
    lbl.setObjectName("continuumFieldLabel")
    return lbl


def make_vsep(parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
    """Create a subtle 1 px vertical separator between toolbar control groups.

    Args:
        parent: Parent Qt widget.

    Returns:
        ``QFrame`` styled as a 1 x 16 px divider.
    """
    sep = QtWidgets.QFrame(parent)
    sep.setObjectName("continuumToolbarSep")
    sep.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    sep.setFixedSize(1, 16)
    return sep


class ContinuumPlaybackBar(QtWidgets.QWidget):
    """Bottom playback transport, Review pager, Undo/Redo, and selected-bout JABS jump bar."""

    play_toggled = QtCore.Signal()
    step_requested = QtCore.Signal(int)
    speed_changed = QtCore.Signal(float)
    scrub_fraction_moved = QtCore.Signal(float)
    undo_requested = QtCore.Signal()
    redo_requested = QtCore.Signal()
    relabel_requested = QtCore.Signal(str)
    clear_label_requested = QtCore.Signal()
    flag_requested = QtCore.Signal()
    neighbors_requested = QtCore.Signal()
    back_from_neighbors_requested = QtCore.Signal()
    prev_page_requested = QtCore.Signal()
    next_page_requested = QtCore.Signal()
    jump_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Build the playback controls, Review pager, and bout metadata bar.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("continuumBottomBar")
        self._relabel_targets: tuple[str, ...] = ()
        self._relabel_selected_count: int = 0
        self._relabel_manual_count: int = 0
        self._relabel_current_class: str | None = None
        self._relabel_blind_mode: bool = False
        self._relabel_color_for_class: Callable[[str], QtGui.QColor] | None = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(4)

        lay.addLayout(self._build_play_row())
        lay.addLayout(self._build_info_row())

    def _build_play_row(self) -> QtWidgets.QHBoxLayout:
        """Assemble Play/Pause, single-frame step, speed, scrub slider, and time offset."""
        play_row = QtWidgets.QHBoxLayout()
        self._play_btn = QtWidgets.QPushButton("Pause (Space)", self)
        self._play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._play_btn.clicked.connect(self.play_toggled)
        play_row.addWidget(self._play_btn)

        step_back = QtWidgets.QPushButton("< -1f", self)
        step_back.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        step_back.clicked.connect(lambda: self.step_requested.emit(-1))
        play_row.addWidget(step_back)

        step_fwd = QtWidgets.QPushButton("+1f >", self)
        step_fwd.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        step_fwd.clicked.connect(lambda: self.step_requested.emit(1))
        play_row.addWidget(step_fwd)

        self._speed_combo = make_combo(self)
        for spd in SPEED_OPTIONS:
            self._speed_combo.addItem(f"{spd:g}x", spd)
        self._speed_combo.setCurrentIndex(SPEED_OPTIONS.index(DEFAULT_PLAYBACK_SPEED))
        self._speed_combo.currentIndexChanged.connect(
            lambda: self.speed_changed.emit(float(self._speed_combo.currentData()))
        )
        play_row.addWidget(self._speed_combo)

        self._scrub_slider = QtWidgets.QSlider(Qt.Orientation.Horizontal, self)
        self._scrub_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scrub_slider.setRange(0, _SCRUB_STEPS)
        self._scrub_slider.setValue(_SCRUB_STEPS // 2)
        self._scrub_slider.sliderMoved.connect(
            lambda val: self.scrub_fraction_moved.emit(float(val) / float(_SCRUB_STEPS))
        )
        play_row.addWidget(self._scrub_slider, 1)

        self._offset_label = QtWidgets.QLabel("+0.00s", self)
        self._offset_label.setObjectName("continuumOffsetLabel")
        self._offset_label.setAlignment(
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
        )
        self._offset_label.setMinimumWidth(58)
        play_row.addWidget(self._offset_label)
        return play_row

    def _build_info_row(self) -> QtWidgets.QHBoxLayout:
        """Assemble selected bout readout, Review pager, Undo/Redo, and action buttons."""
        info_row = QtWidgets.QHBoxLayout()
        info_row.setSpacing(6)
        self._selected_label = _ElidingLabel("No bout selected", self)
        self._selected_label.setObjectName("continuumSelectedLabel")
        self._selected_label.setMinimumWidth(0)
        self._selected_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Preferred,
        )
        info_row.addWidget(self._selected_label, 1)

        self._prev_page_btn = QtWidgets.QPushButton("< Prev", self)
        self._prev_page_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._prev_page_btn.setToolTip("Previous page of bouts ([ or PgUp)")
        self._prev_page_btn.clicked.connect(self.prev_page_requested)
        info_row.addWidget(self._prev_page_btn)

        self._page_label = QtWidgets.QLabel("Page 1/1", self)
        self._page_label.setObjectName("continuumPageLabel")
        info_row.addWidget(self._page_label)

        self._next_page_btn = QtWidgets.QPushButton("Next >", self)
        self._next_page_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._next_page_btn.setToolTip("Next page of bouts (] or PgDn)")
        self._next_page_btn.clicked.connect(self.next_page_requested)
        info_row.addWidget(self._next_page_btn)

        self._pager_sep = make_vsep(self)
        info_row.addWidget(self._pager_sep)
        self._set_pager_visible(False)

        self._undo_btn = QtWidgets.QPushButton("Undo", self)
        self._undo_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self.undo_requested)
        info_row.addWidget(self._undo_btn)

        self._redo_btn = QtWidgets.QPushButton("Redo", self)
        self._redo_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._redo_btn.setEnabled(False)
        self._redo_btn.clicked.connect(self.redo_requested)
        info_row.addWidget(self._redo_btn)

        info_row.addWidget(make_vsep(self))

        self._relabel_btn = FlatMenuButton("Relabel", self)
        self._relabel_btn.setEnabled(False)
        self._relabel_btn.setToolTip("Relabel or clear manual label for selected bout(s)")
        self._relabel_btn.clicked.connect(self._show_relabel_menu)
        info_row.addWidget(self._relabel_btn)

        flag_btn = QtWidgets.QPushButton("Flag (F)", self)
        flag_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        flag_btn.clicked.connect(self.flag_requested)
        info_row.addWidget(flag_btn)

        self._back_neighbors_btn = QtWidgets.QPushButton("Back", self)
        self._back_neighbors_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._back_neighbors_btn.setVisible(False)
        self._back_neighbors_btn.setToolTip("Return to previous view mode")
        self._back_neighbors_btn.clicked.connect(self.back_from_neighbors_requested)
        info_row.addWidget(self._back_neighbors_btn)

        neighbors_btn = QtWidgets.QPushButton("Neighbors (N)", self)
        neighbors_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        neighbors_btn.clicked.connect(self.neighbors_requested)
        info_row.addWidget(neighbors_btn)

        info_row.addWidget(make_vsep(self))

        jump_btn = QtWidgets.QPushButton("Jump in JABS (Enter)", self)
        jump_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        jump_btn.setObjectName("continuumPrimaryBtn")
        jump_btn.clicked.connect(self.jump_requested)
        info_row.addWidget(jump_btn)
        return info_row

    def _set_pager_visible(self, visible: bool) -> None:
        """Show or hide the Review Mode pagination widgets."""
        for widget in (
            self._prev_page_btn,
            self._page_label,
            self._next_page_btn,
            self._pager_sep,
        ):
            widget.setVisible(bool(visible))

    @property
    def selected_text(self) -> str:
        """Current selected-bout readout text."""
        return self._selected_label.text()

    @property
    def is_pager_visible(self) -> bool:
        """Return ``True`` when the Review Mode page controls are visible."""
        return not self._page_label.isHidden()

    @property
    def page_text(self) -> str:
        """Current Review Mode page summary label text."""
        return self._page_label.text()

    @property
    def is_neighbors_back_visible(self) -> bool:
        """Return ``True`` when the Nearest Neighbors Back button is visible."""
        return not self._back_neighbors_btn.isHidden()

    @property
    def relabel_text(self) -> str:
        """Current closed-state label on the bottom-bar Relabel menu button."""
        return self._relabel_btn.text()

    @property
    def is_relabel_enabled(self) -> bool:
        """Return ``True`` when the bottom-bar Relabel dropdown button is enabled."""
        return self._relabel_btn.isEnabled()

    def _sync_relabel_button(self) -> None:
        """Refresh compact Blind-safe Relabel button label and enabled state."""
        n_sel = self._relabel_selected_count
        self._relabel_btn.setText(f"Relabel ({n_sel})" if n_sel > 1 else "Relabel")
        self._relabel_btn.setEnabled(
            n_sel > 0 and (bool(self._relabel_targets) or self._relabel_manual_count > 0)
        )
        self._relabel_btn.updateGeometry()

    def set_relabel_targets(
        self,
        targets: Sequence[str],
        *,
        color_for_class: Callable[[str], QtGui.QColor] | None = None,
    ) -> None:
        """Update ordered relabel destination classes and dot color resolver.

        Args:
            targets: Target behavior class names in canonical order.
            color_for_class: Optional class-to-QColor lookup for muted dot icons.
        """
        self._relabel_targets = tuple(str(t) for t in targets)
        if color_for_class is not None:
            self._relabel_color_for_class = color_for_class
        self._sync_relabel_button()

    def set_relabel_selection(
        self,
        *,
        selected_count: int,
        manual_count: int,
        current_manual_class: str | None,
        blind_mode: bool,
    ) -> None:
        """Sync active selection counts, manual state, and Blind Mode masking.

        Args:
            selected_count: Number of selected bouts.
            manual_count: Selected bouts backed by an active manual label.
            current_manual_class: Single selected bout's manual class, or ``None``.
            blind_mode: When ``True``, active label checkmarks stay hidden.
        """
        self._relabel_selected_count = max(0, int(selected_count))
        self._relabel_manual_count = max(0, int(manual_count))
        self._relabel_current_class = current_manual_class
        self._relabel_blind_mode = bool(blind_mode)
        self._sync_relabel_button()

    def build_relabel_menu(
        self,
    ) -> tuple[QtWidgets.QMenu, Callable[[QtGui.QAction | None], None]]:
        """Construct the bottom-bar Relabel dropdown menu and action dispatcher.

        Returns:
            Pair ``(menu, dispatch)`` mirroring the tile relabel context actions.
        """
        menu = QtWidgets.QMenu(self)
        relabel_actions: dict[QtGui.QAction, str] = {}
        show_check = (
            self._relabel_selected_count == 1
            and not self._relabel_blind_mode
            and self._relabel_current_class is not None
        )
        for cls_name in self._relabel_targets:
            act = menu.addAction(cls_name)
            if self._relabel_color_for_class is not None:
                act.setIcon(
                    _make_color_dot_icon(
                        quiet_class_color(self._relabel_color_for_class(cls_name))
                    )
                )
            if show_check:
                act.setCheckable(True)
                act.setChecked(cls_name == self._relabel_current_class)
            relabel_actions[act] = cls_name

        if self._relabel_targets:
            menu.addSeparator()
        clear_lbl = (
            f"Clear Manual Labels ({self._relabel_manual_count} of {self._relabel_selected_count})"
            if self._relabel_selected_count > 1
            else "Clear Manual Label"
        )
        act_clear = menu.addAction(clear_lbl)
        act_clear.setEnabled(self._relabel_manual_count > 0)

        def _dispatch(chosen: QtGui.QAction | None) -> None:
            """Emit selected relabel class or clear-label action."""
            if chosen is None:
                return
            if chosen in relabel_actions:
                self.relabel_requested.emit(relabel_actions[chosen])
            elif chosen is act_clear:
                self.clear_label_requested.emit()

        return menu, _dispatch

    def _show_relabel_menu(self) -> None:
        """Open the Relabel menu upward above the button and dispatch chosen action."""
        if not self._relabel_btn.isEnabled():
            return
        menu, dispatch = self.build_relabel_menu()
        try:
            menu_sz = menu.sizeHint()
            pos = self._relabel_btn.mapToGlobal(QtCore.QPoint(0, -menu_sz.height() - 4))
            if pos.y() < 0:
                pos = self._relabel_btn.mapToGlobal(
                    QtCore.QPoint(0, self._relabel_btn.height() + 4)
                )
            chosen = menu.exec(pos)
        finally:
            menu.deleteLater()
        dispatch(chosen)

    def set_review_page_state(
        self,
        *,
        visible: bool,
        page_index: int = 0,
        page_count: int = 1,
        start_rank: int = 0,
        end_rank: int = 0,
        total_bouts: int = 0,
    ) -> None:
        """Configure the Review Mode pager and auto-hide when all bouts fit on 1 page.

        Args:
            visible: ``True`` only when Review Mode is active and ``page_count > 1``.
            page_index: Zero-based active page index.
            page_count: Total available pages.
            start_rank: First 1-based global bout rank shown on this page.
            end_rank: Last 1-based global bout rank shown on this page.
            total_bouts: Total number of bouts in the active behavior.
        """
        show = bool(visible) and page_count > 1
        self._set_pager_visible(show)
        if not show:
            return
        self._page_label.setText(
            f"Page {page_index + 1}/{page_count} ({start_rank}-{end_rank} of {total_bouts})"
        )
        self._prev_page_btn.setEnabled(page_index > 0)
        self._next_page_btn.setEnabled(page_index + 1 < page_count)

    def set_neighbors_back_visible(self, visible: bool) -> None:
        """Show or hide the compact Back button when inspecting Nearest Neighbors.

        Args:
            visible: ``True`` when the user entered Neighbors mode from another view.
        """
        self._back_neighbors_btn.setVisible(bool(visible))

    def set_playing(self, playing: bool) -> None:
        """Update Play/Pause button label.

        Args:
            playing: Whether playback is active.
        """
        self._play_btn.setText("Pause (Space)" if playing else "Play (Space)")

    def set_undo_redo_enabled(self, can_undo: bool, can_redo: bool) -> None:
        """Enable or disable Undo and Redo buttons.

        Args:
            can_undo: Whether an edit can be undone.
            can_redo: Whether an undone edit can be re-applied.
        """
        self._undo_btn.setEnabled(bool(can_undo))
        self._redo_btn.setEnabled(bool(can_redo))

    def set_offset(self, offset_sec: float, min_sec: float, max_sec: float) -> None:
        """Update scrub slider position and physical offset readout.

        Args:
            offset_sec: Current synchronized physical time relative to bout anchor.
            min_sec: Earliest relative timestamp across displayed tiles.
            max_sec: Latest relative timestamp across displayed tiles.
        """
        self._offset_label.setText(f"{offset_sec:+.2f}s")
        span = max(max_sec - min_sec, 1e-4)
        frac = min(max((offset_sec - min_sec) / span, 0.0), 1.0)
        self._scrub_slider.blockSignals(True)
        self._scrub_slider.setValue(round(frac * _SCRUB_STEPS))
        self._scrub_slider.blockSignals(False)

    def set_selected_text(self, text: str) -> None:
        """Update bottom selected-bout metadata readout.

        Args:
            text: Formatted rank, class, video, animal, and frame readout.
        """
        self._selected_label.setText(text)
