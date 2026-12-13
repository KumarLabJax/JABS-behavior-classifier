"""Side-positioned hover explanation popover and controller for BALE menus."""

from __future__ import annotations

import contextlib
import logging

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shiboken6 import isValid as _shiboken_is_valid

from jabs.ui.dialogs.bale_theme import (
    MENU_HELP_BODY_QSS,
    MENU_HELP_POPOVER_QSS,
    MENU_HELP_TITLE_QSS,
)

logger = logging.getLogger(__name__)

_ACTION_ICON_PREFIXES = ("↺ ", "✕ ", "○ ", "✂ ")


def _is_valid_qobj(obj: object) -> bool:
    """Return True when ``obj`` is a live PySide6 QObject backed by valid C++ state."""
    return isinstance(obj, QtCore.QObject) and _shiboken_is_valid(obj)


class MenuHoverHelpPopover(QtWidgets.QFrame):
    """Side-positioned wrapped explanation popover for hovered BALE menu actions."""

    _FIXED_WIDTH = 276
    _GAP_PX = 10
    _SCREEN_MARGIN_PX = 8

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize the non-activating frameless menu help popover."""
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("baleMenuHelpPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedWidth(self._FIXED_WIDTH)
        self.setStyleSheet(MENU_HELP_POPOVER_QSS)

        vbox = QtWidgets.QVBoxLayout(self)
        vbox.setContentsMargins(12, 10, 12, 10)
        vbox.setSpacing(4)

        inner_w = self._FIXED_WIDTH - 24

        self.title_label = QtWidgets.QLabel(self)
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setWordWrap(True)
        self.title_label.setFixedWidth(inner_w)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.title_label.setStyleSheet(MENU_HELP_TITLE_QSS)
        vbox.addWidget(self.title_label)

        self.body_label = QtWidgets.QLabel(self)
        self.body_label.setTextFormat(Qt.TextFormat.PlainText)
        self.body_label.setWordWrap(True)
        self.body_label.setFixedWidth(inner_w)
        self.body_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.body_label.setStyleSheet(MENU_HELP_BODY_QSS)
        vbox.addWidget(self.body_label)

    def show_for_menu_action(
        self,
        menu: QtWidgets.QMenu,
        action: QtGui.QAction,
        title: str,
        body: str,
    ) -> None:
        """Measure wrapped text and position the popover beside ``menu``.

        Args:
            menu: Visible menu hosting the hovered action.
            action: Hovered ``QAction`` whose geometry anchors vertical placement.
            title: Short action heading rendered in bold at the top of the popover.
            body: Plain-English explanation text wrapped inside the popover.
        """
        inner_w = self._FIXED_WIDTH - 24
        self.title_label.setText(title)
        self.body_label.setText(body)
        t_h = max(16, self.title_label.heightForWidth(inner_w))
        b_h = max(16, self.body_label.heightForWidth(inner_w))
        self.title_label.setFixedHeight(t_h)
        self.body_label.setFixedHeight(b_h)
        layout = self.layout()
        if layout is not None:
            layout.activate()

        pop_w = self._FIXED_WIDTH
        pop_h = max(44, 10 + t_h + 4 + b_h + 10 + 4)
        self.setFixedSize(pop_w, pop_h)

        m_top_left = menu.mapToGlobal(QtCore.QPoint(0, 0))
        m_size = menu.size()
        if m_size.width() <= 0 or m_size.height() <= 0:
            m_size = menu.sizeHint()
        menu_left = m_top_left.x()
        menu_right = menu_left + m_size.width()
        act_rect = menu.actionGeometry(action)
        anchor_y = menu.mapToGlobal(act_rect.topLeft()).y() - 4

        screen = QtGui.QGuiApplication.screenAt(m_top_left) or menu.screen()
        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1440, 900)

        left_x = menu_left - pop_w - self._GAP_PX
        right_x = menu_right + self._GAP_PX
        fits_left = left_x >= avail.left() + self._SCREEN_MARGIN_PX
        fits_right = right_x + pop_w <= avail.right() - self._SCREEN_MARGIN_PX

        if action.menu() is not None:
            if fits_left:
                x = left_x
            elif fits_right:
                x = right_x
            else:
                x = max(
                    avail.left() + self._SCREEN_MARGIN_PX,
                    min(left_x, avail.right() - pop_w - self._SCREEN_MARGIN_PX),
                )
        else:
            if fits_right:
                x = right_x
            elif fits_left:
                x = left_x
            else:
                x = max(
                    avail.left() + self._SCREEN_MARGIN_PX,
                    min(right_x, avail.right() - pop_w - self._SCREEN_MARGIN_PX),
                )

        y = max(
            avail.top() + self._SCREEN_MARGIN_PX,
            min(anchor_y, avail.bottom() - pop_h - self._SCREEN_MARGIN_PX),
        )
        self.move(x, y)
        self.show()
        self.raise_()


class MenuHoverHelpController(QtCore.QObject):
    """Owns hover timers, leave/enter filtering, and the side explanation popover for menus."""

    _SHOW_DELAY_MS = 220
    _HIDE_CHECK_DELAY_MS = 80

    def __init__(self, parent_widget: QtWidgets.QWidget) -> None:
        """Initialize the shared hover-help controller attached to ``parent_widget``."""
        super().__init__(parent_widget)
        self.popover = MenuHoverHelpPopover(parent_widget)
        self.popover.hide()
        self.show_timer = QtCore.QTimer(self)
        self.show_timer.setSingleShot(True)
        self.show_timer.timeout.connect(self.show_pending)
        self.hide_timer = QtCore.QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._check_hide)
        self._pending: tuple[QtWidgets.QMenu, QtGui.QAction] | None = None
        self._active_menu: QtWidgets.QMenu | None = None
        self._attached_menus: list[QtWidgets.QMenu] = []
        self._is_shutting_down = False

    def attach(self, menu: QtWidgets.QMenu) -> None:
        """Attach hover and hide handling to ``menu`` idempotently.

        Args:
            menu: Menu instance whose hovered action tooltips should render in the popover.
        """
        menu.setToolTipsVisible(False)
        if menu.property("_bale_help_attached"):
            return
        menu.setProperty("_bale_help_attached", True)
        self._attached_menus.append(menu)
        menu.destroyed.connect(self._on_menu_destroyed)
        menu.hovered.connect(self._on_sender_hovered)
        menu.aboutToHide.connect(self._on_sender_about_to_hide)
        menu.aboutToShow.connect(self._on_sender_about_to_show)
        menu.installEventFilter(self)

    def detach(self, menu: QtWidgets.QMenu) -> None:
        """Detach hover-help listeners and drop ``menu`` from tracking before destruction.

        Args:
            menu: Previously attached ``QMenu`` instance about to be cleared or deleted.
        """
        self._attached_menus = [
            m for m in self._attached_menus if m is not menu and _is_valid_qobj(m)
        ]
        if self._pending is not None and self._pending[0] is menu:
            self.show_timer.stop()
            self._pending = None
        if self._active_menu is menu:
            self.hide()
        if not _is_valid_qobj(menu):
            return
        menu.setProperty("_bale_help_attached", False)
        with contextlib.suppress(RuntimeError):
            menu.removeEventFilter(self)
        for sig, slot in (
            (menu.destroyed, self._on_menu_destroyed),
            (menu.hovered, self._on_sender_hovered),
            (menu.aboutToHide, self._on_sender_about_to_hide),
            (menu.aboutToShow, self._on_sender_about_to_show),
        ):
            with contextlib.suppress(RuntimeError):
                sig.disconnect(slot)

    def _on_menu_destroyed(self, obj: object = None) -> None:
        """Remove destroyed menus from tracking lists so teardown never touches dead handles."""
        self._attached_menus = [
            m for m in self._attached_menus if m is not obj and _is_valid_qobj(m)
        ]
        if self._active_menu is obj or not _is_valid_qobj(self._active_menu):
            self._active_menu = None
        if self._pending is not None and (
            self._pending[0] is obj or not _is_valid_qobj(self._pending[0])
        ):
            self._pending = None

    def _on_sender_hovered(self, action: QtGui.QAction | None) -> None:
        """Forward a sender menu's hovered signal to hover handling safely."""
        menu = self.sender()
        if isinstance(menu, QtWidgets.QMenu) and _is_valid_qobj(menu):
            self._on_action_hovered(menu, action)

    def _on_sender_about_to_hide(self) -> None:
        """Forward a sender menu's aboutToHide signal cleanly."""
        menu = self.sender()
        if isinstance(menu, QtWidgets.QMenu):
            self._on_menu_about_to_hide(menu)

    def _on_sender_about_to_show(self) -> None:
        """Clear stale pending hover targets when an attached menu opens."""
        if self._is_shutting_down:
            return
        self.show_timer.stop()
        self._pending = None

    def _on_action_hovered(self, menu: QtWidgets.QMenu, action: QtGui.QAction | None) -> None:
        """Schedule or hide the help popover when hovering an action in an attached menu."""
        self.hide_timer.stop()
        if (
            self._is_shutting_down
            or not _is_valid_qobj(menu)
            or not _is_valid_qobj(action)
            or action is None
            or action.isSeparator()
        ):
            self.hide()
            return
        tip = action.toolTip().strip()
        plain_lbl = action.text().replace("&", "").strip()
        if not tip or tip == plain_lbl:
            self.hide()
            return
        self._pending = (menu, action)
        if self.popover.isVisible():
            self.show_pending()
        else:
            self.show_timer.start(self._SHOW_DELAY_MS)

    def show_pending(self) -> None:
        """Render the popover for the currently hovered action."""
        if self._is_shutting_down or self._pending is None:
            return
        menu, action = self._pending
        if not _is_valid_qobj(menu) or not _is_valid_qobj(action):
            self.hide()
            return
        tip = action.toolTip().strip()
        title = action.text().replace("&", "").strip()
        for prefix in _ACTION_ICON_PREFIXES:
            if title.startswith(prefix):
                title = title[len(prefix) :].strip()
        if not tip or tip == title:
            self.hide()
            return
        self._active_menu = menu
        self.popover.show_for_menu_action(menu, action, title, tip)

    def _on_menu_about_to_hide(self, menu: QtWidgets.QMenu) -> None:
        """Cancel pending timers and dismiss help popups when a menu closes."""
        if self._is_shutting_down:
            return
        if self._pending is not None and self._pending[0] is menu:
            self.show_timer.stop()
            self._pending = None
        if self._active_menu is menu:
            self.hide()
        QtWidgets.QToolTip.hideText()

    def _check_hide(self) -> None:
        """Hide the active help popover once the cursor leaves all attached menus."""
        self._attached_menus = [m for m in self._attached_menus if _is_valid_qobj(m)]
        if any(m.isVisible() and m.underMouse() for m in self._attached_menus):
            return
        self.hide()

    def hide(self) -> None:
        """Stop timers and hide the active help popover immediately."""
        self.show_timer.stop()
        self.hide_timer.stop()
        self._pending = None
        self._active_menu = None
        self.popover.hide()
        QtWidgets.QToolTip.hideText()

    def shutdown(self) -> None:
        """Disable timers and hide popovers cleanly during dialog teardown."""
        self._is_shutting_down = True
        self.hide()
        for menu in list(self._attached_menus):
            self.detach(menu)
        self._attached_menus.clear()

    def eventFilter(self, source: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Start or cancel the hide timer when pointer leaves or enters attached menus.

        Args:
            source: Qt object receiving the intercepted event.
            event: Incoming Qt event instance.

        Returns:
            ``False`` so normal menu event processing continues unmodified.
        """
        if self._is_shutting_down or not _is_valid_qobj(source):
            return False
        if isinstance(source, QtWidgets.QMenu) and source.property("_bale_help_attached"):
            if event.type() == QtCore.QEvent.Type.Leave:
                self.hide_timer.start(self._HIDE_CHECK_DELAY_MS)
            elif event.type() == QtCore.QEvent.Type.Enter:
                self.hide_timer.stop()
        return False
