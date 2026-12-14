"""Focused headless UI tests for `jabs.ui.dialogs.bale_menu_help`."""

from __future__ import annotations

import pytest

try:
    from PySide6 import QtCore, QtWidgets

    from jabs.ui.dialogs.bale_menu_help import MenuHoverHelpController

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
    return app


def test_menu_hover_help_shows_popover_and_hides_on_menu_clear() -> None:
    """Verify hover help displays on action hover and hides when cleared."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    host.resize(400, 300)
    host.show()
    try:
        ctrl = MenuHoverHelpController(host)
        menu = QtWidgets.QMenu(host)
        act = menu.addAction("✕ Test Action")
        act.setToolTip("Plain-English action explanation.")
        ctrl.attach(menu)
        assert menu.property("_bale_help_attached") is True

        ctrl._on_action_hovered(menu, act)
        ctrl.show_pending()
        assert ctrl.popover.title_label.text() == "Test Action"
        assert ctrl.popover.body_label.text() == "Plain-English action explanation."

        menu.clear()
        ctrl.show_pending()
        assert ctrl.popover.isVisible() is False
        ctrl.shutdown()
    finally:
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_menu_hover_help_detach_and_deleted_menu_safety() -> None:
    """Verify detach removes tracked menus and deferred deletion is tolerated."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    host.resize(400, 300)
    host.show()
    try:
        ctrl = MenuHoverHelpController(host)
        temp_menu = QtWidgets.QMenu(host)
        temp_act = temp_menu.addAction("↺ Temp Action")
        temp_act.setToolTip("Transient menu explanation.")
        ctrl.attach(temp_menu)
        assert temp_menu in ctrl._attached_menus

        ctrl._on_action_hovered(temp_menu, temp_act)
        ctrl.detach(temp_menu)
        assert temp_menu not in ctrl._attached_menus
        assert temp_menu.property("_bale_help_attached") is False

        temp_menu.deleteLater()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
        ctrl.show_pending()
        ctrl._check_hide()
        ctrl.shutdown()
        assert ctrl.popover.isVisible() is False
    finally:
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()
