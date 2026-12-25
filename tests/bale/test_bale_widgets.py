"""Focused headless UI tests for `jabs.ui.bale.widgets`."""

from __future__ import annotations

import pytest

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    from jabs.ui.bale.theme import (
        make_chip_button,
        make_color_dot_icon,
        make_overlay_icon_button,
    )
    from jabs.ui.bale.widgets import (
        ActiveFilterChipsBar,
        BoutInspectorCard,
        ClosestBoutRowDisplay,
        ClosestBoutsPanel,
        MapOverlayToolbar,
    )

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


def test_bale_theme_icon_and_chip_factories() -> None:
    """Verify monochrome icon, chip button, and color dot helper factories."""
    _ensure_qapp()
    overlay_btn = make_overlay_icon_button("zoom_in", tooltip="Zoom in", checkable=True)
    assert overlay_btn.isCheckable() is True
    assert not overlay_btn.icon().isNull()

    chip_btn = make_chip_button("✕ Tag", tooltip="Clear tag")
    assert chip_btn.text() == "✕ Tag"
    assert not make_color_dot_icon("#2E6B4E", size=7).isNull()


def test_closest_bouts_panel_populates_emits_and_clears() -> None:
    """Verify neighbor population, click emission, and empty-state reset."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    try:
        panel = ClosestBoutsPanel(host)
        clicked_ids: list[int] = []
        double_clicked_ids: list[int] = []
        panel.bout_clicked.connect(clicked_ids.append)
        panel.bout_double_clicked.connect(double_clicked_ids.append)
        panel.set_neighbors(
            [
                ClosestBoutRowDisplay(
                    bout_idx=7,
                    class_name="Grooming",
                    class_hex="#2E6B4E",
                    class_tooltip="Bout #7",
                    clip_text="cage_1 • Animal 0",
                    clip_tooltip="v1.mp4",
                    duration_text="1.5 s",
                    similarity_text="91%",
                )
            ],
            eyebrow="CLOSEST BOUTS",
            summary="1 of 1 match Grooming",
            filter_text="Filter (1)",
            filter_tooltip="Filter to nearest",
            filter_enabled=True,
        )
        assert panel.table.rowCount() == 1
        assert panel.bout_idx_at_row(0) == 7
        panel._on_cell_clicked(0, 0)
        assert clicked_ids == [7]
        panel._on_cell_double_clicked(0, 0)
        assert double_clicked_ids == [7]
        panel._on_cell_clicked(99, 0)
        panel._on_cell_double_clicked(99, 0)
        assert clicked_ids == [7]
        assert double_clicked_ids == [7]

        # Right- and middle-button double-clicks do not emit bout_double_clicked
        clicked_ids.clear()
        double_clicked_ids.clear()
        host.resize(360, 220)
        host.show()
        QtWidgets.QApplication.processEvents()
        it0 = panel.table.item(0, 0)
        assert it0 is not None
        pos0 = QtCore.QPointF(panel.table.visualItemRect(it0).center())
        for btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            for ev_type, btns in (
                (QtCore.QEvent.Type.MouseButtonPress, btn),
                (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
                (QtCore.QEvent.Type.MouseButtonDblClick, btn),
                (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            ):
                QtWidgets.QApplication.sendEvent(
                    panel.table.viewport(),
                    QtGui.QMouseEvent(
                        ev_type, pos0, pos0, btn, btns, Qt.KeyboardModifier.NoModifier
                    ),
                )
        assert clicked_ids == []
        assert double_clicked_ids == []

        # Left double-click emits normally when row 0 keeps the same bout, and suppresses if replaced
        for ev_type, btns in (
            (QtCore.QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
            (QtCore.QEvent.Type.MouseButtonDblClick, Qt.MouseButton.LeftButton),
            (QtCore.QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton),
        ):
            QtWidgets.QApplication.sendEvent(
                panel.table.viewport(),
                QtGui.QMouseEvent(
                    ev_type,
                    pos0,
                    pos0,
                    Qt.MouseButton.LeftButton,
                    btns,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )
        assert clicked_ids == [7]
        assert double_clicked_ids == [7]

        clicked_ids.clear()
        double_clicked_ids.clear()
        QtWidgets.QApplication.sendEvent(
            panel.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonPress,
                pos0,
                pos0,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            panel.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos0,
                pos0,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        panel.set_neighbors(
            [
                ClosestBoutRowDisplay(
                    bout_idx=9,
                    class_name="Grooming",
                    class_hex="#2E6B4E",
                    class_tooltip="Bout #9",
                    clip_text="cage_2 • Animal 0",
                    clip_tooltip="v2.mp4",
                    duration_text="1.0 s",
                    similarity_text="88%",
                )
            ],
            eyebrow="CLOSEST BOUTS",
            summary="1 of 1 match Grooming",
            filter_text="Filter (1)",
            filter_tooltip="Filter to nearest",
            filter_enabled=True,
        )
        QtWidgets.QApplication.sendEvent(
            panel.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonDblClick,
                pos0,
                pos0,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QtWidgets.QApplication.sendEvent(
            panel.table.viewport(),
            QtGui.QMouseEvent(
                QtCore.QEvent.Type.MouseButtonRelease,
                pos0,
                pos0,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        assert clicked_ids == [7]
        assert double_clicked_ids == []

        panel.set_empty(summary="Cleared", filter_enabled=False)
        assert panel.table.rowCount() == 0
    finally:
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_map_overlay_toolbar_and_active_filter_chips_bar() -> None:
    """Verify overlay toolbar placement and active filter chip bar state."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    host.resize(520, 420)
    host.show()
    try:
        overlays = MapOverlayToolbar(host, show_legend=False, parent=host)
        overlays.reposition(show_view_toggle=True)
        assert overlays.view_overlay.isVisible() is True
        assert overlays.tools_overlay.geometry().left() >= 8

        chips_bar = ActiveFilterChipsBar(host)
        events_log: list[str] = []
        chips_bar.set_chips(
            [
                ("✕ Tag", "Clear tag", lambda: events_log.append("tag")),
                ("✕ State", "Clear state", lambda: events_log.append("state")),
            ],
            reset_callback=lambda: events_log.append("reset"),
        )
        assert chips_bar.isVisible() is True
        assert chips_bar.flow_layout.count() == 3
        chips_bar.set_chips([])
        assert chips_bar.isVisible() is False
    finally:
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        QtWidgets.QApplication.processEvents()


def test_bout_inspector_card_severity_and_slots() -> None:
    """Verify diagnosis severity updates and canvas/bottom widget insertion."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    try:
        card = BoutInspectorCard(host)
        card.set_diagnosis_severity("warn")
        assert card.play_clip_btn.objectName() == ""
        plot_slot = QtWidgets.QLabel("Plot", host)
        bottom_slot = QtWidgets.QLabel("Bottom", host)
        card.set_plot_canvas(plot_slot)
        card.add_bottom_widget(bottom_slot)
        assert card.card_vbox.indexOf(plot_slot) >= 0
        assert card.card_vbox.indexOf(bottom_slot) >= 0
    finally:
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
