from __future__ import annotations

from unittest import mock

import pytest

try:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    from jabs.core.enums import ClassifierMode
    from jabs.ui.behavior_timeline.behavior_timeline_widget import BehaviorTimelineWidget

    SKIP_UI_TESTS = False
    SKIP_REASON = None
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


@pytest.fixture(scope="module", autouse=True)
def qapp():
    """Ensure a QApplication exists for UI-related tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_binary_prediction_bar_compact_follows_identity_mode() -> None:
    """Switching identity mode after load resizes the binary prediction bar.

    The widgets are created while in All Animals mode (compact); switching to
    Selected Animal must expand them without needing a video reload, and switching
    back must compact them again.
    """
    pose = mock.Mock(num_identities=2, num_frames=100)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    timeline.pose = pose
    timeline.active_identity_index = 0

    pred_widget = timeline._prediction_overview_widgets[0][0]
    assert timeline._label_overview_widgets[0].compact
    assert pred_widget.compact

    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ACTIVE
    assert not timeline._label_overview_widgets[0].compact
    assert not pred_widget.compact

    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    assert timeline._label_overview_widgets[0].compact
    assert pred_widget.compact

    timeline.close()


def _send_mouse_press(widget, button: Qt.MouseButton) -> None:
    """Dispatch a synthetic MouseButtonPress at the center of ``widget``."""
    pos = QPointF(max(widget.width() / 2.0, 1.0), max(widget.height() / 2.0, 1.0))
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        pos,
        pos,
        pos,
        button,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, event)


def test_clicking_ethogram_track_emits_identity_selected_in_all_mode() -> None:
    """Left-clicking an animal's label or prediction track in ALL mode selects that animal."""
    pose = mock.Mock(num_identities=3, num_frames=100)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    timeline.pose = pose
    timeline.show()

    emitted: list[int] = []
    timeline.identity_selected.connect(emitted.append)

    _send_mouse_press(timeline._label_overview_widgets[1], Qt.MouseButton.LeftButton)
    _send_mouse_press(timeline._prediction_overview_widgets[2][0], Qt.MouseButton.LeftButton)
    # Right-click should not trigger identity selection
    _send_mouse_press(timeline._label_overview_widgets[0], Qt.MouseButton.RightButton)
    assert emitted == [1, 2]

    # While a label selection is active, clicking another animal's track row is ignored
    emitted.clear()
    timeline.start_selection(10)
    _send_mouse_press(timeline._label_overview_widgets[1], Qt.MouseButton.LeftButton)
    _send_mouse_press(timeline._prediction_overview_widgets[2][0], Qt.MouseButton.LeftButton)
    assert emitted == []
    timeline.clear_selection()
    _send_mouse_press(timeline._label_overview_widgets[1], Qt.MouseButton.LeftButton)
    assert emitted == [1]

    # Switching to ACTIVE mode ignores track-widget click filtering
    emitted.clear()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ACTIVE
    _send_mouse_press(timeline._label_overview_widgets[0], Qt.MouseButton.LeftButton)
    assert emitted == []

    timeline.close()


def test_clicking_identity_header_and_selector_strip_syncs_active_highlight() -> None:
    """Header buttons and the bottom Animal selector bar emit once and track active state."""
    pose = mock.Mock(num_identities=3, num_frames=100)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    timeline.pose = pose

    emitted: list[int] = []
    timeline.identity_selected.connect(emitted.append)

    # Clicking row header emits once without double-firing from eventFilter
    header_buttons = timeline._identity_frames[2].findChildren(QPushButton)
    assert len(header_buttons) == 1
    assert header_buttons[0].text() == "Animal 2 [2]:"
    header_buttons[0].click()
    assert emitted == [2]

    # Bottom selector bar works in both ALL and ACTIVE modes and tracks active_identity_index
    selector = timeline._identity_selector_widget
    assert selector is not None
    assert selector._buttons[0].text().startswith("* ")
    timeline.active_identity_index = 1
    assert selector._buttons[1].text().startswith("* ")
    assert not selector._buttons[0].text().startswith("* ")

    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ACTIVE
    selector._buttons[2].click()
    assert emitted == [2, 2]

    # Resetting pose clears stale click targets and rebuilds selector buttons cleanly
    pose2 = mock.Mock(num_identities=12, num_frames=100)
    pose2.identity_index_to_display.side_effect = str
    timeline.pose = pose2
    assert timeline._identity_selector_widget is not None
    assert set(timeline._identity_selector_widget._buttons.keys()) == set(range(12))
    header_11 = timeline._identity_frames[11].findChildren(QPushButton)
    assert len(header_11) == 1
    assert header_11[0].text() == "Animal 11:"

    timeline.close()


def _send_mouse_double_click(widget: QWidget, x: float, button: Qt.MouseButton) -> None:
    """Dispatch a synthetic MouseButtonDblClick at ``(x, center_y)`` on ``widget``."""
    pos = QPointF(x, max(widget.height() / 2.0, 1.0))
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonDblClick,
        pos,
        pos,
        pos,
        button,
        button,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, event)


def test_double_click_seek_forwards_from_all_timeline_bars_and_ruler() -> None:
    """Overview, detail, prediction, per-class, and ruler bars forward clickSeek."""
    num_frames = 1000
    pose = mock.Mock(num_identities=2, num_frames=num_frames)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.pose = pose
    timeline.set_current_frame(500)
    timeline.resize(1100, 400)
    timeline.show()
    QApplication.processEvents()

    seek_frames: list[int] = []
    timeline.frame_seek_requested.connect(seek_frames.append)

    label_track = timeline._label_overview_widgets[0]
    pred_track = timeline._prediction_overview_widgets[0][0]
    overview_x = label_track._timeline_widget.width() * 0.25
    detail_x = label_track._label_widget.width() / 2.0

    # Binary mode: label overview, label detail, prediction overview, prediction detail, ruler
    _send_mouse_double_click(label_track._timeline_widget, overview_x, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(label_track._label_widget, detail_x, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(pred_track._timeline_widget, overview_x, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(pred_track._label_widget, detail_x, Qt.MouseButton.LeftButton)
    ruler_tick_x = timeline._frame_labels._frame_center_x(550, 400)
    _send_mouse_double_click(timeline._frame_labels, ruler_tick_x, Qt.MouseButton.LeftButton)
    assert seek_frames == [250, 500, 250, 500, 550]

    # Multiclass mode: combined and per-class bars also forward clickSeek
    seek_frames.clear()
    timeline.set_classifier_mode(ClassifierMode.MULTICLASS, ["Grooming", "Rearing"])
    timeline.set_current_frame(500)
    QApplication.processEvents()

    combined_track = timeline._combined_prediction_widgets[0]
    assert combined_track is not None
    per_class_track = timeline._prediction_overview_widgets[0][1]
    _send_mouse_double_click(
        combined_track._label_widget,
        combined_track._label_widget.width() / 2.0,
        Qt.MouseButton.LeftButton,
    )
    _send_mouse_double_click(
        per_class_track._label_widget,
        per_class_track._label_widget.width() / 2.0,
        Qt.MouseButton.LeftButton,
    )
    assert seek_frames == [500, 500]

    timeline.close()


def test_double_click_seek_preserves_selection_and_handles_all_mode() -> None:
    """clickSeek works mid-selection without changing animal and cooperates with ALL clicks."""
    pose = mock.Mock(num_identities=2, num_frames=1000)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    timeline.pose = pose
    timeline.set_current_frame(400)
    timeline.resize(1100, 400)
    timeline.show()
    QApplication.processEvents()

    identities: list[int] = []
    seek_frames: list[int] = []
    timeline.identity_selected.connect(identities.append)
    timeline.frame_seek_requested.connect(seek_frames.append)

    # Not selecting: press switches identity and double-click seeks
    other_bar = timeline._label_overview_widgets[1]._timeline_widget
    _send_mouse_press(other_bar, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(other_bar, other_bar.width() * 0.5, Qt.MouseButton.LeftButton)
    assert identities == [1]
    assert seek_frames == [500]

    # Mid-selection: animal switching is blocked while double-click seek still fires
    identities.clear()
    seek_frames.clear()
    timeline.start_selection(350)
    _send_mouse_press(other_bar, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(other_bar, other_bar.width() * 0.6, Qt.MouseButton.LeftButton)
    assert identities == []
    assert seek_frames == [600]

    timeline.close()
