from __future__ import annotations

import time
from unittest import mock

import pytest

from jabs.behavior_search import (
    BehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    PredictionSearchKind,
    SearchHit,
    TimelineAnnotationSearchQuery,
)
from jabs.core.enums import ClassifierMode

try:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    import jabs.ui.behavior_timeline.behavior_timeline_widget as timeline_module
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


def _all_mode_timeline() -> tuple[BehaviorTimelineWidget, list[int]]:
    """An All Animals timeline for two animals at frame 400, and the frames it seeks to."""
    pose = mock.Mock(num_identities=2, num_frames=1000)
    pose.identity_index_to_display.side_effect = str
    timeline = BehaviorTimelineWidget()
    timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
    timeline.pose = pose
    timeline.set_current_frame(400)
    timeline.resize(1100, 400)
    timeline.show()
    QApplication.processEvents()

    seek_frames: list[int] = []
    timeline.frame_seek_requested.connect(seek_frames.append)
    return timeline, seek_frames


def test_double_click_that_switches_animals_seeks_to_the_pressed_frame() -> None:
    """A double-click on another animal's row seeks to the frame under its first press.

    The first press makes that animal active, which can expand its bars and move a
    different widget under the cursor before the second press. Each case below sends the
    double-click to a different widget than the press, as a moved layout would.
    """
    timeline, seek_frames = _all_mode_timeline()
    assert timeline._active_identity_index == 0
    overview = timeline._label_overview_widgets[1]._timeline_widget
    row = next(w for w, i in timeline._widget_to_identity_index.items() if i == 1)

    # pressed at the overview bar's center (frame 500); the second press lands on a bar
    # that maps its own position to frame 100
    other_bar = timeline._label_overview_widgets[0]._timeline_widget
    _send_mouse_press(overview, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(other_bar, other_bar.width() * 0.1, Qt.MouseButton.LeftButton)
    assert seek_frames == [500]

    # the second press lands on the row itself, where no bar handles it
    seek_frames.clear()
    _send_mouse_press(overview, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(row, 1.0, Qt.MouseButton.LeftButton)
    assert seek_frames == [500]

    timeline.close()


def test_double_click_without_an_animal_switch_seeks_to_its_own_frame() -> None:
    """A press on the active animal's row moves nothing, so the bar's own frame is used."""
    timeline, seek_frames = _all_mode_timeline()
    active_bar = timeline._label_overview_widgets[0]._timeline_widget

    _send_mouse_press(active_bar, Qt.MouseButton.LeftButton)
    _send_mouse_double_click(active_bar, active_bar.width() * 0.25, Qt.MouseButton.LeftButton)
    assert seek_frames == [250]

    timeline.close()


def test_an_old_animal_switching_press_does_not_redirect_a_double_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A press longer ago than the double-click interval is not part of the double-click."""
    timeline, seek_frames = _all_mode_timeline()
    overview = timeline._label_overview_widgets[1]._timeline_widget

    _send_mouse_press(overview, Qt.MouseButton.LeftButton)
    later = time.monotonic() + 10
    monkeypatch.setattr(timeline_module.time, "monotonic", lambda: later)
    _send_mouse_double_click(overview, overview.width() * 0.25, Qt.MouseButton.LeftButton)
    assert seek_frames == [250]

    timeline.close()


_PREDICTION_QUERY = PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION)


@pytest.mark.parametrize(
    ("mode", "query", "hit_behaviors", "expected"),
    [
        (
            ClassifierMode.MULTICLASS,
            _PREDICTION_QUERY,
            ["Walk", "Run"],
            {"combined": ["Walk", "Run"], "rows": [[], ["Run"], ["Walk"]]},
        ),
        (
            ClassifierMode.MULTICLASS,
            TimelineAnnotationSearchQuery(),
            [None],
            {"combined": [None], "rows": [[None], [None], [None]]},
        ),
        (ClassifierMode.BINARY, _PREDICTION_QUERY, ["Walk", "Run"], {"rows": [["Walk", "Run"]]}),
    ],
    ids=["multiclass-predictions", "multiclass-annotations", "binary-predictions"],
)
def test_search_results_go_to_the_rows_of_their_class(
    monkeypatch: pytest.MonkeyPatch,
    mode: ClassifierMode,
    query: BehaviorSearchQuery,
    hit_behaviors: list[str | None],
    expected: dict[str, list],
) -> None:
    """In multi-class mode, a class's row shows only its own hits and the annotations."""
    pose = mock.Mock(num_identities=1, num_frames=100)
    pose.identity_index_to_display.side_effect = str
    timeline = BehaviorTimelineWidget()
    timeline.pose = pose
    timeline.set_classifier_mode(mode, ["Run", "Walk"])
    shown: dict[int, list[str | None]] = {}
    monkeypatch.setattr(
        timeline_module.PredictionTrackWidget,
        "set_search_results",
        lambda self, hits: shown.update({id(self): [hit.behavior for hit in hits]}),
    )

    timeline.set_search_results(
        query, [SearchHit("a.avi", "0", behavior, 5, 9) for behavior in hit_behaviors]
    )

    rows = timeline._prediction_overview_widgets[0]
    assert [shown[id(row)] for row in rows] == expected["rows"]
    combined = timeline._combined_prediction_widgets[0]
    assert (None if combined is None else shown[id(combined)]) == expected.get("combined")
    timeline.close()
