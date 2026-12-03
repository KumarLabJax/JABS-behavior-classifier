from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

try:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QWidget

    from jabs.ui.behavior_timeline.behavior_timeline_widget import BehaviorTimelineWidget
    from jabs.ui.behavior_timeline.frame_ruler_widget import FrameRulerWidget
    from jabs.ui.behavior_timeline.track_widgets.timeline_util import (
        frame_pixel_widths,
        window_geometry,
    )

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


@pytest.mark.parametrize("width", [600, 1005, 1200])
def test_ticks_line_up_with_detail_bar_in_timeline_layout(width: int) -> None:
    """In the real timeline layout, each tick sits at the center of its frame in the bars.

    The detail bars are inset by the identity frame and track widget margins, so they
    are narrower than the ruler; the expected positions come from the pixel edges the
    bar itself draws with, mapped into ruler coordinates.
    """
    num_frames = 1000
    current_frame = 500
    pose = mock.Mock(num_identities=2, num_frames=num_frames)
    pose.identity_index_to_display.side_effect = str

    timeline = BehaviorTimelineWidget()
    timeline.pose = pose
    timeline.resize(width, 300)
    timeline.show()
    QApplication.processEvents()

    ruler = timeline._frame_labels
    bar = ruler._reference_bar
    assert bar is not None
    assert bar.width() < ruler.width()

    window_size = ruler._window_size
    frame_width = bar.width() / ruler._nframes
    geometry = window_geometry(current_frame, window_size, num_frames, frame_width)
    edges = geometry.x0 + np.concatenate(
        ([0], np.cumsum(frame_pixel_widths(geometry, frame_width)))
    )

    start = current_frame - window_size
    for frame in range(start, current_frame + window_size + 1, 50):
        k = frame - start
        left = ruler.mapFromGlobal(bar.mapToGlobal(QPoint(int(edges[k]), 0))).x()
        right = ruler.mapFromGlobal(bar.mapToGlobal(QPoint(int(edges[k + 1]), 0))).x()
        assert ruler._frame_center_x(frame, start) == pytest.approx((left + right) / 2)

    timeline.close()


def test_ticks_span_ruler_width_without_reference_bar() -> None:
    """With no reference bar, the window spans the ruler's own width."""
    ruler = FrameRulerWidget()
    ruler.resize(1005, ruler.sizeHint().height())

    # 1005 / 201 = 5 pixels per frame, so window frame 0 spans pixels 0-5
    assert ruler._frame_center_x(400, 400) == pytest.approx(2.5)
    assert ruler._frame_center_x(600, 400) == pytest.approx(1002.5)


def test_ticks_stay_distinct_below_window_frame_count() -> None:
    """A ruler narrower than the 201-frame window still spreads its ticks apart."""
    ruler = FrameRulerWidget()
    ruler.resize(180, ruler.sizeHint().height())

    positions = [ruler._frame_center_x(frame, 400) for frame in (400, 450, 500, 550, 600)]
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)


@pytest.mark.parametrize(
    ("frame", "expected"),
    [(-50, False), (0, True), (25, False), (950, True), (999, False), (1000, False)],
    ids=["before_start", "first_frame", "between_ticks", "last_tick", "last_frame", "past_end"],
)
def test_has_tick_only_on_existing_frames(frame: int, expected: bool) -> None:
    """Ticks fall every 50 frames and never past the last frame of the video."""
    ruler = FrameRulerWidget()
    ruler.set_num_frames(1000)

    assert ruler._has_tick(frame) is expected


def _send_double_click(widget: QWidget, x: float, button: Qt.MouseButton) -> None:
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


def test_double_click_ruler_emits_frame_seek_aligned_with_ticks() -> None:
    """Double-clicking a tick label in standalone or layout mode seeks to that frame."""
    ruler = FrameRulerWidget()
    ruler.resize(1005, ruler.sizeHint().height())
    ruler.set_num_frames(1000)
    ruler.set_current_frame(500)

    emitted: list[int] = []
    ruler.frame_seek_requested.connect(emitted.append)

    tick_550_x = ruler._frame_center_x(550, 400)
    _send_double_click(ruler, tick_550_x, Qt.MouseButton.LeftButton)
    _send_double_click(ruler, tick_550_x, Qt.MouseButton.RightButton)
    assert emitted == [550]

    # Also verify alignment inside BehaviorTimelineWidget where reference bar is inset
    pose = mock.Mock(num_identities=2, num_frames=1000)
    pose.identity_index_to_display.side_effect = str
    timeline = BehaviorTimelineWidget()
    timeline.pose = pose
    timeline.set_current_frame(500)
    timeline.resize(900, 300)
    timeline.show()
    QApplication.processEvents()

    layout_emitted: list[int] = []
    timeline.frame_seek_requested.connect(layout_emitted.append)
    layout_ruler = timeline._frame_labels
    tick_450_x = layout_ruler._frame_center_x(450, 400)
    _send_double_click(layout_ruler, tick_450_x, Qt.MouseButton.LeftButton)
    assert layout_emitted == [450]

    ruler.close()
    timeline.close()


def test_double_click_in_the_ruler_margins_does_not_seek() -> None:
    """Double-clicks outside the reference bar's span have no frame and do not seek."""
    pose = mock.Mock(num_identities=2, num_frames=1000)
    pose.identity_index_to_display.side_effect = str
    timeline = BehaviorTimelineWidget()
    timeline.pose = pose
    timeline.set_current_frame(500)
    timeline.resize(900, 300)
    timeline.show()
    QApplication.processEvents()

    emitted: list[int] = []
    timeline.frame_seek_requested.connect(emitted.append)
    ruler = timeline._frame_labels
    x0, bar_width = ruler._bar_span()
    assert x0 > 1, "the reference bar is inset from the ruler's left edge"

    _send_double_click(ruler, x0 / 2, Qt.MouseButton.LeftButton)
    _send_double_click(ruler, x0 + bar_width + 0.5, Qt.MouseButton.LeftButton)
    assert emitted == []

    _send_double_click(ruler, x0 + bar_width / 2, Qt.MouseButton.LeftButton)
    assert emitted == [500]

    timeline.close()
