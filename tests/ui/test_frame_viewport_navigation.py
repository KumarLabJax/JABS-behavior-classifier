"""Headless UI tests for videoCrop pan, scroll-wheel zoom, auto-follow, and persistence."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from shapely.geometry import box

from jabs.io.pose_estimation import open_pose_file

try:
    from PySide6 import QtCore, QtGui
    from PySide6.QtWidgets import QApplication

    from jabs.ui.constants import KEEP_CROP_ON_VIDEO_CHANGE_KEY, MIN_CROP_SIZE
    from jabs.ui.main_window.main_window import MainWindow
    from jabs.ui.player_widget import PlayerWidget
    from jabs.ui.player_widget.frame_with_overlays import FrameWithOverlaysWidget
    from jabs.ui.player_widget.overlays.control_overlay import ControlOverlay
    from jabs.ui.settings_dialog.settings_dialog import JabsSettingsDialog
    from jabs.ui.settings_dialog.video_player_group import VideoPlayerSettingsGroup
    from jabs.video_reader.blank_frame_reader import BlankFrameReader

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as exc:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {exc}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


@pytest.fixture(scope="module", autouse=True)
def qapp() -> Iterator[QApplication]:
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _make_frame(width: int = 800, height: int = 800) -> QtGui.QImage:
    """Create a solid RGB QImage of the requested size."""
    img = QtGui.QImage(width, height, QtGui.QImage.Format.Format_RGB888)
    img.fill(QtGui.QColor(40, 40, 40))
    return img


@pytest.fixture
def frame_widget() -> Iterator[FrameWithOverlaysWidget]:
    """Return a rendered 400x400 FrameWithOverlaysWidget holding an 800x800 frame."""
    widget = FrameWithOverlaysWidget()
    widget.resize(400, 400)
    widget.update_frame(_make_frame(800, 800), 0)
    widget.grab()
    yield widget
    widget.close()
    widget.deleteLater()
    QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def _mouse_event(
    event_type: QtCore.QEvent.Type,
    pos: QtCore.QPoint,
    button: QtCore.Qt.MouseButton | None = None,
    buttons: QtCore.Qt.MouseButton | None = None,
) -> QtGui.QMouseEvent:
    """Build a synthetic QMouseEvent at widget coordinates ``pos``."""
    pos_f = QtCore.QPointF(pos)
    return QtGui.QMouseEvent(
        event_type,
        pos_f,
        pos_f,
        QtCore.Qt.MouseButton.NoButton if button is None else button,
        QtCore.Qt.MouseButton.NoButton if buttons is None else buttons,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )


def _wheel_event(
    pos: QtCore.QPoint,
    delta_y: int = 0,
    pixel_delta_y: int = 0,
) -> QtGui.QWheelEvent:
    """Build a synthetic vertical QWheelEvent at widget coordinates ``pos``."""
    pos_f = QtCore.QPointF(pos)
    return QtGui.QWheelEvent(
        pos_f,
        pos_f,
        QtCore.QPoint(0, pixel_delta_y),
        QtCore.QPoint(0, delta_y),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def _pinch_event(
    pos: QtCore.QPoint,
    value: float,
    gesture_type: QtCore.Qt.NativeGestureType | None = None,
) -> QtGui.QNativeGestureEvent:
    """Build a synthetic QNativeGestureEvent at widget coordinates ``pos``."""
    resolved_type = (
        QtCore.Qt.NativeGestureType.ZoomNativeGesture if gesture_type is None else gesture_type
    )
    pt = QtCore.QPointF(pos)
    return QtGui.QNativeGestureEvent(
        resolved_type,
        QtGui.QPointingDevice.primaryPointingDevice(),
        0,
        pt,
        pt,
        pt,
        value,
        QtCore.QPointF(0.0, 0.0),
        0,
    )


def _make_pose_mock(
    identities: list[int],
    hulls_by_id: dict[int, list[object]],
) -> mock.Mock:
    """Create a mock pose object providing convex hulls for arbitrary identity IDs."""
    pose = mock.Mock(identities=identities, has_bounding_boxes=False, fps=30, cm_per_pixel=None)
    pose.identity_index_to_display.side_effect = str
    pose.get_identity_convex_hulls.side_effect = lambda ident: hulls_by_id[ident]
    return pose


def test_widget_to_image_coords_accounts_for_crop_rect(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """widget_to_image_coords maps widget points into the active crop rectangle."""
    frame_widget.set_crop_rect(QtCore.QRect(200, 300, 200, 200))
    frame_widget.grab()

    top_left = frame_widget.widget_to_image_coords(0, 0)
    center = frame_widget.widget_to_image_coords(200, 200)

    assert top_left == (200, 300)
    assert center == (300, 400)


def test_letterboxed_1600x800_viewport_pan_wheel_and_margin_click() -> None:
    """Letterboxed 1600x800 frame maps coords, pans, zooms, and ignores margin clicks."""
    widget = FrameWithOverlaysWidget()
    try:
        widget.resize(400, 400)
        widget.update_frame(_make_frame(1600, 800), 0)
        widget.grab()

        assert widget.scaled_pix_x == 0
        assert widget.scaled_pix_y == 100
        assert widget.scaled_pix_width == 400
        assert widget.scaled_pix_height == 200
        assert widget.widget_to_image_coords(0, 100) == (0, 0)
        assert widget.widget_to_image_coords(200, 200) == (800, 400)

        clicks: list[dict[str, int]] = []
        widget.pixmap_clicked.connect(clicks.append)

        # Clicking in the top letterbox margin (y=20) must not emit pixmap_clicked.
        widget.mousePressEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPoint(200, 20),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )
        widget.mouseReleaseEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPoint(200, 20),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
            )
        )
        assert clicks == []

        # Crop to (400, 200, 400, 200) (1.0 image px per widget px) and pan.
        widget.set_crop_rect(QtCore.QRect(400, 200, 400, 200))
        widget.grab()
        widget.mousePressEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPoint(200, 200),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )
        widget.mouseMoveEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPoint(300, 250),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.MouseButton.LeftButton,
            )
        )
        assert widget.crop_rect == QtCore.QRect(300, 150, 400, 200)
        widget.mouseReleaseEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPoint(300, 250),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.MouseButton.NoButton,
            )
        )

        # Wheel zoom at center (500, 250) stays anchored within +/-2 px.
        before = widget.widget_to_image_coords(200, 200)
        widget.wheelEvent(_wheel_event(QtCore.QPoint(200, 200), delta_y=120))
        widget.grab()
        after = widget.widget_to_image_coords(200, 200)
        assert widget.crop_rect is not None
        assert widget.crop_rect.width() < 400
        assert abs(after[0] - before[0]) <= 2
        assert abs(after[1] - before[1]) <= 2
    finally:
        widget.close()
        widget.deleteLater()
        QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_drag_to_pan_moves_viewport_and_clamps_without_emitting_click(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Dragging while cropped pans 1:1, clamps to bounds, and does not emit pixmap_clicked."""
    clicks: list[dict[str, int]] = []
    frame_widget.pixmap_clicked.connect(clicks.append)
    frame_widget.set_crop_rect(QtCore.QRect(200, 200, 200, 200))
    frame_widget.grab()

    frame_widget.mouseMoveEvent(
        _mouse_event(QtCore.QEvent.Type.MouseMove, QtCore.QPoint(200, 200))
    )
    assert frame_widget.cursor().shape() == QtCore.Qt.CursorShape.OpenHandCursor

    # Drag (+100, +50) widget px at 0.5 img/widget scale -> crop shifts (-50, -25) to (150, 175).
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPoint(200, 200),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(300, 250),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    assert frame_widget.is_panning is True
    assert frame_widget.cursor().shape() == QtCore.Qt.CursorShape.ClosedHandCursor
    assert frame_widget.crop_rect == QtCore.QRect(150, 175, 200, 200)

    # Overshoot drag far right/down -> clamps cleanly at (0, 0) preserving (200, 200) size.
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(900, 900),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    assert frame_widget.crop_rect == QtCore.QRect(0, 0, 200, 200)

    frame_widget.mouseReleaseEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPoint(900, 900),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )
    assert frame_widget.is_panning is False
    assert clicks == []


def test_non_left_buttons_ignored_and_lost_release_resets_pan(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Right/middle clicks do not pan or emit clicks, and lost left-release clears pan state."""
    clicks: list[dict[str, int]] = []
    frame_widget.pixmap_clicked.connect(clicks.append)
    frame_widget.set_crop_rect(QtCore.QRect(200, 200, 200, 200))
    frame_widget.grab()

    for button in (QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.MiddleButton):
        frame_widget.mousePressEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QPoint(200, 200),
                button,
                button,
            )
        )
        frame_widget.mouseMoveEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseMove,
                QtCore.QPoint(260, 260),
                QtCore.Qt.MouseButton.NoButton,
                button,
            )
        )
        frame_widget.mouseReleaseEvent(
            _mouse_event(
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QPoint(260, 260),
                button,
                QtCore.Qt.MouseButton.NoButton,
            )
        )
        assert frame_widget.is_panning is False
        assert frame_widget.crop_rect == QtCore.QRect(200, 200, 200, 200)
        assert clicks == []

    # Start a real left-button pan, then deliver MouseMove with buttons=NoButton (lost release).
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPoint(200, 200),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(240, 240),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    assert frame_widget.is_panning is True
    assert frame_widget.cursor().shape() == QtCore.Qt.CursorShape.ClosedHandCursor

    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(250, 250),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )
    assert frame_widget.is_panning is False
    assert frame_widget.cursor().shape() == QtCore.Qt.CursorShape.OpenHandCursor


def test_short_click_while_cropped_emits_pixmap_clicked_with_cropped_coords(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Clicking without exceeding the drag threshold selects the animal at cropped image coords."""
    clicks: list[dict[str, int]] = []
    frame_widget.pixmap_clicked.connect(clicks.append)
    frame_widget.set_crop_rect(QtCore.QRect(100, 200, 200, 200))
    frame_widget.grab()

    press_pt = QtCore.QPoint(200, 200)
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            press_pt,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseReleaseEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPoint(201, 201),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )

    assert len(clicks) == 1
    assert clicks[0] == {"x": 200, "y": 300}
    assert frame_widget.crop_rect == QtCore.QRect(100, 200, 200, 200)


def test_wheel_zoom_anchors_cursor_and_resets_at_full_frame(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Scroll-wheel zoom keeps cursor anchor fixed, clamps min crop, and resets on full zoom."""
    anchor_widget = QtCore.QPoint(100, 300)  # rel=(0.25, 0.75) -> image (200, 600)
    before = frame_widget.widget_to_image_coords(anchor_widget.x(), anchor_widget.y())
    assert before == (200, 600)

    for _ in range(2):
        frame_widget.wheelEvent(_wheel_event(anchor_widget, delta_y=120))
        frame_widget.grab()

    assert frame_widget.is_cropped is True
    after = frame_widget.widget_to_image_coords(anchor_widget.x(), anchor_widget.y())
    assert abs(after[0] - before[0]) <= 2
    assert abs(after[1] - before[1]) <= 2

    # Repeatedly zoom in -> clamps cleanly at MIN_CROP_SIZE.
    for _ in range(40):
        frame_widget.wheelEvent(_wheel_event(anchor_widget, delta_y=120))
        frame_widget.grab()
    assert frame_widget.crop_rect is not None
    assert frame_widget.crop_rect.width() >= MIN_CROP_SIZE
    assert frame_widget.crop_rect.height() >= MIN_CROP_SIZE

    # Zoom out repeatedly -> auto-resets crop cleanly.
    for _ in range(50):
        frame_widget.wheelEvent(_wheel_event(anchor_widget, delta_y=-120))
        frame_widget.grab()
    assert frame_widget.is_cropped is False
    assert frame_widget.crop_rect is None


@pytest.mark.parametrize("use_pixel_delta", [False, True], ids=["angleDelta", "pixelDelta"])
def test_small_delta_zoom_out_from_min_crop_does_not_stall(
    frame_widget: FrameWithOverlaysWidget,
    use_pixel_delta: bool,
) -> None:
    """Repeated small angleDelta or trackpad pixelDelta zoom-outs expand cleanly from min crop."""
    anchor = QtCore.QPoint(200, 200)
    frame_widget.set_crop_rect(QtCore.QRect(100, 100, MIN_CROP_SIZE, MIN_CROP_SIZE))
    frame_widget.grab()

    for _ in range(6):
        event = (
            _wheel_event(anchor, delta_y=0, pixel_delta_y=-10)
            if use_pixel_delta
            else _wheel_event(anchor, delta_y=-10)
        )
        frame_widget.wheelEvent(event)
        frame_widget.grab()

    assert frame_widget.crop_rect is not None
    assert frame_widget.crop_rect.width() > MIN_CROP_SIZE
    assert frame_widget.crop_rect.height() > MIN_CROP_SIZE


def test_select_mode_cancelled_cleanly_by_wheel_and_reset(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """ControlOverlay._select_mode cancels cleanly on wheelEvent() and reset()."""
    overlay: ControlOverlay = frame_widget._control_overlay
    overlay._select_mode = True
    frame_widget.wheelEvent(_wheel_event(QtCore.QPoint(200, 200), delta_y=120))
    assert overlay._select_mode is False

    overlay._select_mode = True
    frame_widget.reset()
    assert overlay._select_mode is False


def test_pinch_zoom_anchors_cursor_and_resets_at_full_frame(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Trackpad pinch-to-zoom anchors under the cursor and auto-resets at full frame."""
    anchor_widget = QtCore.QPoint(100, 300)  # rel=(0.25, 0.75) -> image (200, 600)
    before = frame_widget.widget_to_image_coords(anchor_widget.x(), anchor_widget.y())
    assert before == (200, 600)

    ev_in = _pinch_event(anchor_widget, 0.4)
    QApplication.sendEvent(frame_widget, ev_in)
    frame_widget.grab()

    assert ev_in.isAccepted()
    assert frame_widget.is_cropped is True
    assert frame_widget.crop_rect is not None
    expected_w = round(800 * math.exp(-0.4))
    assert abs(frame_widget.crop_rect.width() - expected_w) <= 1
    assert abs(frame_widget.crop_rect.height() - expected_w) <= 1
    after = frame_widget.widget_to_image_coords(anchor_widget.x(), anchor_widget.y())
    assert abs(after[0] - before[0]) <= 2
    assert abs(after[1] - before[1]) <= 2

    ev_out = _pinch_event(anchor_widget, -0.6)
    QApplication.sendEvent(frame_widget, ev_out)
    frame_widget.grab()

    assert ev_out.isAccepted()
    assert frame_widget.is_cropped is False
    assert frame_widget.crop_rect is None


def test_pinch_zoom_accumulates_small_deltas_and_resets_on_gesture_boundary(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Small trackpad pinch deltas expand from MIN_CROP_SIZE and reset at gesture boundaries."""
    anchor = QtCore.QPoint(200, 200)
    frame_widget.set_crop_rect(QtCore.QRect(100, 100, MIN_CROP_SIZE, MIN_CROP_SIZE))
    frame_widget.grab()

    for _ in range(4):
        ev = _pinch_event(anchor, -0.015)
        QApplication.sendEvent(frame_widget, ev)
        assert ev.isAccepted()
        frame_widget.grab()

    assert frame_widget.crop_rect is not None
    assert frame_widget.crop_rect.width() > MIN_CROP_SIZE
    assert frame_widget.crop_rect.height() > MIN_CROP_SIZE

    frame_widget._pinch_delta_accum = 0.02
    QApplication.sendEvent(
        frame_widget,
        _pinch_event(
            anchor,
            0.0,
            gesture_type=QtCore.Qt.NativeGestureType.BeginNativeGesture,
        ),
    )
    assert frame_widget._pinch_delta_accum == 0.0

    frame_widget._pinch_delta_accum = -0.02
    QApplication.sendEvent(
        frame_widget,
        _pinch_event(
            anchor,
            0.0,
            gesture_type=QtCore.Qt.NativeGestureType.EndNativeGesture,
        ),
    )
    assert frame_widget._pinch_delta_accum == 0.0


def test_pinch_zoom_respects_auto_follow_active_animal(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Pinch-to-zoom keeps the active animal centered when Auto-Follow is enabled."""
    pose = _make_pose_mock([0], {0: [box(180, 180, 220, 220)]})  # centroid (200, 200)
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 400, 400))
    frame_widget.grab()
    frame_widget.follow_active_animal = True
    frame_widget.grab()

    ev = _pinch_event(QtCore.QPoint(320, 320), 0.35)
    QApplication.sendEvent(frame_widget, ev)
    frame_widget.grab()

    assert ev.isAccepted()
    assert frame_widget.follow_active_animal is True
    assert frame_widget.crop_rect is not None
    assert frame_widget.crop_rect.width() < 400
    assert abs(frame_widget.crop_rect.center().x() - 200) <= 2
    assert abs(frame_widget.crop_rect.center().y() - 200) <= 2


def test_pinch_zoom_ignores_invalid_events_and_cancels_crop_selection(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Invalid/out-of-bounds native gestures are ignored; valid pinch cancels crop selection."""
    # Force vertical letterboxing so y=10 is outside the scaled pixmap.
    frame_widget.update_frame(_make_frame(800, 400), 0)
    frame_widget.grab()
    assert frame_widget._scaled_pix_y > 10

    for bad_ev in (
        _pinch_event(QtCore.QPoint(200, 10), 0.4),
        _pinch_event(QtCore.QPoint(200, 200), 0.0),
        _pinch_event(QtCore.QPoint(200, 200), float("nan")),
        _pinch_event(
            QtCore.QPoint(200, 200),
            0.4,
            gesture_type=QtCore.Qt.NativeGestureType.RotateNativeGesture,
        ),
    ):
        QApplication.sendEvent(frame_widget, bad_ev)
        assert not bad_ev.isAccepted()
        assert frame_widget.is_cropped is False

    overlay: ControlOverlay = frame_widget._control_overlay
    overlay._select_mode = True
    ev_valid = _pinch_event(QtCore.QPoint(200, 200), 0.3)
    QApplication.sendEvent(frame_widget, ev_valid)
    assert ev_valid.isAccepted()
    assert overlay._select_mode is False
    assert frame_widget.is_cropped is True


def test_non_square_zoom_in_stops_when_either_dimension_hits_min_crop(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Zoom-in must stop once either crop edge reaches MIN_CROP_SIZE to preserve aspect ratio."""
    anchor = QtCore.QPoint(200, 200)
    wide_min = QtCore.QRect(100, 100, MIN_CROP_SIZE * 2, MIN_CROP_SIZE)
    tall_min = QtCore.QRect(100, 100, MIN_CROP_SIZE, MIN_CROP_SIZE * 2)

    for rect in (wide_min, tall_min):
        frame_widget.set_crop_rect(rect)
        frame_widget.grab()

        ev_wheel = _wheel_event(anchor, delta_y=120)
        QApplication.sendEvent(frame_widget, ev_wheel)
        frame_widget.grab()
        assert ev_wheel.isAccepted()
        assert frame_widget.crop_rect == rect
        assert frame_widget._wheel_delta_accum == 0.0

        ev_pinch = _pinch_event(anchor, 0.3)
        QApplication.sendEvent(frame_widget, ev_pinch)
        frame_widget.grab()
        assert ev_pinch.isAccepted()
        assert frame_widget.crop_rect == rect
        assert frame_widget._pinch_delta_accum == 0.0

    ev_out = _wheel_event(anchor, delta_y=-120)
    QApplication.sendEvent(frame_widget, ev_out)
    frame_widget.grab()
    assert ev_out.isAccepted()
    assert frame_widget.crop_rect is not None
    assert frame_widget.crop_rect.width() > tall_min.width()
    assert frame_widget.crop_rect.height() > tall_min.height()


def test_follow_active_animal_tracks_frames_handles_missing_hull_and_disengages_on_drag(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Auto-follow tracks active mouse centroid across frames and disengages on manual drag."""
    hull_id0 = [
        box(180, 180, 220, 220),  # frame 0 centroid (200, 200)
        box(580, 380, 620, 420),  # frame 1 centroid (600, 400)
        None,  # frame 2 missing hull -> hold previous crop
    ]
    hull_id1 = [
        box(480, 580, 520, 620),  # centroid (500, 600)
        box(480, 580, 520, 620),
        box(480, 580, 520, 620),
    ]
    pose = _make_pose_mock([0, 1], {0: hull_id0, 1: hull_id1})
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    frame_widget.grab()

    follow_events: list[bool] = []
    frame_widget.follow_active_animal_changed.connect(follow_events.append)

    frame_widget.follow_active_animal = True
    assert frame_widget.follow_active_animal is True
    assert frame_widget.crop_rect == QtCore.QRect(100, 100, 200, 200)

    # Frame 1 moves active animal to (600, 400).
    frame_widget.update_frame(_make_frame(800, 800), 1)
    assert frame_widget.crop_rect == QtCore.QRect(500, 300, 200, 200)

    # Frame 2 has missing hull -> crop stays stably at (500, 300).
    frame_widget.update_frame(_make_frame(800, 800), 2)
    assert frame_widget.crop_rect == QtCore.QRect(500, 300, 200, 200)

    # Wheel zoom while Auto-Follow is enabled keeps crop centered on active animal.
    frame_widget.update_frame(_make_frame(800, 800), 0)
    assert frame_widget.crop_rect == QtCore.QRect(100, 100, 200, 200)
    frame_widget.wheelEvent(_wheel_event(QtCore.QPoint(50, 50), delta_y=120))
    frame_widget.grab()
    assert frame_widget.follow_active_animal is True
    assert frame_widget.crop_rect is not None
    assert abs(frame_widget.crop_rect.center().x() - 200) <= 1
    assert abs(frame_widget.crop_rect.center().y() - 200) <= 1

    # Switching active identity re-centers on animal 1 at (500, 600).
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    frame_widget.set_active_identity(1)
    assert frame_widget.crop_rect == QtCore.QRect(400, 500, 200, 200)

    # Manual drag turns Auto-Follow off.
    frame_widget.grab()
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPoint(200, 200),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(240, 240),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseReleaseEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPoint(240, 240),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )
    assert frame_widget.follow_active_animal is False
    assert follow_events == [True, False]


def test_switching_active_identity_recenters_crop_without_auto_follow(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Switching animals while cropped re-centers the crop even when Auto-Follow is off."""
    pose = _make_pose_mock(
        [0, 1, 2],
        {
            0: [box(180, 180, 220, 220)],  # centroid (200, 200)
            1: [box(580, 480, 620, 520)],  # centroid (600, 500)
            2: [None],
        },
    )
    frame_widget.set_pose(pose)
    frame_widget.set_active_identity(0)
    frame_widget.set_crop_rect(QtCore.QRect(100, 100, 200, 200))
    assert frame_widget.follow_active_animal is False

    # Switching to identity 1 re-centers the 200x200 crop on (600, 500) while keeping Follow off.
    frame_widget.set_active_identity(1)
    assert frame_widget.crop_rect == QtCore.QRect(500, 400, 200, 200)
    assert frame_widget.follow_active_animal is False

    # Switching to an identity with no hull on this frame keeps the existing crop unchanged.
    frame_widget.set_active_identity(2)
    assert frame_widget.crop_rect == QtCore.QRect(500, 400, 200, 200)

    # Re-calling set_active_identity for the already-active identity while Follow is off must
    # not clobber a manually panned crop (including after preserve_crop=True video changes).
    frame_widget.set_crop_rect(QtCore.QRect(10, 20, 200, 200))
    frame_widget.set_active_identity(2)
    assert frame_widget.crop_rect == QtCore.QRect(10, 20, 200, 200)

    # Disabling active-identity emphasis (e.g. jabs-viewer) suppresses crop recentering.
    frame_widget.emphasize_active_identity = False
    frame_widget.set_active_identity(0)
    assert frame_widget.crop_rect == QtCore.QRect(10, 20, 200, 200)


def test_follow_active_animal_gating_and_non_contiguous_identity_ids(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """can_follow_active_animal gates Follow across pose-less videos and arbitrary identity IDs."""
    follow_events: list[bool] = []
    frame_widget.follow_active_animal_changed.connect(follow_events.append)

    # Pose is None -> Follow unavailable and cannot be enabled.
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    assert frame_widget.can_follow_active_animal is False
    frame_widget.follow_active_animal = True
    assert frame_widget.follow_active_animal is False

    # Pose with non-contiguous IDs [10, 25], active identity 25.
    pose = _make_pose_mock(
        [10, 25],
        {
            10: [box(80, 80, 120, 120)],
            25: [box(580, 480, 620, 520)],  # centroid (600, 500)
        },
    )
    frame_widget.set_pose(pose)
    frame_widget.set_active_identity(25)
    assert frame_widget.can_follow_active_animal is True

    frame_widget.follow_active_animal = True
    assert frame_widget.follow_active_animal is True
    assert frame_widget.crop_rect == QtCore.QRect(500, 400, 200, 200)

    # Turning emphasize_active_identity off (as in jabs-viewer) disables Auto-Follow.
    frame_widget.emphasize_active_identity = False
    assert frame_widget.can_follow_active_animal is False
    assert frame_widget.follow_active_animal is False

    # Re-enable emphasis + follow, then switch to pose-less video with preserve_crop=True.
    frame_widget.emphasize_active_identity = True
    frame_widget.follow_active_animal = True
    frame_widget.reset(preserve_crop=True)
    assert frame_widget.is_cropped is True
    assert frame_widget.follow_active_animal is True
    frame_widget.set_pose(None)
    assert frame_widget.is_cropped is True
    assert frame_widget.follow_active_animal is False
    assert follow_events[-1] is False


def test_brightness_contrast_with_crop_paints_cleanly(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Cropping before brightness/contrast renders non-default adjustments without error."""
    frame_widget.set_crop_rect(QtCore.QRect(100, 100, 200, 200))
    frame_widget._on_brightness_changed(1.4)
    frame_widget._on_contrast_changed(1.5)
    rendered = frame_widget.grab()
    assert not rendered.isNull()


def test_reset_preserve_crop_and_clamping_for_smaller_video(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """reset(preserve_crop=True) keeps crop across videos and clamps to smaller resolutions."""
    frame_widget.set_crop_rect(QtCore.QRect(600, 600, 200, 200))
    frame_widget.set_pose(_make_pose_mock([0], {0: [box(680, 680, 720, 720)]}))
    frame_widget.follow_active_animal = True

    frame_widget.reset(preserve_crop=True)
    assert frame_widget.is_cropped is True
    assert frame_widget.follow_active_animal is True

    # Next video is smaller (400x400) -> crop clamps cleanly inside (400, 400).
    frame_widget.update_frame(_make_frame(400, 400), 0)
    assert frame_widget.crop_rect == QtCore.QRect(200, 200, 200, 200)

    # Full reset clears both crop and auto-follow.
    frame_widget.reset(preserve_crop=False)
    assert frame_widget.is_cropped is False
    assert frame_widget.follow_active_animal is False


def test_control_overlay_follow_badge_valid_crop_exact_dimensions_and_guards(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Overlay gates Follow badge on pose, ignores tiny crops, and crops exact abs(dx) x abs(dy)."""
    overlay: ControlOverlay = frame_widget._control_overlay
    frame_widget.mouseMoveEvent(
        _mouse_event(QtCore.QEvent.Type.MouseMove, QtCore.QPoint(200, 200))
    )
    frame_widget.grab()
    assert overlay._follow_badge.isEmpty()

    # Tiny drag (< MIN_CROP_SIZE) in select mode is ignored.
    overlay._select_mode = True
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPoint(100, 100),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(102, 102),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseReleaseEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPoint(102, 102),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )
    assert frame_widget.is_cropped is False

    # Valid drag from (50, 50) to (150, 200) in 400x400 widget displaying 800x800 image
    # yields exact (100, 100, 200, 300) without a +1 px QRect off-by-one.
    overlay._select_mode = True
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QPoint(50, 50),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseMoveEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPoint(150, 200),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    frame_widget.mouseReleaseEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonRelease,
            QtCore.QPoint(150, 200),
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.NoButton,
        )
    )
    assert frame_widget.crop_rect == QtCore.QRect(100, 100, 200, 300)

    # Cropped without pose -> Follow badge stays hidden.
    frame_widget.grab()
    assert overlay._follow_badge.isEmpty()

    # Attach pose and center crop -> Follow badge appears and clicking it toggles Follow.
    frame_widget.set_pose(_make_pose_mock([0], {0: [box(180, 180, 220, 220)]}))
    frame_widget.set_crop_rect(QtCore.QRect(100, 100, 200, 200))
    frame_widget.grab()
    assert not overlay._follow_badge.isEmpty()

    badge_center = overlay._follow_badge.center()
    frame_widget.mouseMoveEvent(_mouse_event(QtCore.QEvent.Type.MouseMove, badge_center))
    assert frame_widget.cursor().shape() == QtCore.Qt.CursorShape.ArrowCursor

    # Non-left click on badge must be ignored.
    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            badge_center,
            QtCore.Qt.MouseButton.RightButton,
            QtCore.Qt.MouseButton.RightButton,
        )
    )
    assert frame_widget.follow_active_animal is False

    frame_widget.mousePressEvent(
        _mouse_event(
            QtCore.QEvent.Type.MouseButtonPress,
            badge_center,
            QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.MouseButton.LeftButton,
        )
    )
    assert frame_widget.follow_active_animal is True


def test_player_widget_load_stream_honors_keep_crop_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PlayerWidget._load_stream preserves or clears crop according to keep_crop_on_video_change."""
    monkeypatch.setattr(
        "jabs.ui.player_widget.player_widget.PlayerThread",
        mock.MagicMock(),
    )
    player = PlayerWidget()
    try:
        player._frame_widget.resize(400, 400)
        player._load_stream(
            BlankFrameReader(width=800, height=800, num_frames=10, fps=30),
            Path("a.mp4"),
            None,
            None,
        )
        player._frame_widget.set_crop_rect(QtCore.QRect(100, 150, 200, 200))

        player.keep_crop_on_video_change = True
        pose_two = _make_pose_mock(
            [0, 1],
            {
                0: [box(180, 180, 220, 220)],
                1: [box(580, 480, 620, 520)],
            },
        )
        player._load_stream(
            BlankFrameReader(width=800, height=800, num_frames=10, fps=30),
            Path("b.mp4"),
            pose_two,
            None,
        )
        assert player._frame_widget.crop_rect == QtCore.QRect(100, 150, 200, 200)

        player._display_image(_make_frame(800, 800), 0)
        player.set_active_identity(1)
        assert player._frame_widget.crop_rect == QtCore.QRect(500, 400, 200, 200)

        player.keep_crop_on_video_change = False
        player._load_stream(
            BlankFrameReader(width=800, height=800, num_frames=10, fps=30),
            Path("c.mp4"),
            None,
            None,
        )
        assert player._frame_widget.crop_rect is None
    finally:
        player.close()
        player.deleteLater()
        QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_video_player_settings_group_defaults_and_roundtrip() -> None:
    """VideoPlayerSettingsGroup defaults to True and coerces bool and string QSettings values."""
    group = VideoPlayerSettingsGroup()
    try:
        assert group.get_values() == {KEEP_CROP_ON_VIDEO_CHANGE_KEY: True}

        group.set_values({KEEP_CROP_ON_VIDEO_CHANGE_KEY: "false"})
        assert group.get_values() == {KEEP_CROP_ON_VIDEO_CHANGE_KEY: False}

        group.set_values({KEEP_CROP_ON_VIDEO_CHANGE_KEY: "true"})
        assert group.get_values() == {KEEP_CROP_ON_VIDEO_CHANGE_KEY: True}

        group.set_values({})
        assert group.get_values() == {KEEP_CROP_ON_VIDEO_CHANGE_KEY: True}
    finally:
        group.close()
        group.deleteLater()
        QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_jabs_settings_dialog_and_main_window_keep_crop_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JabsSettingsDialog and MainWindow initialize and live-update keep_crop_on_video_change."""
    store: dict[str, object] = {KEEP_CROP_ON_VIDEO_CHANGE_KEY: False}

    class _FakeSettings:
        def __init__(self, *_args) -> None:
            pass

        def allKeys(self) -> list[str]:
            return list(store.keys())

        def value(self, key: str, default=None, type=None):
            val = store.get(key, default)
            if type is bool and isinstance(val, str):
                return val.strip().lower() == "true"
            return val

        def setValue(self, key: str, val: object) -> None:
            store[key] = val

    monkeypatch.setattr(
        "jabs.ui.settings_dialog.settings_dialog.QtCore.QSettings",
        _FakeSettings,
    )
    monkeypatch.setattr(
        "jabs.ui.main_window.main_window.QtCore.QSettings",
        _FakeSettings,
    )

    mw = MainWindow("JABS", "JAX Animal Behavior System", process_pool=mock.Mock())
    dialog = JabsSettingsDialog()
    try:
        assert mw._central_widget.keep_crop_on_video_change is False

        player_groups = [
            g for g in dialog._settings_groups if isinstance(g, VideoPlayerSettingsGroup)
        ]
        assert len(player_groups) == 1
        assert player_groups[0].get_values()[KEEP_CROP_ON_VIDEO_CHANGE_KEY] is False

        player_groups[0]._keep_crop_on_video_change.setChecked(True)
        dialog._on_save()
        assert store[KEEP_CROP_ON_VIDEO_CHANGE_KEY] is True

        mw.on_app_settings_changed()
        assert mw._central_widget.keep_crop_on_video_change is True
    finally:
        dialog.close()
        dialog.deleteLater()
        mw.close()
        mw.deleteLater()
        QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_follow_active_animal_stabilizes_jitter_and_snaps_on_seek(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Auto-Follow holds steady through small pose jitter/gaps and snaps on seek."""
    rng = np.random.default_rng(7)
    hulls: list[object] = []
    for frame_idx in range(70):
        if frame_idx < 35:
            # Stationary animal near (250, 250) with +-3 px jitter, a 1-frame spike, and a 3-frame gap.
            if frame_idx in (12, 13, 14):
                hulls.append(None)
                continue
            if frame_idx == 20:
                cx, cy = 340.0, 340.0
            else:
                cx = 250.0 + float(rng.uniform(-3.0, 3.0))
                cy = 250.0 + float(rng.uniform(-3.0, 3.0))
        else:
            # Animal relocated to (550, 520) by frame 50.
            cx, cy = 550.0, 520.0
        hulls.append(box(cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0))

    pose = _make_pose_mock([0], {0: hulls})
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    frame_widget.follow_active_animal = True
    initial_crop = frame_widget.crop_rect
    assert initial_crop is not None

    # Sequential playback over stationary + noisy/gapped frames produces zero camera shake.
    for frame_idx in range(1, 30):
        frame_widget.update_frame(_make_frame(800, 800), frame_idx)
        assert frame_widget.crop_rect == initial_crop

    # Timeline seek across > SEEK_SNAP_FRAME_GAP snaps immediately onto the new location.
    frame_widget.update_frame(_make_frame(800, 800), 50)
    assert frame_widget.crop_rect == QtCore.QRect(450, 420, 200, 200)


def test_follow_active_animal_tracks_walking_mouse_past_deadzone(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Auto-Follow glides cleanly once smoothed trajectory leaves the center deadzone."""
    hulls = [box(180 + i * 6, 180, 220 + i * 6, 220) for i in range(40)]
    pose = _make_pose_mock([0], {0: hulls})
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    frame_widget.follow_active_animal = True

    centers_x: list[int] = []
    for frame_idx in range(1, 35):
        frame_widget.update_frame(_make_frame(800, 800), frame_idx)
        assert frame_widget.crop_rect is not None
        centers_x.append(frame_widget.crop_rect.center().x())

    assert centers_x[-1] > centers_x[0] + 100
    assert all(b >= a for a, b in itertools.pairwise(centers_x))


def test_follow_active_animal_holds_on_long_dropout_and_resnaps_on_return(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Long missing-pose dropouts hold the viewport steady and re-center when pose returns."""
    hulls: list[object] = [box(180, 180, 220, 220) for _ in range(10)]
    hulls.extend([None] * 25)  # > 0.5 s gap at 30 fps
    hulls.extend([box(530, 480, 570, 520) for _ in range(15)])
    pose = _make_pose_mock([0], {0: hulls})
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    frame_widget.follow_active_animal = True
    assert frame_widget.crop_rect == QtCore.QRect(100, 100, 200, 200)

    for frame_idx in range(10, 35):
        frame_widget.update_frame(_make_frame(800, 800), frame_idx)
        assert frame_widget.crop_rect == QtCore.QRect(100, 100, 200, 200)

    frame_widget.update_frame(_make_frame(800, 800), 38)
    assert frame_widget.crop_rect == QtCore.QRect(450, 400, 200, 200)


def test_follow_track_cache_invalidation_and_lru_bound(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Follow track cache stays bounded and clears on set_pose, reset, and closeEvent."""
    identities = list(range(1, 21))
    hulls_by_id = {ident: [box(180, 180, 220, 220)] for ident in identities}
    pose = _make_pose_mock(identities, hulls_by_id)
    frame_widget.set_pose(pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))

    for ident in identities:
        frame_widget.set_active_identity(ident)

    assert list(frame_widget._follow_track_cache) == list(range(5, 21))
    assert pose.get_identity_convex_hulls.call_count == 20

    # Calling set_pose clears cached tracks.
    frame_widget.set_pose(pose)
    assert frame_widget._follow_track_cache == {}

    frame_widget.set_active_identity(1)
    assert len(frame_widget._follow_track_cache) == 1
    frame_widget.reset(preserve_crop=True)
    assert frame_widget._follow_track_cache == {}

    frame_widget.update_frame(_make_frame(800, 800), 0)
    frame_widget.set_pose(pose)
    frame_widget.set_active_identity(1)
    assert len(frame_widget._follow_track_cache) == 1
    frame_widget.close()
    assert frame_widget._follow_track_cache == {}


def test_follow_active_animal_disabled_for_zero_identity_pose(
    frame_widget: FrameWithOverlaysWidget,
) -> None:
    """Auto-Follow is unavailable when the loaded pose has zero identities."""
    empty_pose = _make_pose_mock([], {})
    frame_widget.set_pose(empty_pose)
    frame_widget.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
    assert frame_widget.can_follow_active_animal is False
    frame_widget.follow_active_animal = True
    assert frame_widget.follow_active_animal is False


def test_player_widget_auto_follow_seek_switch_and_no_pose_reset() -> None:
    """PlayerWidget preserves Auto-Follow across seeks/switches and clears on pose-less load."""
    pose_path = Path(__file__).resolve().parents[1] / "data" / "sample_pose_est_v6.h5"
    player = PlayerWidget()
    try:
        player._frame_widget.resize(400, 400)
        player.keep_crop_on_video_change = True
        with open_pose_file(pose_path) as pose:
            frames = BlankFrameReader(pose.num_frames, int(pose.fps), 800, 800)
            player.load_blank_frames(frames, pose)
            fw = player._frame_widget
            fw.set_crop_rect(QtCore.QRect(0, 0, 200, 200))
            fw.follow_active_animal = True
            assert fw.follow_active_animal is True
            crop_start = fw.crop_rect
            assert crop_start is not None

            player.seek_to_frame(500)
            QApplication.processEvents()
            crop_seek = fw.crop_rect
            assert crop_seek is not None
            assert crop_seek != crop_start

            player.set_active_identity(1)
            QApplication.processEvents()
            crop_id1 = fw.crop_rect
            assert crop_id1 is not None
            assert crop_id1 != crop_seek

            # Switching to a video without pose data preserves crop but turns Follow off.
            player._load_stream(
                BlankFrameReader(10, 30, 800, 800),
                None,
                None,
                None,
            )
            assert fw.is_cropped is True
            assert fw.follow_active_animal is False
    finally:
        player.close()
        player.deleteLater()
        QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
