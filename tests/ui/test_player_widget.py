from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from shapely.geometry import box as shapely_box

try:
    from PySide6 import QtCore, QtGui
    from PySide6.QtWidgets import QApplication

    from jabs.ui.player_widget import PlayerWidget
    from jabs.ui.player_widget.overlays.bounding_box import BoundingBoxOverlay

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
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def test_reset_clears_current_video_path():
    """Reset restores the documented no-video-loaded state."""
    widget = PlayerWidget()
    widget._video_path = Path("example.mp4")

    widget.reset()

    assert widget.current_video_path is None


def test_displayed_frame_number_comes_from_the_player_thread():
    """The image and its frame number have to agree, or every overlay is off by a frame.

    The position slider that ``current_frame`` reads is updated by a separate signal,
    which arrives after the image during playback. Taking the number from there left
    the pose, label and segmentation overlays drawn against the previous frame, while
    stepping through with the arrow keys looked correct because that path updates the
    position first.
    """
    widget = PlayerWidget()
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))

    widget._display_image(image, 42)

    assert widget._frame_widget.current_frame == 42
    assert widget.current_frame == 0, "the slider is still where the other signal left it"


def test_the_display_slot_is_declared_with_both_arguments():
    """The Slot declaration has to match the method, which takes the frame number too.

    A stale one-argument declaration still works today - PySide6 dispatches to the
    Python callable, and both arguments arrive whether the connection is direct or
    queued - but it describes a signature that no longer exists.
    """
    widget = PlayerWidget()

    meta = widget.metaObject()
    assert meta.indexOfSlot("_display_image(QImage,int)") != -1
    assert meta.indexOfSlot("_display_image(QImage)") == -1


def test_frame_paints_without_a_pose_file():
    """A video opened without pose must paint; the bbox overlay used to assume a pose."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    frame_widget.set_pose(None)
    frame_widget.identity_overlay_mode = PlayerWidget.IdentityOverlayMode.BBOX
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    widget._display_image(image, 0)
    frame_widget.resize(64, 64)

    frame_widget.grab()


def test_only_the_active_identity_is_emphasized_by_default():
    """The labeling GUI highlights the selected animal and fades the rest."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    frame_widget.set_active_identity(1)

    assert widget.emphasize_active_identity
    assert frame_widget.is_drawn_active(1)
    assert not frame_widget.is_drawn_active(0)

    widget.emphasize_active_identity = False
    assert frame_widget.is_drawn_active(0)


@pytest.mark.parametrize("emphasize", [True, False], ids=["emphasized", "not_emphasized"])
def test_bounding_boxes_follow_active_identity_emphasis(emphasize: bool) -> None:
    """Bounding boxes use the active color only for identities drawn as active.

    With emphasis off, as in the viewer, every box gets the active color instead of
    singling out identity 0.
    """
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    pose = mock.Mock(has_bounding_boxes=True, identities=[0, 1])
    pose.get_bounding_boxes.side_effect = lambda i: np.array(
        [[[10 + 40 * i, 10], [40 + 40 * i, 40]]], dtype=np.float64
    )
    pose.identity_index_to_display.side_effect = str
    frame_widget.set_pose(pose)
    frame_widget.set_active_identity(0)
    frame_widget.identity_overlay_mode = PlayerWidget.IdentityOverlayMode.BBOX
    widget.emphasize_active_identity = emphasize
    image = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    widget._display_image(image, 0)
    frame_widget.resize(100, 100)

    (overlay,) = frame_widget.findChildren(BoundingBoxOverlay)
    overlay._get_accent_color = mock.Mock(return_value=QtGui.QColor("red"))
    overlay._get_highlight_color = mock.Mock(return_value=QtGui.QColor("blue"))
    frame_widget.grab()

    overlay._get_accent_color.assert_called()
    assert overlay._get_highlight_color.called is emphasize


@pytest.mark.parametrize("has_boxes", [True, False], ids=["boxes", "no-boxes"])
def test_bounding_box_overlay_follows_the_capability(has_boxes: bool) -> None:
    """Boxes are drawn exactly when the pose has BOUNDING_BOXES; no version is consulted."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    pose = mock.Mock(has_bounding_boxes=has_boxes, identities=[0])
    pose.get_bounding_boxes.return_value = np.array([[[10, 10], [40, 40]]], dtype=np.float32)
    pose.identity_index_to_display.side_effect = str
    frame_widget.set_pose(pose)
    frame_widget.identity_overlay_mode = PlayerWidget.IdentityOverlayMode.BBOX
    image = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    widget._display_image(image, 0)
    frame_widget.resize(100, 100)

    frame_widget.grab()

    assert pose.get_bounding_boxes.called is has_boxes


def test_reset_stops_the_player_thread_and_closes_the_stream():
    """Reset tears down playback, so a failed load can't leave a thread reading a cleared stream."""
    widget = PlayerWidget()
    thread = mock.Mock()
    stream = mock.Mock()
    widget._player_thread = thread
    widget._video_stream = stream

    widget.reset()

    thread.stop_playback.assert_called()
    thread.wait.assert_called()
    stream.close.assert_called_once()
    assert widget._player_thread is None
    assert widget._video_stream is None


def _widget_with_mock_thread(num_frames: int = 1000) -> tuple["PlayerWidget", mock.Mock]:
    """A player whose slider is enabled and whose player thread is a mock."""
    widget = PlayerWidget()
    thread = mock.Mock()
    widget._player_thread = thread
    widget._video_stream = mock.Mock(num_frames=num_frames)
    widget._video_stream.get_frame_time.return_value = "00:00:00"
    widget._position_slider.setMaximum(num_frames - 1)
    widget._position_slider.setEnabled(True)
    return widget, thread


def test_fast_slider_changes_seek_only_to_the_latest_position(qapp) -> None:
    """A burst of slider values, as from a fast drag, decodes one frame, not one per value."""
    widget, thread = _widget_with_mock_thread()

    for value in range(10, 500, 7):
        widget._position_slider.setValue(value)
    thread.seek.assert_not_called()

    qapp.processEvents()

    assert [c.args[0] for c in thread.seek.call_args_list] == [last := max(range(10, 500, 7))]
    assert widget.current_frame == last


def test_dragging_while_playing_seeks(qapp) -> None:
    """A drag pauses playback until release, and seeks as it goes."""
    widget, thread = _widget_with_mock_thread()
    widget._playing = True
    widget._position_slider.setSliderDown(True)

    widget._position_slider.setValue(300)
    qapp.processEvents()

    # pressing seeks to where the slider was, then the drag seeks to where it went
    assert [c.args[0] for c in thread.seek.call_args_list] == [0, 300]


def test_playback_moving_the_slider_does_not_seek(qapp) -> None:
    """During playback the player thread moves the slider, which must not seek back."""
    widget, thread = _widget_with_mock_thread()
    widget._playing = True

    widget._set_position(120)
    qapp.processEvents()

    thread.seek.assert_not_called()


def test_frame_past_the_end_is_clamped_to_the_last_frame(qapp: "QApplication") -> None:
    """A frame decoded past the reported frame count is shown and reported as the last one."""
    widget, _thread = _widget_with_mock_thread(num_frames=10)
    emitted: list[int] = []
    widget.update_frame_number.connect(emitted.append)
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB888)

    widget._display_image(image, 10)
    widget._on_frame_number_changed(10)

    assert widget._frame_widget.current_frame == 9
    assert widget.current_frame == 9
    assert emitted == [9]


def test_end_of_file_from_a_seek_leaves_the_position_alone(qapp: "QApplication") -> None:
    """The -1 a seek reports at end of file must not move the slider or reach the GUI."""
    widget, _thread = _widget_with_mock_thread(num_frames=10)
    widget._position_slider.setValue(7)
    qapp.processEvents()
    emitted: list[int] = []
    widget.update_frame_number.connect(emitted.append)

    widget._on_frame_number_changed(-1)

    assert widget.current_frame == 7
    assert emitted == []


def test_end_of_file_from_a_seek_keeps_the_current_frame_displayed(qapp: "QApplication") -> None:
    """The empty image a seek emits at end of file must not replace the displayed frame.

    The player thread emits ``None`` for the image, which arrives as an empty QImage.
    """
    widget, _thread = _widget_with_mock_thread(num_frames=10)
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    widget._display_image(image, 7)

    widget._display_image(QtGui.QImage(), -1)

    assert widget._frame_widget.current_frame == 7
    assert not widget._frame_widget.pixmap().isNull()


def test_slider_release_seeks_immediately_and_drops_pending_seek(qapp) -> None:
    """Releasing the slider shows its final frame at once, without a stale seek after it."""
    widget, thread = _widget_with_mock_thread()
    widget._position_slider.setValue(200)

    widget._position_slider_release()
    qapp.processEvents()

    assert [c.args[0] for c in thread.seek.call_args_list] == [200]


def test_step_to_frame_seeks_once(qapp) -> None:
    """Stepping to a frame seeks once, not once for the step and again for the slider."""
    widget, thread = _widget_with_mock_thread()

    widget.seek_to_frame(42)
    qapp.processEvents()

    thread.seek.assert_called_once_with(42)


def test_is_playing_or_pending_is_false_when_idle(qapp) -> None:
    """A player with a loaded video that isn't playing reports nothing in progress."""
    widget, _ = _widget_with_mock_thread()

    assert not widget.is_playing_or_pending


def test_is_playing_or_pending_covers_the_delay_before_range_playback(qapp) -> None:
    """play_range starts the thread after a delay; callers must still see playback as active."""
    widget, thread = _widget_with_mock_thread()

    widget.play_range(10, 20)

    thread.start.assert_not_called()
    assert widget.is_playing_or_pending

    widget.stop()

    assert not widget.is_playing_or_pending


def test_is_playing_or_pending_is_true_while_playing(qapp) -> None:
    """Ordinary playback counts as playing."""
    widget, thread = _widget_with_mock_thread()

    widget.toggle_play()

    thread.start.assert_called_once()
    assert widget.is_playing_or_pending


def _seek_targets(thread: mock.Mock) -> list[int]:
    """Frames the mock player thread was asked to seek to, in order."""
    return [c.args[0] for c in thread.seek.call_args_list]


def test_play_range_shows_the_range_as_playing_before_it_starts(qapp: "QApplication") -> None:
    """During the start delay the controls already show playback, at the range start."""
    widget, _ = _widget_with_mock_thread()

    widget.play_range(10, 20)

    assert widget._play_button.isChecked()
    assert not widget._next_frame_button.isEnabled()
    assert not widget._previous_frame_button.isEnabled()
    assert widget.current_frame == 10


def test_play_range_drops_a_queued_slider_seek(qapp: "QApplication") -> None:
    """A seek queued just before play_range must not move playback off the range start.

    This is how play_bout_clip lost its lead-in frames: it seeks to the bout start,
    then plays a range starting a few frames earlier.
    """
    widget, thread = _widget_with_mock_thread()
    widget.seek_to_frame(100)

    widget.play_range(90, 150)
    qapp.processEvents()

    assert _seek_targets(thread)[-1] == 90


def test_toggle_play_during_range_delay_cancels_the_range(qapp: "QApplication") -> None:
    """Play/Pause shows Pause during the delay, so pressing it stops instead of playing."""
    widget, thread = _widget_with_mock_thread()
    widget.play_range(10, 20)

    widget.toggle_play()

    thread.start.assert_not_called()
    assert not widget.is_playing_or_pending
    assert not widget._play_button.isChecked()
    assert widget._next_frame_button.isEnabled()


def test_frame_steps_during_range_delay_are_ignored(qapp: "QApplication") -> None:
    """Frame steps (seek_to_frame) don't move a pending range, as during playback."""
    widget, thread = _widget_with_mock_thread()
    widget.play_range(10, 20)

    widget.seek_to_frame(500)
    qapp.processEvents()

    assert widget.is_playing_or_pending
    assert _seek_targets(thread) == [10]
    assert widget.current_frame == 10


def test_slider_change_during_range_delay_cancels_and_seeks(qapp: "QApplication") -> None:
    """A wheel/keyboard slider change cancels the pending range and goes where it was moved."""
    widget, thread = _widget_with_mock_thread()
    widget.play_range(10, 20)

    widget._position_slider.setValue(600)
    qapp.processEvents()

    assert not widget.is_playing_or_pending
    thread.start.assert_not_called()
    assert widget.current_frame == 600
    assert _seek_targets(thread)[-1] == 600


def test_slider_click_during_range_delay_cancels_the_range(qapp: "QApplication") -> None:
    """Clicking the slider is a deliberate seek: it cancels the pending range and seeks there."""
    widget, thread = _widget_with_mock_thread()
    widget.play_range(10, 20)
    with QtCore.QSignalBlocker(widget._position_slider):
        widget._position_slider.setValue(300)

    widget._position_slider_clicked()
    widget._position_slider_release()

    assert not widget.is_playing_or_pending
    thread.start.assert_not_called()
    assert _seek_targets(thread)[-1] == 300


def test_failed_playback_start_resets_the_player(qapp: "QApplication") -> None:
    """If the range can't start, the player goes back to idle and forgets the range."""
    widget, _ = _widget_with_mock_thread()
    emitted: list[bool] = []
    widget.playing_changed.connect(emitted.append)
    widget.play_range(10, 20)
    widget._video_stream = None

    # a fired single-shot timer is no longer active when its slot runs
    widget._play_range_timer.stop()
    widget._start_player_thread()

    assert emitted == [True, False]
    assert not widget.is_playing_or_pending
    assert widget._playback_range is None
    assert not widget._play_button.isChecked()


def test_range_delay_emits_playing_changed_and_cancel_emits_stop(qapp: "QApplication") -> None:
    """Listeners (e.g. export actions) see the pending range as playing, and its cancel."""
    widget, _ = _widget_with_mock_thread()
    emitted: list[bool] = []
    widget.playing_changed.connect(emitted.append)

    widget.play_range(10, 20)
    widget.toggle_play()

    assert emitted == [True, False]


def test_reload_frame_during_range_delay_redraws_the_range_start(qapp: "QApplication") -> None:
    """A reload while a range is pending redraws the range start."""
    widget, thread = _widget_with_mock_thread()
    widget.play_range(10, 20)

    widget.reload_frame()

    assert _seek_targets(thread) == [10, 10]


def test_play_range_is_ignored_while_slider_is_dragged(qapp: "QApplication") -> None:
    """A range requested mid-drag would be pulled off its start by the release seek."""
    widget, thread = _widget_with_mock_thread()
    widget._position_slider.setSliderDown(True)

    widget.play_range(10, 20)

    assert not widget.is_playing_or_pending
    assert 10 not in _seek_targets(thread)


def test_play_range_without_player_thread_does_nothing(qapp: "QApplication") -> None:
    """A loaded stream without a player thread can't seek, so the range is ignored."""
    widget, _ = _widget_with_mock_thread()
    widget._player_thread = None

    widget.play_range(10, 20)

    assert not widget.is_playing_or_pending


def test_range_playback_announces_playing_once(qapp: "QApplication") -> None:
    """The delayed thread start doesn't repeat the playing_changed(True) sent by play_range."""
    widget, thread = _widget_with_mock_thread()
    emitted: list[bool] = []
    widget.playing_changed.connect(emitted.append)
    widget.play_range(10, 20)

    widget._play_range_timer.stop()
    widget._start_player_thread()

    thread.start.assert_called_once()
    assert emitted == [True]


def test_play_range_during_range_delay_replaces_the_pending_range(qapp: "QApplication") -> None:
    """A second range requested before the first starts plays instead of the first."""
    widget, thread = _widget_with_mock_thread()
    emitted: list[bool] = []
    widget.playing_changed.connect(emitted.append)
    widget.play_range(10, 20)

    widget.play_range(100, 200)

    assert emitted == [True]
    assert widget._playback_range is not None
    assert widget._playback_range.start_frame == 100
    assert widget._play_range_timer.isActive()
    assert _seek_targets(thread)[-1] == 100


def test_absolute_slider_click_during_range_delay_seeks_to_click(qapp: "QApplication") -> None:
    """An absolute-set click (value changes before sliderPressed) lands where clicked."""
    widget, thread = _widget_with_mock_thread()
    emitted: list[bool] = []
    widget.playing_changed.connect(emitted.append)
    widget.play_range(10, 20)

    # QSlider's order for SH_Slider_AbsoluteSetButtons: valueChanged, then sliderPressed
    widget._position_slider.setValue(500)
    widget._position_slider_clicked()
    widget._position_slider_release()
    qapp.processEvents()

    assert not widget.is_playing_or_pending
    thread.start.assert_not_called()
    assert widget.current_frame == 500
    assert _seek_targets(thread)[-1] == 500
    assert emitted == [True, False]


@pytest.mark.parametrize("frame_index", [-1, 10, 11])
def test_paint_event_survives_frame_past_pose_num_frames(
    qapp: "QApplication", frame_index: int
) -> None:
    """Overlays must skip cleanly when a seek-imprecise frame index is out of range."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    n_frames = 10

    def _raise_oob(start: int, stop: int) -> None:
        raise ValueError(f"frame range [{start}, {stop}) is not within [0, {n_frames})")

    pose = mock.Mock(has_segmentation=True, has_bounding_boxes=True, identities=[0, 1])
    pose.num_frames = n_frames
    pose.identity_index_to_display.side_effect = str
    pose.segmentation_window.side_effect = lambda _i, s, e: _raise_oob(s, e)
    pose.get_points.side_effect = lambda frame, _i: (
        _raise_oob(frame, frame + 1)
        if not (0 <= frame < n_frames)
        else (np.zeros((12, 2)), np.ones(12, dtype=bool))
    )
    pose.get_identity_poses.return_value = (
        np.zeros((n_frames, 12, 2), dtype=float),
        np.ones((n_frames, 12), dtype=bool),
    )
    pose.get_identity_convex_hulls.return_value = [
        shapely_box(10, 10, 40, 40) for _ in range(n_frames)
    ]
    pose.get_bounding_boxes.return_value = np.tile(
        np.array([[[10.0, 10.0], [40.0, 40.0]]]), (n_frames, 1, 1)
    )
    pose.identity_mask.return_value = np.ones(n_frames, dtype=bool)
    pose.get_connected_segments.return_value = []

    frame_widget.set_pose(pose)
    frame_widget.set_active_identity(0)
    frame_widget.segmentation_overlay_enabled = True
    frame_widget.segmentation_color_mode = PlayerWidget.SegmentationColorMode.PREDICTION
    frame_widget.set_segmentation_predictions(
        [
            np.ones(n_frames, dtype=np.int8),
            np.zeros(n_frames, dtype=np.int8),
        ]
    )
    frame_widget.pose_overlay_enabled = True
    frame_widget.track_overlay_enabled = True
    frame_widget.closest_identity_overlay_enabled = True
    frame_widget.set_label_overlay(
        [np.ones(n_frames, dtype=np.int8), np.zeros(n_frames, dtype=np.int8)],
        [np.ones(n_frames, dtype=np.int8), np.zeros(n_frames, dtype=np.int8)],
    )

    image = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    frame_widget.resize(100, 100)

    for mode in (
        PlayerWidget.IdentityOverlayMode.FLOATING,
        PlayerWidget.IdentityOverlayMode.BBOX,
        PlayerWidget.IdentityOverlayMode.MINIMAL,
    ):
        frame_widget.identity_overlay_mode = mode
        widget._display_image(image, frame_index)
        pixmap = frame_widget.grab()
        assert not pixmap.isNull()


def test_bounding_box_overlay_keeps_painter_balanced_when_tab_exceeds_frame(
    qapp: "QApplication",
) -> None:
    """Skipping an oversized identity tab or unwinding on error balances save/restore."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    pose = mock.Mock(has_bounding_boxes=True, identities=[0, 1])
    pose.get_bounding_boxes.return_value = np.array([[[0.0, 0.0], [8.0, 8.0]]], dtype=np.float32)
    pose.identity_index_to_display.side_effect = str
    frame_widget.set_pose(pose)
    frame_widget.identity_overlay_mode = PlayerWidget.IdentityOverlayMode.BBOX
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    widget._display_image(image, 0)
    frame_widget._scaled_pix_x = 0
    frame_widget._scaled_pix_y = 0
    frame_widget._scaled_pix_width = 8
    frame_widget._scaled_pix_height = 8

    overlay = next(o for o in frame_widget.overlays if isinstance(o, BoundingBoxOverlay))
    painter = mock.MagicMock(spec=QtGui.QPainter)
    overlay.paint(painter, QtCore.QRect(0, 0, 8, 8))

    assert painter.save.call_count == 1
    assert painter.restore.call_count == 1
    assert overlay._tab_rects == []

    pose.get_bounding_boxes.side_effect = RuntimeError("bbox failure")
    painter.reset_mock()
    with pytest.raises(RuntimeError, match="bbox failure"):
        overlay.paint(painter, QtCore.QRect(0, 0, 8, 8))

    assert painter.save.call_count == 1
    assert painter.restore.call_count == 1


def test_paint_event_ends_painter_when_overlay_raises(qapp: "QApplication") -> None:
    """An exception inside an overlay must still call QPainter.end() before unwinding."""
    widget = PlayerWidget()
    frame_widget = widget._frame_widget
    image = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(60, 60, 60))
    frame_widget.resize(100, 100)
    widget._display_image(image, 0)

    failing_overlay = mock.Mock(priority=999)
    failing_overlay.paint.side_effect = RuntimeError("boom")
    frame_widget.overlays.append(failing_overlay)

    with pytest.raises(RuntimeError, match="boom"):
        frame_widget.paintEvent(QtGui.QPaintEvent(frame_widget.rect()))

    # Removing the faulty overlay and repainting must succeed with no leftover active painter.
    frame_widget.overlays.remove(failing_overlay)
    pixmap = frame_widget.grab()
    assert not pixmap.isNull()
