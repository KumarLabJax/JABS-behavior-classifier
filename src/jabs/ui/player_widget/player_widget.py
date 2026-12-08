import enum
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from intervaltree import IntervalTree
from PySide6 import QtCore, QtGui, QtWidgets

from jabs.core.pose_protocol import PoseLike
from jabs.project import VideoLabels
from jabs.video_export import render_overlay_frame
from jabs.video_reader import BlankFrameReader, VideoReader

from .frame_with_overlays import FrameWithOverlaysWidget
from .player_thread import PlayerThread

_SPEED_VALUES = [0.5, 1, 2, 4]


@dataclass(frozen=True)
class PlaybackRange:
    """Dataclass to represent a playback range in the video.

    Attributes:
        start_frame (int): The starting frame number of the playback range.
        end_frame (int): The ending frame number of the playback range. (inclusive)
    """

    start_frame: int
    end_frame: int


class PlayerWidget(QtWidgets.QWidget):
    """Video Player Widget.

    Consists of a QLabel to display a frame image, and
    basic player controls below the frame (play/pause button, position slider,
    previous/next frame buttons).

    Signals:
        update_frame_number (int): Emitted when the current frame number changes.
        playback_finished (): Emitted when playback of a range finishes.
        eof_reached (): Emitted when the end of the video file is reached.

    The position slider can be dragged while video is paused or is playing and the
    position will be updated. If video was playing when the slider is dragged
    the playback will resume after the slider is released.
    """

    class LabelOverlayMode(enum.IntEnum):
        """Enum for label overlay options."""

        NONE = 0
        LABEL = 1
        PREDICTION = 2
        BOTH = 3  # manual label and prediction, side by side

    update_frame_number = QtCore.Signal(int)
    playback_finished = QtCore.Signal()
    eof_reached = QtCore.Signal()
    id_label_clicked = QtCore.Signal(int)
    playing_changed = QtCore.Signal(bool)

    PoseOverlayMode = FrameWithOverlaysWidget.PoseOverlayMode
    IdentityOverlayMode = FrameWithOverlaysWidget.IdentityOverlayMode
    SegmentationColorMode = FrameWithOverlaysWidget.SegmentationColorMode

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # make sure the player thread is stopped when quitting the application
        QtCore.QCoreApplication.instance().aboutToQuit.connect(self._cleanup_player_thread)  # type: ignore

        # keep track of the current state
        self._playing = False
        self._resume_playing = False

        # Seeks requested by the slider are coalesced: a seek can take a large fraction of
        # a second on a long-GOP video, and a fast drag changes the value far more often
        # than that. Only the latest position is decoded, once the event loop is free.
        self._pending_seek: int | None = None
        self._seek_timer = QtCore.QTimer(self)
        self._seek_timer.setSingleShot(True)
        self._seek_timer.setInterval(0)
        self._seek_timer.timeout.connect(self._run_pending_seek)
        self._play_range_timer = QtCore.QTimer(self)
        self._play_range_timer.setSingleShot(True)
        self._play_range_timer.setInterval(250)
        self._play_range_timer.timeout.connect(self._start_player_thread)
        self._video_stream = None
        self._video_path: Path | None = None
        self._pose_est = None
        self._playback_range: PlaybackRange | None = None

        # currently selected identity
        self._active_identity = 0

        # player thread to read and prepare frames for display
        self._player_thread = None

        #  - setup Widget UI components

        # custom widget for displaying a resizable image
        self._frame_widget = FrameWithOverlaysWidget()
        self._frame_widget.playback_speed_changed.connect(self._on_playback_speed_changed)
        self._frame_widget.id_label_clicked.connect(self.id_label_clicked)

        #  -- player controls

        # current time and frame display
        font = QtGui.QFont("Courier New", 12)
        self._time_label = QtWidgets.QLabel("00:00:00")
        self._frame_label = QtWidgets.QLabel("0")
        self._frame_label.setFont(font)
        self._time_label.setFont(font)
        self._time_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self._frame_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed
        )
        time_layout = QtWidgets.QHBoxLayout()
        time_layout.addWidget(self._time_label)
        time_layout.addStretch()
        time_layout.addWidget(self._frame_label)

        # play/pause button
        self._play_button = QtWidgets.QPushButton()
        self._play_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._play_button.setCheckable(True)
        self._play_button.setEnabled(False)
        self._play_button.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay)
        )
        self._play_button.clicked.connect(self.toggle_play)

        # previous frame button
        self._previous_frame_button = QtWidgets.QToolButton()
        self._previous_frame_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._previous_frame_button.setText("◀")
        self._previous_frame_button.setMaximumWidth(20)
        self._previous_frame_button.setMaximumHeight(20)
        self._previous_frame_button.setAutoRepeat(True)

        # next frame button
        self._next_frame_button = QtWidgets.QToolButton()
        self._next_frame_button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._next_frame_button.setText("▶")
        self._next_frame_button.setMaximumWidth(20)
        self._next_frame_button.setMaximumHeight(20)
        self._next_frame_button.setAutoRepeat(True)

        # Connect the previous/next frame clicked signals to their respective functions.
        # We need to wrap the functions because they take an optional parameter and Qt always
        # passes a boolean "checked" argument to the click signal handler which is interpreted as
        # the optional "frames" parameter for these functions.
        self._previous_frame_button.clicked.connect(lambda _: self.previous_frame())
        self._next_frame_button.clicked.connect(lambda _: self.next_frame())

        # previous/next button layout
        frame_button_layout = QtWidgets.QHBoxLayout()
        frame_button_layout.setSpacing(2)
        frame_button_layout.addWidget(self._previous_frame_button)
        frame_button_layout.addWidget(self._next_frame_button)
        # prev/next frame buttons are disabled until a video is loaded
        self._disable_frame_buttons()

        # position slider
        self._position_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._position_slider.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        # dragging is handled by valueChanged, which the slider emits as it tracks the mouse
        self._position_slider.sliderPressed.connect(self._position_slider_clicked)
        self._position_slider.sliderReleased.connect(self._position_slider_release)
        self._position_slider.valueChanged.connect(self._on_slider_value_changed)
        self._position_slider.setEnabled(False)

        # -- set up the layout of the components

        # main player control layout
        player_control_layout = QtWidgets.QHBoxLayout()
        player_control_layout.setContentsMargins(2, 0, 2, 0)
        player_control_layout.setSpacing(2)
        player_control_layout.addWidget(self._play_button)
        player_control_layout.addWidget(self._position_slider)
        player_control_layout.addLayout(frame_button_layout)

        # widget layout
        player_layout = QtWidgets.QVBoxLayout()
        player_layout.addWidget(self._frame_widget)
        player_layout.addLayout(time_layout)
        player_layout.addLayout(player_control_layout)

        self.setLayout(player_layout)

    @property
    def pose_est(self) -> PoseLike | None:
        """Pose estimation for the loaded video, or None when no video is loaded."""
        return self._pose_est

    @property
    def pose_overlay_mode(self) -> PoseOverlayMode:
        """return the current pose overlay mode from the frame widget"""
        return self._frame_widget.pose_overlay_mode

    @pose_overlay_mode.setter
    def pose_overlay_mode(self, mode: PoseOverlayMode) -> None:
        """set the pose overlay mode in the frame widget"""
        self._frame_widget.pose_overlay_mode = mode

    @property
    def id_overlay_mode(self) -> IdentityOverlayMode:
        """return the current identity overlay mode from the frame widget"""
        return self._frame_widget.identity_overlay_mode

    @id_overlay_mode.setter
    def id_overlay_mode(self, mode: IdentityOverlayMode) -> None:
        """set the identity overlay mode in the frame widget"""
        self._frame_widget.identity_overlay_mode = mode

    @property
    def overlay_annotations_enabled(self) -> bool:
        """return the current overlay annotations state from the frame widget"""
        return self._frame_widget.overlay_annotations_enabled

    @overlay_annotations_enabled.setter
    def overlay_annotations_enabled(self, enabled: bool) -> None:
        """set the overlay annotations in the frame widget"""
        self._frame_widget.overlay_annotations_enabled = enabled

    @property
    def keep_crop_on_video_change(self) -> bool:
        """Return whether zoomed/cropped viewports persist across video changes."""
        return self._frame_widget.keep_crop_on_video_change

    @keep_crop_on_video_change.setter
    def keep_crop_on_video_change(self, enabled: bool) -> None:
        """Set whether zoomed/cropped viewports persist across video changes."""
        self._frame_widget.keep_crop_on_video_change = enabled

    def set_timeline_annotations(self, annotations: IntervalTree | None) -> None:
        """Update the timeline annotations overlay reference without reloading the video."""
        self._frame_widget.annotations = annotations

    @property
    def segmentation_color_mode(self) -> FrameWithOverlaysWidget.SegmentationColorMode:
        """return how segmentation contours are colored"""
        return self._frame_widget.segmentation_color_mode

    @segmentation_color_mode.setter
    def segmentation_color_mode(self, mode: FrameWithOverlaysWidget.SegmentationColorMode) -> None:
        """set how segmentation contours are colored"""
        self._frame_widget.segmentation_color_mode = mode

    def set_segmentation_predictions(
        self, predictions: list[np.ndarray] | None, color_lut: np.ndarray | None = None
    ) -> None:
        """Set the per-identity predictions used to color segmentation contours.

        Args:
            predictions: One array per identity, in sorted identity order, or None.
            color_lut: RGBA LUT when the values are multi-class LUT indices, else None.
        """
        self._frame_widget.set_segmentation_predictions(predictions, color_lut)

    @property
    def emphasize_active_identity(self) -> bool:
        """return whether pose and segmentation overlays emphasize the active identity"""
        return self._frame_widget.emphasize_active_identity

    @emphasize_active_identity.setter
    def emphasize_active_identity(self, enabled: bool) -> None:
        """set whether pose and segmentation overlays emphasize the active identity"""
        self._frame_widget.emphasize_active_identity = enabled

    def _cleanup_player_thread(self) -> None:
        """cleanup function to stop the player thread if it is running"""
        # a seek still pending belongs to the video being closed
        self._seek_timer.stop()
        self._pending_seek = None
        if self._player_thread is not None:
            self._player_thread.stop_playback()
            self._player_thread.wait()
            try:
                self._player_thread.newImage.disconnect()
                self._player_thread.updatePosition.disconnect()
                self._player_thread.endOfFile.disconnect()
            except TypeError:
                # Already disconnected
                pass
            self._player_thread.deleteLater()
            self._player_thread = None
            # Process pending events to flush any queued signals
            QtWidgets.QApplication.processEvents()

    def reset(self, *, preserve_crop: bool = False) -> None:
        """stop playback, release the loaded video, and clear the player

        Args:
            preserve_crop: If True, keep the active zoomed/cropped viewport when
                resetting the frame widget.
        """
        self.stop()
        self._cleanup_player_thread()
        if self._video_stream is not None:
            self._video_stream.close()
        self._video_stream = None
        self._video_path = None
        self._pose_est = None
        self._active_identity = None
        self._position_slider.setValue(0)
        self._position_slider.setEnabled(False)
        self._play_button.setEnabled(False)
        self._disable_frame_buttons()
        self._frame_label.setText("")
        self._time_label.setText("")
        self._frame_widget.reset(preserve_crop=preserve_crop)

    def load_video(
        self,
        path: Path,
        pose_est: PoseLike | None = None,
        video_labels: VideoLabels | None = None,
    ) -> None:
        """load a new video source

        Args:
            path: path to video file
            pose_est: pose file for this video, or None to play the video without
                pose-based overlays
            video_labels: video labels (behavior and interval annotations) for this
                video, or None to play it without annotation overlays
        """
        self._load_stream(VideoReader(path), path, pose_est, video_labels)

    def load_blank_frames(self, frames: BlankFrameReader, pose_est: PoseLike) -> None:
        """load solid-color frames, to play back pose data that has no video

        Args:
            frames: source of the solid-color frames, sized and timed for the pose
            pose_est: pose to draw over the frames
        """
        self._load_stream(frames, None, pose_est, None)

    def _load_stream(
        self,
        stream: VideoReader | BlankFrameReader,
        path: Path | None,
        pose_est: PoseLike | None,
        video_labels: VideoLabels | None,
    ) -> None:
        """replace the loaded frame source and set up playback for it

        Args:
            stream: source of the frames to play
            path: path of the video file, or None when the frames are not from one
            pose_est: pose to draw over the frames, or None
            video_labels: annotations to draw over the frames, or None
        """
        self.reset(preserve_crop=self.keep_crop_on_video_change)

        self._video_stream = stream
        self._video_path = path
        self._pose_est = pose_est
        self._frame_widget.set_pose(pose_est)
        self._frame_widget.annotations = (
            video_labels.timeline_annotations if video_labels is not None else None
        )

        self._player_thread = PlayerThread(
            self._video_stream, playback_speed=self._frame_widget.playback_speed
        )
        self._player_thread.newImage.connect(self._display_image)
        self._player_thread.updatePosition.connect(self._on_frame_number_changed)
        self._player_thread.endOfFile.connect(self._on_eof)

        # set up the position slider
        self._seek(0)
        self._position_slider.setMaximum(self._video_stream.num_frames - 1)
        self._position_slider.setEnabled(True)

        # enable the play button and next/previous frame buttons
        self._play_button.setEnabled(True)
        self._enable_frame_buttons()

    def stop(self) -> None:
        """stop playing and reset the play button to its initial state"""
        # capture before wait() so we emit only on a true play→stop transition (a
        # pending range counts as playing); this prevents spurious signals when stop()
        # is called while already paused (e.g. during load_video).  The thread is fully
        # joined via wait() before _playing is set to False, so _video_stream is safe to
        # read from the main thread as soon as playing_changed(False) is received.
        was_playing = self.is_playing_or_pending
        self._play_range_timer.stop()

        # if we have an active player thread, terminate
        if self._player_thread:
            self._player_thread.stop_playback()
            self._player_thread.wait()

        # change the icon to play
        self._play_button.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay)
        )

        # switch the button state to off
        self._play_button.setChecked(False)

        self._enable_frame_buttons()
        self._playing = False
        self._playback_range = None

        if was_playing:
            self.playing_changed.emit(False)

    def play_range(self, start: int, end: int) -> None:
        """play a range of frames in the video

        Args:
            start: starting frame number
            end: ending frame number
        """
        if (
            self._video_stream is None
            or self._player_thread is None
            or self._playing
            or self._position_slider.isSliderDown()
        ):
            return

        # ensure the range is valid
        if start < 0 or end >= self.num_frames or start >= end:
            return

        # a new range requested before a pending one starts replaces it; playback was
        # already announced, so listeners see no stop/start between the two
        replacing = self.is_playing_or_pending

        self._playback_range = PlaybackRange(start_frame=start, end_frame=end)

        # drop any slider seek still queued (e.g. from a seek just before this call), or
        # it would run after the seek below and move playback off the range start
        self._seek_timer.stop()
        self._pending_seek = None

        # move the slider to the start frame without triggering its own seek
        with QtCore.QSignalBlocker(self._position_slider):
            self._position_slider.setValue(start)
        self._seek(start)

        # the range counts as playing from here on, so show it that way now rather than
        # when the player thread starts
        self._show_playing_controls()
        if not replacing:
            self.playing_changed.emit(True)

        # start playback, pause for 250 ms first to let things settle after moving
        # the position to the start of the range (start() restarts a pending timer).
        self._play_range_timer.start()

    @property
    def is_playing_or_pending(self) -> bool:
        """Return True if playback is running or a range playback is about to start.

        `play_range` seeks first and starts the player thread after a short delay, so
        `_playing` alone misses the window between the call and the actual start. The
        player treats that window exactly like playback: the controls show it as
        playing, and Play/Pause cancels it. The range is set until `stop()` clears it,
        so this stays True after the delay timer fires, even if playback fails to start.
        """
        return self._playing or self._playback_range is not None

    @property
    def current_frame(self) -> int:
        """return the current frame"""
        return self._position_slider.value()

    @property
    def num_frames(self) -> int:
        """get total number of frames in the loaded video"""
        if self._video_stream is None:
            return 0
        return self._video_stream.num_frames

    @property
    def stream_fps(self) -> int:
        """get frames per second from loaded video"""
        assert self._video_stream is not None
        return self._video_stream.fps

    @property
    def current_video_path(self) -> Path | None:
        """Return the path of the currently loaded video file, or None if no video is loaded."""
        return self._video_path

    def get_raw_frame(self, frame_number: int | None = None) -> QtGui.QPixmap | None:
        """Return a clean pixmap of a frame at original video resolution.

        Reads directly from the video stream without any numpy-level overlays (track,
        segmentation, landmarks).  Must only be called when the video is not playing.

        Args:
            frame_number: Frame index to export. Defaults to the currently selected frame.

        Returns:
            A QPixmap at native video resolution, or None if no video is loaded.

        Raises:
            RuntimeError: If called while the video is playing.
        """
        if self._playing:
            raise RuntimeError("get_raw_frame() must not be called while the video is playing")
        if self._video_stream is None:
            return None
        target_frame = self.current_frame if frame_number is None else frame_number
        self._video_stream.seek(target_frame)
        frame = self._video_stream.load_next_frame()
        if frame["data"] is None:
            return None
        img = frame["data"]
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
        img_rgb = np.ascontiguousarray(img[..., ::-1])  # BGR → RGB
        height, width, channels = img_rgb.shape
        return QtGui.QPixmap.fromImage(
            QtGui.QImage(
                img_rgb.data,
                width,
                height,
                channels * width,
                QtGui.QImage.Format.Format_RGB888,
            )
        )

    def get_overlay_frame(
        self,
        frame_number: int | None = None,
        *,
        draw_pose: bool = True,
        draw_segmentation: bool = True,
        draw_bounding_boxes: bool = False,
        draw_landmarks: bool = False,
    ) -> QtGui.QPixmap | None:
        """Return a frame at original resolution with pose and segmentation overlays.

        Like :meth:`get_raw_frame`, but additionally renders the segmentation contours
        (when the pose file provides them) and the pose keypoints/skeleton for every
        identity, all at native video resolution. The overlays are chosen by the
        arguments, independent of the on-screen overlay toggles. Unlike the live view, the export
        has no active identity: every identity is drawn the same way, with pose skeletons
        at full opacity and segmentation contours in a single color. Must only be called
        when the video is not playing.

        Args:
            frame_number: Frame index to export. Defaults to the currently selected frame.
            draw_pose: Whether to draw the pose keypoints and skeleton.
            draw_segmentation: Whether to draw segmentation contours, when available.
            draw_bounding_boxes: Whether to draw bounding boxes, when available.
            draw_landmarks: Whether to draw the arena landmarks, when the pose file
                records any.

        Returns:
            A QPixmap at native video resolution with overlays drawn, or None if no
            video is loaded.

        Raises:
            RuntimeError: If called while the video is playing.
        """
        if self._playing:
            raise RuntimeError("get_overlay_frame() must not be called while the video is playing")
        if self._video_stream is None or self._pose_est is None:
            return None
        target_frame = self.current_frame if frame_number is None else frame_number
        self._video_stream.seek(target_frame)
        frame = self._video_stream.load_next_frame()
        if frame["data"] is None:
            return None

        # Shared with the video export and the CLI, so a still and a frame of an
        # exported video are rendered by the same code.
        rendered = render_overlay_frame(
            frame["data"],
            self._pose_est,
            target_frame,
            draw_pose=draw_pose,
            draw_segmentation=draw_segmentation,
            draw_bounding_boxes=draw_bounding_boxes,
            draw_landmarks=draw_landmarks,
        )

        rgb = np.ascontiguousarray(rendered[..., ::-1])  # BGR -> RGB
        height, width, channels = rgb.shape
        # QPixmap.fromImage copies the buffer, so the numpy array backing the
        # source QImage can go out of scope safely.
        return QtGui.QPixmap.fromImage(
            QtGui.QImage(
                rgb.data,
                width,
                height,
                channels * width,
                QtGui.QImage.Format.Format_RGB888,
            )
        )

    def _toggle_overlay(self, attr: str, enabled: bool | None) -> None:
        """Toggle or set one of the frame widget's overlay flags.

        Every overlay is painted over the frame already on screen, so changing one
        repaints rather than needing the frame decoded again.

        Args:
            attr: Name of the frame widget property to toggle or set.
            enabled: If provided, sets the property to this value; if None, toggles it.
        """
        current = getattr(self._frame_widget, attr)
        setattr(self._frame_widget, attr, not current if enabled is None else enabled)

    def show_closest(self, enabled: bool | None = None) -> None:
        """Toggle or set the 'show closest' overlay state."""
        self._toggle_overlay("closest_identity_overlay_enabled", enabled)

    def show_track(self, enabled: bool | None = None) -> None:
        """Toggle or set the 'show track' overlay state."""
        self._toggle_overlay("track_overlay_enabled", enabled)

    def overlay_segmentation(self, enabled: bool | None = None) -> None:
        """Toggle or set the 'overlay segmentation' overlay state."""
        self._toggle_overlay("segmentation_overlay_enabled", enabled)

    def overlay_landmarks(self, enabled: bool | None = None) -> None:
        """Toggle or set the 'overlay landmarks' overlay state."""
        self._toggle_overlay("landmark_overlay_enabled", enabled)

    def overlay_dynamic_objects(self, names: Set[str]) -> None:
        """Set which of the pose file's dynamic objects are drawn.

        Args:
            names: Names of the dynamic objects to draw, e.g. ``{"fecal_boli"}``; names
                the pose file does not record are ignored.
        """
        self._frame_widget.dynamic_objects_drawn = names

    def overlay_bounding_boxes(self, enabled: bool | None = None) -> None:
        """Toggle or set whether bounding boxes are drawn.

        Boxes are only drawn while the identity overlay mode is
        :attr:`IdentityOverlayMode.BBOX` and the pose file has them.
        """
        self._toggle_overlay("bounding_box_overlay_enabled", enabled)

    def reload_frame(self) -> None:
        """reload the current frame in the player thread.

        This is useful when video overlays have changed but the video
        is paused and we want to update the current frame display.
        """
        if self._playing or self._player_thread is None:
            return
        # a pending range doesn't pin the slider, so redraw its start frame instead
        if self._playback_range is not None:
            self._player_thread.seek(self._playback_range.start_frame)
        else:
            self._player_thread.seek(self._position_slider.value())

    def _seek(self, position: int) -> None:
        self._player_thread.seek(position)
        self.update_frame_number.emit(position)
        self._update_time_display(position)

    def _position_slider_clicked(self) -> None:
        """Click event for position slider.

        Seek to the new position of the slider. If the video is playing we will temporarily stop playback and
        playback will resume when slider is released. New frame is displayed with the updated position.
        """
        # clicking the slider before a pending range starts cancels the range
        if self._play_range_timer.isActive():
            self.stop()

        # should we resume playing after the slider is released?
        self._resume_playing = self._playing
        if self._playing:
            self._player_thread.stop_playback()
        self._seek(self._position_slider.value())

    def _request_seek(self, position: int) -> None:
        """Seek to ``position`` once the event loop is free, replacing any earlier request."""
        self._pending_seek = position
        if not self._seek_timer.isActive():
            self._seek_timer.start()

    def _run_pending_seek(self) -> None:
        """Perform the most recently requested seek, if it is still wanted."""
        position, self._pending_seek = self._pending_seek, None
        if position is not None and self._player_thread is not None:
            self._seek(position)

    def _position_slider_release(self) -> None:
        """release event for the position slider.

        The new position gets updated for the final time. If we were playing
        when we clicked the slider then we resume playing after releasing.
        """
        self._seek_timer.stop()
        self._pending_seek = None
        self._seek(self._position_slider.value())
        if self._resume_playing:
            self._start_player_thread()
            self._resume_playing = False

    def _on_slider_value_changed(self, value: int) -> None:
        """Seek when the slider value changes by dragging, scrolling, or stepping.

        While playing, the player thread moves the slider itself, so only a drag (which
        pauses playback until release) seeks. Before a pending range starts, only the
        user can move the slider (play_range sets it with signals blocked), so any change
        cancels the range and seeks where the user moved it, like a slider click does.
        Some mouse buttons change the value before the press is reported, so this must
        not depend on isSliderDown().
        """
        if self._player_thread is None:
            return
        if self._playing and not self._position_slider.isSliderDown():
            return
        if not self._playing and self._playback_range is not None:
            self.stop()
        self._request_seek(value)

    def toggle_play(self) -> None:
        """handle clicking on the play/pause button

        don't do anything if a video hasn't been loaded, or if we are seeking
        (user clicks space bar while dagging slider)
        """
        if self._player_thread is None or self._position_slider.isSliderDown():
            return

        if self.is_playing_or_pending:
            # if we are playing (or a range is about to start), stop
            self.stop()

        else:
            # we weren't already playing so start
            self._show_playing_controls()
            self._start_player_thread()

    def next_frame(self, frames: int = 1) -> None:
        """advance to the next frame and display it

        Args:
            frames: optional, number of frames to advance
        """
        self.seek_to_frame(self._position_slider.value() + frames)

    def previous_frame(self, frames: int = 1) -> None:
        """go back to the previous frame and display it

        Args:
            frames: optional number of frames to move back
        """
        self.seek_to_frame(self._position_slider.value() - frames)

    def seek_to_frame(self, frame_number: int):
        """seek to a specific frame number and display it

        Args:
            frame_number: frame number to seek to
        """
        # don't do anything if a video isn't loaded or if the video is playing
        if self._video_stream is None or self.is_playing_or_pending:
            return

        # the frame number should be bounded by the number of frames in the video
        num_frames = self._video_stream.num_frames
        if num_frames == 0:
            return
        new_frame = max(0, min(frame_number, num_frames - 1))

        if new_frame != self._position_slider.value():
            # the slider's valueChanged handler seeks to the new frame
            self._position_slider.setValue(new_frame)

    def set_active_identity(self, identity: int) -> None:
        """set an active identity, which will be labeled in the video"""
        # don't do anything if a video isn't loaded
        if self._player_thread is None:
            return

        self._active_identity = identity
        # The frame widget repaints its overlays; nothing the decoder produces depends
        # on which identity is selected, so the frame itself does not need re-reading.
        self._frame_widget.set_active_identity(identity)

    def set_label_color_lut(self, lut: np.ndarray | None) -> None:
        """Set the color LUT for the label overlay.

        When set, each label value is treated as a LUT index for RGBA color
        lookup. Pass ``None`` to restore binary-mode coloring.

        Args:
            lut: RGBA array of shape ``(N, 4)`` dtype ``uint8``, or ``None``.
        """
        self._frame_widget.set_label_color_lut(lut)

    def set_labels(
        self,
        manual_labels: list[np.ndarray] | None = None,
        predicted_labels: list[np.ndarray] | None = None,
    ) -> None:
        """set labels used for overlay in the frame widget

        Passing both draws the manual label and the prediction side by side.

        Args:
            manual_labels: list of numpy arrays with the manual behavior/not behavior/no
              label value for each identity, or None to hide the manual label marker.
            predicted_labels: list of numpy arrays with the predicted value for each
              identity, or None to hide the prediction marker.

        Notes:
            Each list must match the sorted order of identities.
        """
        self._frame_widget.set_label_overlay(manual_labels, predicted_labels)
        self.reload_frame()

    @property
    def pixmap_clicked(self) -> QtCore.SignalInstance:
        """return the pixmap_clicked signal from the frame widget"""
        return self._frame_widget.pixmap_clicked

    def _show_playing_controls(self) -> None:
        """Show the play button as Pause and disable the previous/next frame buttons."""
        self._play_button.setIcon(
            self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause)
        )
        self._play_button.setChecked(True)
        self._disable_frame_buttons()

    def _enable_frame_buttons(self) -> None:
        """enable the previous/next frame buttons"""
        self._next_frame_button.setEnabled(True)
        self._previous_frame_button.setEnabled(True)

    def _disable_frame_buttons(self) -> None:
        """disable the previous/next frame buttons"""
        self._next_frame_button.setEnabled(False)
        self._previous_frame_button.setEnabled(False)

    def _update_time_display(self, frame_number: int) -> None:
        """update the time and current frame labels with current frame

        Args:
            frame_number: current frame number
        """
        self._frame_label.setText(f"{frame_number}:{self._video_stream.num_frames - 1}")
        self._time_label.setText(self._video_stream.get_frame_time(frame_number))

    @QtCore.Slot(QtGui.QImage, int)
    def _display_image(self, image: QtGui.QImage, frame_number: int) -> None:
        """display a new frame sent from the player thread

        Args:
            image (QImage): frame ready for display as emitted by player thread
            frame_number (int): index of the frame the image was decoded from

        The frame number comes from the player thread with the image, not from
        ``current_frame``: the position slider it reads is updated by a separate signal
        that arrives after this one during playback, so the overlays would be drawn
        against the previous frame.
        """
        if frame_number < 0:
            # a seek reached the end of the file, which comes with no image; keep
            # showing the current frame rather than blanking it
            return
        self._frame_widget.update_frame(image, self._clamp_to_last_frame(frame_number))

    @QtCore.Slot(int)
    def _on_frame_number_changed(self, frame_number: int) -> None:
        """Handle frame number changes from the player thread.

        Args:
            frame_number (int): The new frame number to display.
        """
        if frame_number < 0:
            # the player thread reports -1 when a seek reaches the end of the file;
            # there is no frame to show, so leave the position where the seek put it
            return
        frame_number = self._clamp_to_last_frame(frame_number)

        # update the position slider and time display
        self._set_position(frame_number)

        # If we have a playback range, check if we reached the end
        if self._playback_range and frame_number >= self._playback_range.end_frame:
            self.stop()
            self.playback_finished.emit()

    def _clamp_to_last_frame(self, frame_number: int) -> int:
        """Clamp a frame number from the player thread to the video's last frame.

        A video whose reported frame count is imprecise can decode a frame past that
        count, but the slider, the frame label and every per-frame lookup in the rest of
        the GUI only know frames ``0`` to ``num_frames - 1``.

        Args:
            frame_number: Frame number reported by the player thread.

        Returns:
            ``frame_number``, or the last frame of the video if it is past the end.
        """
        if self._video_stream is None:
            return frame_number
        return min(frame_number, self._video_stream.num_frames - 1)

    @QtCore.Slot()
    def _on_eof(self) -> None:
        """Handle end of file signal from the player thread."""
        self.stop()
        self.eof_reached.emit()

    def _set_position(self, frame_number: int) -> None:
        """update the position slider during playback

        Args:
            frame_number (int): frame_number emitted by player thread
        """
        # don't update the slider position if it is being dragged
        if self._position_slider.isSliderDown():
            return
        self._position_slider.setValue(frame_number)
        self._update_time_display(frame_number)
        self.update_frame_number.emit(frame_number)

    def _start_player_thread(self) -> None:
        """start video playback in player thread"""
        if self._player_thread is None or self._video_stream is None:
            # nothing to play; reset the controls and drop any pending range so the
            # player doesn't look busy or cut off later playback at a stale range end
            self.stop()
            return
        # a range already announced playback when it was requested
        announced = self.is_playing_or_pending
        self._player_thread.start()
        self._playing = True
        if not announced:
            self.playing_changed.emit(True)

    def _on_playback_speed_changed(self, speed: float) -> None:
        """Handle playback speed changes."""
        if self._player_thread is not None:
            self._player_thread.setPlaybackSpeed.emit(speed)
