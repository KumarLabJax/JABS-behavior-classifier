from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
)
from PySide6.QtWidgets import QApplication, QSizePolicy, QToolTip, QWidget

from jabs.behavior_search import SearchHit

from ...colors import (
    BACKGROUND_COLOR,
    BINARY_LABEL_COLOR_LUT,
    POSITION_MARKER_COLOR,
    SELECTION_COLOR,
)
from .annotation_marks import (
    AnnotationMark,
    draw_detail_annotation_marks,
    format_mark_tooltip,
    hit_test_detail_marks,
)
from .timeline_util import (
    DETAIL_WINDOW_SIZE,
    detail_x_to_frame,
    draw_frame_colors,
    frame_edge_x,
    render_search_hits,
    window_frame_count,
    window_geometry,
)


class LabelDetailBar(QWidget):
    """Widget for visualizing manual behavior labels in a video timeline.

    Displays a horizontal bar representing frame-wise labels, with color coding for behavior,
    non-behavior, and gaps in identity. Supports selection, current frame indication, and
    second ticks for time reference.

    Args:
        *args: Additional positional arguments for QWidget.
        **kwargs: Additional keyword arguments for QWidget.
    """

    #: Emitted with the target frame index when the user double-clicks the bar.
    frame_seek_requested = Signal(int)
    #: Emitted with an annotation payload dict when the user clicks a comment mark.
    annotation_clicked = Signal(dict)

    _BORDER_COLOR = QColor(212, 212, 212)

    _BAR_HEIGHT = 30
    _BAR_HEIGHT_COMPACT = 18
    _DEFAULT_WIDTH = 400
    _TICK_HEIGHT = 4

    #: Binary label palette; see :data:`jabs.ui.colors.BINARY_LABEL_COLOR_LUT`
    #: for the index layout.
    COLOR_LUT: np.ndarray = BINARY_LABEL_COLOR_LUT
    GAP_ALPHA = 128  # semi-transparent for gaps

    def __init__(self, *args, **kwargs) -> None:
        # need to strip "compact" out of kwargs before calling super
        self._compact = compact = kwargs.pop("compact", False)
        super().__init__(*args, **kwargs)
        self._color_lut: npt.NDArray[np.uint8] = self.COLOR_LUT

        # allow widget to expand horizontally but maintain fixed vertical size
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

        # number of frames on each side of current frame to include in
        # sliding window
        self._window_size: int = DETAIL_WINDOW_SIZE
        self._window_frames_total = window_frame_count(self._window_size)

        # current position
        self._current_frame = 0
        self._selection_start = None
        self._selection_end = None

        # information about the video needed to properly render widget
        self._num_frames = 0
        self._framerate = 0

        # Direct LUT-index array; binary labels are pre-offset (+1) on set_labels.
        self._labels: npt.NDArray[np.int16] | None = None
        self._identity_mask: npt.NDArray[np.int16] | None = None

        # search results and timeline annotations to render in the bar
        self._search_results: list[SearchHit] = []
        self._annotations: list[AnnotationMark] = []
        self._pending_annotation_click: dict | None = None
        self._annotation_click_timer = QTimer(self)
        self._annotation_click_timer.setSingleShot(True)
        self._annotation_click_timer.timeout.connect(self._emit_pending_annotation_click)

        self._bar_height = self._BAR_HEIGHT_COMPACT if compact else self._BAR_HEIGHT

        # float pixels per frame; set in resizeEvent
        self._frame_width: float = 0.0

        # initialize some brushes and pens once rather than every paintEvent
        self._position_marker_pen = QPen(POSITION_MARKER_COLOR, 1, Qt.PenStyle.SolidLine)
        self._selection_brush = QBrush(SELECTION_COLOR, Qt.BrushStyle.DiagCrossPattern)
        self._padding_brush = QBrush(BACKGROUND_COLOR, Qt.BrushStyle.Dense6Pattern)

    @property
    def compact(self) -> bool:
        """Whether the widget is in compact mode.

        Returns:
            bool: True if the widget is in compact mode, False otherwise.
        """
        return self._compact

    @compact.setter
    def compact(self, value: bool) -> None:
        """Set compact mode and trigger a layout and repaint update."""
        if self._compact != value:
            self._compact = value
            self._bar_height = self._BAR_HEIGHT_COMPACT if self._compact else self._BAR_HEIGHT
            self.updateGeometry()
            self.update()

    def set_color_lut(self, lut: npt.NDArray[np.uint8]) -> None:
        """Replace the color lookup table used to render label frames.

        In binary mode this is never called and the class-level ``COLOR_LUT``
        is used.  In multi-class mode ``BehaviorTimelineWidget`` calls this with
        the per-behavior palette produced by
        :func:`jabs.ui.colors.build_multiclass_color_lut`.

        Args:
            lut: RGBA array of shape ``(N, 4)`` mapping class indices to colors.

        Raises:
            ValueError: If ``lut`` is not a 2-D array with exactly 4 columns.
        """
        if lut.ndim != 2 or lut.shape[1] != 4:
            raise ValueError(f"lut must have shape (N, 4), got {lut.shape}")
        self._color_lut = lut
        self.update()

    def sizeHint(self) -> QSize:
        """Return the recommended initial size for the widget.

        The width is flexible to allow horizontal expansion, while the height is fixed
        to set the vertical size of the label bar.

        Returns:
            QSize: The preferred size of the widget.
        """
        return QSize(self._DEFAULT_WIDTH, self._bar_height)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Handle widget resize events.

        Updates the floating-point pixels-per-frame value based on the new widget width.
        Content expands to fill the full width with no padding.

        Args:
            event: QResizeEvent containing the new and old size of the widget.
        """
        super().resizeEvent(event)
        w = self.size().width()
        self._frame_width = w / self._window_frames_total if w > 0 else 0.0

    def frame_at_x(self, x: float) -> int | None:
        """Return the frame at widget x-coordinate ``x``, or None if there is none.

        Args:
            x: Horizontal position in this widget's coordinates.

        Returns:
            The frame a double-click at ``x`` seeks to.
        """
        return detail_x_to_frame(
            x, self.width(), self._current_frame, self._window_size, self._num_frames
        )

    def _hit_test_annotation(self, x: float, y: float) -> AnnotationMark | None:
        """Return the annotation mark at widget coordinates ``(x, y)``, or ``None``.

        Restricts the hit band to the painted stripe (plus the start-edge pin in
        non-compact mode) so the rest of the bar remains unobstructed.
        """
        if not self._annotations or self._num_frames <= 0 or self._window_frames_total <= 0:
            return None
        widget_width = self.size().width()
        if widget_width <= 0:
            return None
        frame_width = widget_width / self._window_frames_total
        window_start = self._current_frame - self._window_size
        hit_y_max = 4.0 if self._compact else 7.0
        return hit_test_detail_marks(
            x,
            y,
            self._annotations,
            window_start,
            self._window_frames_total,
            frame_width,
            hit_y_min=0.0,
            hit_y_max=hit_y_max,
        )

    def _cancel_pending_annotation_click(self) -> None:
        """Cancel any queued single-click annotation emission."""
        self._annotation_click_timer.stop()
        self._pending_annotation_click = None

    def _emit_pending_annotation_click(self) -> None:
        """Emit the queued annotation click once the double-click window elapses."""
        payload = self._pending_annotation_click
        self._pending_annotation_click = None
        if payload is not None:
            self.annotation_clicked.emit(payload)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Show a pointing cursor and hover tooltip when over an annotation mark."""
        if self._annotations:
            pos = event.position()
            mark = self._hit_test_annotation(pos.x(), pos.y())
            if mark is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                QToolTip.showText(
                    event.globalPosition().toPoint(), format_mark_tooltip(mark), self
                )
            else:
                self.unsetCursor()
                QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        """Clear hover cursor and hide tooltip when the pointer leaves the bar."""
        self.unsetCursor()
        QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Queue an annotation click on press without blocking row activation or double-click seek."""
        self._cancel_pending_annotation_click()
        if event.button() == Qt.MouseButton.LeftButton and self._annotations:
            pos = event.position()
            mark = self._hit_test_annotation(pos.x(), pos.y())
            if mark is not None:
                self._pending_annotation_click = dict(mark.data)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Start the single-click timer on release so a following double-click can cancel it."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._pending_annotation_click is not None
        ):
            if self.rect().contains(event.position().toPoint()):
                self._annotation_click_timer.start(QApplication.doubleClickInterval())
            else:
                self._pending_annotation_click = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Seek to the clicked frame when double-clicking with the left mouse button."""
        self._cancel_pending_annotation_click()
        if event.button() == Qt.MouseButton.LeftButton:
            frame = self.frame_at_x(event.position().x())
            if frame is not None:
                self.frame_seek_requested.emit(frame)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Handle widget paint events.

        Draws the label bar, including frame-wise color-coded labels, selection overlay, current frame marker,
        bounding box, and second ticks. Handles out-of-bounds frames with a padding pattern and uses a color
        lookup table to map label values to colors.

        Args:
            event: QPaintEvent containing the region to be redrawn.
        """
        widget_width = self.size().width()
        if widget_width == 0 or self._window_frames_total == 0:
            return
        self._frame_width = widget_width / self._window_frames_total
        fw = self._frame_width

        # the current frame is centered, so near either end of the video part of
        # the window falls outside it; those frames are drawn with a padding pattern
        geometry = window_geometry(self._current_frame, self._window_size, self._num_frames, fw)

        qp = QPainter(self)
        qp.setPen(Qt.PenStyle.NoPen)

        # Fill entire bar with the padding pattern, then overdraw in-bounds content
        qp.setBrush(self._padding_brush)
        qp.drawRect(0, 0, widget_width, self._bar_height)

        # Draw the main bar image
        if self._labels is not None and geometry.has_in_bounds_content:
            # _labels stores direct LUT indices (binary labels are pre-offset on set_labels)
            color_indices = self._labels[geometry.slice_start : geometry.slice_end + 1]

            # Map indices to RGBA colors
            colors = self._color_lut[color_indices]

            # set alpha for frames with dropped identity to make them semi-transparent
            gap_mask = self._identity_mask[geometry.slice_start : geometry.slice_end + 1] == 0
            colors[gap_mask, 3] = self.GAP_ALPHA

            draw_frame_colors(qp, colors, geometry, fw, self._bar_height)

        # Draw selection overlay if in select mode
        if self._selection_start is not None:
            self._draw_selection_overlay(qp)

        render_search_hits(
            qp,
            self._search_results,
            0,
            geometry.start,
            self._frame_width,
            self._bar_height,
            self._window_frames_total,
        )

        if self._annotations:
            draw_detail_annotation_marks(
                qp,
                self._annotations,
                geometry.start,
                self._window_frames_total,
                self._frame_width,
                y=1.0,
                height=3.0 if not self._compact else 2.0,
                draw_start_pin=not self._compact,
            )

        self._draw_position_marker(qp)
        self._draw_bounding_box(qp)
        self._draw_second_ticks(qp, geometry.start, geometry.end)

        # done drawing
        qp.end()

    def _draw_position_marker(self, painter: QPainter) -> None:
        """Draw the marker indicating the current frame position.

        Renders a vertical line at the center of the label bar to visually indicate
        the current frame within the windowed view.

        Args:
            painter: The active QPainter used for drawing.
        """
        painter.setPen(self._position_marker_pen)
        position_offset = self.size().width() // 2
        painter.drawLine(position_offset, 0, position_offset, self._bar_height - 1)

    def _draw_bounding_box(self, painter: QPainter) -> None:
        """Draw the bounding box around the label bar.

        Renders a rectangular border to visually frame the label bar area.

        Args:
            painter: The active QPainter used for drawing.
        """
        painter.setPen(self._BORDER_COLOR)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(0, 0, self.size().width() - 1, self._bar_height - 1)

    def _draw_selection_overlay(self, painter: QPainter) -> None:
        """Draw the selection overlay on the label bar.

        Renders a patterned rectangle over the selected range of frames, visually indicating
        the current selection between the selection start and the current frame.

        Args:
            painter: The active QPainter used for drawing.
        """
        fw = self._frame_width
        start = self._current_frame - self._window_size

        if self._selection_end is not None:
            true_start, true_end = self._selection_start, self._selection_end
        else:
            true_start = min(self._selection_start, self._current_frame)
            true_end = max(self._selection_start, self._current_frame)

        # Clamp to the visible window (in window-relative frame indices)
        vis_start = max(true_start - start, 0)
        vis_end = min(true_end - start + 1, self._window_frames_total)

        if vis_end <= vis_start:
            return

        x0 = frame_edge_x(vis_start, fw)
        x1 = frame_edge_x(vis_end, fw)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._selection_brush)
        painter.drawRect(x0, 0, max(x1 - x0, 1), self._bar_height)

    def _draw_second_ticks(self, painter: QPainter, start: int, end: int) -> None:
        """Draw vertical tick marks at one-second intervals along the label bar.

        Uses the current frame rate to determine tick positions, providing a visual reference
        for elapsed time within the windowed view.

        Args:
            painter: The active QPainter used for drawing.
            start: The starting frame number of the current view.
            end: The ending frame number of the current view.
        """
        if self._framerate == 0:
            return

        fw = self._frame_width
        tick_y = self._bar_height - self._TICK_HEIGHT
        painter.setBrush(self._BORDER_COLOR)
        for i in range(start, end + 1):
            if i % self._framerate == 0:
                win_i = i - start
                x0 = frame_edge_x(win_i, fw)
                x1 = frame_edge_x(win_i + 1, fw)
                painter.drawRect(x0, tick_y, max(x1 - x0, 1), self._TICK_HEIGHT)

    def set_labels(self, labels: npt.NDArray[np.int16], mask: npt.NDArray[np.int16]) -> None:
        """Load and display the label track and identity mask.

        Updates the widget with new frame-wise behavior labels and the corresponding identity mask,
        then triggers a repaint to reflect the changes.

        ``labels`` must already be a direct LUT-index array: for binary classifiers, callers
        shift ``TrackLabels.get_labels()`` by +1 (NONE→0, NOT_BEHAVIOR→1, BEHAVIOR→2)
        before calling; multi-class callers can pass the array from
        ``VideoLabels.build_multiclass_label_array`` directly, since that generates the correct
        LUT indexing directly.

        Args:
            labels: Class-index array of shape ``(n_frames,)`` with dtype ``int16``.
            mask: Integer array indicating valid identity frames (1 = present, 0 = gap).
        """
        if labels.ndim != 1:
            raise ValueError("labels must be a 1D array")
        if mask.ndim != 1:
            raise ValueError("mask must be a 1D array")
        if labels.shape[0] != mask.shape[0]:
            raise ValueError(
                f"labels and mask must have the same length: {labels.shape[0]} != {mask.shape[0]}"
            )
        if labels.shape[0] != self._num_frames:
            raise ValueError(
                f"labels length must match num_frames: {labels.shape[0]} != {self._num_frames}"
            )
        if np.any(labels < 0) or np.any(labels >= len(self._color_lut)):
            raise ValueError("labels contain indices outside the active color LUT range")

        self._labels = labels
        self._identity_mask = mask
        self.update()

    def set_search_results(self, search_results: list[SearchHit]) -> None:
        """Set the search results for the widget.

        Args:
            search_results (list[SearchHit]): List of SearchHit objects to display.
        """
        self._search_results = search_results

    def set_annotations(self, marks: list[AnnotationMark]) -> None:
        """Set timeline annotation marks to render along the bar's top edge.

        Args:
            marks: Normalized :class:`AnnotationMark` entries for this track.
        """
        self._cancel_pending_annotation_click()
        self._annotations = list(marks)
        if not self._annotations:
            self.unsetCursor()
            QToolTip.hideText()
        self.update()

    @Slot(int)
    def set_current_frame(self, current_frame: int) -> None:
        """
        Update the current frame and refresh the label bar view.

        Recenters the widget's window around the specified frame and triggers a repaint
        to reflect the new current frame position.

        Args:
            current_frame: The index of the frame to center the view on.
        """
        self._current_frame = current_frame
        self.update()

    def set_num_frames(self, num_frames: int) -> None:
        """Set the total number of frames in the current video.

        Updates the internal frame count, which is required for correct rendering
        of the label bar and its elements.

        Args:
            num_frames: The total number of frames in the loaded video.
        """
        self._num_frames = num_frames

    def set_framerate(self, fps: int) -> None:
        """Set the frame rate for the currently loaded video.

        Updates the internal frame rate value, which is used to determine the placement
        of second tick marks along the label bar.

        Args:
            fps: Frame rate in frames per second.
        """
        self._framerate = fps

    def start_selection(self, start_frame: int, end_frame: int | None = None) -> None:
        """Begin highlighting a selection range on the label bar.

        Sets the starting frame for the selection overlay, which will extend to the current frame
        unless an end frame is specified.

        Args:
            start_frame: The frame index where the selection begins.
            end_frame: Optional; the frame index where the selection ends. If not provided,
                the selection will extend to the current frame.
        """
        self._selection_start = start_frame
        self._selection_end = end_frame

    def clear_selection(self) -> None:
        """Stop highlighting the selection range.

        Clears the selection overlay from the label bar.
        """
        self._selection_start = None
        self._selection_end = None

    def reset(self) -> None:
        """Reset the widget to its initial state.

        Clears all internal attributes such as labels and identity mask and then triggers a repaint.
        """
        self._cancel_pending_annotation_click()
        self._labels = None
        self._identity_mask = None
        self._selection_start = None
        self._selection_end = None
        self._annotations = []
        self._num_frames = 0
        self._color_lut = self.COLOR_LUT
        self.unsetCursor()
        QToolTip.hideText()
        self.update()
