"""Compact timeline ruler strip for whole-video (``identity=None``) annotations."""

from __future__ import annotations

import logging

import shiboken6
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from .track_widgets.annotation_marks import (
    AnnotationMark,
    draw_detail_annotation_marks,
    format_mark_tooltip,
    hit_test_detail_marks,
)
from .track_widgets.timeline_util import DETAIL_WINDOW_SIZE, window_frame_count

logger = logging.getLogger(__name__)


class VideoAnnotationStripWidget(QWidget):
    """Slim ruler strip showing whole-video (``identity=None``) timeline annotations.

    Aligns horizontally with a reference detail bar (mirroring :class:`FrameRulerWidget`)
    and remains visible across all timeline view modes, including
    ``BehaviorTimelineWidget.ViewMode.PREDICTIONS``, whenever the current video has at
    least one whole-video annotation.
    """

    #: Emitted with an annotation payload dict when the user clicks a whole-video mark.
    annotation_clicked = Signal(dict)

    _STRIP_HEIGHT = 9
    _TRACK_BG_COLOR = QColor(128, 128, 128, 36)
    _BORDER_COLOR = QColor(180, 180, 180, 120)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

        self._window_size: int = DETAIL_WINDOW_SIZE
        self._window_frames_total: int = window_frame_count(self._window_size)
        self._current_frame: int = 0
        self._num_frames: int = 0
        self._reference_bar: QWidget | None = None
        self._marks: list[AnnotationMark] = []

    def sizeHint(self) -> QSize:
        """Return fixed compact vertical size matching the timeline width."""
        return QSize(400, self._STRIP_HEIGHT)

    def has_annotations(self) -> bool:
        """Return whether the strip currently holds any whole-video annotation marks.

        Returns:
            ``True`` when at least one whole-video annotation mark is loaded.
        """
        return bool(self._marks)

    def set_annotations(self, marks: list[AnnotationMark]) -> None:
        """Replace the displayed whole-video annotation marks and repaint.

        Args:
            marks: Normalized whole-video :class:`AnnotationMark` entries.
        """
        self._marks = list(marks)
        if not self._marks:
            self.unsetCursor()
            QToolTip.hideText()
        self.update()

    def set_reference_bar(self, bar: QWidget | None) -> None:
        """Align horizontal frame mapping with ``bar`` (same span as ``FrameRulerWidget``).

        Args:
            bar: Visible detail bar to align against, or ``None`` for full width.
        """
        self._reference_bar = bar
        self.update()

    @Slot(int)
    def set_current_frame(self, current_frame: int) -> None:
        """Recenter the sliding window on ``current_frame``.

        Args:
            current_frame: Zero-based center frame index.
        """
        self._current_frame = current_frame
        self.update()

    def set_num_frames(self, num_frames: int) -> None:
        """Set total frame count for the current video.

        Args:
            num_frames: Number of frames in the active video.
        """
        self._num_frames = num_frames
        self.update()

    def reset(self) -> None:
        """Clear loaded annotations and reset frame state."""
        self._marks = []
        self._current_frame = 0
        self._num_frames = 0
        self._reference_bar = None
        self.unsetCursor()
        QToolTip.hideText()
        self.update()

    def _bar_span(self) -> tuple[int, int]:
        """Return ``(x_offset, width)`` of the reference bar in this widget's coordinates."""
        bar = self._reference_bar
        if bar is None or not shiboken6.isValid(bar) or not bar.isVisible():
            return 0, self.size().width()
        x = self.mapFromGlobal(bar.mapToGlobal(QPoint(0, 0))).x()
        return x, bar.width()

    def _hit_test(self, x: float, y: float) -> AnnotationMark | None:
        """Return the whole-video mark at ``(x, y)``, or ``None``."""
        if self._num_frames <= 0 or not self._marks:
            return None
        x0, bar_width = self._bar_span()
        if bar_width <= 0 or self._window_frames_total <= 0:
            return None
        frame_width = bar_width / self._window_frames_total
        window_start = self._current_frame - self._window_size
        return hit_test_detail_marks(
            x,
            y,
            self._marks,
            window_start,
            self._window_frames_total,
            frame_width,
            x_offset=float(x0),
            hit_y_min=0.0,
            hit_y_max=float(self.height()),
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        """Paint the slim whole-video annotation track and visible marks."""
        if self._num_frames <= 0 or not self._marks:
            return
        x0, bar_width = self._bar_span()
        if bar_width <= 0 or self._window_frames_total <= 0:
            return

        frame_width = bar_width / self._window_frames_total
        window_start = self._current_frame - self._window_size

        painter = QPainter(self)
        painter.setPen(self._BORDER_COLOR)
        painter.setBrush(self._TRACK_BG_COLOR)
        painter.drawRect(x0, 0, bar_width - 1, self._STRIP_HEIGHT - 1)

        draw_detail_annotation_marks(
            painter,
            self._marks,
            window_start,
            self._window_frames_total,
            frame_width,
            x_offset=float(x0),
            y=1.0,
            height=4.0,
            draw_start_pin=True,
        )
        painter.end()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Show a pointing cursor and tooltip while hovering over a whole-video mark."""
        pos = event.position()
        mark = self._hit_test(pos.x(), pos.y())
        if mark is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            QToolTip.showText(event.globalPosition().toPoint(), format_mark_tooltip(mark), self)
        else:
            self.unsetCursor()
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        """Clear hover cursor and hide tooltip when the pointer leaves the strip."""
        self.unsetCursor()
        QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Emit :attr:`annotation_clicked` when left-clicking a whole-video mark."""
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            mark = self._hit_test(pos.x(), pos.y())
            if mark is not None:
                self.annotation_clicked.emit(dict(mark.data))
                event.accept()
                return
        super().mousePressEvent(event)
