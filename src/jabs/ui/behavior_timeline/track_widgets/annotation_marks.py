"""Timeline annotation mark geometry, rendering, and hit-testing helpers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from jabs.project.timeline_annotations import TimelineAnnotations

from .timeline_util import frame_edge_x

logger = logging.getLogger(__name__)

#: Default fallback color when an annotation's stored color string is invalid.
DEFAULT_MARK_COLOR = QColor(220, 220, 220)

#: Minimum visible pixel width for single-frame or very narrow detail-bar marks.
MIN_DETAIL_MARK_WIDTH_PX = 4

#: Minimum horizontal hit-test width in pixels so single-frame marks stay easy to click.
MIN_DETAIL_HIT_WIDTH_PX = 8

#: Minimum visible pixel width for marks on the zoomed-out overview bar.
MIN_OVERVIEW_MARK_WIDTH_PX = 2

#: Maximum characters shown in the description line of a hover tooltip.
_TOOLTIP_DESCRIPTION_MAX_CHARS = 120


@dataclass(frozen=True)
class AnnotationMark:
    """Normalized timeline annotation prepared for painting and click hit-testing.

    Attributes:
        start: Inclusive start frame.
        end: Inclusive end frame.
        data: Dialog-compatible payload dictionary matching ``AnnotationOverlay``
            (includes ``start``, ``end``, ``tag``, ``color``, ``description``,
            ``identity``, ``display_identity``, and optional ``id``/``hashtags``/``extras``).
        color: Validated ``QColor`` for rendering the mark.
    """

    start: int
    end: int
    data: dict[str, Any]
    color: QColor


def _parse_mark_color(raw_color: str | None) -> QColor:
    """Return a valid ``QColor`` for ``raw_color``, falling back to a neutral gray."""
    color = QColor(raw_color) if raw_color else QColor()
    return color if color.isValid() else QColor(DEFAULT_MARK_COLOR)


def extract_annotation_marks(
    annotations: TimelineAnnotations | None,
    *,
    identity: int | None,
) -> list[AnnotationMark]:
    """Extract sorted :class:`AnnotationMark` items for one animal or the whole video.

    Args:
        annotations: Video ``TimelineAnnotations`` container, or ``None``.
        identity: Zero-based animal identity index, or ``None`` for whole-video annotations.

    Returns:
        Deterministically sorted list of :class:`AnnotationMark` entries matching ``identity``.
    """
    if annotations is None:
        return []

    marks: list[AnnotationMark] = []
    for ann in annotations.iter_annotations():
        if ann.identity_index != identity:
            continue
        payload: dict[str, Any] = {
            "start": ann.start,
            "end": ann.end,
            "tag": ann.tag,
            "color": ann.color,
            "description": ann.description,
            "identity": ann.identity_index,
            "display_identity": ann.display_identity,
        }
        if ann.id is not None:
            payload["id"] = ann.id
        if ann.hashtags:
            payload["hashtags"] = ann.hashtags
        if ann.extras is not None:
            payload["extras"] = ann.extras
        marks.append(
            AnnotationMark(
                start=ann.start,
                end=ann.end,
                data=payload,
                color=_parse_mark_color(ann.color),
            )
        )

    marks.sort(
        key=lambda m: (
            m.start,
            m.end,
            str(m.data.get("tag") or "").lower(),
            str(m.data.get("id") or ""),
        )
    )
    return marks


def detail_mark_rect(
    start: int,
    end: int,
    window_start: int,
    window_frames_total: int,
    frame_width: float,
    *,
    x_offset: float = 0.0,
    y: float = 1.0,
    height: float = 3.0,
    min_width_px: float = MIN_DETAIL_MARK_WIDTH_PX,
) -> QRectF | None:
    """Compute the pixel rectangle for an annotation mark in a sliding detail window.

    Single-frame (``start == end``) and narrow marks are expanded to at least
    ``min_width_px`` pixels while staying clamped inside the visible bar span.

    Args:
        start: Inclusive start frame of the annotation.
        end: Inclusive end frame of the annotation.
        window_start: First frame index of the sliding window (may be negative).
        window_frames_total: Total number of frame slots in the sliding window.
        frame_width: Pixels per frame in the sliding window.
        x_offset: Horizontal pixel offset of the bar's left edge.
        y: Top pixel coordinate for the mark.
        height: Pixel height of the mark stripe.
        min_width_px: Minimum rendered width in pixels.

    Returns:
        Visible ``QRectF`` in widget coordinates, or ``None`` if outside the window.
    """
    if window_frames_total <= 0 or frame_width <= 0.0:
        return None

    vis_start = max(start - window_start, 0)
    vis_end = min(end - window_start + 1, window_frames_total)
    if vis_end <= vis_start:
        return None

    bar_width = frame_edge_x(window_frames_total, frame_width)
    if bar_width <= 0:
        return None

    x0 = float(frame_edge_x(vis_start, frame_width))
    x1 = float(frame_edge_x(vis_end, frame_width))
    width = x1 - x0
    if width < min_width_px:
        center = (x0 + x1) / 2.0
        clamped_w = min(float(min_width_px), float(bar_width))
        x0 = max(0.0, min(float(bar_width) - clamped_w, center - clamped_w / 2.0))
        width = clamped_w

    return QRectF(x_offset + x0, y, width, height)


def draw_detail_annotation_marks(
    painter: QPainter,
    marks: Sequence[AnnotationMark],
    window_start: int,
    window_frames_total: int,
    frame_width: float,
    *,
    x_offset: float = 0.0,
    y: float = 1.0,
    height: float = 3.0,
    draw_start_pin: bool = True,
) -> None:
    """Paint annotation stripes and optional start-edge pins across a sliding detail window.

    Args:
        painter: Active ``QPainter`` on the target widget.
        marks: Sorted annotation marks to paint.
        window_start: First frame of the sliding window.
        window_frames_total: Total frame slots in the sliding window.
        frame_width: Pixels per frame in the sliding window.
        x_offset: Horizontal pixel offset of the bar's left edge.
        y: Top pixel coordinate of the stripe.
        height: Height of the stripe in pixels.
        draw_start_pin: When ``True``, draw a small downward start-edge triangle when
            the annotation's start frame is inside the visible window.
    """
    if not marks or window_frames_total <= 0 or frame_width <= 0.0:
        return

    painter.save()
    outline_pen = QPen(QColor(0, 0, 0, 140), 1)
    for mark in marks:
        rect = detail_mark_rect(
            mark.start,
            mark.end,
            window_start,
            window_frames_total,
            frame_width,
            x_offset=x_offset,
            y=y,
            height=height,
        )
        if rect is None:
            continue

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(mark.color)
        painter.drawRect(rect)

        # Subtle bottom contrast edge so light annotation colors remain legible
        painter.setPen(outline_pen)
        bottom_y = rect.y() + rect.height()
        painter.drawLine(QPointF(rect.left(), bottom_y), QPointF(rect.right(), bottom_y))

        if draw_start_pin and window_start <= mark.start < window_start + window_frames_total:
            pin_x = rect.left() + min(2.0, rect.width() / 2.0)
            pin_top = rect.y() + rect.height()
            pin = QPolygonF(
                [
                    QPointF(pin_x - 2.5, pin_top),
                    QPointF(pin_x + 2.5, pin_top),
                    QPointF(pin_x, pin_top + 3.0),
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(mark.color)
            painter.drawPolygon(pin)

    painter.restore()


def draw_overview_annotation_marks(
    painter: QPainter,
    marks: Sequence[AnnotationMark],
    num_frames: int,
    widget_width: int,
    *,
    y: int = 0,
    height: int = 2,
) -> None:
    """Paint compact colored annotation marks along the top padding of an overview bar.

    Args:
        painter: Active ``QPainter`` on the overview bar.
        marks: Annotation marks to paint.
        num_frames: Total frames in the video.
        widget_width: Pixel width of the overview bar.
        y: Top pixel coordinate (defaults to ``0``, inside the top padding).
        height: Height of the mark in pixels.
    """
    if not marks or num_frames <= 0 or widget_width <= 0:
        return

    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    scale = widget_width / num_frames
    for mark in marks:
        if mark.end < 0 or mark.start >= num_frames:
            continue
        clamped_start = max(0, min(num_frames - 1, mark.start))
        clamped_end = max(clamped_start, min(num_frames - 1, mark.end))
        x0 = int(clamped_start * scale)
        x1 = int((clamped_end + 1) * scale)
        width = max(x1 - x0, MIN_OVERVIEW_MARK_WIDTH_PX)
        if x0 + width > widget_width:
            x0 = max(0, widget_width - width)
        painter.setBrush(mark.color)
        painter.drawRect(x0, y, width, height)
    painter.restore()


def hit_test_detail_marks(
    x: float,
    y: float,
    marks: Sequence[AnnotationMark],
    window_start: int,
    window_frames_total: int,
    frame_width: float,
    *,
    x_offset: float = 0.0,
    hit_y_min: float = 0.0,
    hit_y_max: float = 9.0,
    min_hit_width_px: float = MIN_DETAIL_HIT_WIDTH_PX,
) -> AnnotationMark | None:
    """Return the topmost visible :class:`AnnotationMark` under ``(x, y)``, or ``None``.

    Iterates in reverse draw order so clicking an overlapping region selects the
    mark painted on top.

    Args:
        x: Cursor x coordinate in widget space.
        y: Cursor y coordinate in widget space.
        marks: Sorted annotation marks for the widget.
        window_start: First frame of the sliding window.
        window_frames_total: Total frame slots in the sliding window.
        frame_width: Pixels per frame in the sliding window.
        x_offset: Horizontal pixel offset of the bar's left edge.
        hit_y_min: Minimum y coordinate of the clickable strip.
        hit_y_max: Maximum y coordinate of the clickable strip (inclusive).
        min_hit_width_px: Minimum horizontal hit target width in pixels.

    Returns:
        Matching :class:`AnnotationMark`, or ``None`` if no mark was hit.
    """
    if not marks or y < hit_y_min or y > hit_y_max:
        return None

    for mark in reversed(marks):
        rect = detail_mark_rect(
            mark.start,
            mark.end,
            window_start,
            window_frames_total,
            frame_width,
            x_offset=x_offset,
            y=hit_y_min,
            height=hit_y_max - hit_y_min,
            min_width_px=min_hit_width_px,
        )
        if rect is not None and rect.left() <= x <= rect.right():
            return mark
    return None


def format_mark_tooltip(mark: AnnotationMark) -> str:
    """Format a concise plain-text hover tooltip for an annotation mark.

    Args:
        mark: The hovered :class:`AnnotationMark`.

    Returns:
        Plain-text tooltip showing tag, frame span, and truncated description preview.
    """
    tag = str(mark.data.get("tag") or "note")
    frame_span = (
        f"frame {mark.start}" if mark.start == mark.end else f"frames {mark.start}-{mark.end}"
    )
    header = f"#{tag} ({frame_span})"
    description = str(mark.data.get("description") or "").strip()
    if not description:
        return f"{header}\nClick for details"
    if len(description) > _TOOLTIP_DESCRIPTION_MAX_CHARS:
        description = description[: _TOOLTIP_DESCRIPTION_MAX_CHARS - 1].rstrip() + "…"
    return f"{header}\n{description}"
