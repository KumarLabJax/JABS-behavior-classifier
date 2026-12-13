"""Stateless QPainter helpers for rendering dark-room bout tiles cleanly."""

from __future__ import annotations

import logging
import re

from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt

from jabs.continuum.egocentric import CROP_BODY_LENGTH_MULT, DEFAULT_VISIBLE_BODY_LENGTH_MULT
from jabs.continuum.models import TileFrameBuffer

from .theme import DARK_WELL_BG, quiet_class_color

logger = logging.getLogger(__name__)

_CAGE_RE = re.compile(r"cage[_-]?(\d+)", re.IGNORECASE)

ZOOM_MIN = 0.75
ZOOM_MAX = 3.0
HEADER_H = 20
TRACK_H = 8
TILE_PAD = 2

TILE_WELL_BG = QtGui.QColor(DARK_WELL_BG)
BLIND_STRIPE_COLOR = QtGui.QColor("#585858")
PRED_PILL_BG = QtGui.QColor("#263342")
PRED_PILL_BORDER = QtGui.QColor("#435C7A")
PRED_PILL_TEXT = QtGui.QColor("#8AB4DE")
FLAG_DOT_COLOR = QtGui.QColor("#D48A29")
SELECT_BORDER_COLOR = QtGui.QColor("#7691B3")
HOVER_BORDER_COLOR = QtGui.QColor("#4A4A4A")
IDLE_BORDER_COLOR = QtGui.QColor("#363636")
VIDEO_FRAME_BORDER = QtGui.QColor("#202020")
TRACK_OUTER_BG = QtGui.QColor("#202020")
TRACK_BG_COLOR = QtGui.QColor("#424242")
ZERO_TICK_COLOR = QtGui.QColor("#666666")
PLAYHEAD_HALO_COLOR = QtGui.QColor("#1E1E1E")
PLAYHEAD_COLOR = QtGui.QColor("#C8A858")
TEXT_PRIMARY = QtGui.QColor("#B8BCC4")
TEXT_MUTED = QtGui.QColor("#7E828A")


def short_cage_label(video_name: str) -> str:
    """Return compact cage identifier or truncated video stem for tile headers.

    Args:
        video_name: Basename of the video file.

    Returns:
        Short label such as ``"c3357"`` or a 10-character stem fallback.
    """
    match = _CAGE_RE.search(video_name)
    if match:
        return f"c{match.group(1)}"
    stem = video_name.rsplit(".", 1)[0]
    return stem[:10] if len(stem) > 10 else stem


def compute_zoom_source_rect(img_w: int, img_h: int, zoom: float) -> QtCore.QRectF:
    """Compute centered sub-rectangle inside a ``3.2x`` baseline egocentric buffer.

    Args:
        img_w: Buffer image width in pixels.
        img_h: Buffer image height in pixels.
        zoom: Global zoom multiplier (``1.0`` displays ``2.4x`` body length).

    Returns:
        Clamped ``QRectF`` source crop rectangle inside ``[0, 0, img_w, img_h]``.
    """
    clamped_zoom = min(max(float(zoom), ZOOM_MIN), ZOOM_MAX)
    base_frac = DEFAULT_VISIBLE_BODY_LENGTH_MULT / CROP_BODY_LENGTH_MULT
    visible_frac = min(1.0, base_frac / clamped_zoom)
    src_w = max(1.0, float(img_w) * visible_frac)
    src_h = max(1.0, float(img_h) * visible_frac)
    sx = max(0.0, 0.5 * (float(img_w) - src_w))
    sy = max(0.0, 0.5 * (float(img_h) - src_h))
    return QtCore.QRectF(sx, sy, src_w, src_h)


def paint_header_right_zone(
    painter: QtGui.QPainter,
    hdr_rect: QtCore.QRect,
    *,
    flagged: bool,
    show_pred_pill: bool,
    show_badge: bool,
    class_tag: str,
    dot_color: QtGui.QColor,
    deleted: bool,
) -> int:
    """Paint right-aligned header badges right-to-left and return left boundary x.

    Args:
        painter: Active ``QPainter``.
        hdr_rect: Tile header rectangle.
        flagged: Whether to draw the amber border-case flag dot.
        show_pred_pill: Whether to draw the compact predicted ``P`` pill.
        show_badge: Whether to show the class dot and optional elided label.
        class_tag: Text label shown when ``hdr_rect`` has sufficient width.
        dot_color: Calibrated behavior color for the dot.
        deleted: Whether this manual label was cleared.

    Returns:
        Rightmost x coordinate available to the left header zone.
    """
    right_x = hdr_rect.right() - 6
    mid_y = hdr_rect.center().y()

    if flagged:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(FLAG_DOT_COLOR)
        painter.drawEllipse(QtCore.QPoint(right_x - 3, mid_y), 3, 3)
        right_x -= 10

    if show_pred_pill:
        pill_rect = QtCore.QRect(right_x - 15, mid_y - 6, 15, 13)
        painter.setPen(QtGui.QPen(PRED_PILL_BORDER, 1))
        painter.setBrush(PRED_PILL_BG)
        painter.drawRoundedRect(pill_rect, 3.0, 3.0)
        pill_font = QtGui.QFont(painter.font())
        pill_font.setPointSizeF(8.0)
        pill_font.setWeight(QtGui.QFont.Weight.DemiBold)
        painter.save()
        painter.setFont(pill_font)
        painter.setPen(PRED_PILL_TEXT)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, "P")
        painter.restore()
        right_x -= 19

    if show_badge:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(QtCore.QPoint(right_x - 3, mid_y), 3, 3)
        right_x -= 10
        if hdr_rect.width() >= 175 and class_tag:
            fm = QtGui.QFontMetrics(painter.font())
            max_cls_w = max(24, min(right_x - hdr_rect.left() - 68, int(hdr_rect.width() * 0.36)))
            if max_cls_w >= 24:
                elided_cls = fm.elidedText(class_tag, Qt.TextElideMode.ElideRight, max_cls_w)
                cls_w = fm.horizontalAdvance(elided_cls)
                text_rect = QtCore.QRect(right_x - cls_w, hdr_rect.top(), cls_w, hdr_rect.height())
                painter.setPen(TEXT_MUTED if deleted else QtGui.QColor("#A0A4AC"))
                painter.drawText(
                    text_rect,
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                    elided_cls,
                )
                right_x -= cls_w + 5

    return right_x


def paint_header_left_zone(
    painter: QtGui.QPainter,
    hdr_rect: QtCore.QRect,
    *,
    right_limit_x: int,
    rank: int,
    dur_sec: float,
    cage_str: str,
    identity: int | None = None,
) -> None:
    """Paint rank, duration, cage, and optional animal ID with zero overlap.

    Args:
        painter: Active ``QPainter``.
        hdr_rect: Tile header rectangle.
        right_limit_x: Exclusive right boundary returned by :func:`paint_header_right_zone`.
        rank: 1-based tile rank.
        dur_sec: Physical bout duration in seconds.
        cage_str: Short cage label from :func:`short_cage_label`.
        identity: Optional zero-based animal track identity shown as ``a<id>`` when space allows.
    """
    left_x = hdr_rect.left() + 6
    avail_w = right_limit_x - left_x - 6
    if avail_w <= 6:
        return
    fm = QtGui.QFontMetrics(painter.font())
    rank_txt = f"#{rank}"
    rank_w = fm.horizontalAdvance(rank_txt)
    if rank_w >= avail_w:
        elided = fm.elidedText(rank_txt, Qt.TextElideMode.ElideRight, avail_w)
        painter.setPen(TEXT_PRIMARY)
        painter.drawText(
            QtCore.QRect(left_x, hdr_rect.top(), avail_w, hdr_rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )
        return

    painter.setPen(TEXT_PRIMARY)
    painter.drawText(
        QtCore.QRect(left_x, hdr_rect.top(), rank_w + 2, hdr_rect.height()),
        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
        rank_txt,
    )
    tail_avail = avail_w - rank_w
    candidates = [
        f" · {dur_sec:.2f}s · {cage_str} · a{int(identity)}" if identity is not None else "",
        f" · {dur_sec:.2f}s · {cage_str}",
        f" · {dur_sec:.2f}s",
    ]
    tail_txt = next(
        (cand for cand in candidates if cand and fm.horizontalAdvance(cand) <= tail_avail),
        "",
    )
    if not tail_txt:
        return
    painter.setPen(TEXT_MUTED)
    painter.drawText(
        QtCore.QRect(left_x + rank_w, hdr_rect.top(), tail_avail, hdr_rect.height()),
        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
        tail_txt,
    )


def paint_timeline_track(
    painter: QtGui.QPainter,
    track_rect: QtCore.QRect,
    *,
    buffer: TileFrameBuffer | None,
    class_color: QtGui.QColor,
    blind: bool,
    deleted: bool,
    offset_sec: float,
    x_for_offset: object,
) -> int | None:
    """Paint the quiet video-aligned timeline track, bout span, and playhead.

    Args:
        painter: Active ``QPainter``.
        track_rect: Horizontal timeline strip aligned to the rendered video square.
        buffer: Bound ``TileFrameBuffer`` or ``None`` if empty.
        class_color: Raw JABS behavior color before dark-room attenuation.
        blind: Whether Blind label-hiding mode is active.
        deleted: Whether manual labels on this bout were cleared.
        offset_sec: Current playback position relative to bout anchor.
        x_for_offset: Callable mapping ``float`` seconds to integer x pixels.

    Returns:
        Drawn integer playhead x coordinate, or ``None`` when buffer is empty.
    """
    painter.fillRect(track_rect.adjusted(-2, -2, 2, 2), TILE_WELL_BG)
    rail_y = track_rect.top() + (track_rect.height() - 2) // 2
    painter.fillRect(
        QtCore.QRect(track_rect.left(), rail_y, track_rect.width(), 2), TRACK_OUTER_BG
    )
    if buffer is None or len(buffer.relative_time_sec) < 2 or not callable(x_for_offset):
        return None

    clip_x0 = int(x_for_offset(float(buffer.relative_time_sec[0]), track_rect))
    clip_x1 = max(clip_x0 + 2, int(x_for_offset(float(buffer.relative_time_sec[-1]), track_rect)))
    painter.fillRect(QtCore.QRect(clip_x0, rail_y, clip_x1 - clip_x0, 2), TRACK_BG_COLOR)

    x0 = int(x_for_offset(buffer.bout_start_sec, track_rect))
    x1 = max(x0 + 2, int(x_for_offset(buffer.bout_end_sec, track_rect)))
    span_color = (
        BLIND_STRIPE_COLOR
        if (blind or deleted)
        else quiet_class_color(class_color, surface=TILE_WELL_BG, scale=0.90)
    )
    span_y = track_rect.top() + (track_rect.height() - 3) // 2
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(span_color)
    painter.drawRoundedRect(QtCore.QRect(x0, span_y, x1 - x0, 3), 1.0, 1.0)

    x_zero = int(x_for_offset(0.0, track_rect))
    painter.fillRect(QtCore.QRect(x_zero, track_rect.top() + 1, 1, 6), ZERO_TICK_COLOR)

    xp = int(x_for_offset(offset_sec, track_rect))
    painter.fillRect(QtCore.QRect(xp - 2, track_rect.top(), 4, 8), PLAYHEAD_HALO_COLOR)
    painter.fillRect(QtCore.QRect(xp - 1, track_rect.top(), 2, 8), PLAYHEAD_COLOR)
    return xp
