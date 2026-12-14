"""Where the Videos tab sends JABS: the frame and animal for a seek, a clip or a timeline click."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jabs.bale.video_screener import VideoFocalEvent, VideoSummaryRecord

logger = logging.getLogger(__name__)

# Frame count assumed for a video whose track length is unknown.
DEFAULT_TRACK_FRAMES = 1800


def video_seek_target(
    focal: VideoFocalEvent,
    *,
    frame_zero: bool,
    target_identity: int | None,
    target_frame: int | None,
) -> tuple[int, int, int | None]:
    """Return the animal, first frame and (optional) last frame to seek JABS to.

    Args:
        focal: The video's focal event.
        frame_zero: Seek to frame 0 of animal 0 instead of the focal event.
        target_identity: An animal to seek to instead.
        target_frame: A frame to seek to instead; no span is selected then.

    Returns:
        ``(identity, start_frame, end_frame)``; ``end_frame`` is None when no span
        should be selected.
    """
    ident = (
        int(target_identity)
        if target_identity is not None
        else (0 if frame_zero else int(focal.identity))
    )
    start_f = (
        int(target_frame)
        if target_frame is not None
        else (0 if frame_zero else int(focal.start_frame))
    )
    end_f = (
        None
        if (frame_zero or target_frame is not None or focal.end_frame <= focal.start_frame)
        else int(focal.end_frame)
    )
    return ident, start_f, end_f


def focal_clip_end(rec: VideoSummaryRecord, focal: VideoFocalEvent, start_frame: int) -> int:
    """Return the last frame of the clip played for a video's focal event.

    Args:
        rec: The video's summary.
        focal: The video's focal event.
        start_frame: The clip's first frame.

    Returns:
        The focal event's last frame, or for a single-frame event, 90 frames on
        (capped at the video's last frame, but at least frame 30).
    """
    start_f = start_frame
    return (
        int(focal.end_frame)
        if focal.end_frame > focal.start_frame
        else min(max(30, (rec.max_track_frames or DEFAULT_TRACK_FRAMES) - 1), start_f + 90)
    )


def timeline_click_target(
    rec: VideoSummaryRecord,
    x_frame: float,
    y_val: float | None,
    lane_identities: Sequence[int],
) -> tuple[int, int | None]:
    """Return the frame and animal a click on the video timeline points at.

    Args:
        rec: The video's summary.
        x_frame: The clicked frame, unrounded.
        y_val: The clicked lane position, or None.
        lane_identities: The animal shown in each timeline lane, top first.

    Returns:
        ``(frame, identity)``: the frame clamped to the video, and the clicked
        lane's animal, or None when no lane was clicked.
    """
    max_f = max(1, (rec.max_track_frames or DEFAULT_TRACK_FRAMES) - 1)
    target_f = max(0, min(round(x_frame), max_f))
    clicked_ident: int | None = None
    if y_val is not None and math.isfinite(y_val) and lane_identities:
        lane_i = max(0, min(round(y_val), len(lane_identities) - 1))
        clicked_ident = int(lane_identities[lane_i])
    return target_f, clicked_ident
