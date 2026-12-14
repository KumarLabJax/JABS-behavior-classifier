"""Where the Videos tab sends JABS (``jabs.ui.bale.video_navigation``)."""

import pytest

from jabs.bale.video_screener import VideoFocalEvent, VideoSummaryRecord
from jabs.ui.bale.video_navigation import (
    focal_clip_end,
    timeline_click_target,
    video_seek_target,
)

SPAN = VideoFocalEvent(identity=2, start_frame=100, end_frame=130, reason="longest")
POINT = VideoFocalEvent(identity=2, start_frame=100, end_frame=100, reason="start")


@pytest.mark.parametrize(
    ("focal", "kw", "expected"),
    [
        (SPAN, {}, (2, 100, 130)),
        (POINT, {}, (2, 100, None)),
        (SPAN, {"frame_zero": True}, (0, 0, None)),
        (SPAN, {"target_identity": 1}, (1, 100, 130)),
        (SPAN, {"target_frame": 42}, (2, 42, None)),
        (SPAN, {"frame_zero": True, "target_identity": 1, "target_frame": 42}, (1, 42, None)),
    ],
    ids=["focal-span", "focal-point", "frame-zero", "animal", "frame", "explicit-over-zero"],
)
def test_video_seek_target(
    focal: VideoFocalEvent, kw: dict, expected: tuple[int, int, int | None]
) -> None:
    """A seek goes to the focal event, frame 0, or an explicit animal and frame."""
    args = {"frame_zero": False, "target_identity": None, "target_frame": None}
    args.update(kw)
    assert video_seek_target(focal, **args) == expected


@pytest.mark.parametrize(
    ("focal", "max_track_frames", "start", "expected"),
    [
        (SPAN, 0, 100, 130),
        (POINT, 1000, 100, 190),
        (POINT, 150, 100, 149),
        (POINT, 10, 0, 30),
        (POINT, 0, 100, 190),
    ],
    ids=["span", "point", "near-end", "short-video", "unknown-length"],
)
def test_focal_clip_end(
    focal: VideoFocalEvent, max_track_frames: int, start: int, expected: int
) -> None:
    """A clip ends with the focal span, or 90 frames on within the video."""
    rec = VideoSummaryRecord(video="v.mp4", max_track_frames=max_track_frames)
    assert focal_clip_end(rec, focal, start) == expected


@pytest.mark.parametrize(
    ("x", "y", "lanes", "expected"),
    [
        (12.6, None, [0, 1], (13, None)),
        (-5.0, 0.4, [3, 1], (0, 3)),
        (99999.0, 1.6, [3, 1], (999, 1)),
        (50.0, -2.0, [3, 1], (50, 3)),
        (50.0, float("nan"), [3, 1], (50, None)),
        (50.0, 0.0, [], (50, None)),
    ],
    ids=["frame-only", "clamp-start", "clamp-end-and-lane", "lane-below", "nan-lane", "no-lanes"],
)
def test_timeline_click_target(
    x: float, y: float | None, lanes: list[int], expected: tuple[int, int | None]
) -> None:
    """A click picks a frame within the video and the lane's animal."""
    rec = VideoSummaryRecord(video="v.mp4", max_track_frames=1000)
    assert timeline_click_target(rec, x, y, lanes) == expected


def test_timeline_click_unknown_length() -> None:
    """A video of unknown length is treated as 1800 frames long."""
    rec = VideoSummaryRecord(video="v.mp4")
    assert timeline_click_target(rec, 5000.0, None, []) == (1799, None)
