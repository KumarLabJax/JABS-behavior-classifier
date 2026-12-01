"""Tests for :func:`jabs.video_reader.frame_time.format_frame_time`."""

import pytest

from jabs.video_reader import BlankFrameReader
from jabs.video_reader.frame_time import format_frame_time


@pytest.mark.parametrize(
    ("frame_number", "frame_duration", "expected"),
    [
        (0, 1 / 30, "00:00:00"),
        (29, 1 / 30, "00:00:00"),
        (30, 1 / 30, "00:00:01"),
        (30 * 61, 1 / 30, "00:01:01"),
        (30 * 3600, 1 / 30, "01:00:00"),
        (120, 1 / 60, "00:00:02"),
    ],
    ids=["first", "under-a-second", "one-second", "over-a-minute", "an-hour", "60fps"],
)
def test_format_frame_time(frame_number: int, frame_duration: float, expected: str) -> None:
    """A frame number and frame duration render as zero-padded H:M:S."""
    assert format_frame_time(frame_number, frame_duration) == expected


def test_format_frame_time_truncates_rather_than_rounds() -> None:
    """A partial second is dropped, so the label never names a second not yet reached."""
    assert format_frame_time(59, 1 / 30) == "00:00:01"


def test_blank_frame_reader_uses_the_shared_formatter() -> None:
    """BlankFrameReader reports the same string the shared helper produces."""
    reader = BlankFrameReader(num_frames=10_000, fps=30, width=4, height=4)

    assert reader.get_frame_time(30 * 61) == format_frame_time(30 * 61, 1 / 30)
