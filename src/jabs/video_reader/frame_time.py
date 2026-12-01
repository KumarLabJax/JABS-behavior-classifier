"""Format a frame's position in a video as an elapsed-time string.

Both frame sources in this package - :class:`~jabs.video_reader.VideoReader` and
:class:`~jabs.video_reader.BlankFrameReader` - show the elapsed time of the
frame being displayed, and the player widget reads it from whichever of the two
it holds. Keeping the rule here gives the two sources one definition to share,
so a frame number cannot be rendered one way when a video is open and another
way when it is not.
"""

import time

# Elapsed time is rendered as hours:minutes:seconds, zero padded.
_TIME_FORMAT = "%H:%M:%S"


def format_frame_time(frame_number: int, frame_duration: float) -> str:
    """Return the elapsed time at a frame, formatted for display.

    Args:
        frame_number: Zero-based index of the frame, so frame ``0`` is at time
            zero.
        frame_duration: Length of one frame in seconds, that is ``1 / fps``.

    Returns:
        The elapsed time as ``"%H:%M:%S"``. The hours field wraps after 24
        hours, which no JABS video comes close to.
    """
    return time.strftime(_TIME_FORMAT, time.gmtime(frame_number * frame_duration))
