"""User-facing summaries of videos whose pose file cannot be used.

An unusable video stays in its project but is left out of training and
classification. These builders turn the project's unusable videos into the one
summary the GUI shows (in a dialog) and the CLI logs (as a WARNING), so the
user is told rather than finding out from the totals. They are plain functions
so they can be tested without Qt.
"""

from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple

__all__ = [
    "UnusableNotice",
    "mismatched_labels_notice",
    "skipped_training_notice",
    "unsupported_behaviors_notice",
    "unusable_videos_notice",
]


class UnusableNotice(NamedTuple):
    """A summary for the user: a short message and the per-video details.

    Attributes:
        message: One or two sentences saying what happened.
        details: One line per video.
    """

    message: str
    details: str

    def as_text(self) -> str:
        """Return the message and details as one block of text, for a log."""
        return f"{self.message}\n{self.details}"


def _videos(count: int) -> str:
    """Return ``"1 video"`` or ``"<count> videos"``."""
    return "1 video" if count == 1 else f"{count} videos"


def unusable_videos_notice(
    unusable: Mapping[str, str], annotated: Collection[str]
) -> UnusableNotice | None:
    """Summarize the unusable videos of a project, flagging those with labels.

    Args:
        unusable: Unusable videos mapped to the reason their pose file cannot be used.
        annotated: Videos that have annotations.

    Returns:
        The notice, or None when no video is unusable.
    """
    if not unusable:
        return None
    labeled = [video for video in unusable if video in annotated]
    message = (
        f"{_videos(len(unusable))} cannot be used because the pose file cannot be "
        "opened. They stay in the project but are left out of training and classification."
    )
    if labeled:
        message += f" {_videos(len(labeled))} with labels will not be trained on."
    lines = [
        f"{video}{' (labeled)' if video in annotated else ''}: {reason}"
        for video, reason in sorted(unusable.items())
    ]
    return UnusableNotice(message, "\n".join(lines))


def mismatched_labels_notice(mismatched: Mapping[str, str]) -> UnusableNotice | None:
    """Summarize the videos whose labels can't be used, though their pose file can.

    Args:
        mismatched: The videos, mapped to why their labels can't be used.

    Returns:
        The notice, or None when there is no such video.
    """
    if not mismatched:
        return None
    message = (
        f"The labels of {_videos(len(mismatched))} can't be used. They are left out of "
        "training, and don't count toward enabling it."
    )
    lines = [f"{video}: {reason}" for video, reason in sorted(mismatched.items())]
    return UnusableNotice(message, "\n".join(lines))


def skipped_training_notice(
    skipped: Sequence[str], reasons: Mapping[str, str]
) -> UnusableNotice | None:
    """Summarize the labeled videos left out of a training run.

    Args:
        skipped: Labeled videos that were not trained on.
        reasons: Videos that can't be trained on, mapped to the reason.

    Returns:
        The notice, or None when no labeled video was skipped.
    """
    if not skipped:
        return None
    message = (
        f"{_videos(len(skipped))} with labels for this training run "
        f"{'was' if len(skipped) == 1 else 'were'} left out because the pose file "
        "cannot be opened or does not fit the labels. The classifier was trained without their labels."
    )
    lines = [f"{video}: {reasons.get(video, 'unusable')}" for video in sorted(skipped)]
    return UnusableNotice(message, "\n".join(lines))


def unsupported_behaviors_notice(behaviors: Sequence[str]) -> UnusableNotice | None:
    """Summarize the behaviors whose names label files can't hold.

    Args:
        behaviors: The behavior names, such as one pasted with a tab in it.

    Returns:
        The notice, or None when there is none.
    """
    if not behaviors:
        return None
    message = (
        "JABS can't show, change or train on the labels of some behaviors, because their names "
        "have a character that label files can't hold, such as a tab. Close the project and "
        "give them other names with jabs-cli rename-behavior."
    )
    # repr, since the character may not be visible
    return UnusableNotice(message, "\n".join(repr(b) for b in behaviors))
