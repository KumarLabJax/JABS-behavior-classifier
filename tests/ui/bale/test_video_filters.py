"""The Videos tab's filter counts, search and relaxation (``jabs.ui.bale.video_filters``)."""

from typing import Any

import pytest

from jabs.bale.video_screener import VideoSummaryRecord
from jabs.ui.bale.video_filters import (
    VideoFilterCounts,
    matches_video_search,
    video_filter_counts,
    video_filter_relaxation,
    video_filter_summary,
)


def _video(name: str, **kw: Any) -> VideoSummaryRecord:
    """Build one video summary with predictions."""
    return VideoSummaryRecord(video=name, has_predictions=True, **kw)


ZERO = _video("zero.mp4", primary_bucket="E5 Zero Behavior")
BUSY = _video(
    "busy.mp4",
    pred_pos_frames=900,
    pred_bout_count=12,
    outlier_tags=["E1_high_frames", "E1_high_bouts"],
    primary_bucket="E1 High Frames & Bouts",
)
UNCERTAIN = _video(
    "uncertain.mp4",
    pred_pos_frames=40,
    pred_bout_count=2,
    pred_low_conf_pos_bouts=2,
    outlier_tags=["E3a_low_conf_pos"],
    primary_bucket="E3a Low-Conf Beh",
)
VIDEOS = [ZERO, BUSY, UNCERTAIN]


def _counts(**kw: Any) -> VideoFilterCounts:
    """Call ``video_filter_counts`` on ``VIDEOS`` with no filters."""
    args: dict[str, Any] = {
        "source": "predictions",
        "unlabeled_only": False,
        "tags": None,
        "unseen_only": False,
        "seen_videos": set(),
    }
    args.update(kw)
    return video_filter_counts(VIDEOS, **args)


def test_video_filter_counts() -> None:
    """Each preset counts its own videos."""
    counts = _counts(seen_videos={"busy.mp4"})
    assert counts.todo == 2
    assert counts.all == 3
    assert counts.high_frames == 1
    assert counts.high_bouts == 1
    assert counts.zero == 1
    assert counts.uncertain == 1
    assert counts.possible_misses == 0


def test_video_filter_counts_with_to_do_on() -> None:
    """With To Do on, every count leaves out Seen videos."""
    counts = _counts(unseen_only=True, seen_videos={"busy.mp4", "zero.mp4"})
    assert (counts.todo, counts.all, counts.high_frames, counts.zero) == (1, 1, 0, 0)


def test_video_filter_summary() -> None:
    """The summary line reads the counts."""
    counts = VideoFilterCounts(
        todo=0,
        all=1,
        high_frames=0,
        high_bouts=0,
        zero=4,
        unusual=2,
        uncertain=3,
        possible_misses=5,
    )
    assert video_filter_summary(counts) == (
        "1 video • 2 unusual • 3 uncertain • 5 possible misses • 4 zero"
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("uncertain.mp4", True),
        ("cage7", True),
        ("e3a low-conf", True),
        ("uncertain bouts", True),
        ("e3a_low_conf_pos", True),
        ("grooming note", True),
        ("rearing", False),
    ],
    ids=["name", "cage", "bucket", "bucket-display-name", "screening-tag", "comment", "none"],
)
def test_matches_video_search(query: str, expected: bool) -> None:
    """The search covers name, cage, bucket names, screening tags and comments."""
    rec = _video(
        "uncertain.mp4",
        cage="cage7",
        primary_bucket="E3a Low-Conf Beh",
        outlier_tags=["E3a_low_conf_pos"],
        comment_search_text="Grooming note",
    )
    assert matches_video_search(rec, query) is expected


def _relax(picked: set[str], current: set[str], **kw: Any) -> str:
    """Call ``video_filter_relaxation`` on ``VIDEOS``."""
    args: dict[str, Any] = {
        "preset": "all",
        "source": "predictions",
        "unlabeled_only": False,
        "text_query": "",
        "tags": None,
        "unseen_only": False,
        "seen_videos": None,
        "pinned_todo_videos": None,
    }
    args.update(kw)
    return video_filter_relaxation(VIDEOS, picked, current, **args)


def test_relaxation_not_needed_when_a_picked_video_is_shown() -> None:
    """Nothing changes when the table already shows a picked video."""
    assert _relax({"zero.mp4", "busy.mp4"}, {"busy.mp4"}, preset="high_frames") == ""


def test_relaxation_resets_the_preset() -> None:
    """A video hidden only by the preset switches the preset to All."""
    assert _relax({"zero.mp4"}, {"busy.mp4"}, preset="high_frames") == "preset"


def test_relaxation_turns_off_to_do() -> None:
    """A Seen video hidden by To Do turns To Do off."""
    relax = _relax(
        {"zero.mp4"},
        {"busy.mp4"},
        unseen_only=True,
        seen_videos={"zero.mp4"},
        pinned_todo_videos=set(),
    )
    assert relax == "todo"


def test_relaxation_does_both() -> None:
    """A Seen video outside the preset switches the preset and turns To Do off."""
    relax = _relax(
        {"zero.mp4"},
        {"busy.mp4"},
        preset="high_frames",
        unseen_only=True,
        seen_videos={"zero.mp4"},
        pinned_todo_videos=set(),
    )
    assert relax == "both"


def test_relaxation_keeps_the_text_search() -> None:
    """The text search is never loosened, so a video it hides stays hidden."""
    assert _relax({"zero.mp4"}, set(), preset="high_frames", text_query="busy") == ""
