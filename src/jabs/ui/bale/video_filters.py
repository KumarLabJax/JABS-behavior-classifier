"""The Videos tab's filter counts, text search, and filter relaxation for map selections."""

from __future__ import annotations

import logging
from collections.abc import Collection
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from jabs.bale.video_screener import filter_video_records

from .display_labels import display_video_bucket, plural

if TYPE_CHECKING:
    from jabs.bale.video_screener import (
        VideoMetricSource,
        VideoScreeningPreset,
        VideoSummaryRecord,
    )

logger = logging.getLogger(__name__)

# How a map selection outside the visible videos loosened the filters: not at all, the
# preset to All, the To Do filter off, or both.
VideoFilterRelaxation = Literal["", "preset", "todo", "both"]


@dataclass(frozen=True)
class VideoFilterCounts:
    """Number of videos each Videos-tab filter would show, before the text search.

    Attributes:
        todo: Videos not yet marked Seen.
        all: Every video.
        high_frames: Videos with the most behavior frames.
        high_bouts: Videos with the most bouts.
        zero: Videos with no behavior.
        unusual: Videos flagged by any screening check.
        uncertain: Videos with low-confidence behavior bouts.
        possible_misses: Videos with near-miss Not-Behavior spans.
    """

    todo: int
    all: int
    high_frames: int
    high_bouts: int
    zero: int
    unusual: int
    uncertain: int
    possible_misses: int


def video_filter_counts(
    records: list[VideoSummaryRecord],
    *,
    source: VideoMetricSource,
    unlabeled_only: bool,
    tags: set[str] | None,
    unseen_only: bool,
    seen_videos: AbstractSet[str],
) -> VideoFilterCounts:
    """Count the videos each Videos-tab filter shows.

    Pinned To Do videos (already Seen, kept while selected) are not counted.

    Args:
        records: Every video's summary.
        source: Whether metrics come from predictions or labels.
        unlabeled_only: Whether only unlabeled videos are shown.
        tags: The tag selection, or None for all.
        unseen_only: Whether the To Do filter is on; applies to every count but ``todo``,
            which always leaves out Seen videos.
        seen_videos: Basenames of the videos marked Seen.

    Returns:
        The counts.
    """

    def count(preset: VideoScreeningPreset, use_unseen: bool) -> int:
        return len(
            filter_video_records(
                records,
                preset=preset,
                source=source,
                unlabeled_only=unlabeled_only,
                text_query="",
                tags=tags,
                unseen_only=use_unseen,
                seen_videos=seen_videos if use_unseen else None,
                pinned_todo_videos=None,
            )
        )

    return VideoFilterCounts(
        todo=count("all", True),
        all=count("all", unseen_only),
        high_frames=count("high_frames", unseen_only),
        high_bouts=count("high_bouts", unseen_only),
        zero=count("zero_all", unseen_only),
        unusual=count("any_outlier", unseen_only),
        uncertain=count("low_conf_pos", unseen_only),
        possible_misses=count("low_conf_none", unseen_only),
    )


def video_filter_summary(counts: VideoFilterCounts) -> str:
    """Return the Videos tab's one-line summary of the filter counts.

    Args:
        counts: The filter counts.

    Returns:
        The summary text.
    """
    return (
        f"{plural(counts.all, 'video')} • {counts.unusual} unusual • "
        f"{counts.uncertain} uncertain • {counts.possible_misses} possible misses • "
        f"{counts.zero} zero"
    )


def matches_video_search(rec: VideoSummaryRecord, query: str) -> bool:
    """Return whether a video matches the Videos-tab search box.

    The search covers the video name, cage, screening bucket (internal and display
    name), screening tags and comment text.

    Args:
        rec: The video's summary.
        query: The lowercased search text.

    Returns:
        True when ``query`` is part of the video's searchable text.
    """
    return (
        query
        in (
            f"{rec.video} {rec.cage} {rec.primary_bucket} "
            f"{display_video_bucket(rec.primary_bucket)} "
            + " ".join(rec.outlier_tags)
            + (f" {rec.comment_search_text}" if rec.comment_search_text else "")
        ).lower()
    )


def video_filter_relaxation(
    records: list[VideoSummaryRecord],
    picked: Collection[str],
    current_names: Collection[str],
    *,
    preset: VideoScreeningPreset,
    source: VideoMetricSource,
    unlabeled_only: bool,
    text_query: str,
    tags: set[str] | None,
    unseen_only: bool,
    seen_videos: AbstractSet[str] | None,
    pinned_todo_videos: AbstractSet[str] | None,
) -> VideoFilterRelaxation:
    """Return how to loosen the filters so a map selection of hidden videos shows up.

    Only the preset (to All) and the To Do filter are loosened, the preset first.

    Args:
        records: Every video's summary.
        picked: The selected video names.
        current_names: The names of the videos the table shows.
        preset: The current preset.
        source: Whether metrics come from predictions or labels.
        unlabeled_only: Whether only unlabeled videos are shown.
        text_query: The search text.
        tags: The tag selection, or None for all.
        unseen_only: Whether the To Do filter is on.
        seen_videos: Basenames of the videos marked Seen, when ``unseen_only``.
        pinned_todo_videos: Seen videos kept in To Do, when ``unseen_only``.

    Returns:
        ``""`` when a picked video is already shown or loosening would not show any;
        ``"preset"`` to switch the preset to All; ``"todo"`` to turn To Do off;
        ``"both"`` to do both.
    """
    picked_set = set(picked)
    if picked_set & set(current_names):
        return ""

    def names(preset: VideoScreeningPreset, *, with_todo: bool) -> set[str]:
        return {
            r.video
            for r in filter_video_records(
                records,
                preset=preset,
                source=source,
                unlabeled_only=unlabeled_only,
                text_query=text_query,
                tags=tags,
                unseen_only=unseen_only if with_todo else False,
                seen_videos=seen_videos if with_todo else None,
                pinned_todo_videos=pinned_todo_videos if with_todo else None,
            )
        }

    if preset != "all" and picked_set & names("all", with_todo=True):
        return "preset"
    if unseen_only:
        if picked_set & names(preset, with_todo=False):
            return "todo"
        if preset != "all" and picked_set & names("all", with_todo=False):
            return "both"
    return ""
