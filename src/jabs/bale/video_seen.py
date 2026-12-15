"""Whole-video Seen flags and the Videos tab's pinned To Do videos.

A video marked Seen leaves the To Do list, unless it is pinned: a video marked Seen
while it is open stays listed until the selection moves away from it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .examined_store import ExaminedBoutStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoSeenUpdate:
    """What :func:`update_videos_seen` changed.

    Attributes:
        targets: The videos updated, by their report names, sorted.
        bases: Their basenames.
        store_changed: Whether a Seen flag was added or removed in the store.
        pin_added: Whether a video was newly pinned to To Do.
    """

    targets: list[str]
    bases: set[str]
    store_changed: bool
    pin_added: bool


def update_videos_seen(
    video_names: Sequence[str],
    *,
    seen: bool,
    pin_if_todo: bool,
    unseen_only: bool,
    behavior: str,
    store: ExaminedBoutStore,
    seen_set: set[str],
    pinned: set[str],
    canonical_name: Callable[[str], str],
) -> VideoSeenUpdate:
    """Mark or unmark videos as Seen, and pin or unpin them in To Do.

    Marking a video Seen while To Do is on pins it when ``pin_if_todo``, and
    otherwise unpins it; unmarking always unpins it. The store is changed in memory
    only; the caller saves it.

    Args:
        video_names: The videos, by name or path.
        seen: True to mark Seen, False to unmark.
        pin_if_todo: Pin videos marked Seen when To Do is on.
        unseen_only: Whether the To Do filter is on.
        behavior: The behavior the Seen flags are kept for.
        store: The examined store, changed in memory.
        seen_set: Basenames of the videos marked Seen, changed in place.
        pinned: Basenames of the pinned To Do videos, changed in place.
        canonical_name: Returns a video's name as the report lists it.

    Returns:
        What changed.
    """
    targets: list[str] = []
    bases: set[str] = set()
    store_changed = False
    pin_added = False

    for vname in sorted(set(video_names)):
        base = Path(str(vname)).name
        if not base:
            continue
        targets.append(canonical_name(vname))
        bases.add(base)
        already_seen = base in seen_set
        if seen:
            if not already_seen:
                store.mark_video(base, behavior, persist=False)
                seen_set.add(base)
                store_changed = True
            if unseen_only and pin_if_todo:
                if base not in pinned:
                    pinned.add(base)
                    pin_added = True
            else:
                pinned.discard(base)
        else:
            if already_seen:
                store.unmark_video(base, behavior, persist=False)
                seen_set.discard(base)
                store_changed = True
            pinned.discard(base)

    return VideoSeenUpdate(targets, bases, store_changed, pin_added)


def pinned_videos_to_drop(
    pinned: set[str], selected_video: str | None, seen_set: set[str]
) -> set[str]:
    """Return the pinned To Do videos to drop once the selection moved away from them.

    Args:
        pinned: Basenames of the pinned To Do videos.
        selected_video: The selected video's name or path, or None.
        seen_set: Basenames of the videos marked Seen.

    Returns:
        The pinned basenames that are Seen and not selected.
    """
    keep_base = Path(selected_video).name if selected_video else ""
    return {b for b in pinned if b != keep_base and b in seen_set}
