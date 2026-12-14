"""Whole-video Seen flags and pinned To Do videos (``jabs.bale.video_seen``)."""

from typing import Any
from unittest import mock

from jabs.bale.video_seen import VideoSeenUpdate, pinned_videos_to_drop, update_videos_seen


def _update(names: list[str], seen_set: set[str], pinned: set[str], **kw: Any) -> tuple:
    """Call ``update_videos_seen`` with a mock store; return the update and the store."""
    store = mock.Mock()
    args: dict[str, Any] = {
        "seen": True,
        "pin_if_todo": False,
        "unseen_only": True,
        "behavior": "Grooming",
        "store": store,
        "seen_set": seen_set,
        "pinned": pinned,
        "canonical_name": lambda v: f"canon/{v}",
    }
    args.update(kw)
    return update_videos_seen(names, **args), store


def test_mark_seen() -> None:
    """Marking flags unseen videos in the store, skips blank names, and unpins."""
    seen_set, pinned = {"b.mp4"}, {"b.mp4"}
    update, store = _update(["dir/b.mp4", "a.mp4", "", "a.mp4"], seen_set, pinned)
    assert update == VideoSeenUpdate(
        targets=["canon/a.mp4", "canon/dir/b.mp4"],
        bases={"a.mp4", "b.mp4"},
        store_changed=True,
        pin_added=False,
    )
    store.mark_video.assert_called_once_with("a.mp4", "Grooming", persist=False)
    store.save.assert_not_called()
    assert (seen_set, pinned) == ({"a.mp4", "b.mp4"}, set())


def test_mark_seen_pins_while_to_do_is_on() -> None:
    """Marking with pinning while To Do is on keeps the video listed."""
    seen_set, pinned = {"a.mp4"}, set()
    update, store = _update(["a.mp4"], seen_set, pinned, pin_if_todo=True)
    assert (update.store_changed, update.pin_added) == (False, True)
    store.mark_video.assert_not_called()
    assert pinned == {"a.mp4"}
    update, _ = _update(["a.mp4"], seen_set, pinned, pin_if_todo=True)
    assert update.pin_added is False


def test_mark_seen_does_not_pin_with_to_do_off() -> None:
    """Pinning only applies while To Do is on."""
    pinned = {"a.mp4"}
    update, _ = _update(["a.mp4"], set(), pinned, pin_if_todo=True, unseen_only=False)
    assert update.pin_added is False
    assert pinned == set()


def test_unmark_seen() -> None:
    """Unmarking removes Seen flags and pins."""
    seen_set, pinned = {"a.mp4"}, {"a.mp4", "b.mp4"}
    update, store = _update(["a.mp4", "b.mp4"], seen_set, pinned, seen=False)
    assert update.store_changed is True
    store.unmark_video.assert_called_once_with("a.mp4", "Grooming", persist=False)
    assert (seen_set, pinned) == (set(), set())


def test_pinned_videos_to_drop() -> None:
    """Seen pinned videos other than the selected one are dropped."""
    pinned = {"a.mp4", "b.mp4", "c.mp4"}
    seen_set = {"a.mp4", "b.mp4"}
    assert pinned_videos_to_drop(pinned, "dir/a.mp4", seen_set) == {"b.mp4"}
    assert pinned_videos_to_drop(pinned, None, seen_set) == {"a.mp4", "b.mp4"}
