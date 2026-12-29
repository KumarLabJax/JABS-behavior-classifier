"""Tests for renaming a behavior in the BALE review ledger."""

import json
from pathlib import Path

from jabs.bale.examined_store import ExaminedBoutStore, make_bout_signature_key
from jabs.bale.models import BoutRecord


def _bout(behavior: str, start: int, source: str = "labeled") -> BoutRecord:
    """Return a bout of ten frames."""
    return BoutRecord(
        bout_id=start,
        video="video1.avi",
        identity=2,
        behavior=behavior,
        class_name=behavior,
        is_positive=True,
        start_frame=start,
        end_frame=start + 9,
        duration_frames=10,
        source=source,
    )


def test_rename_behavior_moves_bouts_and_videos(tmp_path: Path) -> None:
    """Everything reviewed for the behavior is found under its new name, also after a restart."""
    store = ExaminedBoutStore(tmp_path)
    store.mark_many([_bout("Walk", 0), _bout("Walk", 50, "predicted"), _bout("Run", 0)])
    store.mark_video("video1.avi", "Walk")

    store.rename_behavior("Walk", "Stroll")

    for ledger in (store, ExaminedBoutStore(tmp_path)):
        assert ledger.find_match(_bout("Stroll", 0)) is not None
        # found by its overlap, which uses the index and not only the key
        assert ledger.find_match(_bout("Stroll", 51, "predicted")) is not None
        assert ledger.find_match(_bout("Run", 0)) is not None
        assert ledger.find_match(_bout("Walk", 0)) is None
        assert ledger.is_video_seen("video1.avi", "Stroll")
        assert not ledger.is_video_seen("video1.avi", "Walk")
    saved = json.loads(store.path.read_text(encoding="utf-8"))["entries"]
    assert make_bout_signature_key(_bout("Stroll", 0)) in saved
    assert all(key == entry["key"] for key, entry in saved.items())


def test_rename_behavior_drops_reviews_of_an_earlier_behavior(tmp_path: Path) -> None:
    """Reviews left by a removed behavior do not carry over to one renamed to its name."""
    store = ExaminedBoutStore(tmp_path)
    store.mark_many([_bout("Walk", 0), _bout("Stroll", 100)])

    store.rename_behavior("Walk", "Stroll")

    assert store.find_match(_bout("Stroll", 0)) is not None
    assert store.find_match(_bout("Stroll", 100)) is None


def test_rename_behavior_without_reviews_writes_nothing(tmp_path: Path) -> None:
    """A project never opened in BALE does not get a ledger."""
    store = ExaminedBoutStore(tmp_path)
    store.rename_behavior("Walk", "Stroll")
    assert not store.path.exists()


def test_rename_behavior_to_the_same_stripped_name_keeps_reviews(tmp_path: Path) -> None:
    """BALE strips behavior names, so a rename that only adds spaces is no rename."""
    store = ExaminedBoutStore(tmp_path)
    store.mark_many([_bout("Walk", 0)])
    store.mark_video("video1.avi", "Walk")

    store.rename_behavior("Walk", "Walk ")

    for ledger in (store, ExaminedBoutStore(tmp_path)):
        assert ledger.find_match(_bout("Walk", 0)) is not None
        assert ledger.is_video_seen("video1.avi", "Walk")
