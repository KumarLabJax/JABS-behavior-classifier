"""BALE's project status text (``jabs.ui.bale.status_text``)."""

from types import SimpleNamespace

import pytest

from jabs.bale.relabel_guard import MIN_DUAL_CLASS_CV_TRACKS
from jabs.ui.bale.status_text import cv_badge, skipped_cache_notice


def test_cv_badge_ready() -> None:
    """Once CV is reliable, the badge reads ready and is hidden."""
    badge = cv_badge(12, True, True)
    assert (badge.text, badge.severity, badge.visible) == ("✓ 12 CV Tracks", "ok", False)
    assert badge.menu_text == f"Dual-Class CV Tracks: 12/{MIN_DUAL_CLASS_CV_TRACKS} (Ready)"


def test_cv_badge_low() -> None:
    """When JABS can train but CV is unreliable, the badge warns."""
    badge = cv_badge(3, True, False)
    assert (badge.text, badge.severity, badge.visible) == (
        f"⚠ 3/{MIN_DUAL_CLASS_CV_TRACKS} CV Tracks",
        "warn",
        True,
    )
    assert badge.menu_text.endswith(f"(Low (<{MIN_DUAL_CLASS_CV_TRACKS}))")


def test_cv_badge_too_low() -> None:
    """When JABS cannot train, the badge is an error."""
    badge = cv_badge(1, False, False)
    assert (badge.text, badge.severity, badge.visible) == ("✗ 1 CV Tracks", "error", True)
    assert badge.menu_text.endswith("(Too Low (<2))")
    assert badge.tooltip.startswith("1 animal track(s) contain")


@pytest.mark.parametrize(
    ("stale", "missing", "expected"),
    [
        (0, 0, None),
        (1, 0, "1 track has out-of-date features"),
        (2, 0, "2 tracks have out-of-date features"),
        (0, 1, "1 track has missing cached features"),
        (2, 3, "5 tracks skipped (2 out-of-date, 3 missing features)"),
    ],
    ids=["none", "one-stale", "stale", "missing", "both"],
)
def test_skipped_cache_notice(stale: int, missing: int, expected: str | None) -> None:
    """The notice counts skipped tracks and says how to fix them."""
    fm = SimpleNamespace(skipped_stale_cache_tracks=stale, skipped_missing_cache_tracks=missing)
    notice = skipped_cache_notice(fm)
    if expected is None:
        assert notice is None
    else:
        assert notice is not None
        assert notice.startswith(expected)
        assert "open Train or Classify in JABS" in notice


def test_skipped_cache_notice_without_counts() -> None:
    """A feature matrix without skip counts has nothing to report."""
    assert skipped_cache_notice(SimpleNamespace()) is None
