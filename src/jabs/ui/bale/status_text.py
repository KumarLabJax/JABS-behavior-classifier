"""Status text BALE shows about the project: the CV readiness badge and skipped-track notice."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from jabs.bale.relabel_guard import MIN_DUAL_CLASS_CV_TRACKS, MIN_DUAL_CLASS_FRAMES_PER_TRACK

if TYPE_CHECKING:
    from jabs.bale.models import BoutFeatureMatrix

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CvBadge:
    """The CV readiness badge and its menu entry.

    Attributes:
        menu_text: The Options menu entry.
        text: The badge text.
        severity: ``"ok"``, ``"warn"`` or ``"error"``, for the badge style.
        visible: Whether the badge is shown; it is hidden once CV is ready.
        tooltip: The badge tooltip.
    """

    menu_text: str
    text: str
    severity: Literal["ok", "warn", "error"]
    visible: bool
    tooltip: str


def cv_badge(cv_groups: int, jabs_met: bool, dual_class_cv_met: bool) -> CvBadge:
    """Return the CV readiness badge for the project's dual-class track count.

    Args:
        cv_groups: Animal tracks with enough labeled frames of each class.
        jabs_met: Whether JABS has enough of them to train.
        dual_class_cv_met: Whether there are enough for reliable cross-validation.

    Returns:
        The badge: ready, low (JABS can train but CV is unreliable) or too low.
    """
    min_tracks = MIN_DUAL_CLASS_CV_TRACKS
    min_frames = MIN_DUAL_CLASS_FRAMES_PER_TRACK
    status_word = (
        "Ready" if dual_class_cv_met else (f"Low (<{min_tracks})" if jabs_met else "Too Low (<2)")
    )
    menu_text = f"Dual-Class CV Tracks: {cv_groups}/{min_tracks} ({status_word})"
    tooltip = (
        f"{cv_groups} animal track(s) contain ≥{min_frames} labeled frames of each class.\n"
        f"JABS needs ≥{min_frames} frames per class in ≥2 tracks to Train, "
        f"and ≥{min_tracks} dual-class tracks for reliable CV."
    )
    if dual_class_cv_met:
        return CvBadge(menu_text, f"✓ {cv_groups} CV Tracks", "ok", False, tooltip)
    if jabs_met:
        return CvBadge(menu_text, f"⚠ {cv_groups}/{min_tracks} CV Tracks", "warn", True, tooltip)
    return CvBadge(menu_text, f"✗ {cv_groups} CV Tracks", "error", True, tooltip)


def skipped_cache_notice(feature_matrix: BoutFeatureMatrix) -> str | None:
    """Return a notice about tracks skipped for out-of-date or missing feature caches.

    Args:
        feature_matrix: The report's bout feature matrix.

    Returns:
        The notice, or None when no track was skipped.
    """
    fm = feature_matrix
    n_stale = int(getattr(fm, "skipped_stale_cache_tracks", 0))
    n_miss = int(getattr(fm, "skipped_missing_cache_tracks", 0))
    n_skip = n_stale + n_miss
    if n_skip <= 0:
        return None
    if n_stale > 0 and n_miss == 0:
        return (
            f"{n_stale} track{'s have' if n_stale != 1 else ' has'} out-of-date features "
            "— open Train or Classify in JABS to recompute"
        )
    if n_stale == 0 and n_miss > 0:
        return (
            f"{n_miss} track{'s have' if n_miss != 1 else ' has'} missing cached features "
            "— open Train or Classify in JABS to compute"
        )
    return (
        f"{n_skip} tracks skipped ({n_stale} out-of-date, {n_miss} missing features) "
        "— open Train or Classify in JABS to recompute"
    )
