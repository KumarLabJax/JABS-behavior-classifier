"""BALE's per-bout triage rules: which bouts need review, which are flagged, and their priority.

Each rule depends on the workflow mode: Audit Labels reviews manual labels, Review
Predictions reviews predicted bouts, and Sub-Types looks for outliers among labels.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

if TYPE_CHECKING:
    from .models import BoutRecord, ConfusionAndOutlierResult, ExplorerWorkflowMode

logger = logging.getLogger(__name__)

# The Audit Labels and Sub-Types issue badges (jabs.ui.bale.bout_diagnosis) use these too.
# The bout export (recommended_action and its summary counts) uses these too.
# A labeled bout needs review in Audit Labels mode at or above this confusion score.
AUDIT_CONFUSION_THRESHOLD = 0.55
# A suggested trim or split counts only at or above this transition score.
AUDIT_TRANSITION_THRESHOLD = 0.50
# A labeled bout needs review in Audit Labels mode with at least this many outlier votes.
AUDIT_OUTLIER_VOTES = 4
# A labeled bout is a Sub-Types outlier with at least this many votes, or this score.
SUBTYPE_OUTLIER_VOTES = 3
SUBTYPE_OUTLIER_SCORE = 0.78
# A bout that needs review is Flagged at or above this confusion score.
FLAGGED_CONFUSION_THRESHOLD = 0.65


def bout_is_label_halo(rec: BoutRecord) -> bool:
    """Return whether a bout is a predicted fragment overlapping an existing human label.

    Args:
        rec: The bout.

    Returns:
        True for a predicted bout marked as a label halo (Label Edge).
    """
    return bool(
        getattr(rec, "origin_source", rec.source) == "predicted"
        and getattr(rec, "is_label_halo", False)
    )


def bout_needs_review(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    *,
    mode: ExplorerWorkflowMode,
    reviewed_ids: Collection[int],
    deleted_ids: Collection[int],
) -> bool:
    """Return whether a bout belongs in the Needs Review queue for ``mode``.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.
        mode: The workflow mode.
        reviewed_ids: Bout ids already reviewed this session.
        deleted_ids: Bout ids deleted this session.

    Returns:
        False for a reviewed or deleted bout. Otherwise, in Review Predictions
        mode, True for a standalone predicted bout (not a Label Edge halo); in
        Sub-Types mode, True for a labeled outlier; in Audit Labels mode, True
        for a labeled bout that looks mislabeled, has a suggested trim or split,
        or has many outlier votes.
    """
    if rec.bout_id in deleted_ids or rec.bout_id in reviewed_ids:
        return False
    if mode == "predict":
        # Standalone predicted bouts stay cleanly separated from Label Edge (Halo) fragments
        return rec.source == "predicted" and not bool(getattr(rec, "is_label_halo", False))
    if mode == "subtypes":
        return rec.source == "labeled" and (
            int(diag.outlier_votes[b_idx]) >= SUBTYPE_OUTLIER_VOTES
            or float(diag.outlier_scores[b_idx]) >= SUBTYPE_OUTLIER_SCORE
        )
    # Audit Labels mode
    if rec.source != "labeled":
        return False
    return (
        float(diag.confusion_scores[b_idx]) >= AUDIT_CONFUSION_THRESHOLD
        or (
            diag.suggested_trim_bounds[b_idx] is not None
            and float(diag.transition_scores[b_idx]) >= AUDIT_TRANSITION_THRESHOLD
        )
        or (
            diag.suggested_split_frame[b_idx] is not None
            and float(diag.transition_scores[b_idx]) >= AUDIT_TRANSITION_THRESHOLD
        )
        or int(diag.outlier_votes[b_idx]) >= AUDIT_OUTLIER_VOTES
    )


def bout_is_flagged(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    *,
    mode: ExplorerWorkflowMode,
    reviewed_ids: Collection[int],
    deleted_ids: Collection[int],
) -> bool:
    """Return whether a bout wears the high-priority Flagged ring.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.
        mode: The workflow mode.
        reviewed_ids: Bout ids already reviewed this session.
        deleted_ids: Bout ids deleted this session.

    Returns:
        True when the bout needs review and its confusion score is at least
        :data:`FLAGGED_CONFUSION_THRESHOLD`; never in Sub-Types mode.
    """
    if mode == "subtypes":
        return False
    return bool(
        bout_needs_review(
            rec, b_idx, diag, mode=mode, reviewed_ids=reviewed_ids, deleted_ids=deleted_ids
        )
        and float(diag.confusion_scores[b_idx]) >= FLAGGED_CONFUSION_THRESHOLD
    )


def bout_priority_score(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    *,
    mode: ExplorerWorkflowMode,
    orig_boundary_flags: Mapping[int, tuple[bool, bool]],
) -> float:
    """Return a bout's queue priority for ``mode``; higher sorts first.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.
        mode: The workflow mode.
        orig_boundary_flags: Per bout id, whether it had a suggested trim and a
            suggested split when the report loaded; a bout missing here uses the
            current suggestions.

    Returns:
        In Review Predictions mode, a weighted doubt score, with Label Edge
        halos ranked below standalone predictions; in Sub-Types mode, the
        outlier score; in Audit Labels mode, the strongest of the confusion,
        boundary and outlier signals.
    """
    if mode == "predict":
        # Highest doubt / disagreement standalone predictions first; Label Edge halos rank cleanly below
        base_score = float(
            0.70 * diag.confusion_scores[b_idx]
            + 0.20 * diag.knn_disagreement[b_idx]
            + 0.10 * rec.postproc_fragility
        )
        if bool(getattr(rec, "is_label_halo", False)):
            return -0.50 + 0.40 * base_score
        return base_score
    if mode == "subtypes":
        return float(diag.outlier_scores[b_idx])
    has_trim, has_split = orig_boundary_flags.get(
        rec.bout_id,
        (
            diag.suggested_trim_bounds[b_idx] is not None,
            diag.suggested_split_frame[b_idx] is not None,
        ),
    )
    return float(
        max(
            diag.confusion_scores[b_idx],
            0.88 * diag.transition_scores[b_idx] if (has_trim or has_split) else 0.0,
            0.75 * diag.outlier_scores[b_idx]
            if int(diag.outlier_votes[b_idx]) >= AUDIT_OUTLIER_VOTES
            else 0.0,
        )
    )


def bout_class_key(rec: BoutRecord, *, is_unlabeled: bool, all_multiclass_view: bool) -> str:
    """Return a bout's Behavior Class filter key.

    Args:
        rec: The bout.
        is_unlabeled: Whether the bout was cleared to No Label this session.
        all_multiclass_view: Whether the view shows every multi-class behavior.

    Returns:
        ``"unlabeled"``, ``"class:<Name>"`` for a positive non-None bout in the
        all-behaviors multi-class view, otherwise ``"pos"`` or ``"neg"``.
    """
    if is_unlabeled:
        return "unlabeled"
    if all_multiclass_view and rec.is_positive and rec.class_name != MULTICLASS_NONE_BEHAVIOR:
        return f"class:{rec.class_name}"
    return "pos" if rec.is_positive else "neg"


def bout_state_key(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    *,
    mode: ExplorerWorkflowMode,
    reviewed_ids: Collection[int],
    deleted_ids: Collection[int],
) -> str:
    """Return a bout's review Status filter key; the keys do not overlap.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.
        mode: The workflow mode.
        reviewed_ids: Bout ids already reviewed this session.
        deleted_ids: Bout ids deleted this session.

    Returns:
        ``"reviewed"`` (in Review Predictions mode a manual label counts as
        reviewed); then, in Review Predictions mode, ``"label_edge"``,
        ``"flagged"`` or ``"predicted"``; otherwise ``"flagged"`` or
        ``"unreviewed"``.
    """
    is_rev = rec.bout_id in reviewed_ids or (mode == "predict" and rec.source == "labeled")
    if is_rev:
        return "reviewed"
    if mode == "predict":
        if bout_is_label_halo(rec):
            return "label_edge"
        if bout_is_flagged(
            rec, b_idx, diag, mode=mode, reviewed_ids=reviewed_ids, deleted_ids=deleted_ids
        ):
            return "flagged"
        return "predicted"
    if bout_is_flagged(
        rec, b_idx, diag, mode=mode, reviewed_ids=reviewed_ids, deleted_ids=deleted_ids
    ):
        return "flagged"
    return "unreviewed"


def recommended_action(rec: BoutRecord, b_idx: int, diag: ConfusionAndOutlierResult) -> str:
    """Return the action the bout export recommends for a bout.

    Uses the same thresholds as the review queue and issue badges: for a
    prediction, a Label Edge, a likely false positive, a stitched gap, a novel
    bout or a confirmation; for a label, the Audit Labels checks in the badge's
    order (likely mislabel, trim, split, borderline, outlier) or Keep.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.

    Returns:
        The recommended action.
    """
    trim = diag.suggested_trim_bounds[b_idx]
    split_f = diag.suggested_split_frame[b_idx]
    if rec.source == "predicted":
        if rec.is_label_halo:
            side_lbl = (
                "onset"
                if rec.halo_side == "before"
                else ("offset" if rec.halo_side == "after" else "bridge")
            )
            action = f"Label Edge ({side_lbl} halo, {rec.start_frame}-{rec.end_frame})"
        elif (
            diag.confusion_scores[b_idx] >= FLAGGED_CONFUSION_THRESHOLD
            and diag.knn_disagreement[b_idx] >= 0.50
        ):
            action = f"Mark False Pos -> Add Neg ({rec.start_frame}-{rec.end_frame})"
        elif rec.postproc_fragility >= 0.35:
            action = "Split Stitched Gap"
        elif diag.ood_scores[b_idx] >= 0.85:
            action = "Inspect OOD Novelty"
        else:
            action = f"Confirm -> Add Pos ({rec.start_frame}-{rec.end_frame})"
    else:
        # Same rules, in the same order, as the table's Audit Labels issue badge
        target = "Neg" if rec.is_positive else "Pos"
        if diag.confusion_scores[b_idx] >= FLAGGED_CONFUSION_THRESHOLD:
            action = f"Flip -> {target} (Inspect)"
        elif trim is not None and diag.transition_scores[b_idx] >= AUDIT_TRANSITION_THRESHOLD:
            action = f"Trim Ends -> {trim[0]}-{trim[1]}"
        elif split_f is not None and diag.transition_scores[b_idx] >= AUDIT_TRANSITION_THRESHOLD:
            action = f"Split @ {split_f}"
        elif diag.confusion_scores[b_idx] >= AUDIT_CONFUSION_THRESHOLD:
            action = f"Borderline -> Keep or Flip to {target} (Inspect)"
        elif int(diag.outlier_votes[b_idx]) >= AUDIT_OUTLIER_VOTES:
            action = f"Inspect Outlier ({int(diag.outlier_votes[b_idx])}/5 votes)"
        else:
            action = "Keep (Clean)"
    return action
