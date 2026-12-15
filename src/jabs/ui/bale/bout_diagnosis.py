"""The issue BALE's inspector and bout table show for one bout: badge, fix, diagnosis, severity."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from jabs.bale import frames_to_seconds
from jabs.bale.triage import (
    AUDIT_CONFUSION_THRESHOLD,
    AUDIT_OUTLIER_VOTES,
    AUDIT_TRANSITION_THRESHOLD,
    FLAGGED_CONFUSION_THRESHOLD,
    SUBTYPE_OUTLIER_SCORE,
    SUBTYPE_OUTLIER_VOTES,
)

from .display_labels import plain_feature_label

if TYPE_CHECKING:
    from jabs.bale.models import (
        BoutRecord,
        ClusterAndEmbeddingResult,
        ConfusionAndOutlierResult,
        ExplorerWorkflowMode,
    )

    from .theme import IssueSeverity

logger = logging.getLogger(__name__)


class BoutIssue(NamedTuple):
    """The issue shown for one bout.

    Attributes:
        badge: Short issue label for the table and inspector badge.
        suggested_fix: Short suggested action.
        diagnosis: Plain-language explanation, with the keyboard shortcuts to act on it.
        severity: Severity used to color the badge.
    """

    badge: str
    suggested_fix: str
    diagnosis: str
    severity: IssueSeverity


def describe_bout_issue(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    emb: ClusterAndEmbeddingResult,
    *,
    mode: ExplorerWorkflowMode,
    is_multiclass: bool,
    report_behavior: str,
    saved_note: str | None,
    is_unlabeled: bool,
    fps_for_video: Callable[[str], float],
) -> BoutIssue:
    """Return the issue to show for a bout.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics and embedding arrays.
        diag: The report's diagnostics.
        emb: The report's embedding and clustering.
        mode: The workflow mode.
        is_multiclass: Whether the report is for a multi-class project.
        report_behavior: The report's behavior, used when the bout has none.
        saved_note: The note saved for this bout this session, or None when there
            is none or the bout was only marked examined.
        is_unlabeled: Whether the bout was cleared to No Label this session.
        fps_for_video: Returns a video's frame rate. Called only for a Label Edge
            halo, since resolving the frame rate can read files.

    Returns:
        The bout's issue. A saved note takes precedence; otherwise the issue comes
        from the diagnostics for a predicted bout, from its Sub-Types group in
        Sub-Types mode, or from the Audit Labels checks for a labeled bout.
    """
    beh = rec.behavior if (rec.behavior and rec.behavior != "None") else report_behavior
    opp_name = "None" if is_multiclass else f"Not-{beh}"

    if saved_note is not None:
        saved_txt = saved_note
        if is_unlabeled:
            return BoutIssue(
                "○ No Label",
                saved_txt,
                f"{saved_txt}. Saved as examined for this project — press [V] to unmark or [Z]/[C] to label.",
                "neutral",
            )
        return BoutIssue(
            "✓ Saved",
            saved_txt,
            f"{saved_txt}. Annotation saved to disk and synced with the JABS timeline.",
            "ok",
        )

    conf = float(diag.confusion_scores[b_idx])
    knn_dis = float(diag.knn_disagreement[b_idx])
    trans = float(diag.transition_scores[b_idx])
    trim = diag.suggested_trim_bounds[b_idx]
    split_f = diag.suggested_split_frame[b_idx]
    votes = int(diag.outlier_votes[b_idx])
    cid = int(emb.cluster_labels[b_idx])
    top_feats = emb.top_z_diffs_per_bout[b_idx] if b_idx < len(emb.top_z_diffs_per_bout) else []
    feat_snippet = (
        ", ".join(f"{n} ({z:+.1f} SD)" for n, z in top_feats[:2]) if top_feats else "core features"
    )
    knn_classes = getattr(diag, "knn_majority_class", None) or []
    oof_classes = getattr(diag, "oof_top_class", None) or []
    knn_cls = knn_classes[b_idx] if b_idx < len(knn_classes) else ""
    oof_cls = oof_classes[b_idx] if b_idx < len(oof_classes) else ""
    knn_alt = knn_cls if (is_multiclass and knn_cls and knn_cls != rec.class_name) else ""
    oof_alt = oof_cls if (is_multiclass and oof_cls and oof_cls != rec.class_name) else ""

    if rec.source == "predicted":
        mean_p = float(diag.oof_mean_probs[b_idx])
        if bool(getattr(rec, "is_label_halo", False)):
            side = str(getattr(rec, "halo_side", "") or "")
            side_tag = (
                "Onset"
                if side == "before"
                else ("Offset" if side == "after" else ("Bridge" if side == "between" else "Halo"))
            )
            h_dist = getattr(rec, "halo_distance_frames", None)
            dist_txt = (
                "touching an existing label"
                if h_dist == 0
                else (
                    f"{int(h_dist)}f from an existing label"
                    if h_dist is not None
                    else "adjacent to an existing label"
                )
            )
            return BoutIssue(
                f"Label Edge ({side_tag})",
                "Extend [Z], Skip [X], or Seen [V]",
                f"Predicted boundary/halo fragment ({rec.duration_frames}f / "
                f"{frames_to_seconds(rec.duration_frames, fps_for_video(rec.video)):.2f}s, "
                f"{dist_txt}, mean P={mean_p:.2f}). Useful for refining bout beginnings & ends — "
                f"press [Z] to extend {rec.class_name}, [X] for No Label, [C] for {opp_name}, or [V] to mark Seen.",
                "tag",
            )
        if conf >= 0.65 and knn_dis >= 0.50:
            alt_knn = knn_alt or opp_name
            fix_txt = (
                f"Mark {opp_name} [C]"
                if alt_knn == opp_name
                else f"Assign {alt_knn} [Z] or {opp_name} [C]"
            )
            return BoutIssue(
                f"False Pos? ({round(conf * 100)}%)",
                fix_txt,
                f"Suspect prediction \u2014 predicted {rec.class_name} (mean P={mean_p:.2f}), "
                f"but {round(knn_dis * 7)}/7 nearest human-labeled bouts are {alt_knn}.",
                "error",
            )
        if rec.postproc_fragility >= 0.35:
            return BoutIssue(
                "Stitched Gap",
                "Play Clip & Confirm [Z] or Split",
                f"Post-processing stitched across raw frame dropouts ({int(rec.postproc_fragility * 100)}% gap frames). "
                "Play clip [Space] to verify whether this is one continuous bout.",
                "warn",
            )
        if float(diag.ood_scores[b_idx]) >= 0.85:
            return BoutIssue(
                "Novel / Unseen",
                "Confirm [Z], No Label [X], or Reject [C]",
                f"Unusual kinematics outside current training coverage ({feat_snippet}). "
                "Labeling this bout will expand classifier generalization.",
                "warn",
            )
        alt_pred = oof_alt or knn_alt
        uncertain_diag = (
            f"Predicted {rec.class_name} (mean P={mean_p:.2f}; nearest class: {alt_pred}). "
            f"Watch clip [Space] and press [Z] to confirm/assign, [X] for no label, or [C] to mark as {opp_name}."
            if (alt_pred and alt_pred != opp_name)
            else f"Predicted {rec.class_name} (mean P={mean_p:.2f}). "
            "Watch clip [Space] and press [Z] to confirm, [X] for no label, or [C] to mark as hard negative."
        )
        return BoutIssue(
            f"Uncertain ({round(conf * 100)}%)",
            f"Confirm {rec.class_name} [Z], Skip [X], or Not [C]",
            uncertain_diag,
            "info",
        )

    # Labeled bout in Groups mode
    if mode == "subtypes":
        c_feats = emb.cluster_top_features.get(cid, [])
        c_desc = (
            ", ".join(f"{plain_feature_label(n, 20)} ({z:+.1f} SD)" for n, z in c_feats[:2])
            if c_feats
            else feat_snippet
        )
        if (
            votes >= SUBTYPE_OUTLIER_VOTES
            or float(diag.outlier_scores[b_idx]) >= SUBTYPE_OUTLIER_SCORE
        ):
            return BoutIssue(
                f"Outlier ({votes}/5) • G{cid}",
                "Play Clip to Inspect",
                f"Kinematic outlier ({votes}/5 metrics) in Group {cid}. "
                f"Deviates most on {feat_snippet}.",
                "warn",
            )
        return BoutIssue(
            f"Group {cid}",
            f"Group profile: {c_desc[:42]}",
            f"Assigned to behavioral Group {cid} (of {emb.optimal_k}). "
            f"Defining kinematics: {c_desc}.",
            "ok",
        )

    # Labeled bout in Audit mode
    mc_alt = oof_alt or knn_alt
    if conf >= FLAGGED_CONFUSION_THRESHOLD:
        target_lbl = mc_alt if mc_alt else (opp_name if rec.is_positive else beh)
        target_key = "C" if target_lbl == opp_name else "Z"
        fix_hint = (
            f"Assign {target_lbl} [Z] or {opp_name} [C]"
            if (is_multiclass and rec.is_positive and target_lbl != opp_name)
            else f"Switch to {target_lbl} [{target_key}]"
        )
        return BoutIssue(
            f"Likely Mislabel ({round(conf * 100)}%)",
            fix_hint,
            f"Likely mislabeled ({round(conf * 100)}% disagreement) \u2014 out-of-fold classifier "
            f"and {round(knn_dis * 7)}/7 similar bouts indicate {target_lbl}. "
            f"{fix_hint}, clear [X], or keep {rec.class_name}.",
            "error",
        )
    if trim is not None and trans >= AUDIT_TRANSITION_THRESHOLD:
        keep_key = "Z" if rec.is_positive else "C"
        return BoutIssue(
            "Trim Boundary",
            f"Trim to {trim[0]}\u2013{trim[1]} [T]",
            f"Sloppy start/end boundary \u2014 frames outside {trim[0]}\u2013{trim[1]} match the opposite state. "
            f"Press [T] to trim cleanly to {trim[0]}\u2013{trim[1]}, or [{keep_key}] to keep as-is.",
            "warn",
        )
    if split_f is not None and trans >= AUDIT_TRANSITION_THRESHOLD:
        keep_key = "Z" if rec.is_positive else "C"
        return BoutIssue(
            "Chimeric Bout",
            f"Split @ frame {split_f}",
            f"Merged two-state bout \u2014 behavior shifts sharply near frame {split_f}. "
            f"Click Split to separate at frame {split_f}, or [{keep_key}] to keep as-is.",
            "warn",
        )
    if conf >= AUDIT_CONFUSION_THRESHOLD:
        target_lbl = mc_alt if mc_alt else (opp_name if rec.is_positive else beh)
        return BoutIssue(
            f"Borderline ({round(conf * 100)}%)",
            f"Keep {rec.class_name} or Switch ({target_lbl})",
            f"Borderline grey-zone bout ({round(conf * 100)}% classifier doubt; nearest class: {target_lbl}). "
            f"Play clip [Space] to keep {rec.class_name} or switch to {target_lbl}.",
            "warn",
        )
    if votes >= AUDIT_OUTLIER_VOTES:
        keep_key = "Z" if rec.is_positive else "C"
        return BoutIssue(
            f"Outlier ({votes}/5)",
            f"Keep [{keep_key}] after verifying clip",
            f"Unusual posture/kinematics ({votes}/5 outlier votes: {feat_snippet}), "
            f"though classifier agrees with the label. Play clip [Space] and press [{keep_key}] to keep.",
            "warn",
        )
    return BoutIssue(
        "Clean",
        "No change needed",
        f"Consistent {rec.class_name} bout ({round((1.0 - conf) * 100)}% out-of-fold agreement, Group {cid}).",
        "ok",
    )
