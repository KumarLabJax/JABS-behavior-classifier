"""Pure BALE triage filters, hashtag comment extractors, and diagnostic hints."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.bale.comment_tags import format_comment_summary, load_project_comment_annotations
from jabs.bale.models import BoutRecord

from .models import (
    ALL_BEHAVIORS_KEY,
    ContinuumCohort,
    ContinuumViewMode,
    FilterOption,
    FocusBand,
)

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)

_TAG_PREFIX = "tag:"


def extract_bout_comments(
    project: Project,
    records: Sequence[BoutRecord],
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """Collect overlapping timeline comments and ``#hashtag`` tags per bout record.

    Args:
        project: Active JABS ``Project`` instance.
        records: Ordered sequence of bout records from feature extraction.

    Returns:
        Tuple ``(tags_by_bout, summaries_by_bout)`` aligned 1-to-1 with ``records``.
    """
    if not records:
        return (), ()
    try:
        vm = getattr(project, "video_manager", None)
        if vm is None or not (hasattr(vm, "videos") or hasattr(vm, "video_files")):
            return tuple(() for _ in records), tuple("" for _ in records)
        comment_map = load_project_comment_annotations(project)
    except (OSError, ValueError, RuntimeError, AttributeError):
        logger.debug("Skipped comment extraction cleanly on stub/incomplete project")
        return tuple(() for _ in records), tuple("" for _ in records)

    if not comment_map:
        return tuple(() for _ in records), tuple("" for _ in records)

    tags_list: list[tuple[str, ...]] = []
    summaries: list[str] = []
    for rec in records:
        anns = comment_map.get(rec.video) or comment_map.get(Path(rec.video).name) or ()
        matched = [
            ann
            for ann in anns
            if ann.matches_bout(
                identity=rec.identity,
                start_frame=rec.start_frame,
                end_frame=rec.end_frame,
            )
        ]
        if not matched:
            tags_list.append(())
            summaries.append("")
            continue
        uniq_tags = tuple(dict.fromkeys(ht for ann in matched for ht in ann.hashtags if ht))
        compact, _multiline = format_comment_summary(
            matched,
            bout_identity=rec.identity,
            bout_start=rec.start_frame,
            bout_end=rec.end_frame,
        )
        summary = f"{compact[:93]}..." if len(compact) > 96 else compact
        tags_list.append(uniq_tags)
        summaries.append(summary)
    return tuple(tags_list), tuple(summaries)


_FilterPredicate = Callable[[ContinuumCohort, AbstractSet[int]], npt.NDArray[np.bool_]]
_LIKELY_MISLABEL_THRESHOLD = 0.65
_BORDERLINE_CONF_LOW = 0.55
_BORDERLINE_OOF_LOW = 0.35
_BORDERLINE_OOF_HIGH = 0.65
_OUTLIER_VOTES_MIN = 3
_OUTLIER_SCORE_THRESHOLD = 0.78
_OOD_THRESHOLD = 0.80


def _mask_likely_mislabel(
    cohort: ContinuumCohort, _flagged: AbstractSet[int]
) -> npt.NDArray[np.bool_]:
    """Select bouts whose out-of-fold disagreement exceeds the mislabel cutoff."""
    n_total = len(cohort.records)
    conf = cohort.confusion_scores
    if conf is None or len(conf) != n_total:
        return np.zeros(n_total, dtype=bool)
    return np.asarray(conf, dtype=np.float64) >= _LIKELY_MISLABEL_THRESHOLD


def _mask_borderline(cohort: ContinuumCohort, _flagged: AbstractSet[int]) -> npt.NDArray[np.bool_]:
    """Select BALE-aligned Borderline bouts (0.55 <= confusion < 0.65)."""
    n_total = len(cohort.records)
    conf = cohort.confusion_scores
    if conf is not None and len(conf) == n_total:
        conf_arr = np.asarray(conf, dtype=np.float64)
        return (conf_arr >= _BORDERLINE_CONF_LOW) & (conf_arr < _LIKELY_MISLABEL_THRESHOLD)
    oof = cohort.oof_mean_probs
    if oof is not None and len(oof) == n_total:
        oof_arr = np.asarray(oof, dtype=np.float64)
        return (oof_arr >= _BORDERLINE_OOF_LOW) & (oof_arr <= _BORDERLINE_OOF_HIGH)
    return np.zeros(n_total, dtype=bool)


def _mask_outliers(cohort: ContinuumCohort, _flagged: AbstractSet[int]) -> npt.NDArray[np.bool_]:
    """Select multi-detector kinematic outlier bouts."""
    n_total = len(cohort.records)
    mask = np.zeros(n_total, dtype=bool)
    if cohort.outlier_votes is not None and len(cohort.outlier_votes) == n_total:
        mask |= np.asarray(cohort.outlier_votes, dtype=np.int32) >= _OUTLIER_VOTES_MIN
    if cohort.outlier_scores is not None and len(cohort.outlier_scores) == n_total:
        mask |= np.asarray(cohort.outlier_scores, dtype=np.float64) >= _OUTLIER_SCORE_THRESHOLD
    return mask


def _mask_boundary(cohort: ContinuumCohort, _flagged: AbstractSet[int]) -> npt.NDArray[np.bool_]:
    """Select bouts with suggested BALE boundary trim/split edits or high fragility."""
    n_total = len(cohort.records)
    boundary = cohort.has_boundary_issue
    if boundary is None or len(boundary) != n_total:
        return np.zeros(n_total, dtype=bool)
    return np.asarray(boundary, dtype=bool)


def _mask_ood(cohort: ContinuumCohort, _flagged: AbstractSet[int]) -> npt.NDArray[np.bool_]:
    """Select bouts with novel/out-of-distribution kinematic feature profiles."""
    n_total = len(cohort.records)
    ood = cohort.ood_scores
    if ood is None or len(ood) != n_total:
        return np.zeros(n_total, dtype=bool)
    return np.asarray(ood, dtype=np.float64) >= _OOD_THRESHOLD


def _mask_label_edges(
    cohort: ContinuumCohort, _flagged: AbstractSet[int]
) -> npt.NDArray[np.bool_]:
    """Select bouts lying on annotation halo edges."""
    return np.asarray([bool(rec.is_label_halo) for rec in cohort.records], dtype=bool)


def _mask_has_comment(
    cohort: ContinuumCohort, _flagged: AbstractSet[int]
) -> npt.NDArray[np.bool_]:
    """Select bouts overlapping any project timeline comment or hashtag."""
    n_total = len(cohort.records)
    tags_by_bout = cohort.comment_tags_by_bout
    if len(tags_by_bout) != n_total:
        return np.zeros(n_total, dtype=bool)
    return np.asarray([bool(t) for t in tags_by_bout], dtype=bool)


def _mask_flagged(
    cohort: ContinuumCohort, flagged_bout_indices: AbstractSet[int]
) -> npt.NDArray[np.bool_]:
    """Select bouts flagged during the current Bout-Visualizer session."""
    return np.asarray(
        [idx in flagged_bout_indices for idx in range(len(cohort.records))], dtype=bool
    )


def _mask_unlabeled(cohort: ContinuumCohort, _flagged: AbstractSet[int]) -> npt.NDArray[np.bool_]:
    """Select bouts or bookmarked moments that do not yet have a manual human label."""
    return np.asarray([rec.source != "labeled" for rec in cohort.records], dtype=bool)


_FILTER_PREDICATES: MappingProxyType[str, _FilterPredicate] = MappingProxyType(
    {
        "likely_mislabel": _mask_likely_mislabel,
        "borderline": _mask_borderline,
        "outliers": _mask_outliers,
        "boundary": _mask_boundary,
        "ood": _mask_ood,
        "label_edges": _mask_label_edges,
        "has_comment": _mask_has_comment,
        "flagged": _mask_flagged,
        "unlabeled": _mask_unlabeled,
    }
)


def compute_behavior_scope_mask(
    cohort: ContinuumCohort,
    *,
    mode: ContinuumViewMode,
    review_behavior: str,
    class_a: str,
    class_b: str,
    focus_band: FocusBand,
    row_behaviors: Sequence[str],
) -> tuple[npt.NDArray[np.bool_], str]:
    """Compute a boolean mask restricting Filter counts to the active behavior scope.

    Args:
        cohort: Pre-built :class:`ContinuumCohort`.
        mode: Active BV display mode.
        review_behavior: Active behavior selector in Review mode (or ``ALL_BEHAVIORS_KEY``).
        class_a: Class A selector for Continuum mode.
        class_b: Class B selector for Continuum mode.
        focus_band: Active Continuum focus band.
        row_behaviors: Ordered Y-axis behavior list for Behavior Grid mode.

    Returns:
        Tuple ``(scope_mask, scope_label)`` where ``scope_mask`` has length
        ``len(cohort.records)`` and ``scope_label`` names the scoped behavior slice.
    """
    n_total = len(cohort.records)
    if n_total == 0:
        return np.zeros(0, dtype=bool), "Cohort"

    if mode == "review":
        if not review_behavior or review_behavior == ALL_BEHAVIORS_KEY:
            return np.ones(n_total, dtype=bool), "All Behaviors"
        mask = np.asarray(
            [rec.class_name == review_behavior for rec in cohort.records], dtype=bool
        )
        return mask, review_behavior

    if mode == "continuum":
        if focus_band == "all_classes_tour":
            return np.ones(n_total, dtype=bool), "All Classes"
        chosen = tuple(
            dict.fromkeys(b for b in (class_a, class_b) if b and b != ALL_BEHAVIORS_KEY)
        )
        if not chosen:
            return np.ones(n_total, dtype=bool), "All Behaviors"
        chosen_set = set(chosen)
        mask = np.asarray([rec.class_name in chosen_set for rec in cohort.records], dtype=bool)
        return mask, " / ".join(chosen)

    if mode in ("rows", "paired"):
        chosen = tuple(dict.fromkeys(b for b in row_behaviors if b and b != ALL_BEHAVIORS_KEY))
        if not chosen:
            return np.ones(n_total, dtype=bool), "All Behaviors"
        chosen_set = set(chosen)
        mask = np.asarray([rec.class_name in chosen_set for rec in cohort.records], dtype=bool)
        return mask, " / ".join(chosen)

    return np.ones(n_total, dtype=bool), "All Behaviors"


def compute_filter_mask(
    cohort: ContinuumCohort,
    filter_key: str,
    *,
    flagged_bout_indices: AbstractSet[int] = frozenset(),
    excluded_bout_ids: AbstractSet[int] = frozenset(),
    scope_mask: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.bool_]:
    """Compute a boolean bout mask matching BALE triage slices and ``#hashtags``.

    Args:
        cohort: Pre-built :class:`ContinuumCohort` carrying diagnostics and comments.
        filter_key: Active filter key (``"all"``, ``"likely_mislabel"``, ``"borderline"``,
            ``"outliers"``, ``"boundary"``, ``"ood"``, ``"label_edges"``, ``"has_comment"``,
            ``"flagged"``, or ``"tag:<name>"``).
        flagged_bout_indices: Optional observer-flagged row indices into ``cohort.records``.
        excluded_bout_ids: Optional bout IDs deleted from disk during the current session.
        scope_mask: Optional boolean mask restricting candidates to active behavior(s).

    Returns:
        Boolean array of shape ``(len(cohort.records),)``.
    """
    n_total = len(cohort.records)
    if n_total == 0:
        return np.zeros(0, dtype=bool)
    active = np.asarray(
        [rec.bout_id not in excluded_bout_ids for rec in cohort.records], dtype=bool
    )
    if scope_mask is not None and len(scope_mask) == n_total:
        active &= np.asarray(scope_mask, dtype=bool)
    if not filter_key or filter_key == "all":
        return active

    predicate = _FILTER_PREDICATES.get(filter_key)
    if predicate is not None:
        return active & predicate(cohort, flagged_bout_indices)

    if filter_key.startswith(_TAG_PREFIX):
        tag_name = filter_key[len(_TAG_PREFIX) :]
        tags_by_bout = cohort.comment_tags_by_bout
        if len(tags_by_bout) != n_total or not tag_name:
            return np.zeros(n_total, dtype=bool)
        return active & np.asarray([tag_name in t for t in tags_by_bout], dtype=bool)

    return active


def build_filter_options(
    cohort: ContinuumCohort,
    *,
    flagged_bout_indices: AbstractSet[int] = frozenset(),
    excluded_bout_ids: AbstractSet[int] = frozenset(),
    scope_mask: npt.NDArray[np.bool_] | None = None,
    scope_label: str = "",
    active_filter_key: str = "all",
) -> list[FilterOption]:
    """Build ordered filter dropdown options scoped to the active behavior selection.

    Args:
        cohort: Pre-built :class:`ContinuumCohort`.
        flagged_bout_indices: Observer-flagged bout row indices.
        excluded_bout_ids: Deleted bout IDs excluded from active counts.
        scope_mask: Optional boolean mask restricting counts to active behavior(s).
        scope_label: Optional short label naming the active behavior scope.
        active_filter_key: Currently active filter key to preserve even at ``(0)`` matches.

    Returns:
        List of :class:`FilterOption` entries ready for the UI Filter combo box.
    """
    base_mask = compute_filter_mask(
        cohort,
        "all",
        excluded_bout_ids=excluded_bout_ids,
        scope_mask=scope_mask,
    )
    n_total = int(np.sum(base_mask))
    all_label = (
        f"All {scope_label} ({n_total})"
        if scope_label and scope_label not in ("All Behaviors", "All Classes", "Cohort")
        else f"All Bouts ({n_total})"
    )
    options: list[FilterOption] = [FilterOption("all", all_label, n_total, False, "all")]

    defs: tuple[tuple[str, str, bool, bool, str], ...] = (
        ("likely_mislabel", "Likely Mislabels", True, True, "checks"),
        ("borderline", "Borderline Grey-Zone", True, True, "checks"),
        ("outliers", "Kinematic Outliers (3+/5)", False, True, "checks"),
        ("boundary", "Boundary / Split", False, True, "checks"),
        ("ood", "Unseen Kinematics", True, True, "checks"),
        ("label_edges", "Label Edges (Halo)", False, False, "checks"),
        ("has_comment", "Has Comment / #Tag", False, True, "comments"),
        ("flagged", "Flagged in BV", False, False, "comments"),
        ("unlabeled", "Unlabeled Only", False, False, "comments"),
    )
    for key, label, req_sup, keep_if_zero, group in defs:
        cnt = int(
            np.sum(
                compute_filter_mask(
                    cohort,
                    key,
                    flagged_bout_indices=flagged_bout_indices,
                    excluded_bout_ids=excluded_bout_ids,
                    scope_mask=scope_mask,
                )
            )
        )
        if not keep_if_zero and cnt == 0 and key != active_filter_key:
            continue
        options.append(FilterOption(key, f"{label} ({cnt})", cnt, req_sup, group))

    if len(cohort.comment_tags_by_bout) == len(cohort.records) or active_filter_key.startswith(
        _TAG_PREFIX
    ):
        tag_counts: dict[str, int] = {}
        n_tag_rows = len(cohort.comment_tags_by_bout)
        for idx in np.flatnonzero(base_mask):
            idx_int = int(idx)
            if idx_int < n_tag_rows:
                for tag in cohort.comment_tags_by_bout[idx_int]:
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
        if active_filter_key.startswith(_TAG_PREFIX):
            active_tag = active_filter_key[len(_TAG_PREFIX) :]
            if active_tag and active_tag not in tag_counts:
                tag_counts[active_tag] = 0
        for tag, cnt in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            options.append(
                FilterOption(f"{_TAG_PREFIX}{tag}", f"#{tag} ({cnt})", cnt, False, "comments")
            )
    return options


def format_bout_diagnostic_hint(cohort: ContinuumCohort | None, bout_index: int) -> str:
    """Format concise BALE triage and ``#hashtag`` hints for the selected bout strip.

    Args:
        cohort: Active :class:`ContinuumCohort`, or ``None``.
        bout_index: Row index into ``cohort.records``.

    Returns:
        Short plain-English hint string, or empty string when clean/untagged.
    """
    if cohort is None or not (0 <= bout_index < len(cohort.records)):
        return ""
    n_total = len(cohort.records)
    hints: list[str] = []
    if cohort.confusion_scores is not None and len(cohort.confusion_scores) == n_total:
        conf = float(cohort.confusion_scores[bout_index])
        if conf >= 0.65:
            alt = (
                cohort.oof_top_class[bout_index] if bout_index < len(cohort.oof_top_class) else ""
            )
            alt_txt = f" (suggests {alt})" if alt else ""
            hints.append(f"Likely Mislabel {round(conf * 100)}%{alt_txt}")
        elif conf >= _BORDERLINE_CONF_LOW:
            hints.append(f"Borderline {round(conf * 100)}%")
    if (
        cohort.has_boundary_issue is not None
        and len(cohort.has_boundary_issue) == n_total
        and bool(cohort.has_boundary_issue[bout_index])
    ):
        hints.append("Boundary/Split")
    votes = (
        int(cohort.outlier_votes[bout_index])
        if cohort.outlier_votes is not None and len(cohort.outlier_votes) == n_total
        else 0
    )
    out_sc = (
        float(cohort.outlier_scores[bout_index])
        if cohort.outlier_scores is not None and len(cohort.outlier_scores) == n_total
        else 0.0
    )
    if votes >= 3 or out_sc >= 0.78:
        hints.append(f"Outlier {votes}/5" if votes > 0 else "Outlier")
    if bout_index < len(cohort.comment_summaries_by_bout):
        comment_txt = cohort.comment_summaries_by_bout[bout_index]
        if comment_txt:
            hints.append(comment_txt)
    return "  |  ".join(hints)
