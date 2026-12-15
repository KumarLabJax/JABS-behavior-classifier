"""Which bouts BALE's triage queue shows, in what order, and its tab counts.

Pure functions of the report's bouts and the user's current filters; the dialog
reads the filters from its widgets and passes them in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Literal

from jabs.bale.triage import bout_needs_review
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

if TYPE_CHECKING:
    from jabs.bale.models import (
        BoutRecord,
        ConfusionAndOutlierResult,
        ExplorerWorkflowMode,
        SubtypeScope,
    )

logger = logging.getLogger(__name__)

# The queue tab: To Do, Label Edges, All or Done.
QueueFilterMode = Literal["needs_review", "label_edges", "all", "reviewed"]


def mode_eligible_indices(
    records: Sequence[BoutRecord],
    *,
    mode: ExplorerWorkflowMode,
    deleted_ids: Collection[int],
    single_behavior: str | None,
    is_multiclass: bool,
    subtype_scope: SubtypeScope,
) -> list[int]:
    """Return the indices of the bouts that belong to ``mode``'s triage queue.

    Args:
        records: The report's bouts.
        mode: The workflow mode.
        deleted_ids: Bout ids deleted this session; never eligible.
        single_behavior: The behavior selected in the behavior menu, or None
            for all classes.
        is_multiclass: Whether the project is multi-class.
        subtype_scope: The Sub-Types scope; ``"pos_only"`` keeps only positive
            bouts in Sub-Types mode, unless none are positive.

    Returns:
        In Review Predictions mode, bouts that were predictions (including
        ones promoted this session) of the selected behavior; otherwise
        manual labels, in a multi-class project only of the selected behavior
        or None. In index order.
    """
    out: list[int] = []
    for i, r in enumerate(records):
        if r.bout_id in deleted_ids:
            continue
        if mode == "predict":
            # Only predicted bouts (including predictions promoted in-session) belong here
            if getattr(r, "origin_source", r.source) != "predicted":
                continue
            if single_behavior is not None:
                orig_beh = getattr(r, "origin_behavior", "") or r.behavior
                if orig_beh != single_behavior:
                    continue
            out.append(i)
        else:
            if r.source != "labeled":
                continue
            if (
                single_behavior is not None
                and is_multiclass
                and r.behavior not in (single_behavior, MULTICLASS_NONE_BEHAVIOR)
            ):
                continue
            out.append(i)
    if mode == "subtypes" and subtype_scope == "pos_only" and out:
        pos_out = [i for i in out if records[i].is_positive]
        if pos_out:
            return pos_out
    return out


def matches_selection_filter(
    b_idx: int, cohort_set: AbstractSet[int], cohort_filters: AbstractSet[str] | None
) -> bool:
    """Return whether a bout passes the Selected / Unselected cohort filter.

    Args:
        b_idx: The bout's index.
        cohort_set: The indices of the selected cohort (e.g. a map lasso); an
            empty set means no cohort, so every bout passes.
        cohort_filters: The checked cohort rows, ``"selected"`` and/or
            ``"unselected"``; None means only ``"selected"``.

    Returns:
        Whether the bout's side of the cohort is checked.
    """
    if not cohort_set:
        return True
    active = cohort_filters if cohort_filters is not None else {"selected"}
    if not active:
        return False
    return ("selected" in active) if (b_idx in cohort_set) else ("unselected" in active)


def bout_matches_search_query(
    rec: BoutRecord,
    q: str,
    *,
    short_name: str,
    animal_text: str,
    cluster_label: int,
    comment_text: str,
    is_unlabeled: bool,
) -> bool:
    """Return whether a bout matches a lowercase search query.

    Matches the video name, its short display name, the animal, the identity,
    the cluster (``c3``), comment text, or the bout's class, where class
    queries avoid false hits such as ``"grooming"`` matching ``"Not-Grooming"``.

    Args:
        rec: The bout.
        q: The lowercase, stripped query; empty matches everything.
        short_name: The video's short display name.
        animal_text: The animal's display text, lowercase (``"animal 2"``).
        cluster_label: The bout's sub-type cluster number.
        comment_text: The lowercase search text of the bout's comments, or ``""``.
        is_unlabeled: Whether the bout was cleared to No Label this session.

    Returns:
        Whether the bout matches.
    """
    if not q:
        return True
    anim_num = animal_text.removeprefix("animal ").strip()
    if (
        q in rec.video.lower()
        or q in short_name.lower()
        or q in animal_text
        or q == anim_num
        or q == str(rec.identity)
        or q in f"c{int(cluster_label)}"
        or (comment_text and q in comment_text)
    ):
        return True

    if is_unlabeled:
        return q in ("no label", "unlabeled")
    cls_l = rec.class_name.lower()
    if cls_l.startswith("not-"):
        return (q.startswith("not") and q in cls_l) or "not-" in q or q in ("neg", "negative", "-")
    if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
        return q in "none" or q in ("neg", "negative", "-")
    return q in cls_l or q in ("pos", "positive", "+")


def bout_in_queue_tab(
    rec: BoutRecord,
    b_idx: int,
    diag: ConfusionAndOutlierResult,
    *,
    queue_filter: QueueFilterMode,
    mode: ExplorerWorkflowMode,
    reviewed_ids: Collection[int],
    deleted_ids: Collection[int],
    pinned_ids: Collection[int],
) -> bool:
    """Return whether a bout belongs in the active queue tab.

    Args:
        rec: The bout.
        b_idx: The bout's index into the diagnostics arrays.
        diag: The report's diagnostics.
        queue_filter: The active queue tab.
        mode: The workflow mode.
        reviewed_ids: Bout ids reviewed this session.
        deleted_ids: Bout ids deleted this session.
        pinned_ids: Bout ids pinned to To Do this session.

    Returns:
        For To Do, bouts that need review plus pinned, undeleted ones; for
        Done, reviewed bouts; for any other tab, True.
    """
    if queue_filter == "needs_review":
        return bout_needs_review(
            rec, b_idx, diag, mode=mode, reviewed_ids=reviewed_ids, deleted_ids=deleted_ids
        ) or (rec.bout_id in pinned_ids and rec.bout_id not in deleted_ids)
    if queue_filter == "reviewed":
        return rec.bout_id in reviewed_ids
    return True


def queue_indices(
    eligible: Sequence[int],
    *,
    lasso_indices: Sequence[int],
    cohort_filters: AbstractSet[str] | None,
    queue_filter: QueueFilterMode,
    query: str,
    in_queue_tab: Callable[[int], bool],
    matches_query: Callable[[int, str], bool],
    priority: Callable[[int], float],
) -> list[int]:
    """Return the bouts the triage queue shows, in display order.

    Args:
        eligible: Indices that pass the mode and the Class, Status and tag filters.
        lasso_indices: The map selection, in selection order; empty for none.
        cohort_filters: The checked Selected / Unselected cohort rows, or None.
        queue_filter: The active queue tab.
        query: The lowercase, stripped search text.
        in_queue_tab: Whether an index belongs in the active queue tab.
        matches_query: Whether an index matches a search query.
        priority: An index's queue priority; higher sorts first.

    Returns:
        With a map selection showing only the selected cohort, the selected
        bouts in selection order; with another cohort choice, the eligible
        bouts on the checked side; otherwise the To Do or Done tab's bouts, or
        every eligible bout. Then narrowed by the search, and, without a map
        selection, sorted by priority, highest first.
    """
    if not eligible:
        return []

    if lasso_indices:
        active_sel = cohort_filters if cohort_filters is not None else {"selected"}
        if active_sel == {"selected"}:
            eligible_set = set(eligible)
            pool = [i for i in lasso_indices if i in eligible_set]
        else:
            cohort_set = set(lasso_indices)
            pool = [i for i in eligible if matches_selection_filter(i, cohort_set, cohort_filters)]
    elif queue_filter in ("needs_review", "reviewed"):
        pool = [i for i in eligible if in_queue_tab(i)]
    else:
        pool = list(eligible)

    if query:
        pool = [i for i in pool if matches_query(i, query)]

    if not lasso_indices:
        pool.sort(key=priority, reverse=True)
    return pool


def queue_tab_counts(
    eligible: Sequence[int],
    records: Sequence[BoutRecord],
    *,
    needs_review: Callable[[int], bool],
    reviewed_ids: Collection[int],
) -> tuple[int, int, int]:
    """Return the To Do, Done and All tab counts.

    Args:
        eligible: Indices that pass the mode and the Class, Status and tag filters.
        records: The report's bouts.
        needs_review: Whether an index needs review.
        reviewed_ids: Bout ids reviewed this session.

    Returns:
        ``(to_do, done, all)``: bouts needing review, reviewed bouts, and
        every eligible bout.
    """
    n_needs = sum(1 for i in eligible if needs_review(i))
    n_done = sum(1 for i in eligible if records[i].bout_id in reviewed_ids)
    return n_needs, n_done, len(eligible)


def backdrop_enabled(
    *,
    mode: ExplorerWorkflowMode,
    show_backdrop: bool,
    has_cohort: bool,
    state_filters: Collection[str] | None,
    class_filters: Collection[str] | None,
) -> bool:
    """Return whether the Review Predictions map draws labeled bouts behind the predictions.

    Args:
        mode: The workflow mode.
        show_backdrop: Whether the labeled backdrop option is on.
        has_cohort: Whether a Box, Lasso or Quick-Select cohort is active.
        state_filters: The Status / Category selection, or None.
        class_filters: The Behavior Class selection, or None.

    Returns:
        True in Review Predictions mode with the option on, unless a cohort or a
        status filter is active, or the class filter shows only No Label bouts.
    """
    return not (
        mode != "predict"
        or not show_backdrop
        or has_cohort
        or state_filters is not None
        or (class_filters is not None and class_filters == {"unlabeled"})
    )


def is_backdrop_bout(
    rec: BoutRecord,
    *,
    deleted_ids: Collection[int],
    single_behavior: str | None,
    is_multiclass: bool,
) -> bool:
    """Return whether a bout can be drawn in the labeled backdrop.

    Args:
        rec: The bout.
        deleted_ids: Bout ids whose labels were removed.
        single_behavior: The behavior shown, or None for all behaviors.
        is_multiclass: Whether the project is multi-class.

    Returns:
        True for a bout that started as a label and is not deleted; with one
        multi-class behavior shown, only labels of that behavior or None.
    """
    if rec.bout_id in deleted_ids:
        return False
    if getattr(rec, "origin_source", rec.source) != "labeled":
        return False
    return not (
        single_behavior is not None
        and is_multiclass
        and rec.behavior not in (single_behavior, MULTICLASS_NONE_BEHAVIOR)
    )
