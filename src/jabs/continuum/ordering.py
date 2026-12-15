"""Similarity ordering, Single-Behavior Review paging, and mode dispatch for BV."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import numpy.typing as npt
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering
from scipy.spatial.distance import pdist

from jabs.bale.clustering_and_embedding import nearest_bouts
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

from .grid_ordering import pick_spaced_indices, select_behavior_rows
from .models import (
    ALL_BEHAVIORS_KEY,
    ContinuumCohort,
    ContinuumSample,
    ContinuumSelectionResult,
    ContinuumViewMode,
    EmbeddingOrderMethod,
    FocusBand,
    PairedOrderMode,
    ReviewPageMeta,
)
from .scoring import compute_order_scores

logger = logging.getLogger(__name__)
_DEFAULT_FPS_PLACEHOLDER = 30.0
_MAX_OLO_SUBSET = 32
_OVERLAP_LOW_PCT = 25.0
_OVERLAP_HIGH_PCT = 75.0


def _extract_leaves(linkage_mat: npt.NDArray[np.float64], n_leaves: int) -> list[int]:
    """Traverse a SciPy linkage matrix in left-to-right leaf order."""
    children: dict[int, tuple[int, int]] = {}
    for row_idx, row in enumerate(linkage_mat):
        children[n_leaves + row_idx] = (int(row[0]), int(row[1]))

    root = n_leaves + len(linkage_mat) - 1
    stack = [root]
    order: list[int] = []
    while stack:
        node = stack.pop()
        if node < n_leaves:
            order.append(node)
        else:
            left, right = children[node]
            stack.append(right)
            stack.append(left)
    return order


def _smooth_subset_order(
    X_sub: npt.NDArray[np.float64],
    raw_scores: npt.NDArray[np.float64],
    *,
    preserve_poles: bool = True,
) -> list[int]:
    """Order a small subset (<= 32) smoothly via optimal leaf ordering."""
    n = len(X_sub)
    if preserve_poles:
        if n <= 3:
            return list(range(n))
        if n > _MAX_OLO_SUBSET or X_sub.shape[1] == 0:
            inner = sorted(range(1, n - 1), key=lambda i: float(raw_scores[i]))
            return [0, *inner, n - 1]
        inner = sorted(range(1, n - 1), key=lambda i: float(raw_scores[i]))
        if len(inner) >= 3:
            inner_arr = X_sub[inner]
            dists = pdist(inner_arr, metric="euclidean")
            if np.any(dists > 0.0):
                z = linkage(dists, method="average")
                olo = optimal_leaf_ordering(z, dists)
                leaves = [int(i) for i in _extract_leaves(olo, len(inner))]
                inner_ordered = [inner[i] for i in leaves]
                if raw_scores[inner_ordered[0]] > raw_scores[inner_ordered[-1]]:
                    inner_ordered.reverse()
                return [0, *inner_ordered, n - 1]
        return [0, *inner, n - 1]

    if n <= 2 or n > _MAX_OLO_SUBSET or X_sub.shape[1] == 0:
        return list(np.argsort(raw_scores, kind="mergesort"))

    dists = pdist(X_sub, metric="euclidean")
    if not np.any(dists > 0.0):
        return list(np.argsort(raw_scores, kind="mergesort"))
    z = linkage(dists, method="average")
    olo = optimal_leaf_ordering(z, dists)
    leaves = [int(i) for i in _extract_leaves(olo, n)]
    if raw_scores[leaves[0]] > raw_scores[leaves[-1]]:
        leaves.reverse()
    return leaves


def _make_sample(
    cohort: ContinuumCohort,
    idx: int,
    *,
    score: float,
    rank: int,
    role_tag: str,
    grid_row: int,
    grid_col: int,
) -> ContinuumSample:
    """Build one ``ContinuumSample`` entry from ``cohort.records[idx]``."""
    rec = cohort.records[idx]
    return ContinuumSample(
        bout_index=idx,
        record=rec,
        continuum_score=float(score),
        rank=int(rank),
        role_tag=role_tag,
        anchor_frame=rec.start_frame,
        fps=_DEFAULT_FPS_PLACEHOLDER,
        context_start_frame=rec.start_frame,
        context_end_frame=rec.end_frame,
        grid_row=int(grid_row),
        grid_col=int(grid_col),
    )


def select_review_page(
    cohort: ContinuumCohort,
    *,
    behavior: str,
    order_method: EmbeddingOrderMethod = "typical_to_outlier",
    descending: bool = False,
    page_index: int = 0,
    n_rows: int = 4,
    n_cols: int = 5,
    excluded_bout_ids: AbstractSet[int] = frozenset(),
    filter_mask: npt.NDArray[np.bool_] | None = None,
) -> ContinuumSelectionResult:
    """Select one paged slice of bouts ordered by metric for Review Mode.

    Args:
        cohort: Pre-built :class:`ContinuumCohort` with features and BALE embeddings.
        behavior: Target behavior class name, or ``ALL_BEHAVIORS_KEY`` across classes.
        order_method: Shared BALE ordering / embedding method applied within the pool.
        descending: If ``True``, sort descending.
        page_index: Zero-based requested page index (clamped safely to valid pages).
        n_rows: Number of grid rows per page.
        n_cols: Number of grid columns per page.
        excluded_bout_ids: Optional cleared bout IDs omitted from display.
        filter_mask: Optional boolean mask restricting candidate bouts.

    Returns:
        :class:`ContinuumSelectionResult` carrying paginated samples and ``review_meta``.
    """
    eff_rows = max(1, int(n_rows))
    eff_cols = max(1, int(n_cols))
    page_size = eff_rows * eff_cols
    eff_excluded = set(excluded_bout_ids)
    if filter_mask is not None and len(filter_mask) == len(cohort.records):
        for i, rec in enumerate(cohort.records):
            if not bool(filter_mask[i]):
                eff_excluded.add(rec.bout_id)
    is_all_beh = behavior == ALL_BEHAVIORS_KEY
    disp_beh = "All Behaviors" if is_all_beh else behavior
    target_indices = [
        i
        for i, rec in enumerate(cohort.records)
        if (is_all_beh or rec.class_name == behavior) and rec.bout_id not in eff_excluded
    ]
    total_bouts = len(target_indices)
    if total_bouts == 0:
        empty_meta = ReviewPageMeta(
            behavior=disp_beh,
            page_index=0,
            page_count=1,
            page_size=page_size,
            total_bouts=0,
            start_rank=0,
            end_rank=0,
            descending=descending,
        )
        return ContinuumSelectionResult(
            samples=[],
            class_a=disp_beh,
            class_b=disp_beh,
            mode="review",
            focus_band="full_spectrum",
            cohort_size_a=0,
            cohort_size_b=0,
            anchor_bout_index=None,
            n_cols=eff_cols,
            order_method=order_method,
            review_meta=empty_meta,
        )

    eff_method: EmbeddingOrderMethod = (
        "typical_to_outlier" if order_method == "contrast_axis" else order_method
    )
    scores = compute_order_scores(
        cohort,
        order_method=eff_method,
        target_indices=target_indices,
    )
    ordered = sorted(
        target_indices,
        key=lambda i: (
            -float(scores[i]) if descending else float(scores[i]),
            cohort.records[i].bout_id,
        ),
    )

    page_count = max(1, math.ceil(total_bouts / float(page_size)))
    eff_page = min(max(0, int(page_index)), page_count - 1)
    start_pos = eff_page * page_size
    page_indices = ordered[start_pos : start_pos + page_size]

    samples = [
        _make_sample(
            cohort,
            idx,
            score=float(scores[idx]),
            rank=start_pos + offset + 1,
            role_tag="review",
            grid_row=offset // eff_cols,
            grid_col=offset % eff_cols,
        )
        for offset, idx in enumerate(page_indices)
    ]
    meta = ReviewPageMeta(
        behavior=disp_beh,
        page_index=eff_page,
        page_count=page_count,
        page_size=page_size,
        total_bouts=total_bouts,
        start_rank=start_pos + 1,
        end_rank=start_pos + len(page_indices),
        descending=descending,
    )
    return ContinuumSelectionResult(
        samples=samples,
        class_a=disp_beh,
        class_b=disp_beh,
        mode="review",
        focus_band="full_spectrum",
        cohort_size_a=total_bouts,
        cohort_size_b=total_bouts,
        anchor_bout_index=None,
        n_cols=eff_cols,
        order_method=eff_method,
        review_meta=meta,
    )


def _select_border_zone(
    idx_a: npt.NDArray[np.intp],
    idx_b: npt.NDArray[np.intp],
    scores: npt.NDArray[np.float64],
    X_std: npt.NDArray[np.float64],
    max_tiles: int,
    resample_seed: int,
) -> list[tuple[int, str]]:
    """Select pole exemplars and overlap-band bouts ordered along the separation axis."""
    sorted_a = [int(i) for i in idx_a[np.argsort(scores[idx_a], kind="mergesort")]]
    sorted_b = [int(i) for i in idx_b[np.argsort(scores[idx_b], kind="mergesort")]]
    if not sorted_a and not sorted_b:
        return []
    if not sorted_a:
        chosen = pick_spaced_indices(sorted_b, max_tiles, resample_seed)
        return [(idx, "class_b") for idx in chosen]
    if not sorted_b:
        chosen = pick_spaced_indices(sorted_a, max_tiles, resample_seed)
        return [(idx, "class_a") for idx in chosen]

    if len(sorted_a) + len(sorted_b) <= max_tiles:
        combined = sorted(dict.fromkeys(sorted_a + sorted_b), key=lambda i: float(scores[i]))
        return [(idx, "continuum") for idx in combined]

    pole_a = sorted_a[0]
    pole_b = sorted_b[-1]
    remaining_budget = max(0, max_tiles - 2)
    pool = list(dict.fromkeys(i for i in (sorted_a + sorted_b) if i not in {pole_a, pole_b}))

    low_a = float(np.percentile(scores[idx_a], _OVERLAP_HIGH_PCT))
    high_a = float(np.max(scores[idx_a]))
    low_b = float(np.min(scores[idx_b]))
    high_b = float(np.percentile(scores[idx_b], _OVERLAP_LOW_PCT))
    band_low = min(low_a, low_b)
    band_high = max(high_a, high_b)

    overlap_pool = sorted(
        [i for i in pool if band_low <= float(scores[i]) <= band_high],
        key=lambda i: float(scores[i]),
    )
    if len(overlap_pool) >= remaining_budget:
        middle = pick_spaced_indices(overlap_pool, remaining_budget, resample_seed)
    else:
        half_mid = max(1, remaining_budget // 2)
        tail_a = [i for i in sorted_a if i != pole_a][-half_mid:]
        head_b = [i for i in sorted_b if i != pole_b][: remaining_budget - len(tail_a)]
        middle = sorted(tail_a + head_b, key=lambda i: float(scores[i]))
        if len(middle) < remaining_budget:
            extras = [i for i in pool if i not in set(middle)]
            midpoint = 0.5 * (float(np.mean(scores[idx_a])) + float(np.mean(scores[idx_b])))
            extras.sort(key=lambda i: abs(float(scores[i]) - midpoint))
            middle.extend(extras[: remaining_budget - len(middle)])
            middle.sort(key=lambda i: float(scores[i]))

    selected = [pole_a, *middle, pole_b]
    sub_scores = scores[selected]
    smooth_perm = _smooth_subset_order(X_std[selected], sub_scores, preserve_poles=True)
    ordered = [selected[p] for p in smooth_perm]

    tagged: list[tuple[int, str]] = []
    for pos, idx in enumerate(ordered):
        if pos == 0:
            tagged.append((idx, "pole_a"))
        elif pos == len(ordered) - 1:
            tagged.append((idx, "pole_b"))
        else:
            tagged.append((idx, "border"))
    return tagged


def _select_all_classes_tour(
    cohort: ContinuumCohort,
    scores: npt.NDArray[np.float64],
    max_tiles: int,
    resample_seed: int,
    excluded_bout_ids: AbstractSet[int],
) -> list[tuple[int, str]]:
    """Select balanced representative and border bouts across up to 5 active classes."""
    classes = [
        cls_name for cls_name in cohort.available_classes if cls_name != MULTICLASS_NONE_BEHAVIOR
    ]
    if len(classes) < 2:
        classes = list(cohort.available_classes)
    if not classes:
        return []

    per_class = max(1, max_tiles // len(classes))
    selected: list[int] = []
    for cls_name in classes:
        idxs = [
            i
            for i, rec in enumerate(cohort.records)
            if rec.class_name == cls_name and rec.bout_id not in excluded_bout_ids
        ]
        if not idxs:
            continue
        cls_scores = compute_order_scores(
            cohort,
            order_method="typical_to_outlier",
            target_indices=idxs,
        )
        by_centrality = sorted(
            idxs, key=lambda i: (float(cls_scores[i]), cohort.records[i].bout_id)
        )
        picked = pick_spaced_indices(by_centrality, per_class, resample_seed)
        selected.extend(picked)

    selected = selected[:max_tiles]
    if len(selected) >= 3 and cohort.X_std.shape[1] > 0:
        sub_scores = scores[selected]
        perm = _smooth_subset_order(cohort.X_std[selected], sub_scores, preserve_poles=False)
        selected = [selected[p] for p in perm]
    return [(idx, "tour") for idx in selected]


def _select_neighbors_result(
    cohort: ContinuumCohort,
    *,
    class_a: str,
    class_b: str,
    focus_band: FocusBand,
    cohort_size_a: int,
    cohort_size_b: int,
    idx_a: npt.NDArray[np.intp],
    anchor_bout_index: int | None,
    max_tiles: int,
    n_cols: int,
    excluded_bout_ids: AbstractSet[int],
) -> ContinuumSelectionResult:
    """Build nearest-neighbor ContinuumSelectionResult delegating to ``jabs.bale``."""
    eligible_pool = [
        i for i, rec in enumerate(cohort.records) if rec.bout_id not in excluded_bout_ids
    ]
    if not eligible_pool:
        return ContinuumSelectionResult(
            samples=[],
            class_a=class_a,
            class_b=class_b,
            mode="neighbors",
            focus_band=focus_band,
            cohort_size_a=cohort_size_a,
            cohort_size_b=cohort_size_b,
            anchor_bout_index=anchor_bout_index,
            n_cols=n_cols,
        )

    eligible_set = set(eligible_pool)
    if anchor_bout_index is not None and anchor_bout_index in eligible_set:
        eff_anchor = anchor_bout_index
    else:
        first_a = next((int(i) for i in idx_a if int(i) in eligible_set), None)
        eff_anchor = first_a if first_a is not None else eligible_pool[0]

    bout_ids = [rec.bout_id for rec in cohort.records]
    matches = nearest_bouts(
        eff_anchor,
        eligible_pool,
        X_repr=cohort.X_std,
        rf_prox=cohort.rf_proximity,
        limit=max_tiles,
        bout_ids=bout_ids,
        include_anchor=True,
    )
    samples = [
        _make_sample(
            cohort,
            m.bout_idx,
            score=float(m.distance),
            rank=pos + 1,
            role_tag="anchor" if m.bout_idx == eff_anchor else "neighbor",
            grid_row=pos // max(1, n_cols),
            grid_col=pos % max(1, n_cols),
        )
        for pos, m in enumerate(matches)
    ]
    return ContinuumSelectionResult(
        samples=samples,
        class_a=class_a,
        class_b=class_b,
        mode="neighbors",
        focus_band=focus_band,
        cohort_size_a=cohort_size_a,
        cohort_size_b=cohort_size_b,
        anchor_bout_index=eff_anchor,
        n_cols=n_cols,
    )


def _select_rows_result(
    cohort: ContinuumCohort,
    *,
    class_a: str,
    class_b: str,
    mode: ContinuumViewMode,
    focus_band: FocusBand,
    paired_order: PairedOrderMode,
    order_method: EmbeddingOrderMethod,
    row_behaviors: tuple[str, ...],
    cohort_size_a: int,
    cohort_size_b: int,
    anchor_bout_index: int | None,
    n_cols: int,
    resample_seed: int,
    excluded_bout_ids: AbstractSet[int],
    scores: npt.NDArray[np.float64],
) -> ContinuumSelectionResult:
    """Build Behavior Grid (``rows`` / ``paired``) selection result."""
    placements = select_behavior_rows(
        cohort,
        row_behaviors,
        n_cols,
        paired_order,
        resample_seed,
        excluded_bout_ids,
        order_method=order_method,
        scores=scores,
    )
    samples = [
        _make_sample(
            cohort,
            p.bout_index,
            score=p.continuum_score,
            rank=pos + 1,
            role_tag=p.role_tag,
            grid_row=p.grid_row,
            grid_col=p.grid_col,
        )
        for pos, p in enumerate(placements)
    ]
    return ContinuumSelectionResult(
        samples=samples,
        class_a=row_behaviors[0] if row_behaviors else class_a,
        class_b=(
            row_behaviors[1]
            if len(row_behaviors) > 1
            else (row_behaviors[0] if row_behaviors else class_b)
        ),
        mode=mode,
        focus_band=focus_band,
        cohort_size_a=cohort_size_a,
        cohort_size_b=cohort_size_b,
        anchor_bout_index=anchor_bout_index,
        row_behaviors=row_behaviors,
        n_cols=n_cols,
        order_method=order_method,
    )


def _select_continuum_result(
    cohort: ContinuumCohort,
    *,
    class_a: str,
    class_b: str,
    mode: ContinuumViewMode,
    focus_band: FocusBand,
    order_method: EmbeddingOrderMethod,
    row_behaviors: tuple[str, ...],
    cohort_size_a: int,
    cohort_size_b: int,
    idx_a: npt.NDArray[np.intp],
    idx_b: npt.NDArray[np.intp],
    anchor_bout_index: int | None,
    max_tiles: int,
    n_cols: int,
    resample_seed: int,
    excluded_bout_ids: AbstractSet[int],
    scores: npt.NDArray[np.float64],
) -> ContinuumSelectionResult:
    """Build Continuum Mode (Border Zone / Full Spectrum / Tour) selection result."""
    if focus_band == "all_classes_tour":
        chosen_pairs = _select_all_classes_tour(
            cohort, scores, max_tiles, resample_seed, excluded_bout_ids
        )
    elif focus_band == "full_spectrum":
        both = sorted(
            dict.fromkeys(int(i) for i in np.concatenate([idx_a, idx_b])),
            key=lambda i: float(scores[i]),
        )
        picked = pick_spaced_indices(both, max_tiles, resample_seed)
        chosen_pairs = [(idx, "spectrum") for idx in picked]
    else:
        chosen_pairs = _select_border_zone(
            idx_a, idx_b, scores, cohort.X_std, max_tiles, resample_seed
        )

    samples = [
        _make_sample(
            cohort,
            idx,
            score=float(scores[idx]),
            rank=pos + 1,
            role_tag=role_tag,
            grid_row=pos // n_cols,
            grid_col=pos % n_cols,
        )
        for pos, (idx, role_tag) in enumerate(chosen_pairs)
    ]
    logger.debug(
        "Selected %d continuum samples (order=%s, band=%s)",
        len(samples),
        order_method,
        focus_band,
    )
    return ContinuumSelectionResult(
        samples=samples,
        class_a=class_a,
        class_b=class_b,
        mode=mode,
        focus_band=focus_band,
        cohort_size_a=cohort_size_a,
        cohort_size_b=cohort_size_b,
        anchor_bout_index=anchor_bout_index,
        row_behaviors=row_behaviors,
        n_cols=n_cols,
        order_method=order_method,
    )


def select_continuum_samples(
    cohort: ContinuumCohort,
    *,
    class_a: str,
    class_b: str,
    mode: ContinuumViewMode = "continuum",
    focus_band: FocusBand = "border_zone",
    paired_order: PairedOrderMode = "shared_axis",
    order_method: EmbeddingOrderMethod = "contrast_axis",
    row_behaviors: Sequence[str] | None = None,
    n_rows: int = 2,
    n_cols: int = 5,
    anchor_bout_index: int | None = None,
    max_tiles: int = 10,
    resample_seed: int = 0,
    review_behavior: str = "",
    review_page: int = 0,
    review_descending: bool = False,
    excluded_bout_ids: AbstractSet[int] = frozenset(),
    filter_mask: npt.NDArray[np.bool_] | None = None,
) -> ContinuumSelectionResult:
    """Select and order bouts across Review, Continuum, Behavior Grid, or Neighbors modes.

    Args:
        cohort: Pre-built ``ContinuumCohort`` containing bout records, scaled features,
            and shared BALE embeddings.
        class_a: Primary left-pole / Row-1 class name.
        class_b: Primary right-pole / Row-2 class name.
        mode: Comparison layout mode (``"review"``, ``"continuum"``, ``"rows"``,
            ``"paired"``, or ``"neighbors"``).
        focus_band: Sampling emphasis for continuum mode (``"border_zone"``,
            ``"full_spectrum"``, or ``"all_classes_tour"``).
        paired_order: Row pairing strategy when 2 rows are shown in Behavior Grid mode.
        order_method: Shared BALE embedding or distance metric used to order bouts.
        row_behaviors: Ordered Y-axis class names when ``mode`` is ``"rows"`` or
            ``"paired"`` (defaults to ``(class_a, class_b)``).
        n_rows: Number of rows per page (used in ``"review"`` mode).
        n_cols: Number of clips per row along the X axis.
        anchor_bout_index: Query bout row index into ``cohort.records`` used by
            ``"neighbors"`` mode.
        max_tiles: Maximum number of tiles to return in continuum and neighbors modes.
        resample_seed: Deterministic integer offset for drawing alternate samples.
        review_behavior: Target class for ``"review"`` mode (defaults to ``class_a``).
        review_page: Zero-based page index for ``"review"`` mode.
        review_descending: When True in ``"review"`` mode, reverse order (outliers first).
        excluded_bout_ids: Optional bout IDs deleted from disk and excluded from display.
        filter_mask: Optional boolean mask restricting active candidate bouts.

    Returns:
        ``ContinuumSelectionResult`` containing ranked ``ContinuumSample`` entries with
        explicit ``grid_row`` / ``grid_col`` coordinates and cohort summary counts.
    """
    eff_rows_count = max(1, int(n_rows))
    eff_cols = max(1, int(n_cols))
    eff_rows = tuple(row_behaviors) if row_behaviors is not None else (class_a, class_b)
    if not cohort.records or max_tiles <= 0:
        return ContinuumSelectionResult(
            samples=[],
            class_a=class_a,
            class_b=class_b,
            mode=mode,
            focus_band=focus_band,
            cohort_size_a=0,
            cohort_size_b=0,
            anchor_bout_index=anchor_bout_index,
            row_behaviors=eff_rows,
            n_cols=eff_cols,
            order_method=order_method,
        )

    eff_excluded = frozenset(excluded_bout_ids)
    if filter_mask is not None and len(filter_mask) == len(cohort.records):
        eff_excluded = eff_excluded | {
            rec.bout_id for i, rec in enumerate(cohort.records) if not bool(filter_mask[i])
        }

    if mode == "review":
        target_beh = (
            review_behavior
            or class_a
            or (cohort.available_classes[0] if cohort.available_classes else "")
        )
        return select_review_page(
            cohort,
            behavior=target_beh,
            order_method=order_method,
            descending=review_descending,
            page_index=review_page,
            n_rows=eff_rows_count,
            n_cols=eff_cols,
            excluded_bout_ids=eff_excluded,
        )

    active_mask = np.asarray(
        [rec.bout_id not in eff_excluded for rec in cohort.records], dtype=bool
    )
    mask_a = active_mask & np.asarray(
        [rec.class_name == class_a for rec in cohort.records], dtype=bool
    )
    mask_b = active_mask & np.asarray(
        [rec.class_name == class_b for rec in cohort.records], dtype=bool
    )
    cohort_size_a = int(np.sum(mask_a))
    cohort_size_b = int(np.sum(mask_b))
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)

    if mode == "neighbors":
        return _select_neighbors_result(
            cohort,
            class_a=class_a,
            class_b=class_b,
            focus_band=focus_band,
            cohort_size_a=cohort_size_a,
            cohort_size_b=cohort_size_b,
            idx_a=idx_a,
            anchor_bout_index=anchor_bout_index,
            max_tiles=max_tiles,
            n_cols=eff_cols,
            excluded_bout_ids=eff_excluded,
        )

    scores = compute_order_scores(
        cohort,
        order_method=order_method,
        mask_a=mask_a,
        mask_b=mask_b,
    )
    if mode in ("rows", "paired"):
        return _select_rows_result(
            cohort,
            class_a=class_a,
            class_b=class_b,
            mode=mode,
            focus_band=focus_band,
            paired_order=paired_order,
            order_method=order_method,
            row_behaviors=eff_rows,
            cohort_size_a=cohort_size_a,
            cohort_size_b=cohort_size_b,
            anchor_bout_index=anchor_bout_index,
            n_cols=eff_cols,
            resample_seed=resample_seed,
            excluded_bout_ids=eff_excluded,
            scores=scores,
        )
    return _select_continuum_result(
        cohort,
        class_a=class_a,
        class_b=class_b,
        mode=mode,
        focus_band=focus_band,
        order_method=order_method,
        row_behaviors=eff_rows,
        cohort_size_a=cohort_size_a,
        cohort_size_b=cohort_size_b,
        idx_a=idx_a,
        idx_b=idx_b,
        anchor_bout_index=anchor_bout_index,
        max_tiles=max_tiles,
        n_cols=eff_cols,
        resample_seed=resample_seed,
        excluded_bout_ids=eff_excluded,
        scores=scores,
    )
