"""Multi-behavior Y x X grid selection and Matched Twins pairing for Bout-Visualizer."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist

from jabs.bale.models import BoutRecord

from .models import ContinuumCohort, EmbeddingOrderMethod, GridPlacement, PairedOrderMode

logger = logging.getLogger(__name__)


def pick_spaced_indices(
    sorted_indices: list[int],
    k: int,
    resample_seed: int,
) -> list[int]:
    """Pick up to ``k`` well-spaced unique indices from an ordered sequence.

    Args:
        sorted_indices: Already-ordered list of bout indices.
        k: Maximum number of indices to return.
        resample_seed: Deterministic integer offset rotating sample phase.

    Returns:
        Ordered list of selected indices preserving original rank order.
    """
    n = len(sorted_indices)
    if n <= k:
        return list(sorted_indices)
    if k <= 0:
        return []
    if k == 1:
        pos = abs(int(resample_seed)) % n
        return [sorted_indices[pos]]

    stride = n / float(k)
    phase = (abs(int(resample_seed)) % max(1, round(stride))) * 0.5
    picked: list[int] = []
    used: set[int] = set()
    for i in range(k):
        raw_pos = round((i + 0.5) * stride - 0.5 + phase)
        pos = min(max(raw_pos, 0), n - 1)
        while pos in used and pos + 1 < n:
            pos += 1
        while pos in used and pos - 1 >= 0:
            pos -= 1
        if pos not in used:
            used.add(pos)
            picked.append(sorted_indices[pos])
    return sorted(picked, key=sorted_indices.index)


def pick_diverse_spaced_indices(
    ordered_idxs: list[int],
    records: Sequence[BoutRecord],
    count: int,
    resample_seed: int,
) -> list[int]:
    """Select up to ``count`` unique bouts maximizing distinct source videos.

    Args:
        ordered_idxs: Pre-sorted candidate bout indices.
        records: Full bout record sequence matching ``ordered_idxs``.
        count: Maximum number of bouts to draw across rows of the same behavior.
        resample_seed: Deterministic offset rotating representative picks per video.

    Returns:
        Ordered subset of indices prioritizing distinct MP4 source recordings.
    """
    if count <= 0 or not ordered_idxs:
        return []
    if len(ordered_idxs) <= count:
        return list(ordered_idxs)

    by_video: dict[str, list[int]] = {}
    for idx in ordered_idxs:
        by_video.setdefault(records[idx].video, []).append(idx)

    rank_pos = {idx: pos for pos, idx in enumerate(ordered_idxs)}
    seed_off = abs(int(resample_seed))
    primary_set: set[int] = set()
    for v_idxs in by_video.values():
        primary_set.add(v_idxs[seed_off % len(v_idxs)])

    primary_ordered = [i for i in ordered_idxs if i in primary_set]
    if len(primary_ordered) >= count:
        picked = pick_spaced_indices(primary_ordered, count, resample_seed)
        return sorted(picked, key=lambda idx: rank_pos[idx])

    secondary_ordered = [i for i in ordered_idxs if i not in primary_set]
    extras = pick_spaced_indices(secondary_ordered, count - len(primary_ordered), resample_seed)
    combined = primary_ordered + extras
    return sorted(combined, key=lambda idx: rank_pos[idx])


def _select_matched_twin_rows(
    row_a: str,
    row_b: str,
    cohort: ContinuumCohort,
    n_cols: int,
    excluded_bout_ids: AbstractSet[int],
) -> list[GridPlacement]:
    """Pair closest cross-class bouts vertically for 2-row Matched Twins view."""
    idx_a = [
        i
        for i, rec in enumerate(cohort.records)
        if rec.class_name == row_a and rec.bout_id not in excluded_bout_ids
    ]
    idx_b = [
        i
        for i, rec in enumerate(cohort.records)
        if rec.class_name == row_b and rec.bout_id not in excluded_bout_ids
    ]
    if not idx_a or not idx_b:
        return []

    if cohort.rf_proximity is not None and len(cohort.rf_proximity) == len(cohort.records):
        prox_sub = np.asarray(cohort.rf_proximity[np.ix_(idx_a, idx_b)], dtype=np.float64)
        dist_mat = np.sqrt(np.clip(1.0 - prox_sub, 0.0, 1.0))
    elif cohort.X_std.shape[1] > 0:
        xa = np.asarray(cohort.X_std[idx_a], dtype=np.float64)
        xb = np.asarray(cohort.X_std[idx_b], dtype=np.float64)
        dist_mat = cdist(xa, xb, metric="euclidean")
    else:
        return []

    n_b = len(idx_b)
    k_per_row = min(n_b, max(1, int(n_cols)))
    candidates: list[tuple[float, int, int]] = []
    for ia in range(len(idx_a)):
        row = dist_mat[ia]
        col_idxs = (
            np.argpartition(row, k_per_row - 1)[:k_per_row] if k_per_row < n_b else range(n_b)
        )
        for ib_raw in col_idxs:
            ib = int(ib_raw)
            candidates.append((float(row[ib]), ia, ib))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs: list[tuple[float, int, int]] = []
    for dist, ia, ib in candidates:
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        pairs.append((dist, idx_a[ia], idx_b[ib]))
        if len(pairs) >= n_cols:
            break

    pairs.sort(key=lambda item: -item[0])
    out: list[GridPlacement] = []
    for col, (dist, bout_a, bout_b) in enumerate(pairs):
        out.append(GridPlacement(bout_a, "twin_a", -dist, 0, col))
        out.append(GridPlacement(bout_b, "twin_b", dist, 1, col))
    return out


def _score_row_bouts(
    idxs: list[int],
    cls_name: str,
    cohort: ContinuumCohort,
    all_centroids: dict[str, npt.NDArray[np.float64]],
    displayed_set: set[str],
    external_scores: npt.NDArray[np.float64] | None,
) -> tuple[list[int], dict[int, float]]:
    """Order candidates for one behavior row using shared metric or prototype-to-border."""
    if external_scores is not None and len(external_scores) == len(cohort.records):
        scored = sorted((float(external_scores[i]), i) for i in idxs)
        return [pair[1] for pair in scored], {pair[1]: pair[0] for pair in scored}

    if cohort.X_std.shape[1] == 0:
        return list(idxs), {bout_idx: float(k) for k, bout_idx in enumerate(idxs)}

    c_self = all_centroids[cls_name]
    other_centroids = [
        all_centroids[other]
        for other in displayed_set
        if other != cls_name and other in all_centroids
    ]
    if not other_centroids:
        other_centroids = [c for other, c in all_centroids.items() if other != cls_name]

    scored_bouts: list[tuple[float, int]] = []
    for i in idxs:
        d_self = float(np.linalg.norm(cohort.X_std[i] - c_self))
        if other_centroids:
            d_other = min(float(np.linalg.norm(cohort.X_std[i] - oc)) for oc in other_centroids)
            border_score = d_self - d_other
        else:
            border_score = d_self
        scored_bouts.append((border_score, i))
    scored_bouts.sort(key=lambda pair: (pair[0], pair[1]))
    return [pair[1] for pair in scored_bouts], {pair[1]: pair[0] for pair in scored_bouts}


def select_behavior_rows(
    cohort: ContinuumCohort,
    row_behaviors: Sequence[str],
    n_cols: int,
    paired_order: PairedOrderMode,
    resample_seed: int,
    excluded_bout_ids: AbstractSet[int],
    *,
    order_method: EmbeddingOrderMethod = "typical_to_outlier",
    scores: npt.NDArray[np.float64] | None = None,
) -> list[GridPlacement]:
    """Select up to ``n_cols`` bouts per behavior row with explicit grid placement.

    Args:
        cohort: Pre-built :class:`ContinuumCohort` containing features and embeddings.
        row_behaviors: Ordered Y-axis behavior class names (may contain duplicates).
        n_cols: Maximum number of tiles per row.
        paired_order: Whether 2 distinct rows pair cross-class Matched Twins.
        resample_seed: Deterministic integer seed for alternate sampling.
        excluded_bout_ids: Deleted bout IDs excluded from placement.
        order_method: Active shared embedding/distance ordering method.
        scores: Optional precomputed per-bout scores overriding prototype-to-border when
            non-``typical_to_outlier`` metric is chosen.

    Returns:
        Row-major sorted list of :class:`GridPlacement` objects.
    """
    if not row_behaviors:
        return []
    if (
        len(row_behaviors) == 2
        and paired_order == "matched_twins"
        and row_behaviors[0] != row_behaviors[1]
    ):
        twins = _select_matched_twin_rows(
            row_behaviors[0], row_behaviors[1], cohort, n_cols, excluded_bout_ids
        )
        if twins:
            return twins

    by_class: dict[str, list[int]] = {}
    for idx, rec in enumerate(cohort.records):
        if rec.bout_id in excluded_bout_ids or not rec.class_name:
            continue
        by_class.setdefault(rec.class_name, []).append(idx)

    all_centroids: dict[str, npt.NDArray[np.float64]] = {}
    if cohort.X_std.shape[1] > 0:
        for cls_name, idxs in by_class.items():
            all_centroids[cls_name] = np.mean(cohort.X_std[idxs], axis=0)

    displayed_set = set(row_behaviors)
    rows_by_class: dict[str, list[int]] = {}
    for row_idx, cls_name in enumerate(row_behaviors):
        rows_by_class.setdefault(cls_name, []).append(row_idx)

    use_ext_scores = (
        scores
        if (order_method != "typical_to_outlier" or cohort.rf_proximity is not None)
        else None
    )
    placements: list[GridPlacement] = []
    for cls_name, row_list in rows_by_class.items():
        idxs = list(by_class.get(cls_name, []))
        if not idxs:
            continue
        need_count = len(row_list) * n_cols
        ordered_idxs, score_lookup = _score_row_bouts(
            idxs,
            cls_name,
            cohort,
            all_centroids,
            displayed_set,
            use_ext_scores,
        )
        picked = pick_diverse_spaced_indices(
            ordered_idxs, cohort.records, need_count, resample_seed
        )
        for occ_idx, row_idx in enumerate(row_list):
            chunk = picked[occ_idx * n_cols : (occ_idx + 1) * n_cols]
            for col_idx, bout_idx in enumerate(chunk):
                placements.append(
                    GridPlacement(
                        bout_index=bout_idx,
                        role_tag=f"row_{row_idx}",
                        continuum_score=score_lookup[bout_idx],
                        grid_row=row_idx,
                        grid_col=col_idx,
                    )
                )

    placements.sort(key=lambda item: (item.grid_row, item.grid_col))
    logger.debug("Selected %d grid placements across %d rows", len(placements), len(row_behaviors))
    return placements
