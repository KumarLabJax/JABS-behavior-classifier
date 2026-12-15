"""1D bout scoring functions across shared BALE representation metrics for BV."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from .cohort import compute_continuum_axis, compute_rf_contrast_scores
from .models import ContinuumCohort, EmbeddingOrderMethod

logger = logging.getLogger(__name__)


def _orient_1d_axis(
    scores: npt.NDArray[np.float64],
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[np.float64]:
    """Ensure ``mean(scores[mask_b]) >= mean(scores[mask_a])`` when both masks are non-empty."""
    out = np.asarray(scores, dtype=np.float64).copy()
    if (
        mask_a is not None
        and mask_b is not None
        and np.any(mask_a)
        and np.any(mask_b)
        and float(np.mean(out[mask_b])) < float(np.mean(out[mask_a]))
    ):
        out = -out
    return out


def _pca_1d_fallback(X_std: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute a fallback 1st principal component via centered SVD when BALE PCA is absent."""
    n_bouts = len(X_std)
    if n_bouts == 0 or X_std.ndim != 2 or X_std.shape[1] == 0:
        return np.zeros(n_bouts, dtype=np.float64)
    centered = X_std - np.mean(X_std, axis=0, keepdims=True)
    if float(np.max(np.abs(centered))) <= 1e-12:
        return np.zeros(n_bouts, dtype=np.float64)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[0]


def _typical_to_outlier_scores(
    cohort: ContinuumCohort,
    target_indices: Sequence[int],
) -> npt.NDArray[np.float64]:
    """Score bouts by distance from target-class center (Euclidean or RF Frechet)."""
    n_total = len(cohort.records)
    if n_total == 0:
        return np.zeros(0, dtype=np.float64)
    ref = list(target_indices) if target_indices else list(range(n_total))
    if cohort.rf_proximity is not None and len(cohort.rf_proximity) == n_total:
        dist_rf = np.sqrt(
            np.clip(1.0 - np.asarray(cohort.rf_proximity, dtype=np.float64), 0.0, 1.0)
        )
        return np.mean(dist_rf[:, ref], axis=1)
    if cohort.X_std.shape[1] == 0:
        return np.zeros(n_total, dtype=np.float64)
    center = np.mean(cohort.X_std[ref], axis=0, keepdims=True)
    return np.linalg.norm(cohort.X_std - center, axis=1)


def _tsne_1d_scores(
    coords_tsne: npt.NDArray[np.float32],
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Project 2D t-SNE coordinates onto class separation axis or dominant 1D axis."""
    xy = np.asarray(coords_tsne, dtype=np.float64)
    if mask_a is not None and mask_b is not None and np.any(mask_a) and np.any(mask_b):
        diff = np.mean(xy[mask_b], axis=0) - np.mean(xy[mask_a], axis=0)
        norm = float(np.linalg.norm(diff))
        if norm > 1e-9:
            return xy @ (diff / norm)
    ref = list(target_indices) if target_indices else list(range(len(xy)))
    centered = xy[ref] - np.mean(xy[ref], axis=0, keepdims=True)
    if len(ref) >= 2 and float(np.max(np.abs(centered))) > 1e-9:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return (xy - np.mean(xy[ref], axis=0, keepdims=True)) @ vt[0]
    return xy[:, 0]


def _score_confusion(
    cohort: ContinuumCohort,
    _mask_a: npt.NDArray[np.bool_] | None,
    _mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts from highest BALE confusion score downward."""
    n_total = len(cohort.records)
    if cohort.confusion_scores is not None and len(cohort.confusion_scores) == n_total:
        return -np.asarray(cohort.confusion_scores, dtype=np.float64)
    return _typical_to_outlier_scores(cohort, target_indices or [])


def _score_bale_outlier(
    cohort: ContinuumCohort,
    _mask_a: npt.NDArray[np.bool_] | None,
    _mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts by BALE kinematic outlier score."""
    n_total = len(cohort.records)
    if cohort.outlier_scores is not None and len(cohort.outlier_scores) == n_total:
        return np.asarray(cohort.outlier_scores, dtype=np.float64)
    return _typical_to_outlier_scores(cohort, target_indices or [])


def _score_mds(
    cohort: ContinuumCohort,
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts along the primary RF-proximity MDS coordinate or contrast score."""
    n_total = len(cohort.records)
    if cohort.coords_mds_2d is not None and len(cohort.coords_mds_2d) == n_total:
        return _orient_1d_axis(cohort.coords_mds_2d[:, 0], mask_a, mask_b)
    if cohort.rf_proximity is not None and mask_a is not None and mask_b is not None:
        return compute_rf_contrast_scores(cohort.rf_proximity, mask_a, mask_b)
    return _typical_to_outlier_scores(cohort, target_indices or [])


def _score_pca(
    cohort: ContinuumCohort,
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
    _target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts along PC1 oriented between Class A and Class B."""
    n_total = len(cohort.records)
    if cohort.coords_pca_2d is not None and len(cohort.coords_pca_2d) == n_total:
        return _orient_1d_axis(cohort.coords_pca_2d[:, 0], mask_a, mask_b)
    return _orient_1d_axis(_pca_1d_fallback(cohort.X_std), mask_a, mask_b)


def _score_tsne(
    cohort: ContinuumCohort,
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts along 2D t-SNE projection or fallback to PC1."""
    n_total = len(cohort.records)
    if cohort.coords_tsne_2d is not None and len(cohort.coords_tsne_2d) == n_total:
        return _orient_1d_axis(
            _tsne_1d_scores(cohort.coords_tsne_2d, mask_a, mask_b, target_indices),
            mask_a,
            mask_b,
        )
    return _score_pca(cohort, mask_a, mask_b, target_indices)


def _score_contrast_axis(
    cohort: ContinuumCohort,
    mask_a: npt.NDArray[np.bool_] | None,
    mask_b: npt.NDArray[np.bool_] | None,
    _target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts along the supervised Ridge/RF Class A vs Class B axis."""
    n_total = len(cohort.records)
    if mask_a is not None and mask_b is not None:
        if cohort.rf_proximity is not None and len(cohort.rf_proximity) == n_total:
            return compute_rf_contrast_scores(cohort.rf_proximity, mask_a, mask_b)
        axis = compute_continuum_axis(cohort.X_std, mask_a, mask_b)
        if cohort.X_std.shape[1] > 0:
            return cohort.X_std @ axis
    return _orient_1d_axis(_pca_1d_fallback(cohort.X_std), mask_a, mask_b)


def _score_typical_to_outlier(
    cohort: ContinuumCohort,
    _mask_a: npt.NDArray[np.bool_] | None,
    _mask_b: npt.NDArray[np.bool_] | None,
    target_indices: Sequence[int] | None,
) -> npt.NDArray[np.float64]:
    """Order bouts by distance from the target-class centroid."""
    return _typical_to_outlier_scores(cohort, target_indices or [])


_OrderScorer = Callable[
    [
        ContinuumCohort,
        npt.NDArray[np.bool_] | None,
        npt.NDArray[np.bool_] | None,
        Sequence[int] | None,
    ],
    npt.NDArray[np.float64],
]
_ORDER_SCORERS: MappingProxyType[str, _OrderScorer] = MappingProxyType(
    {
        "confusion": _score_confusion,
        "bale_outlier": _score_bale_outlier,
        "mds": _score_mds,
        "tsne": _score_tsne,
        "pca": _score_pca,
        "contrast_axis": _score_contrast_axis,
        "typical_to_outlier": _score_typical_to_outlier,
    }
)


def compute_order_scores(
    cohort: ContinuumCohort,
    *,
    order_method: EmbeddingOrderMethod,
    mask_a: npt.NDArray[np.bool_] | None = None,
    mask_b: npt.NDArray[np.bool_] | None = None,
    target_indices: Sequence[int] | None = None,
) -> npt.NDArray[np.float64]:
    """Compute per-bout 1D ordering scores using the active shared BALE metric.

    Args:
        cohort: Pre-built :class:`ContinuumCohort` with scaled features and embeddings.
        order_method: Shared BALE ordering / embedding method key.
        mask_a: Optional Class A mask used to orient bidirectional axes cleanly.
        mask_b: Optional Class B mask used to orient bidirectional axes cleanly.
        target_indices: Optional class subset used as center reference in single-class views.

    Returns:
        1D ``float64`` array of length ``len(cohort.records)``.
    """
    if not cohort.records:
        return np.zeros(0, dtype=np.float64)
    scorer = _ORDER_SCORERS.get(order_method, _score_typical_to_outlier)
    return scorer(cohort, mask_a, mask_b, target_indices)
