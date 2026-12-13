"""Shared BALE <-> Bout-Visualizer representation scaling and embedding bridge."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from jabs.bale.clustering_and_embedding import (
    compute_clustering_and_embedding,
    select_feature_lens_mask,
)
from jabs.bale.models import (
    BoutFeatureMatrix,
    ClusterAndEmbeddingResult,
    ConfusionAndOutlierResult,
    FeatureLens,
    RepresentationSpace,
)

from .models import (
    BvLensKey,
    ContinuumCohort,
    ContinuumCohortBundle,
    ContinuumViewMode,
    EmbeddingOrderMethod,
    RepresentationView,
)

logger = logging.getLogger(__name__)
_BALE_IQR_DIVISOR = 1.3489795
_CLIP_SD = 3.5


@dataclass(frozen=True)
class LensSpec:
    """Mapping between a BV feature space UI key and BALE lens/space parameters."""

    key: BvLensKey
    label: str
    feature_lens: FeatureLens
    space: RepresentationSpace
    requires_supervised: bool


@dataclass(frozen=True)
class OrderSpec:
    """Specification of one shared bout ordering / embedding method across modes."""

    key: EmbeddingOrderMethod
    label: str
    requires_supervised: bool
    review_supported: bool
    continuum_supported: bool
    grid_supported: bool


LENS_SPECS: tuple[LensSpec, ...] = (
    LensSpec("classifier_weighted", "Model-Weighted", "classifier_weighted", "classifier", True),
    LensSpec("rf_proximity", "Model Similarity (RF Proximity)", "all", "rf_proximity", True),
    LensSpec("intrinsic", "All Movement", "intrinsic", "unsupervised", False),
    LensSpec("locomotion", "Speed & Turning", "locomotion", "unsupervised", False),
    LensSpec("posture", "Body Posture", "posture", "unsupervised", False),
    LensSpec("social", "Social Distance", "social", "unsupervised", False),
)

ORDER_SPECS: tuple[OrderSpec, ...] = (
    OrderSpec("typical_to_outlier", "Typical to Outlier", False, True, False, True),
    OrderSpec("confusion", "Model Confusion (BALE)", True, True, True, True),
    OrderSpec("contrast_axis", "Class Axis (Ridge)", False, False, True, True),
    OrderSpec("pca", "Similarity (PCA)", False, True, True, True),
    OrderSpec("mds", "MDS (RF Proximity)", True, True, True, True),
    OrderSpec("tsne", "t-SNE (Neighborhoods)", False, True, True, True),
    OrderSpec("bale_outlier", "Outlier Score (BALE)", False, True, True, True),
)

_LENS_BY_KEY: MappingProxyType[BvLensKey, LensSpec] = MappingProxyType(
    {spec.key: spec for spec in LENS_SPECS}
)
_ORDER_BY_KEY: MappingProxyType[EmbeddingOrderMethod, OrderSpec] = MappingProxyType(
    {spec.key: spec for spec in ORDER_SPECS}
)


def standardize_bout_features(
    X: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    clip_sd: float = _CLIP_SD,
) -> npt.NDArray[np.float64]:
    """Robustly standardize a bout feature matrix using BALE median/(IQR, 0.5*std) scaling.

    Args:
        X: Raw bout feature matrix of shape ``(n_bouts, n_features)``.
        clip_sd: Symmetric Winsorization bound applied after scaling.

    Returns:
        Standardized ``float64`` array of shape ``(n_bouts, n_features)`` with
        non-finite entries imputed to ``0.0``.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((arr.shape[0] if arr.ndim >= 1 else 0, 0), dtype=np.float64)

    n_bouts = arr.shape[0]
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    sorted_x = np.sort(clean, axis=0)
    med = (
        sorted_x[n_bouts // 2]
        if (n_bouts % 2 == 1)
        else 0.5 * (sorted_x[n_bouts // 2 - 1] + sorted_x[n_bouts // 2])
    )
    q25 = sorted_x[int(0.25 * max(0, n_bouts - 1))]
    q75 = sorted_x[int(0.75 * max(0, n_bouts - 1))]
    std_col = np.std(clean, axis=0)
    scale = np.maximum((q75 - q25) / _BALE_IQR_DIVISOR, 0.5 * std_col)
    robust_sd = np.where(scale > 1e-5, scale, 1.0)

    out = np.nan_to_num(
        (clean - med[None, :]) / robust_sd[None, :], nan=0.0, posinf=0.0, neginf=0.0
    )
    return np.clip(out, -float(clip_sd), float(clip_sd))


def lens_spec_for(key: BvLensKey) -> LensSpec:
    """Return the :class:`LensSpec` for ``key``, defaulting to ``intrinsic``.

    Args:
        key: Requested BV feature lens key.

    Returns:
        Matching :class:`LensSpec` metadata entry.
    """
    return _LENS_BY_KEY.get(key, _LENS_BY_KEY["intrinsic"])


def order_spec_for(key: EmbeddingOrderMethod) -> OrderSpec:
    """Return the :class:`OrderSpec` for ``key``, defaulting to ``typical_to_outlier``.

    Args:
        key: Requested BV ordering / embedding method key.

    Returns:
        Matching :class:`OrderSpec` metadata entry.
    """
    return _ORDER_BY_KEY.get(key, _ORDER_BY_KEY["typical_to_outlier"])


def default_order_for_mode(mode: ContinuumViewMode) -> EmbeddingOrderMethod:
    """Return the default ordering metric for ``mode``.

    Args:
        mode: Active BV display mode.

    Returns:
        Default :class:`EmbeddingOrderMethod` key for that mode.
    """
    if mode in ("review", "rows", "paired"):
        return "typical_to_outlier"
    return "contrast_axis"


def orders_for_mode(mode: ContinuumViewMode) -> tuple[OrderSpec, ...]:
    """Return ordered :class:`OrderSpec` entries supported by ``mode``.

    Args:
        mode: Active BV display mode.

    Returns:
        Tuple of supported :class:`OrderSpec` descriptors in display order.
    """
    if mode == "review":
        return tuple(s for s in ORDER_SPECS if s.review_supported)
    if mode == "continuum":
        return tuple(s for s in ORDER_SPECS if s.continuum_supported)
    return tuple(s for s in ORDER_SPECS if s.grid_supported)


def resolve_effective_lens(
    lens_key: BvLensKey,
    *,
    has_supervised_model: bool,
) -> BvLensKey:
    """Fall back from supervised lenses to ``intrinsic`` when no RF model exists.

    Args:
        lens_key: Requested BV feature lens key.
        has_supervised_model: Whether manual labels produced valid RF weights/proximity.

    Returns:
        Safe :class:`BvLensKey` supported by the active cohort bundle.
    """
    spec = lens_spec_for(lens_key)
    if spec.requires_supervised and not has_supervised_model:
        logger.debug("Falling back from %s to intrinsic without supervised RF", lens_key)
        return "intrinsic"
    return spec.key


def resolve_effective_order(
    order_method: EmbeddingOrderMethod,
    *,
    mode: ContinuumViewMode,
    has_supervised_model: bool,
) -> EmbeddingOrderMethod:
    """Resolve a mode-compatible and supervision-safe ordering method.

    Args:
        order_method: Requested ordering / embedding key.
        mode: Active BV display mode.
        has_supervised_model: Whether an RF proximity matrix is available.

    Returns:
        Valid :class:`EmbeddingOrderMethod` for ``mode`` and supervision status.
    """
    valid_keys = {s.key for s in orders_for_mode(mode)}
    eff = order_method if order_method in valid_keys else default_order_for_mode(mode)
    spec = order_spec_for(eff)
    if spec.requires_supervised and not has_supervised_model:
        fallback = default_order_for_mode(mode)
        logger.debug("Falling back from %s to %s without supervised RF", eff, fallback)
        return fallback
    return eff


def build_bale_scaled_matrix(
    feature_matrix: BoutFeatureMatrix,
    diagnostics: ConfusionAndOutlierResult,
    *,
    feature_lens: FeatureLens,
    space: RepresentationSpace,
) -> tuple[npt.NDArray[np.float32], list[str]]:
    """Scale and optionally RF-weight bout features identically to ``jabs.bale``.

    Replicates the median / ``max(IQR / 1.3489795, 0.5 * std)`` scaling, ``+/-3.5``
    clipping, and optional ``sqrt(stat_feature_weights)`` multiplication used by
    :func:`jabs.bale.clustering_and_embedding.compute_clustering_and_embedding`.

    Args:
        feature_matrix: Extracted ``BoutFeatureMatrix``.
        diagnostics: Matching ``ConfusionAndOutlierResult`` supplying feature weights.
        feature_lens: Active BALE ``FeatureLens`` filter.
        space: Active BALE ``RepresentationSpace``.

    Returns:
        Tuple ``(X_repr, kept_feature_names)`` with shape ``(n_bouts, n_active_dims)``.
    """
    X_bout = feature_matrix.X_bout
    n_bouts, n_stats = X_bout.shape
    if n_bouts == 0 or n_stats == 0:
        return np.zeros((n_bouts, 0), dtype=np.float32), []

    X_clean = np.nan_to_num(X_bout, nan=0.0, posinf=0.0, neginf=0.0)
    lens_mask = select_feature_lens_mask(feature_matrix.stat_names, feature_lens)
    std_mask = lens_mask & (np.std(X_clean, axis=0) > 1e-8)
    if not np.any(std_mask):
        std_mask = lens_mask
    if not np.any(std_mask):
        std_mask = np.ones(n_stats, dtype=bool)

    active_idx = np.flatnonzero(std_mask)
    X_scaled = standardize_bout_features(X_clean[:, active_idx], clip_sd=_CLIP_SD).astype(
        np.float32
    )

    use_rf_weights = (
        space in ("classifier", "rf_proximity") or feature_lens == "classifier_weighted"
    )
    if use_rf_weights and len(diagnostics.stat_feature_weights) >= n_stats:
        w_active = np.asarray(diagnostics.stat_feature_weights, dtype=np.float32)[active_idx]
        X_repr = (X_scaled * np.sqrt(np.maximum(w_active, 1e-6))[None, :]).astype(np.float32)
    else:
        X_repr = X_scaled

    kept_names = [feature_matrix.stat_names[int(i)] for i in active_idx]
    return X_repr, kept_names


def build_representation_view(
    bundle: ContinuumCohortBundle,
    *,
    lens_key: BvLensKey = "classifier_weighted",
    compute_tsne: bool = False,
    compute_mds: bool = False,
) -> tuple[RepresentationView, ContinuumCohort]:
    """Build a BALE-parity representation view and matching ``ContinuumCohort``.

    Args:
        bundle: Pre-extracted ``ContinuumCohortBundle`` with diagnostics attached.
        lens_key: Requested BV feature lens / representation key.
        compute_tsne: Whether to compute BALE 2D t-SNE coordinates on demand.
        compute_mds: Whether to compute BALE 2D RF-proximity MDS coordinates on demand.

    Returns:
        Tuple ``(RepresentationView, ContinuumCohort)`` ready for fast ordering.
    """
    eff_key = resolve_effective_lens(lens_key, has_supervised_model=bundle.has_supervised_model)
    spec = lens_spec_for(eff_key)
    eff_mds = bool(compute_mds or spec.space == "rf_proximity") and bundle.has_supervised_model

    embedding: ClusterAndEmbeddingResult = compute_clustering_and_embedding(
        bundle.feature_matrix,
        bundle.diagnostics,
        space=spec.space,
        subtype_scope="all_labeled",
        feature_lens=spec.feature_lens,
        compute_tsne=compute_tsne,
        compute_mds=eff_mds,
    )
    X_repr, kept_names = build_bale_scaled_matrix(
        bundle.feature_matrix,
        bundle.diagnostics,
        feature_lens=spec.feature_lens,
        space=spec.space,
    )
    raw_rf = bundle.diagnostics.rf_proximity_matrix
    rf_prox = (
        np.asarray(raw_rf, dtype=np.float32)
        if (spec.space == "rf_proximity" and raw_rf is not None)
        else None
    )
    view = RepresentationView(
        lens_key=eff_key,
        feature_lens=spec.feature_lens,
        space=spec.space,
        X_repr=X_repr,
        rf_proximity=rf_prox,
        embedding=embedding,
    )
    diag = bundle.diagnostics
    recs = bundle.feature_matrix.records
    n_recs = len(recs)
    out_scores = np.asarray(diag.outlier_scores, dtype=np.float64)
    conf_scores = np.asarray(diag.confusion_scores, dtype=np.float64)
    oof_probs = np.asarray(diag.oof_mean_probs, dtype=np.float64)
    out_votes = np.asarray(diag.outlier_votes, dtype=np.int32)
    ood_scores = np.asarray(diag.ood_scores, dtype=np.float64)
    has_boundary = np.asarray(
        [
            (
                (i < len(diag.suggested_trim_bounds) and diag.suggested_trim_bounds[i] is not None)
                or (
                    i < len(diag.suggested_split_frame)
                    and diag.suggested_split_frame[i] is not None
                )
                or rec.postproc_fragility >= 0.35
            )
            for i, rec in enumerate(recs)
        ],
        dtype=bool,
    )
    cohort = ContinuumCohort(
        records=list(recs),
        X_std=np.asarray(X_repr, dtype=np.float64),
        feature_names=kept_names,
        available_classes=list(bundle.available_classes),
        is_multiclass=bundle.is_multiclass,
        skipped_stale_cache_count=bundle.skipped_stale_cache_count,
        rf_proximity=rf_prox,
        outlier_scores=out_scores if len(out_scores) == n_recs else None,
        coords_pca_2d=embedding.coords_pca_2d,
        coords_mds_2d=embedding.coords_mds_2d,
        coords_tsne_2d=embedding.coords_tsne_2d,
        lens_key=eff_key,
        has_supervised_model=bundle.has_supervised_model,
        confusion_scores=conf_scores if len(conf_scores) == n_recs else None,
        oof_mean_probs=oof_probs if len(oof_probs) == n_recs else None,
        outlier_votes=out_votes if len(out_votes) == n_recs else None,
        ood_scores=ood_scores if len(ood_scores) == n_recs else None,
        has_boundary_issue=has_boundary if len(has_boundary) == n_recs else None,
        oof_top_class=tuple(diag.oof_top_class) if len(diag.oof_top_class) == n_recs else (),
        comment_tags_by_bout=bundle.comment_tags_by_bout,
        comment_summaries_by_bout=bundle.comment_summaries_by_bout,
    )
    logger.debug(
        "Built representation view lens=%s (%d bouts x %d dims, mds=%s, tsne=%s)",
        eff_key,
        X_repr.shape[0],
        X_repr.shape[1] if X_repr.ndim == 2 else 0,
        eff_mds,
        compute_tsne,
    )
    return view, cohort
