"""Which embedding BALE's map needs, and recomputing it when the settings change.

The Sub-Types lens, the scope and the space override chosen in the dialog resolve to
the representation space, feature lens, scope and group count the engine embeds with.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .engine import recompute_embedding_only

if TYPE_CHECKING:
    from .models import (
        BaleReport,
        ExplorerWorkflowMode,
        FeatureLens,
        ProjectionMethod,
        RepresentationSpace,
        SubtypeScope,
    )

logger = logging.getLogger(__name__)

# The space chosen in the Space menu, or "auto" to follow the mode and lens.
SpaceOverride = Literal["auto", "classifier", "unsupervised", "rf_proximity"]

# The Sub-Types lens choices that are feature lenses of their own.
_FEATURE_LENSES = ("all", "intrinsic", "locomotion", "posture", "social", "classifier_weighted")


@dataclass(frozen=True)
class EmbeddingParams:
    """The settings the map's embedding and Sub-Types groups are computed with.

    Attributes:
        space: The representation space.
        subtype_scope: Which labeled bouts the Sub-Types groups cover.
        feature_lens: Which features the embedding uses.
        target_behavior: The multi-class behavior the Sub-Types groups cover, or None.
        forced_k: A fixed number of Sub-Types groups, or None to choose one.
    """

    space: RepresentationSpace
    subtype_scope: SubtypeScope
    feature_lens: FeatureLens
    target_behavior: str | None
    forced_k: int | None


def effective_subtype_scope(mode: ExplorerWorkflowMode, scope: SubtypeScope) -> SubtypeScope:
    """Return the Sub-Types scope in effect: the chosen one in Sub-Types mode, else all labels.

    Args:
        mode: The workflow mode.
        scope: The scope chosen in the Sub-Types bar.

    Returns:
        The scope.
    """
    if mode != "subtypes":
        return "all_labeled"
    return scope


def effective_feature_lens(mode: ExplorerWorkflowMode, lens_ui: str) -> FeatureLens:
    """Return the feature lens in effect for the Sub-Types lens choice.

    Args:
        mode: The workflow mode.
        lens_ui: The lens chosen in the Sub-Types bar; ``"rf_proximity"`` is a space
            rather than a lens.

    Returns:
        ``"all"`` outside Sub-Types mode or for RF proximity, the chosen lens when it
        is a feature lens, else ``"intrinsic"``.
    """
    if mode != "subtypes":
        return "all"
    if lens_ui == "rf_proximity":
        return "all"
    if lens_ui in _FEATURE_LENSES:
        return lens_ui  # type: ignore[return-value]
    return "intrinsic"


def effective_forced_k(mode: ExplorerWorkflowMode, forced_k: int | None) -> int | None:
    """Return the fixed number of Sub-Types groups in effect.

    Args:
        mode: The workflow mode.
        forced_k: The group count chosen in the Sub-Types bar, or None.

    Returns:
        ``forced_k`` in Sub-Types mode, else None.
    """
    return forced_k if mode == "subtypes" else None


def effective_space(
    mode: ExplorerWorkflowMode, override: SpaceOverride, lens_ui: str
) -> RepresentationSpace:
    """Return the representation space in effect.

    Args:
        mode: The workflow mode.
        override: The space chosen in the Space menu, or ``"auto"``.
        lens_ui: The lens chosen in the Sub-Types bar.

    Returns:
        The override when set. Otherwise, in Sub-Types mode, RF proximity or the
        classifier space for those lens choices and the unsupervised space for the
        rest; outside Sub-Types mode, the classifier space.
    """
    if override != "auto":
        return override
    if mode == "subtypes":
        if lens_ui == "rf_proximity":
            return "rf_proximity"
        if lens_ui == "classifier_weighted":
            return "classifier"
        return "unsupervised"
    return "classifier"


def embedding_needs_recompute(
    report: BaleReport, params: EmbeddingParams, *, projection: ProjectionMethod
) -> bool:
    """Return whether the report's embedding differs from ``params`` or lacks a projection.

    Args:
        report: The report.
        params: The settings the map needs.
        projection: The map's projection.

    Returns:
        True when any setting changed, or t-SNE or MDS coordinates are needed but missing.
    """
    emb = report.embedding
    need_tsne = projection == "tsne" and emb.coords_tsne_2d is None
    need_mds = (
        params.space == "rf_proximity" or projection == "mds"
    ) and emb.coords_mds_2d is None
    return bool(
        report.space != params.space
        or emb.subtype_scope != params.subtype_scope
        or emb.feature_lens != params.feature_lens
        or emb.target_behavior != params.target_behavior
        or emb.forced_k != params.forced_k
        or need_tsne
        or need_mds
    )


def recompute_embedding(
    report: BaleReport, params: EmbeddingParams, *, projection: ProjectionMethod
) -> BaleReport:
    """Recompute the report's embedding and Sub-Types groups with ``params``.

    t-SNE coordinates are computed for the t-SNE projection, and MDS coordinates
    for the MDS projection or the RF proximity space.

    Args:
        report: The report.
        params: The settings to embed with.
        projection: The map's projection.

    Returns:
        The report with the new embedding.
    """
    return recompute_embedding_only(
        report,
        space=params.space,
        subtype_scope=params.subtype_scope,
        feature_lens=params.feature_lens,
        target_behavior=params.target_behavior,
        compute_tsne=projection == "tsne",
        compute_mds=(params.space == "rf_proximity" or projection == "mds"),
        forced_k=params.forced_k,
    )
