"""Bout cohort loading, BALE diagnostics extraction, and 1D contrast axes for BV."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.bale.bout_extractor import collect_labeled_bout_records, extract_bout_feature_matrix
from jabs.bale.comment_tags import load_project_annotation_docs, load_project_comment_annotations
from jabs.bale.models import (
    BoutFeatureMatrix,
    BoutRecord,
    FeatureLens,
)
from jabs.bale.outlier_and_confusion import compute_confusion_and_outliers
from jabs.bale.prediction_extractor import collect_predicted_bout_records
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.project.track_labels import TrackLabels

from .filters import extract_bout_comments
from .models import BvLensKey, CohortScope, ContinuumCohort, ContinuumCohortBundle
from .representation import (
    build_representation_view,
)
from .representation import (
    standardize_bout_features as standardize_bout_features,
)

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)
_MIN_SAMPLES_FOR_RIDGE = 20


def _sort_class_names(records: list[BoutRecord], is_multiclass: bool) -> list[str]:
    """Return available class names ordered by frequency, keeping None last."""
    counts = Counter(rec.class_name for rec in records if rec.class_name)
    if not counts:
        return []
    none_label = MULTICLASS_NONE_BEHAVIOR
    ordered = [
        cls_name
        for cls_name, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if not (is_multiclass and cls_name == none_label)
    ]
    if is_multiclass and none_label in counts:
        ordered.append(none_label)
    return ordered


_MIN_BOOKMARK_POSITIVE_PROB = 0.05


@dataclass(frozen=True)
class _BookmarkPrediction:
    """Model prediction summary attached to an unlabeled bookmarked span."""

    behavior: str
    class_name: str
    is_positive: bool
    mean_pred_prob: float


def _lookup_identity_array(
    arrays_by_id: Mapping[object, object] | None,
    identity: int,
) -> object:
    """Look up per-identity prediction array by ``int`` or ``str`` animal key."""
    if not isinstance(arrays_by_id, Mapping):
        return None
    if identity in arrays_by_id:
        return arrays_by_id[identity]
    return arrays_by_id.get(str(identity))


def _find_overlapping_manual_label(
    doc: dict[str, object] | None,
    *,
    identity: int,
    start_frame: int,
    end_frame: int,
    is_multiclass: bool,
) -> tuple[str, str, bool, int, int] | None:
    """Return ``(behavior, class_name, is_positive, start_frame, end_frame)`` on overlap."""
    if not isinstance(doc, dict):
        return None
    labels_root = doc.get("unfragmented_labels") or doc.get("labels") or {}
    if not isinstance(labels_root, dict):
        return None
    beh_map = labels_root.get(str(identity))
    if not isinstance(beh_map, dict):
        return None
    best: tuple[int, tuple[str, str, bool, int, int]] | None = None
    for beh_name, blocks in beh_map.items():
        if not isinstance(beh_name, str) or not isinstance(blocks, list):
            continue
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            try:
                b_start = int(blk["start"])
                b_end = int(blk["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b_start <= end_frame and b_end >= start_frame:
                if is_multiclass:
                    if not blk.get("present", False):
                        continue
                    is_pos = beh_name != MULTICLASS_NONE_BEHAVIOR
                    cls_name = beh_name if is_pos else MULTICLASS_NONE_BEHAVIOR
                else:
                    is_pos = bool(blk.get("present", True))
                    cls_name = beh_name if is_pos else f"Not-{beh_name}"
                overlap = min(b_end, end_frame) - max(b_start, start_frame) + 1
                candidate = (beh_name, cls_name, is_pos, b_start, b_end)
                if best is None or overlap > best[0]:
                    best = (overlap, candidate)
    return best[1] if best is not None else None


def _infer_bookmark_prediction(
    pred_cache: dict[str, object],
    project: Project,
    video: str,
    *,
    identity: int,
    start_frame: int,
    end_frame: int,
    is_multiclass: bool,
    eff_behavior: str,
) -> _BookmarkPrediction:
    """Summarize stored model probabilities over an unlabeled bookmarked window."""
    if video not in pred_cache:
        pm = getattr(project, "prediction_manager", None)
        if pm is None:
            pred_cache[video] = None
        else:
            try:
                pred_cache[video] = (
                    pm.load_multiclass_predictions(video)
                    if is_multiclass
                    else pm.load_predictions(video, eff_behavior)
                )
            except (OSError, ValueError, RuntimeError, KeyError, AttributeError):
                pred_cache[video] = None

    cached = pred_cache[video]
    if is_multiclass:
        if isinstance(cached, tuple) and len(cached) == 4:
            _, probs_d, _, cls_names = cached
            prob_arr = _lookup_identity_array(probs_d, identity)
            if (
                isinstance(prob_arr, np.ndarray)
                and prob_arr.ndim == 2
                and prob_arr.shape[0] > 0
                and cls_names
                and prob_arr.shape[1] == len(cls_names)
            ):
                s = max(0, min(start_frame, prob_arr.shape[0] - 1))
                e = max(s, min(end_frame, prob_arr.shape[0] - 1))
                sl = np.asarray(prob_arr[s : e + 1], dtype=np.float64)
                mean_probs = np.mean(sl, axis=0)
                peak_probs = np.max(sl, axis=0)
                pos_indices = [
                    idx for idx, name in enumerate(cls_names) if name != MULTICLASS_NONE_BEHAVIOR
                ]
                if pos_indices:
                    best_idx = max(
                        pos_indices,
                        key=lambda idx: (float(peak_probs[idx]), float(mean_probs[idx])),
                    )
                    if float(peak_probs[best_idx]) >= _MIN_BOOKMARK_POSITIVE_PROB:
                        best_cls = str(cls_names[best_idx])
                        return _BookmarkPrediction(
                            behavior=best_cls,
                            class_name=best_cls,
                            is_positive=True,
                            mean_pred_prob=float(mean_probs[best_idx]),
                        )
                none_idx = next(
                    (
                        idx
                        for idx, name in enumerate(cls_names)
                        if name == MULTICLASS_NONE_BEHAVIOR
                    ),
                    0,
                )
                none_mean = (
                    float(mean_probs[none_idx]) if len(mean_probs) > none_idx else float("nan")
                )
                return _BookmarkPrediction(
                    behavior=eff_behavior,
                    class_name=MULTICLASS_NONE_BEHAVIOR,
                    is_positive=False,
                    mean_pred_prob=none_mean,
                )
        return _BookmarkPrediction(
            behavior=eff_behavior,
            class_name=MULTICLASS_NONE_BEHAVIOR,
            is_positive=False,
            mean_pred_prob=float("nan"),
        )

    if isinstance(cached, tuple) and len(cached) >= 2:
        preds_d, probs_d = cached[0], cached[1]
        pred_arr = _lookup_identity_array(preds_d, identity)
        prob_arr = _lookup_identity_array(probs_d, identity)
        if isinstance(pred_arr, np.ndarray) and pred_arr.size > 0:
            flat_pred = np.asarray(pred_arr).ravel()
            s = max(0, min(start_frame, flat_pred.shape[0] - 1))
            e = max(s, min(end_frame, flat_pred.shape[0] - 1))
            pos_mask = flat_pred[s : e + 1] == TrackLabels.Label.BEHAVIOR.value
            is_pos = bool(np.mean(pos_mask) >= 0.5)
            mean_p = float("nan")
            if isinstance(prob_arr, np.ndarray) and prob_arr.size > 0:
                flat_prob = np.asarray(prob_arr, dtype=np.float64).ravel()
                if s < flat_prob.shape[0]:
                    e_p = min(e, flat_prob.shape[0] - 1)
                    conf_sl = flat_prob[s : e_p + 1]
                    p_beh = np.where(pos_mask[: conf_sl.shape[0]], conf_sl, 1.0 - conf_sl)
                    if p_beh.size > 0:
                        mean_p = float(np.mean(p_beh))
            cls_name = eff_behavior if is_pos else f"Not-{eff_behavior}"
            return _BookmarkPrediction(
                behavior=eff_behavior,
                class_name=cls_name,
                is_positive=is_pos,
                mean_pred_prob=mean_p,
            )
    return _BookmarkPrediction(
        behavior=eff_behavior,
        class_name=f"Not-{eff_behavior}",
        is_positive=False,
        mean_pred_prob=float("nan"),
    )


def collect_bookmarked_bout_records(
    project: Project,
    *,
    behavior: str | None = None,
    start_bout_id: int = 0,
) -> list[BoutRecord]:
    """Turn timeline comment/hashtag bookmarks into reviewable ``BoutRecord`` items.

    Args:
        project: Active JABS ``Project`` instance.
        behavior: Optional target behavior name for binary projects or fallbacks.
        start_bout_id: Starting sequential ``bout_id`` assigned to returned records.

    Returns:
        Sorted list of :class:`BoutRecord` items matching project timeline bookmarks.
    """
    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
    behavior_names = list(sm.behavior_names)
    eff_behavior = behavior or (behavior_names[0] if behavior_names else "")

    docs = load_project_annotation_docs(project)
    comment_map = load_project_comment_annotations(project, docs=docs)
    if not comment_map:
        return []

    records: list[BoutRecord] = []
    pred_cache: dict[str, object] = {}
    seen_manual_blocks: set[tuple[str, int, int, int, str]] = set()
    next_id = int(start_bout_id)

    for video in sorted(comment_map.keys()):
        doc = docs.get(video)
        for ann in comment_map[video]:
            if ann.identity is None:
                continue
            identity = int(ann.identity)
            start_frame = max(0, int(ann.start))
            end_frame = max(start_frame, int(ann.end))

            manual = _find_overlapping_manual_label(
                doc,
                identity=identity,
                start_frame=start_frame,
                end_frame=end_frame,
                is_multiclass=is_multiclass,
            )
            if manual is not None:
                beh, cls_name, is_pos, m_start, m_end = manual
                rec_start = max(0, m_start)
                rec_end = max(rec_start, m_end)
                block_key = (video, identity, rec_start, rec_end, cls_name)
                if block_key in seen_manual_blocks:
                    continue
                seen_manual_blocks.add(block_key)
                source = "labeled"
                mean_prob = float("nan")
            else:
                rec_start = start_frame
                rec_end = end_frame
                pred_summary = _infer_bookmark_prediction(
                    pred_cache,
                    project,
                    video,
                    identity=identity,
                    start_frame=rec_start,
                    end_frame=rec_end,
                    is_multiclass=is_multiclass,
                    eff_behavior=eff_behavior,
                )
                beh = pred_summary.behavior
                cls_name = pred_summary.class_name
                is_pos = pred_summary.is_positive
                mean_prob = pred_summary.mean_pred_prob
                source = "predicted"

            dur = rec_end - rec_start + 1
            records.append(
                BoutRecord(
                    bout_id=next_id,
                    source=source,
                    video=video,
                    identity=identity,
                    behavior=beh,
                    class_name=cls_name,
                    is_positive=is_pos,
                    start_frame=rec_start,
                    end_frame=rec_end,
                    duration_frames=dur,
                    mean_pred_prob=mean_prob,
                )
            )
            next_id += 1
    return records


def _collect_scope_records(
    project: Project,
    *,
    scope: CohortScope,
    eff_behavior: str | None,
    is_multiclass: bool,
    max_predicted_bouts: int,
) -> list[BoutRecord]:
    """Collect manual labeled, predicted, or bookmarked ``BoutRecord`` items for ``scope``."""
    if scope == "bookmarks":
        return collect_bookmarked_bout_records(
            project,
            behavior=eff_behavior,
            start_bout_id=0,
        )
    records: list[BoutRecord] = []
    if scope in ("labeled_only", "labeled_and_preds"):
        labeled_records = collect_labeled_bout_records(
            project,
            behavior=eff_behavior,
            include_positive=True,
            include_negative=True,
            include_all_multiclass=is_multiclass,
        )
        records.extend(labeled_records)
    if scope in ("preds_only", "labeled_and_preds"):
        next_id = max((rec.bout_id for rec in records), default=-1) + 1
        pred_behavior = None if is_multiclass else eff_behavior
        pred_records, _, _ = collect_predicted_bout_records(
            project,
            behavior=pred_behavior,
            max_predicted_bouts=max_predicted_bouts,
            start_bout_id=next_id,
        )
        records.extend(pred_records)
    return records


def _empty_cohort_bundle(scope: CohortScope, is_multiclass: bool) -> ContinuumCohortBundle:
    """Build an empty `ContinuumCohortBundle` (used for empty scopes or cancellation)."""
    empty_fm = BoutFeatureMatrix(
        records=[],
        X_bout=np.zeros((0, 0), dtype=np.float32),
        stat_names=[],
        base_feature_names=[],
        stat_to_base_idx=np.zeros(0, dtype=np.int32),
    )
    empty_diag = compute_confusion_and_outliers(empty_fm)
    return ContinuumCohortBundle(
        scope=scope,
        feature_matrix=empty_fm,
        diagnostics=empty_diag,
        available_classes=(),
        is_multiclass=is_multiclass,
        has_supervised_model=False,
        skipped_stale_cache_count=0,
    )


def load_cohort_bundle(
    project: Project,
    *,
    scope: CohortScope = "labeled_only",
    behavior: str | None = None,
    max_predicted_bouts: int = 1000,
    cancel_check: Callable[[], bool] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> ContinuumCohortBundle:
    """Extract bout features and BALE diagnostics once per source scope.

    Args:
        project: Loaded JABS ``Project`` instance.
        scope: Provenance scope (``"labeled_only"``, ``"preds_only"``, or
            ``"labeled_and_preds"``).
        behavior: Optional target behavior name for binary projects or feature settings.
        max_predicted_bouts: Maximum number of predicted bouts sampled when predictions
            are included.
        cancel_check: Optional zero-argument callable returning ``True`` to abort early.
        on_progress: Optional callback receiving ``(stage, done, total)`` updates.

    Returns:
        Cached :class:`ContinuumCohortBundle` ready for instant metric/lens switching.
    """
    is_multiclass = project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
    if cancel_check is not None and cancel_check():
        return _empty_cohort_bundle(scope, is_multiclass)
    behavior_names = list(project.settings_manager.behavior_names)
    eff_behavior = behavior or (behavior_names[0] if behavior_names else None)

    records = _collect_scope_records(
        project,
        scope=scope,
        eff_behavior=eff_behavior,
        is_multiclass=is_multiclass,
        max_predicted_bouts=max_predicted_bouts,
    )
    if cancel_check is not None and cancel_check():
        return _empty_cohort_bundle(scope, is_multiclass)
    if not records:
        return _empty_cohort_bundle(scope, is_multiclass)

    retain_frames = scope not in ("preds_only", "bookmarks")
    feat_matrix = extract_bout_feature_matrix(
        project,
        records,
        behavior=eff_behavior,
        retain_frame_features=retain_frames,
        cancel_check=cancel_check,
        on_progress=on_progress,
    )
    if cancel_check is not None and cancel_check():
        return _empty_cohort_bundle(scope, is_multiclass)
    if on_progress is not None:
        on_progress("diagnostics", 0, 1)
    diagnostics = compute_confusion_and_outliers(feat_matrix)
    # Free transient frame-level arrays immediately once OOF/RF diagnostics complete.
    feat_matrix.frame_features_by_bout.clear()

    if cancel_check is not None and cancel_check():
        return _empty_cohort_bundle(scope, is_multiclass)
    available_classes = tuple(_sort_class_names(list(feat_matrix.records), is_multiclass))
    has_sup = diagnostics.rf_proximity_matrix is not None
    comment_tags, comment_summaries = extract_bout_comments(project, feat_matrix.records)
    logger.info(
        "Loaded cohort bundle scope=%s: %d bouts across %d classes (supervised_rf=%s)",
        scope,
        len(feat_matrix.records),
        len(available_classes),
        has_sup,
    )
    return ContinuumCohortBundle(
        scope=scope,
        feature_matrix=feat_matrix,
        diagnostics=diagnostics,
        available_classes=available_classes,
        is_multiclass=is_multiclass,
        has_supervised_model=has_sup,
        skipped_stale_cache_count=feat_matrix.skipped_feature_cache_tracks,
        comment_tags_by_bout=comment_tags,
        comment_summaries_by_bout=comment_summaries,
    )


def _lens_key_from_feature_lens(feature_lens: FeatureLens) -> BvLensKey:
    """Map legacy ``FeatureLens`` values onto BV lens keys cleanly."""
    if feature_lens == "classifier_weighted":
        return "classifier_weighted"
    if feature_lens in ("intrinsic", "locomotion", "posture", "social"):
        return feature_lens
    return "intrinsic"


def build_continuum_cohort(
    project: Project,
    *,
    scope: CohortScope = "labeled_only",
    behavior: str | None = None,
    feature_lens: FeatureLens = "all",
    lens_key: BvLensKey | None = None,
    max_predicted_bouts: int = 1000,
    compute_tsne: bool = False,
    compute_mds: bool = False,
) -> ContinuumCohort:
    """Collect bout records and build a BALE-aligned cohort from a JABS project.

    Args:
        project: Loaded JABS ``Project`` instance.
        scope: Whether to load manual labels only, predictions only, or both.
        behavior: Target behavior name for binary projects or feature-settings lookup.
        feature_lens: Ethological feature subset filter from ``jabs.bale``.
        lens_key: Explicit BV feature lens key (overrides ``feature_lens`` when given).
        max_predicted_bouts: Maximum number of predicted bouts to sample when ``scope``
            includes predictions.
        compute_tsne: Whether to compute BALE 2D t-SNE coordinates on build.
        compute_mds: Whether to compute BALE 2D RF-proximity MDS coordinates on build.

    Returns:
        ``ContinuumCohort`` containing aligned records, scaled features, BALE embeddings,
        and available class names.
    """
    bundle = load_cohort_bundle(
        project,
        scope=scope,
        behavior=behavior,
        max_predicted_bouts=max_predicted_bouts,
    )
    eff_key = lens_key if lens_key is not None else _lens_key_from_feature_lens(feature_lens)
    _, cohort = build_representation_view(
        bundle,
        lens_key=eff_key,
        compute_tsne=compute_tsne,
        compute_mds=compute_mds,
    )
    return cohort


def compute_continuum_axis(
    X_std: npt.NDArray[np.float64],
    mask_a: npt.NDArray[np.bool_],
    mask_b: npt.NDArray[np.bool_],
    *,
    l2_reg: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Compute a unit-norm 1D direction separating Class A from Class B.

    Args:
        X_std: Standardized bout matrix of shape ``(n_bouts, n_dims)``.
        mask_a: Boolean mask selecting Class A rows.
        mask_b: Boolean mask selecting Class B rows.
        l2_reg: Ridge regularization strength added to pooled covariance diagonal.

    Returns:
        Unit-length direction vector of shape ``(n_dims,)`` oriented from Class A
        (negative) toward Class B (positive).
    """
    n_dims = X_std.shape[1] if X_std.ndim == 2 else 0
    if n_dims == 0:
        return np.zeros(0, dtype=np.float64)

    n_a = int(np.sum(mask_a))
    n_b = int(np.sum(mask_b))
    if n_a == 0 or n_b == 0:
        axis = np.zeros(n_dims, dtype=np.float64)
        axis[0] = 1.0
        return axis

    xa = X_std[mask_a]
    xb = X_std[mask_b]
    mu_a = np.mean(xa, axis=0)
    mu_b = np.mean(xb, axis=0)
    diff = mu_b - mu_a

    axis = diff.copy()
    if n_a >= 2 and n_b >= 2 and (n_a + n_b) >= _MIN_SAMPLES_FOR_RIDGE:
        da = xa - mu_a[None, :]
        db = xb - mu_b[None, :]
        denom = max(1, n_a + n_b - 2)
        sw = (da.T @ da + db.T @ db) / float(denom)
        sw_reg = sw + float(l2_reg) * np.eye(n_dims, dtype=np.float64)
        try:
            solved = np.linalg.solve(sw_reg, diff)
            if np.all(np.isfinite(solved)) and np.linalg.norm(solved) > 1e-12:
                axis = solved
        except np.linalg.LinAlgError:
            axis = diff.copy()

    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= 1e-12:
        fallback = np.zeros(n_dims, dtype=np.float64)
        fallback[0] = 1.0
        return fallback

    unit = axis / norm
    if float(np.dot(mu_b - mu_a, unit)) < 0.0:
        unit = -unit
    return unit


def compute_rf_contrast_scores(
    rf_proximity: npt.NDArray[np.float32],
    mask_a: npt.NDArray[np.bool_],
    mask_b: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Score bouts by ``mean_rf_prox_B - mean_rf_prox_A`` from Class A to Class B.

    Args:
        rf_proximity: Symmetric ``(n_bouts, n_bouts)`` Random Forest leaf proximity matrix.
        mask_a: Boolean mask selecting Class A bouts.
        mask_b: Boolean mask selecting Class B bouts.

    Returns:
        1D ``float64`` contrast score array where lower values lie near Class A and higher
        values lie near Class B.
    """
    n_bouts = len(rf_proximity)
    if n_bouts == 0:
        return np.zeros(0, dtype=np.float64)
    prox = np.asarray(rf_proximity, dtype=np.float64)
    prox_a = np.mean(prox[:, mask_a], axis=1) if np.any(mask_a) else np.zeros(n_bouts)
    prox_b = np.mean(prox[:, mask_b], axis=1) if np.any(mask_b) else np.zeros(n_bouts)
    return prox_b - prox_a
