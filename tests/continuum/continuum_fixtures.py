"""Shared synthetic bout, feature matrix, and BALE bundle fixtures for continuum tests."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from jabs.bale.models import BoutFeatureMatrix, BoutRecord
from jabs.bale.outlier_and_confusion import compute_confusion_and_outliers
from jabs.continuum.cohort import standardize_bout_features
from jabs.continuum.models import ContinuumCohort, ContinuumCohortBundle


def make_bout_record(
    bout_id: int,
    class_name: str,
    *,
    video: str = "study_1.cage_100.mp4",
    start_frame: int = 100,
    duration: int = 10,
    source: str = "labeled",
    mean_pred_prob: float = 0.85,
) -> BoutRecord:
    """Create a synthetic :class:`BoutRecord` for continuum unit tests.

    Args:
        bout_id: Unique synthetic bout identifier.
        class_name: Display class name (e.g. ``"HTR"``, ``"Startle"``, ``"Not-HTR"``).
        video: Synthetic video filename.
        start_frame: Zero-based start frame index.
        duration: Bout duration in frames.
        source: Provenance string (``"labeled"`` or ``"predicted"``).
        mean_pred_prob: Predicted confidence when ``source == "predicted"``.

    Returns:
        Populated :class:`BoutRecord` instance.
    """
    is_pos = not class_name.startswith("Not-") and class_name != "None"
    beh = class_name[4:] if class_name.startswith("Not-") else class_name
    return BoutRecord(
        bout_id=bout_id,
        source="predicted" if source == "predicted" else "labeled",
        video=video,
        identity=0,
        behavior=beh,
        class_name=class_name,
        is_positive=is_pos,
        start_frame=start_frame,
        end_frame=start_frame + duration - 1,
        duration_frames=duration,
        mean_pred_prob=mean_pred_prob,
    )


def make_divergent_feature_matrix(
    *,
    n_per_class: int = 18,
    source: str = "labeled",
    seed: int = 7,
) -> BoutFeatureMatrix:
    """Create a synthetic feature matrix whose sparse features have ``std >> IQR``.

    This specifically exposes any mismatch between BALE IQR/SD hybrid scaling and
    naive z-score or unit-variance standardization.

    Args:
        n_per_class: Number of bouts per behavior class (uses 2 classes).
        source: Provenance assigned to all generated records.
        seed: Deterministic RNG seed.

    Returns:
        Populated :class:`BoutFeatureMatrix` with kinematics, posture, and social cols.
    """
    rng = np.random.default_rng(seed)
    n_total = n_per_class * 2
    records: list[BoutRecord] = []
    for idx in range(n_per_class):
        records.append(
            make_bout_record(
                idx,
                "HTR",
                video=f"v{idx % 4}.mp4",
                start_frame=40 + idx * 25,
                source=source,
            )
        )
    for idx in range(n_per_class):
        records.append(
            make_bout_record(
                n_per_class + idx,
                "Startle",
                video=f"v{idx % 4}.mp4",
                start_frame=500 + idx * 25,
                source=source,
            )
        )

    base_names = [
        "head_speed_cm_s",
        "angular_vel_deg_s",
        "body_length_px",
        "rear_elongation",
        "social_pair_dist_cm",
    ]
    stat_names = [f"{b}_mean" for b in base_names] + [f"{b}_max" for b in base_names]
    stat_to_base_idx = np.asarray(list(range(len(base_names))) * 2, dtype=np.int32)

    X = rng.normal(0.0, 0.25, size=(n_total, len(stat_names))).astype(np.float32)
    # Strong class separation on locomotion columns
    X[:n_per_class, 0] -= 2.0
    X[n_per_class:, 0] += 2.0
    X[:n_per_class, 1] -= 1.5
    X[n_per_class:, 1] += 1.5
    # Divergent sparse heavy-tail feature (IQR == 0, std >> 0)
    X[:, 2] = 0.0
    X[0, 2] = 25.0
    X[-1, 2] = -25.0
    X[3, 7] = 18.0

    return BoutFeatureMatrix(
        records=records,
        X_bout=X,
        stat_names=stat_names,
        base_feature_names=base_names,
        stat_to_base_idx=stat_to_base_idx,
        frame_features_by_bout={},
        skipped_stale_cache_tracks=0,
    )


def make_divergent_bundle(
    *,
    n_per_class: int = 18,
    source: str = "labeled",
    seed: int = 7,
) -> ContinuumCohortBundle:
    """Build a complete :class:`ContinuumCohortBundle` with real BALE diagnostics.

    Args:
        n_per_class: Number of bouts per behavior class.
        source: ``"labeled"`` (builds RF proximity) or ``"predicted"`` (unsupervised only).
        seed: Deterministic RNG seed.

    Returns:
        Populated :class:`ContinuumCohortBundle`.
    """
    fm = make_divergent_feature_matrix(n_per_class=n_per_class, source=source, seed=seed)
    diag = compute_confusion_and_outliers(fm)
    return ContinuumCohortBundle(
        scope="preds_only" if source == "predicted" else "labeled_only",
        feature_matrix=fm,
        diagnostics=diag,
        available_classes=("HTR", "Startle"),
        is_multiclass=True,
        has_supervised_model=diag.rf_proximity_matrix is not None,
        skipped_stale_cache_count=0,
    )


def make_two_class_cohort(
    *,
    n_a: int = 15,
    n_b: int = 15,
    separation: float = 1.0,
    with_embeddings: bool = False,
) -> ContinuumCohort:
    """Create a synthetic 2-class standardized cohort with optional embeddings.

    Args:
        n_a: Number of Class A (``BodyTwitch``) bouts.
        n_b: Number of Class B (``Startle``) bouts.
        separation: Inter-class mean offset along feature 0.
        with_embeddings: When True, populate PCA, MDS, t-SNE, RF prox, and outlier scores.

    Returns:
        Populated :class:`ContinuumCohort`.
    """
    rng = np.random.default_rng(42)
    xa = rng.normal(loc=0.0, scale=0.6, size=(n_a, 6))
    xb = rng.normal(loc=0.0, scale=0.6, size=(n_b, 6))
    xa[:, 0] = np.linspace(-2.5, -2.5 + 3.0 / max(separation, 0.2), n_a)
    xb[:, 0] = np.linspace(2.5 - 3.0 / max(separation, 0.2), 2.5, n_b)
    X = np.vstack([xa, xb])
    X_std = standardize_bout_features(X)
    records = [make_bout_record(i, "BodyTwitch", start_frame=50 + i * 20) for i in range(n_a)] + [
        make_bout_record(n_a + j, "Startle", start_frame=500 + j * 20) for j in range(n_b)
    ]
    rf_prox: npt.NDArray[np.float32] | None = None
    outliers: npt.NDArray[np.float64] | None = None
    pca: npt.NDArray[np.float32] | None = None
    mds: npt.NDArray[np.float32] | None = None
    tsne: npt.NDArray[np.float32] | None = None
    if with_embeddings:
        dists = np.linalg.norm(X_std[:, None, :] - X_std[None, :, :], axis=2)
        rf_prox = np.exp(-0.3 * dists).astype(np.float32)
        outliers = np.clip(np.linalg.norm(X_std, axis=1) / 5.0, 0.0, 1.0).astype(np.float64)
        pca = X_std[:, :2].astype(np.float32)
        mds = np.column_stack([X_std[:, 0] * 1.1, -X_std[:, 1]]).astype(np.float32)
        tsne = np.column_stack([X_std[:, 0] * 0.9, X_std[:, 2]]).astype(np.float32)
    return ContinuumCohort(
        records=records,
        X_std=X_std,
        feature_names=[f"f{k}" for k in range(6)],
        available_classes=["BodyTwitch", "Startle"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
        rf_proximity=rf_prox,
        outlier_scores=outliers,
        coords_pca_2d=pca,
        coords_mds_2d=mds,
        coords_tsne_2d=tsne,
        lens_key="classifier_weighted" if with_embeddings else "intrinsic",
        has_supervised_model=with_embeddings,
    )
