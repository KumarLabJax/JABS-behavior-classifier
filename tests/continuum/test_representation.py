"""Tests proving BV representation, scaling, and neighbors match ``jabs.bale`` exactly."""

from __future__ import annotations

from typing import ClassVar, cast

import numpy as np
import pytest
from continuum_fixtures import make_bout_record, make_divergent_bundle

from jabs.bale.clustering_and_embedding import compute_clustering_and_embedding, nearest_bouts
from jabs.bale.models import BoutFeatureMatrix, BoutRecord
from jabs.continuum.cohort import load_cohort_bundle
from jabs.continuum.ordering import select_continuum_samples
from jabs.continuum.representation import (
    build_bale_scaled_matrix,
    build_representation_view,
    resolve_effective_lens,
    resolve_effective_order,
)
from jabs.core.enums import ClassifierMode
from jabs.project import Project


def test_bale_scaled_matrix_and_pca_match_bale_on_sparse_features() -> None:
    """Divergent sparse features (IQR == 0, std >> 0) match BALE scaling and PCA coords."""
    bundle = make_divergent_bundle(n_per_class=16, source="labeled")
    for lens_key, feature_lens, space in (
        ("intrinsic", "intrinsic", "unsupervised"),
        ("classifier_weighted", "classifier_weighted", "rf_weighted"),
        ("locomotion", "locomotion", "unsupervised"),
    ):
        X_bv, _kept = build_bale_scaled_matrix(
            bundle.feature_matrix,
            bundle.diagnostics,
            feature_lens=feature_lens,
            space=space,
        )
        bale_emb = compute_clustering_and_embedding(
            bundle.feature_matrix,
            bundle.diagnostics,
            space=space,
            feature_lens=feature_lens,
            compute_tsne=False,
            compute_mds=False,
        )
        view, cohort = build_representation_view(bundle, lens_key=lens_key)
        assert X_bv.shape == view.X_repr.shape
        np.testing.assert_allclose(X_bv, view.X_repr, rtol=1e-5, atol=1e-5)
        assert cohort.coords_pca_2d is not None
        assert bale_emb.coords_pca_2d is not None
        np.testing.assert_allclose(
            view.embedding.coords_pca_2d, bale_emb.coords_pca_2d, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(cohort.coords_pca_2d, bale_emb.coords_pca_2d, atol=1e-5)


def test_neighbors_mode_uses_bale_rf_proximity_directly() -> None:
    """Neighbors ordering in BV matches ``jabs.bale.nearest_bouts(..., rf_prox=...)``."""
    bundle = make_divergent_bundle(n_per_class=14, source="labeled")
    _, cohort = build_representation_view(bundle, lens_key="rf_proximity", compute_mds=True)
    assert cohort.rf_proximity is not None

    anchor = 3
    res = select_continuum_samples(
        cohort,
        class_a="HTR",
        class_b="Startle",
        mode="neighbors",
        anchor_bout_index=anchor,
        max_tiles=8,
    )
    assert res.samples[0].bout_index == anchor

    expected = nearest_bouts(
        anchor,
        list(range(len(cohort.records))),
        rf_prox=cohort.rf_proximity,
        limit=7,
        bout_ids=[r.bout_id for r in cohort.records],
        include_anchor=False,
    )
    assert [s.bout_index for s in res.samples[1:]] == [m.bout_idx for m in expected]


def test_preds_only_bundle_runs_unsupervised_bale_and_clears_frame_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Predictions-only scope runs BALE unsupervised metrics without crashing and clears RAM."""

    class _SettingsStub:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names: ClassVar[list[str]] = ["HTR", "Startle"]

    class _ProjectStub:
        settings_manager = _SettingsStub()

    records = [make_bout_record(i, "HTR", source="predicted") for i in range(12)] + [
        make_bout_record(12 + i, "Startle", source="predicted") for i in range(12)
    ]

    def _fake_predicted(*_args: object, **_kwargs: object) -> tuple[list[BoutRecord], dict, dict]:
        return records, {}, {}

    def _fake_extract(
        _proj: object, recs: list[BoutRecord], **_kwargs: object
    ) -> BoutFeatureMatrix:
        rng = np.random.default_rng(11)
        X = rng.normal(size=(len(recs), 4)).astype(np.float32)
        return BoutFeatureMatrix(
            records=list(recs),
            X_bout=X,
            stat_names=["s0_mean", "s1_mean", "s2_mean", "s3_mean"],
            base_feature_names=["s0", "s1", "s2", "s3"],
            stat_to_base_idx=np.array([0, 1, 2, 3], dtype=np.int32),
            frame_features_by_bout={r.bout_id: np.zeros((5, 2), dtype=np.float32) for r in recs},
            skipped_stale_cache_tracks=0,
        )

    monkeypatch.setattr("jabs.continuum.cohort.collect_predicted_bout_records", _fake_predicted)
    monkeypatch.setattr("jabs.continuum.cohort.extract_bout_feature_matrix", _fake_extract)

    bundle = load_cohort_bundle(cast(Project, _ProjectStub()), scope="preds_only")
    assert bundle.has_supervised_model is False
    assert bundle.diagnostics.rf_proximity_matrix is None
    assert bundle.feature_matrix.frame_features_by_bout == {}
    assert resolve_effective_lens("classifier_weighted", has_supervised_model=False) == "intrinsic"
    assert resolve_effective_lens("rf_proximity", has_supervised_model=False) == "intrinsic"
    assert (
        resolve_effective_order("mds", mode="review", has_supervised_model=False)
        == "typical_to_outlier"
    )

    view, cohort = build_representation_view(
        bundle,
        lens_key="classifier_weighted",
        compute_tsne=True,
        compute_mds=True,
    )
    assert view.lens_key == "intrinsic"
    assert cohort.outlier_scores is not None
    assert cohort.outlier_scores.shape == (24,)
    assert cohort.coords_pca_2d is not None
    assert cohort.coords_tsne_2d is not None
    assert cohort.coords_mds_2d is None


def test_bale_scaled_matrix_fits_only_labeled_bouts_when_predictions_included() -> None:
    """In labeled_and_preds scope, BV fits scale stats on labeled bouts only, matching BALE."""
    labeled_recs = [
        make_bout_record(i, "HTR" if i % 2 == 0 else "Startle", source="labeled")
        for i in range(12)
    ]
    pred_recs = [make_bout_record(100 + i, "HTR", source="predicted") for i in range(12)]
    all_recs = labeled_recs + pred_recs

    rng = np.random.default_rng(19)
    X_lab = rng.normal(loc=0.0, scale=1.0, size=(12, 3)).astype(np.float32)
    X_pred = rng.normal(loc=50.0, scale=10.0, size=(12, 3)).astype(np.float32)
    fm = BoutFeatureMatrix(
        records=all_recs,
        X_bout=np.vstack([X_lab, X_pred]),
        stat_names=["f0_m", "f1_m", "f2_m"],
        base_feature_names=["f0", "f1", "f2"],
        stat_to_base_idx=np.array([0, 1, 2], dtype=np.int32),
    )
    from jabs.bale.clustering_and_embedding import scale_bale_feature_matrix
    from jabs.bale.outlier_and_confusion import compute_confusion_and_outliers

    diag = compute_confusion_and_outliers(fm)
    X_bv, _ = build_bale_scaled_matrix(fm, diag, feature_lens="all", space="unsupervised")
    bale_scaled = scale_bale_feature_matrix(
        fm,
        stat_feature_weights=diag.stat_feature_weights,
        feature_lens="all",
        space="unsupervised",
        fit_indices=list(range(12)),
        clip_sd=3.5,
    )
    assert np.allclose(X_bv, bale_scaled.X_repr, atol=1e-6)
    assert abs(float(np.median(X_bv[:12]))) < 1.0


def test_multiclass_preds_only_ignores_selected_behavior_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In multi-class projects, BV loads predictions across ALL classes even if behavior is set."""
    captured_calls: list[dict[str, object]] = []
    recs = [
        make_bout_record(0, "Grooming", source="predicted"),
        make_bout_record(1, "Rearing", source="predicted"),
    ]

    def _fake_predicted(
        _proj: object, *, behavior: str | None = None, **_kw: object
    ) -> tuple[list[BoutRecord], dict, dict]:
        captured_calls.append({"behavior": behavior})
        return recs, {}, {}

    def _fake_extract(_proj: object, rs: list[BoutRecord], **_kw: object) -> BoutFeatureMatrix:
        return BoutFeatureMatrix(
            records=list(rs),
            X_bout=np.ones((len(rs), 3), dtype=np.float32),
            stat_names=["s0_m", "s1_m", "s2_m"],
            base_feature_names=["s0", "s1", "s2"],
            stat_to_base_idx=np.array([0, 1, 2], dtype=np.int32),
        )

    class _SettingsStub:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names: ClassVar[list[str]] = ["Grooming", "Rearing"]

    class _MulticlassProjectStub:
        settings_manager = _SettingsStub()

    monkeypatch.setattr("jabs.continuum.cohort.collect_predicted_bout_records", _fake_predicted)
    monkeypatch.setattr("jabs.continuum.cohort.extract_bout_feature_matrix", _fake_extract)

    bundle = load_cohort_bundle(
        cast(Project, _MulticlassProjectStub()),
        scope="preds_only",
        behavior="Rearing",
    )
    assert captured_calls == [{"behavior": None}]
    assert {r.class_name for r in bundle.feature_matrix.records} == {"Grooming", "Rearing"}
