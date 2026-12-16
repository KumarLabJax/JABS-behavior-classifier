"""Tests for Bout Continuum cohort loading and similarity ordering."""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
from continuum_fixtures import make_bout_record, make_two_class_cohort

from jabs.bale.models import BoutFeatureMatrix, BoutRecord
from jabs.continuum.cohort import (
    build_continuum_cohort,
    compute_continuum_axis,
    standardize_bout_features,
)
from jabs.continuum.models import ContinuumCohort
from jabs.continuum.ordering import select_continuum_samples, select_review_page
from jabs.core.enums import ClassifierMode
from jabs.project import Project


def _make_record(
    bout_id: int,
    class_name: str,
    *,
    video: str = "study_1.cage_100.mp4",
    start_frame: int = 100,
    duration: int = 10,
    source: str = "labeled",
) -> BoutRecord:
    """Create a synthetic BoutRecord for ordering tests."""
    return make_bout_record(
        bout_id,
        class_name,
        video=video,
        start_frame=start_frame,
        duration=duration,
        source=source,
    )


def _make_two_class_cohort(
    *,
    n_a: int = 15,
    n_b: int = 15,
    separation: float = 1.0,
) -> ContinuumCohort:
    """Create a synthetic 2-class standardized cohort with controlled border overlap."""
    return make_two_class_cohort(n_a=n_a, n_b=n_b, separation=separation)


def test_standardize_bout_features_handles_nans_and_clips() -> None:
    """Standardization imputes non-finite entries and enforces symmetric Winsorization."""
    X = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.0],
            [2.0, np.nan],
            [3.0, np.inf],
            [1000.0, 3.0],
        ],
        dtype=np.float64,
    )
    X_std = standardize_bout_features(X, clip_sd=3.5)
    assert X_std.shape == (5, 2)
    assert np.all(np.isfinite(X_std))
    assert float(np.max(np.abs(X_std))) <= 3.5


def test_compute_continuum_axis_orients_class_b_above_class_a() -> None:
    """1D separation axis is unit length and places Class B mean above Class A mean."""
    cohort = _make_two_class_cohort(n_a=12, n_b=12)
    mask_a = np.asarray([r.class_name == "BodyTwitch" for r in cohort.records], dtype=bool)
    mask_b = ~mask_a
    axis = compute_continuum_axis(cohort.X_std, mask_a, mask_b)
    assert axis.shape == (6,)
    assert np.isclose(np.linalg.norm(axis), 1.0, atol=1e-6)
    scores = cohort.X_std @ axis
    assert float(np.mean(scores[mask_b])) > float(np.mean(scores[mask_a]))


def test_border_zone_selection_returns_10_unique_tiles_spanning_poles() -> None:
    """Border Zone continuum selects 10 distinct bouts anchored by Class A and Class B poles."""
    cohort = _make_two_class_cohort(n_a=16, n_b=16, separation=0.9)
    res = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="continuum",
        focus_band="border_zone",
        max_tiles=10,
    )
    assert len(res.samples) == 10
    assert len({s.bout_index for s in res.samples}) == 10
    assert res.samples[0].role_tag == "pole_a"
    assert res.samples[-1].role_tag == "pole_b"
    assert res.samples[0].record.class_name == "BodyTwitch"
    assert res.samples[-1].record.class_name == "Startle"
    assert res.samples[-1].continuum_score > res.samples[0].continuum_score


def test_border_zone_empty_overlap_fallback_succeeds() -> None:
    """Widely separated classes with empty 25th-75th overlap still yield 10 ordered border bouts."""
    rng = np.random.default_rng(7)
    xa = rng.normal(loc=-10.0, scale=0.2, size=(12, 4))
    xb = rng.normal(loc=10.0, scale=0.2, size=(12, 4))
    X_std = standardize_bout_features(np.vstack([xa, xb]))
    records = [_make_record(i, "BodyTwitch") for i in range(12)] + [
        _make_record(12 + j, "Startle") for j in range(12)
    ]
    cohort = ContinuumCohort(
        records=records,
        X_std=X_std,
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=["BodyTwitch", "Startle"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    res = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="continuum",
        focus_band="border_zone",
        max_tiles=10,
    )
    assert len(res.samples) == 10
    assert res.samples[0].record.class_name == "BodyTwitch"
    assert res.samples[-1].record.class_name == "Startle"


def test_paired_rails_shared_axis_and_matched_twins() -> None:
    """Paired Rails places 5 Class A in Row 0 and 5 Class B in Row 1 with grid coords."""
    cohort = _make_two_class_cohort(n_a=12, n_b=12)
    res_axis = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="rows",
        paired_order="shared_axis",
        row_behaviors=["BodyTwitch", "Startle"],
        n_cols=5,
        max_tiles=10,
    )
    assert len(res_axis.samples) == 10
    assert all(
        s.record.class_name == "BodyTwitch" and s.grid_row == 0 for s in res_axis.samples[:5]
    )
    assert all(s.record.class_name == "Startle" and s.grid_row == 1 for s in res_axis.samples[5:])

    res_twins = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="paired",
        paired_order="matched_twins",
        n_cols=5,
        max_tiles=10,
    )
    assert len(res_twins.samples) == 10
    assert sum(1 for s in res_twins.samples if s.role_tag == "twin_a" and s.grid_row == 0) == 5
    assert sum(1 for s in res_twins.samples if s.role_tag == "twin_b" and s.grid_row == 1) == 5


def test_behavior_rows_sparse_y1_duplicate_and_excluded_ids() -> None:
    """Behavior Rows prevents sparse spillover across rows and handles Y=1, duplicates, and exclusions."""
    cohort = _make_two_class_cohort(n_a=2, n_b=6)
    res_sparse = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="rows",
        row_behaviors=["BodyTwitch", "Startle"],
        n_cols=4,
    )
    row0 = [s for s in res_sparse.samples if s.grid_row == 0]
    row1 = [s for s in res_sparse.samples if s.grid_row == 1]
    assert [s.grid_col for s in row0] == [0, 1]
    assert [s.grid_col for s in row1] == [0, 1, 2, 3]
    assert all(s.record.class_name == "BodyTwitch" for s in row0)
    assert all(s.record.class_name == "Startle" for s in row1)

    res_y1 = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="BodyTwitch",
        mode="rows",
        row_behaviors=["BodyTwitch"],
        n_cols=2,
    )
    assert len(res_y1.samples) == 2

    res_dup = select_continuum_samples(
        cohort,
        class_a="Startle",
        class_b="Startle",
        mode="rows",
        row_behaviors=["Startle", "Startle"],
        n_cols=3,
        excluded_bout_ids={2, 3},
    )
    assert all(s.record.bout_id not in {2, 3} for s in res_dup.samples)
    assert len(res_dup.samples) == 4
    assert len({s.record.bout_id for s in res_dup.samples}) == 4


def test_neighbors_mode_places_anchor_first_and_ranks_by_distance() -> None:
    """Neighbors mode delegates to nearest_bouts and places the anchor bout at slot #1."""
    cohort = _make_two_class_cohort(n_a=10, n_b=10)
    anchor_idx = 5
    res = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="neighbors",
        anchor_bout_index=anchor_idx,
        max_tiles=10,
    )
    assert len(res.samples) == 10
    assert res.samples[0].bout_index == anchor_idx
    assert res.samples[0].role_tag == "anchor"
    dists = [s.continuum_score for s in res.samples]
    assert dists[0] == 0.0
    assert all(dists[i] <= dists[i + 1] + 1e-12 for i in range(len(dists) - 1))


def test_all_classes_tour_covers_five_twitch_classes() -> None:
    """All Classes Tour samples evenly across all 5 non-None behaviors."""
    classes = ["BodyTwitch", "Startle", "HTR", "Wet_Dog_Shake", "Flinch_Turn"]
    rng = np.random.default_rng(11)
    blocks: list[npt.NDArray[np.float64]] = []
    records: list[BoutRecord] = []
    bid = 0
    for c_idx, cls_name in enumerate(classes):
        pts = rng.normal(loc=float(c_idx) * 2.0, scale=0.4, size=(6, 4))
        blocks.append(pts)
        for _ in range(6):
            records.append(_make_record(bid, cls_name))
            bid += 1

    cohort = ContinuumCohort(
        records=records,
        X_std=standardize_bout_features(np.vstack(blocks)),
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=classes,
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    res = select_continuum_samples(
        cohort,
        class_a="BodyTwitch",
        class_b="Startle",
        mode="continuum",
        focus_band="all_classes_tour",
        max_tiles=10,
    )
    assert len(res.samples) == 10
    seen_classes = {s.record.class_name for s in res.samples}
    assert seen_classes == set(classes)


def test_binary_mode_and_small_empty_cohorts() -> None:
    """Selection handles binary Not-<behavior> classes, <10 bouts, and empty cohorts cleanly."""
    empty = ContinuumCohort(
        records=[],
        X_std=np.zeros((0, 0), dtype=np.float64),
        feature_names=[],
        available_classes=[],
        is_multiclass=False,
        skipped_stale_cache_count=0,
    )
    res_empty = select_continuum_samples(empty, class_a="HTR", class_b="Not-HTR")
    assert res_empty.samples == []

    X_small = standardize_bout_features(np.array([[0.0, 1.0], [1.0, 0.0], [3.0, -1.0]]))
    recs = [_make_record(0, "HTR"), _make_record(1, "HTR"), _make_record(2, "Not-HTR")]
    small = ContinuumCohort(
        records=recs,
        X_std=X_small,
        feature_names=["f0", "f1"],
        available_classes=["HTR", "Not-HTR"],
        is_multiclass=False,
        skipped_stale_cache_count=0,
    )
    res_small = select_continuum_samples(small, class_a="HTR", class_b="Not-HTR", max_tiles=10)
    assert len(res_small.samples) == 3
    assert len({s.bout_index for s in res_small.samples}) == 3


def test_duplicate_behavior_rows_show_distinct_videos_and_bouts() -> None:
    """Selecting the same behavior across 3 rows partitions unique bouts and distinct videos."""
    rng = np.random.default_rng(7)
    records = [_make_record(i, "Startle", video=f"study_1.cage_{100 + i}.mp4") for i in range(15)]
    records.append(_make_record(15, "HTR", video="study_1.cage_200.mp4"))
    X = np.vstack([rng.normal(0.0, 0.5, size=(15, 4)), np.array([[4.0, 4.0, 4.0, 4.0]])])
    cohort = ContinuumCohort(
        records=records,
        X_std=standardize_bout_features(X),
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=["Startle", "HTR"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    res = select_continuum_samples(
        cohort,
        class_a="Startle",
        class_b="HTR",
        mode="rows",
        row_behaviors=["Startle", "Startle", "Startle"],
        n_cols=4,
    )
    assert len(res.samples) == 12
    assert len({s.bout_index for s in res.samples}) == 12
    assert len({s.record.video for s in res.samples}) == 12
    assert [s.grid_row for s in res.samples] == [0] * 4 + [1] * 4 + [2] * 4


def test_build_continuum_cohort_three_scopes_and_multiclass_preds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_continuum_cohort supports labels-only, preds-only (all multiclass), and both."""

    class _SettingsStub:
        def __init__(self, mode: ClassifierMode, behaviors: list[str]) -> None:
            self.classifier_mode = mode
            self.behavior_names = behaviors

    class _ProjStub:
        def __init__(self, mode: ClassifierMode, behaviors: list[str]) -> None:
            self.settings_manager = _SettingsStub(mode, behaviors)

    calls: list[dict[str, object]] = []

    def _fake_labeled(*_args: object, **_kwargs: object) -> list[BoutRecord]:
        calls.append({"fn": "labeled", **_kwargs})
        return [
            _make_record(0, "BodyTwitch", source="labeled"),
            _make_record(1, "HTR", source="labeled"),
        ]

    def _fake_predicted(
        *_args: object, **kwargs: object
    ) -> tuple[
        list[BoutRecord], dict[int, npt.NDArray[np.float32]], dict[int, npt.NDArray[np.int8]]
    ]:
        calls.append({"fn": "predicted", **kwargs})
        start_id = int(cast(int, kwargs.get("start_bout_id", 0)))
        return (
            [
                _make_record(start_id, "Startle", source="predicted"),
                _make_record(start_id + 1, "HTR", source="predicted"),
            ],
            {},
            {},
        )

    def _fake_matrix(
        _proj: object,
        records: list[BoutRecord],
        **_kwargs: object,
    ) -> BoutFeatureMatrix:
        n_recs = len(records)
        return BoutFeatureMatrix(
            records=list(records),
            X_bout=np.arange(n_recs * 3, dtype=np.float32).reshape(n_recs, 3),
            stat_names=["f0_mean", "f1_mean", "f2_mean"],
            base_feature_names=["f0", "f1", "f2"],
            stat_to_base_idx=np.array([0, 1, 2], dtype=np.int32),
            frame_features_by_bout={},
            skipped_stale_cache_tracks=0,
        )

    monkeypatch.setattr("jabs.continuum.cohort.collect_labeled_bout_records", _fake_labeled)
    monkeypatch.setattr("jabs.continuum.cohort.collect_predicted_bout_records", _fake_predicted)
    monkeypatch.setattr("jabs.continuum.cohort.extract_bout_feature_matrix", _fake_matrix)

    mc_proj = cast(Project, _ProjStub(ClassifierMode.MULTICLASS, ["BodyTwitch", "HTR", "Startle"]))
    c_lab = build_continuum_cohort(mc_proj, scope="labeled_only")
    assert [r.source for r in c_lab.records] == ["labeled", "labeled"]
    assert all(c["fn"] == "labeled" for c in calls)

    calls.clear()
    c_pred = build_continuum_cohort(mc_proj, scope="preds_only")
    assert [r.source for r in c_pred.records] == ["predicted", "predicted"]
    assert [r.class_name for r in c_pred.records] == ["Startle", "HTR"]
    assert calls[0]["fn"] == "predicted"
    assert calls[0]["behavior"] is None
    assert calls[0]["start_bout_id"] == 0

    calls.clear()
    c_both = build_continuum_cohort(mc_proj, scope="labeled_and_preds")
    assert len(c_both.records) == 4
    assert len({r.bout_id for r in c_both.records}) == 4
    assert calls[1]["start_bout_id"] == 2

    calls.clear()
    bin_proj = cast(Project, _ProjStub(ClassifierMode.BINARY, ["HTR"]))
    build_continuum_cohort(bin_proj, scope="preds_only")
    assert calls[0]["behavior"] == "HTR"


def test_review_page_scales_to_358_bouts_with_global_ranks_and_all_metrics() -> None:
    """Review Mode paginates 358 bouts at <=30/page with reverse order and all BALE metrics."""
    cohort_large = make_two_class_cohort(n_a=358, n_b=20, with_embeddings=True)

    seen_indices: list[int] = []
    seen_ranks: list[int] = []
    n_pages = 0
    for page_idx in range(20):
        res = select_review_page(
            cohort_large,
            behavior="BodyTwitch",
            order_method="typical_to_outlier",
            descending=False,
            page_index=page_idx,
            n_rows=5,
            n_cols=6,
        )
        assert res.review_meta is not None
        meta = res.review_meta
        assert meta.total_bouts == 358
        assert meta.page_count == 12
        assert len(res.samples) <= 30
        if page_idx == 0:
            n_pages = meta.page_count
        if page_idx >= meta.page_count:
            assert meta.page_index == meta.page_count - 1
            break
        seen_indices.extend(s.bout_index for s in res.samples)
        seen_ranks.extend(s.rank for s in res.samples)
        assert [s.grid_row * 6 + s.grid_col for s in res.samples] == list(range(len(res.samples)))

    assert n_pages == 12
    assert len(seen_indices) == 358
    assert len(set(seen_indices)) == 358
    assert seen_ranks == list(range(1, 359))

    rev_p0 = select_review_page(
        cohort_large,
        behavior="BodyTwitch",
        order_method="typical_to_outlier",
        descending=True,
        page_index=0,
        n_rows=4,
        n_cols=5,
    )
    fwd_last = select_review_page(
        cohort_large,
        behavior="BodyTwitch",
        order_method="typical_to_outlier",
        descending=False,
        page_index=99,
        n_rows=4,
        n_cols=5,
    )
    assert rev_p0.samples[0].bout_index == fwd_last.samples[-1].bout_index
    assert rev_p0.samples[0].rank == 1

    for method in ("typical_to_outlier", "pca", "mds", "tsne", "bale_outlier"):
        res_m = select_continuum_samples(
            cohort_large,
            class_a="BodyTwitch",
            class_b="Startle",
            mode="review",
            review_behavior="BodyTwitch",
            order_method=method,
            n_rows=4,
            n_cols=5,
            max_tiles=20,
        )
        assert res_m.order_method == method
        assert len(res_m.samples) == 20
        assert res_m.review_meta is not None
        assert res_m.review_meta.total_bouts == 358


def test_continuum_and_grid_support_shared_bale_embeddings() -> None:
    """Continuum Mode and Behavior Grid both honor PCA, MDS, t-SNE, and BALE outlier metrics."""
    cohort = make_two_class_cohort(n_a=18, n_b=18, with_embeddings=True)
    for method in ("contrast_axis", "pca", "mds", "tsne", "bale_outlier"):
        res = select_continuum_samples(
            cohort,
            class_a="BodyTwitch",
            class_b="Startle",
            mode="continuum",
            focus_band="full_spectrum",
            order_method=method,
            max_tiles=10,
        )
        assert len(res.samples) == 10
        assert res.order_method == method
        scores = [s.continuum_score for s in res.samples]
        assert scores == sorted(scores)


def test_border_zone_pins_poles_even_when_outscored_and_deduplicates_identical_classes() -> None:
    """Border Zone always pins true pole_a/pole_b ends and deduplicates equal class_a==class_b."""
    from jabs.continuum.grid_ordering import _select_matched_twin_rows
    from jabs.continuum.ordering import _select_border_zone

    cohort = make_two_class_cohort(n_a=12, n_b=12, with_embeddings=False)
    idx_a = np.arange(0, 12, dtype=np.intp)
    idx_b = np.arange(12, 24, dtype=np.intp)
    scores = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    # Give one Class B bout a score lower than every Class A bout
    scores[12] = -0.5

    tagged = _select_border_zone(idx_a, idx_b, scores, cohort.X_std, max_tiles=10, resample_seed=0)
    assert tagged[0] == (0, "pole_a")
    assert tagged[-1][1] == "pole_b"
    assert tagged[-1][0] in set(idx_b.tolist())

    # Same-class small subset <= max_tiles must never duplicate records
    dup_tagged = _select_border_zone(
        idx_a[:4], idx_a[:4], scores, cohort.X_std, max_tiles=12, resample_seed=0
    )
    chosen_idxs = [idx for idx, _role in dup_tagged]
    assert len(chosen_idxs) == 4
    assert len(set(chosen_idxs)) == 4

    # Matched Twins computes bounded pairs identically without 3D intermediates
    twins = _select_matched_twin_rows("BodyTwitch", "Startle", cohort, 4, frozenset())
    assert len(twins) == 8
    cols_a = [p.bout_index for p in twins if p.role_tag == "twin_a"]
    cols_b = [p.bout_index for p in twins if p.role_tag == "twin_b"]
    assert len(set(cols_a)) == 4
    assert len(set(cols_b)) == 4
