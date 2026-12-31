"""Tests for BALE triage filters, comment hashtag matching, and confusion ordering."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from continuum_fixtures import make_bout_record

from jabs.bale.comment_tags import VideoCommentAnnotation
from jabs.bale.models import BoutFeatureMatrix
from jabs.continuum.cohort import (
    collect_bookmarked_bout_records,
    load_cohort_bundle,
    standardize_bout_features,
)
from jabs.continuum.egocentric import compute_egocentric_transforms, compute_peak_motion_frame
from jabs.continuum.filters import (
    build_filter_options,
    compute_behavior_scope_mask,
    compute_filter_mask,
    extract_bout_comments,
    format_bout_diagnostic_hint,
)
from jabs.continuum.models import ALL_BEHAVIORS_KEY, ContinuumCohort
from jabs.continuum.ordering import select_continuum_samples, select_review_page
from jabs.core.enums import ClassifierMode
from jabs.io.labels import TRAINING_FILTER, LabelDocument, from_v1
from jabs.io.pose_estimation import open_pose_file
from jabs.project import Project
from jabs.project.track_labels import TrackLabels


def _label_documents(docs: dict[str, dict[str, object]]) -> dict[str, LabelDocument]:
    """Read format 1 test documents, keyed by video, as JABS does."""
    return {
        video: from_v1({"file": video, "num_frames": 100, **doc})[0] for video, doc in docs.items()
    }


def _make_diagnosed_cohort() -> ContinuumCohort:
    """Create a 5-bout multiclass cohort spanning BALE mislabels, outliers, boundary, and tags."""
    recs = [
        make_bout_record(0, "HTR", start_frame=10, duration=10),
        make_bout_record(1, "Startle", start_frame=100, duration=10),
        make_bout_record(2, "HTR", start_frame=200, duration=10),
        make_bout_record(3, "BodyTwitch", start_frame=300, duration=10),
        replace(
            make_bout_record(4, "HTR", start_frame=400, duration=10, source="predicted"),
            is_label_halo=True,
        ),
    ]
    X_std = standardize_bout_features(np.arange(15, dtype=np.float64).reshape(5, 3))
    return ContinuumCohort(
        records=recs,
        X_std=X_std,
        feature_names=["f0", "f1", "f2"],
        available_classes=["HTR", "Startle", "BodyTwitch"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
        outlier_scores=np.array([0.1, 0.2, 0.85, 0.3, 0.2], dtype=np.float64),
        confusion_scores=np.array([0.88, 0.58, 0.10, 0.20, 0.72], dtype=np.float64),
        oof_mean_probs=np.array([0.12, 0.42, 0.90, 0.80, 0.28], dtype=np.float64),
        outlier_votes=np.array([0, 1, 4, 0, 1], dtype=np.int32),
        ood_scores=np.array([0.1, 0.1, 0.2, 0.86, 0.1], dtype=np.float64),
        has_boundary_issue=np.array([False, True, False, False, False], dtype=bool),
        oof_top_class=("Startle", "HTR", "HTR", "BodyTwitch", "Startle"),
        comment_tags_by_bout=(("check",), (), ("blurry",), (), ()),
        comment_summaries_by_bout=("#check odd twist", "", "#blurry frame", "", ""),
    )


def test_bale_problem_and_hashtag_filter_masks_and_options() -> None:
    """BALE problem thresholds, dynamic hashtags, and BV flags filter cohorts accurately."""
    cohort = _make_diagnosed_cohort()

    assert list(np.flatnonzero(compute_filter_mask(cohort, "likely_mislabel"))) == [0, 4]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "borderline"))) == [1]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "outliers"))) == [2]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "boundary"))) == [1]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "ood"))) == [3]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "label_edges"))) == [4]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "has_comment"))) == [0, 2]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "tag:check"))) == [0]
    assert list(
        np.flatnonzero(compute_filter_mask(cohort, "flagged", flagged_bout_indices={1, 3}))
    ) == [1, 3]

    opts = {o.key: o for o in build_filter_options(cohort, flagged_bout_indices={1})}
    assert opts["likely_mislabel"].count == 2
    assert opts["likely_mislabel"].requires_supervised is True
    assert opts["tag:check"].label == "#check (1)"
    assert opts["flagged"].count == 1

    hint0 = format_bout_diagnostic_hint(cohort, 0)
    assert "Likely Mislabel 88% (suggests Startle)" in hint0
    assert "#check odd twist" in hint0


def test_confusion_ordering_and_all_behaviors_review_with_filter_mask() -> None:
    """Model Confusion puts highest-confusion bouts first and All Behaviors spans classes."""
    cohort = _make_diagnosed_cohort()
    mask = compute_filter_mask(cohort, "likely_mislabel")
    res = select_continuum_samples(
        cohort,
        class_a="HTR",
        class_b="Startle",
        mode="review",
        review_behavior=ALL_BEHAVIORS_KEY,
        order_method="confusion",
        filter_mask=mask,
        n_rows=4,
        n_cols=5,
        max_tiles=20,
    )
    assert [s.bout_index for s in res.samples] == [0, 4]
    assert res.review_meta is not None
    assert res.review_meta.behavior == "All Behaviors"
    assert res.review_meta.total_bouts == 2

    rev = select_review_page(
        cohort,
        behavior=ALL_BEHAVIORS_KEY,
        order_method="confusion",
        descending=True,
        filter_mask=mask,
    )
    assert [s.bout_index for s in rev.samples] == [4, 0]


def test_extract_bout_comments_matches_overlapping_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """extract_bout_comments pairs only video/identity/frame overlapping annotations."""

    class _VmStub:
        videos: tuple[str, ...] = ("v1.mp4",)

    class _VmLegacyStub:
        video_files: tuple[str, ...] = ("v1.mp4",)

    class _ProjStub:
        video_manager = _VmStub()

    class _ProjLegacyStub:
        video_manager = _VmLegacyStub()

    recs = [
        make_bout_record(0, "HTR", video="v1.mp4", start_frame=20, duration=15),
        make_bout_record(1, "HTR", video="v1.mp4", start_frame=200, duration=10),
    ]
    anns = [
        VideoCommentAnnotation(
            start=25,
            end=40,
            tag="check",
            hashtags=("check", "review"),
            description="border",
            identity=0,
        ),
        VideoCommentAnnotation(
            start=25,
            end=40,
            tag="other_mouse",
            hashtags=("ignore",),
            description="wrong id",
            identity=1,
        ),
    ]
    monkeypatch.setattr(
        "jabs.continuum.filters.load_project_comment_annotations",
        lambda _p: {"v1.mp4": anns},
    )
    tags, summaries = extract_bout_comments(cast(Project, _ProjStub()), recs)
    assert tags == (("check", "review"), ())
    assert "#check" in summaries[0]
    assert summaries[1] == ""
    tags_legacy, _ = extract_bout_comments(cast(Project, _ProjLegacyStub()), recs)
    assert tags_legacy == (("check", "review"), ())


def test_behavior_scoped_filter_counts_and_disjoint_borderline() -> None:
    """Filter counts scope cleanly to active behavior(s) and Borderline excludes mislabels."""
    cohort = _make_diagnosed_cohort()
    # Record 0 has conf=0.88 and oof=0.12. Force oof=0.50 (inside [0.35, 0.65]) on bout 4
    # (which already has conf=0.72 >= 0.65) to prove Likely Mislabels and Borderline stay disjoint.
    assert cohort.oof_mean_probs is not None
    cohort.oof_mean_probs[4] = 0.50

    assert list(np.flatnonzero(compute_filter_mask(cohort, "likely_mislabel"))) == [0, 4]
    assert list(np.flatnonzero(compute_filter_mask(cohort, "borderline"))) == [1]
    assert cohort.confusion_scores is not None
    cohort.confusion_scores[2] = 0.50
    assert list(np.flatnonzero(compute_filter_mask(cohort, "borderline"))) == [1]

    scope_htr, lbl_htr = compute_behavior_scope_mask(
        cohort,
        mode="review",
        review_behavior="HTR",
        class_a="HTR",
        class_b="Startle",
        focus_band="border_zone",
        row_behaviors=(),
    )
    assert lbl_htr == "HTR"
    opts_htr = {
        o.key: o for o in build_filter_options(cohort, scope_mask=scope_htr, scope_label=lbl_htr)
    }
    assert opts_htr["all"].label == "All HTR (3)"
    assert opts_htr["likely_mislabel"].count == 2
    assert opts_htr["borderline"].count == 0
    assert opts_htr["outliers"].count == 1
    assert opts_htr["ood"].count == 0

    scope_startle, lbl_startle = compute_behavior_scope_mask(
        cohort,
        mode="review",
        review_behavior="Startle",
        class_a="HTR",
        class_b="Startle",
        focus_band="border_zone",
        row_behaviors=(),
    )
    opts_startle = {
        o.key: o
        for o in build_filter_options(cohort, scope_mask=scope_startle, scope_label=lbl_startle)
    }
    assert opts_startle["all"].label == "All Startle (1)"
    assert opts_startle["likely_mislabel"].count == 0
    assert opts_startle["borderline"].count == 1
    assert opts_startle["boundary"].count == 1

    # Zero-match active hashtag stays listed at (0) instead of collapsing away
    opts_sticky = {
        o.key: o
        for o in build_filter_options(
            cohort,
            scope_mask=scope_startle,
            scope_label=lbl_startle,
            active_filter_key="tag:r2_remaining",
        )
    }
    assert opts_sticky["tag:r2_remaining"].label == "#r2_remaining (0)"
    assert opts_sticky["tag:r2_remaining"].count == 0
    assert (
        int(
            np.sum(
                compute_filter_mask(
                    cohort,
                    "tag:r2_remaining",
                    scope_mask=scope_startle,
                )
            )
        )
        == 0
    )

    scope_grid, lbl_grid = compute_behavior_scope_mask(
        cohort,
        mode="rows",
        review_behavior=ALL_BEHAVIORS_KEY,
        class_a="HTR",
        class_b="Startle",
        focus_band="border_zone",
        row_behaviors=("Startle", "BodyTwitch"),
    )
    assert lbl_grid == "Startle / BodyTwitch"
    opts_grid = {
        o.key: o for o in build_filter_options(cohort, scope_mask=scope_grid, scope_label=lbl_grid)
    }
    assert opts_grid["all"].count == 2
    assert opts_grid["ood"].count == 1
    assert opts_grid["likely_mislabel"].count == 0


def test_unlabeled_filter_mask_and_options() -> None:
    """Unlabeled Only filter selects source!='labeled' and hides itself when zero."""
    cohort = _make_diagnosed_cohort()
    assert list(np.flatnonzero(compute_filter_mask(cohort, "unlabeled"))) == [4]
    opts = {o.key: o for o in build_filter_options(cohort)}
    assert opts["unlabeled"].count == 1
    assert opts["unlabeled"].label == "Unlabeled Only (1)"

    all_labeled = ContinuumCohort(
        records=[make_bout_record(i, "HTR", start_frame=10 * i + 1) for i in range(3)],
        X_std=cohort.X_std[:3],
        feature_names=cohort.feature_names,
        available_classes=["HTR"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    opts_none = {o.key: o for o in build_filter_options(all_labeled)}
    assert "unlabeled" not in opts_none


def test_collect_bookmarked_bout_records_and_bookmarks_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """collect_bookmarked_bout_records preserves labels and infers classes on unlabeled clips."""
    docs = _label_documents(
        {
            "v_lab.mp4": {
                "unfragmented_labels": {
                    "0": {"Startle": [{"start": 10, "end": 18, "present": True}]}
                }
            },
            "v_unlab.mp4": {"unfragmented_labels": {"1": {}}},
        }
    )
    anns = {
        "v_lab.mp4": [
            VideoCommentAnnotation(
                start=12,
                end=16,
                tag="check",
                hashtags=("check",),
                description="#check manual",
                identity=0,
            )
        ],
        "v_unlab.mp4": [
            VideoCommentAnnotation(
                start=20,
                end=24,
                tag="r2_flinch_turn",
                hashtags=("r2_flinch_turn", "r2_rare_mining"),
                description="#r2_flinch_turn #r2_rare_mining",
                identity=1,
            ),
            VideoCommentAnnotation(
                start=40,
                end=44,
                tag="r2_confounder_fp",
                hashtags=("r2_confounder_fp", "r2_rare_mining"),
                description="#r2_confounder_fp #r2_rare_mining",
                identity=1,
            ),
        ],
    }

    probs_arr = np.zeros((60, 4), dtype=np.float32)
    probs_arr[:, 0] = 0.96
    probs_arr[20:25, 0] = 0.55
    probs_arr[20:25, 2] = 0.42  # Flinch_Turn peak >= 0.05

    class _SmStub:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names = ("BodyTwitch", "Flinch_Turn", "Startle")

    class _PmStub:
        def load_multiclass_predictions(
            self, video: str
        ) -> tuple[
            dict[object, object], dict[object, object], dict[object, object], list[str] | None
        ]:
            if video == "v_unlab.mp4":
                return ({}, {1: probs_arr}, {}, ["None", "BodyTwitch", "Flinch_Turn", "Startle"])
            return ({}, {}, {}, None)

    class _VmStub:
        videos = ("v_lab.mp4", "v_unlab.mp4")

    class _ProjStub:
        settings_manager = _SmStub()
        prediction_manager = _PmStub()
        video_manager = _VmStub()
        training_label_filter = TRAINING_FILTER

        def label_mismatch(self, _video: str) -> None:
            return None

    proj = cast(Project, _ProjStub())
    monkeypatch.setattr("jabs.continuum.cohort.load_project_annotation_docs", lambda _p: docs)
    monkeypatch.setattr(
        "jabs.continuum.cohort.load_project_comment_annotations",
        lambda _p, docs=None: anns,
    )
    monkeypatch.setattr("jabs.continuum.filters.load_project_comment_annotations", lambda _p: anns)

    recs = collect_bookmarked_bout_records(proj)
    assert len(recs) == 3
    by_tag = {(r.video, r.start_frame): r for r in recs}
    r_lab = by_tag[("v_lab.mp4", 10)]
    assert r_lab.source == "labeled"
    assert r_lab.start_frame == 10
    assert r_lab.end_frame == 18
    assert r_lab.class_name == "Startle"
    assert r_lab.is_positive is True

    r_ft = by_tag[("v_unlab.mp4", 20)]
    assert r_ft.source == "predicted"
    assert r_ft.class_name == "Flinch_Turn"
    assert r_ft.is_positive is True
    assert np.isclose(r_ft.mean_pred_prob, 0.42, atol=1e-5)

    r_none = by_tag[("v_unlab.mp4", 40)]
    assert r_none.source == "predicted"
    assert r_none.class_name == "None"
    assert r_none.is_positive is False

    monkeypatch.setattr(
        "jabs.continuum.cohort.extract_bout_feature_matrix",
        lambda _p, records, **_kw: BoutFeatureMatrix(
            records=list(records),
            X_bout=np.arange(len(records) * 4, dtype=np.float32).reshape(len(records), 4),
            stat_names=["f0_m", "f1_m", "f2_m", "f3_m"],
            base_feature_names=["f0", "f1", "f2", "f3"],
            stat_to_base_idx=np.array([0, 1, 2, 3], dtype=np.int32),
        ),
    )
    bundle = load_cohort_bundle(proj, scope="bookmarks")
    assert bundle.scope == "bookmarks"
    assert len(bundle.feature_matrix.records) == 3
    tags_set = {t for ts in bundle.comment_tags_by_bout for t in ts}
    assert "r2_rare_mining" in tags_set


def test_bookmark_mc_none_present_false_labels_fallback_and_binary_unpredicted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bookmarks honor MC None/present=False, pre-unfragmented labels, and Binary fallback."""
    mc_docs = _label_documents(
        {
            "v_none.mp4": {
                "unfragmented_labels": {
                    "0": {
                        "Startle": [{"start": 10, "end": 18, "present": False}],
                        "None": [{"start": 10, "end": 18, "present": True}],
                    }
                }
            },
            "v_fallback.mp4": {
                "labels": {
                    "0": {
                        "BodyTwitch": [{"start": 20, "end": 28, "present": True}],
                    }
                },
            },
        }
    )
    mc_anns = {
        "v_none.mp4": [
            VideoCommentAnnotation(
                start=11,
                end=15,
                tag="check_none",
                hashtags=("check_none",),
                description="#check_none",
                identity=0,
            )
        ],
        "v_fallback.mp4": [
            VideoCommentAnnotation(
                start=21,
                end=26,
                tag="check_lbl",
                hashtags=("check_lbl",),
                description="#check_lbl",
                identity=0,
            )
        ],
    }

    class _McSm:
        classifier_mode = ClassifierMode.MULTICLASS
        behavior_names = ("BodyTwitch", "Startle")

    class _EmptyPm:
        def load_multiclass_predictions(self, _video: str) -> None:
            return None

        def load_predictions(self, _video: str, _beh: str) -> None:
            return None

    class _McVm:
        videos = ("v_none.mp4", "v_fallback.mp4")

    class _McProj:
        settings_manager = _McSm()
        prediction_manager = _EmptyPm()
        video_manager = _McVm()
        training_label_filter = TRAINING_FILTER

        def label_mismatch(self, _video: str) -> None:
            return None

    monkeypatch.setattr("jabs.continuum.cohort.load_project_annotation_docs", lambda _p: mc_docs)
    monkeypatch.setattr(
        "jabs.continuum.cohort.load_project_comment_annotations",
        lambda _p, docs=None: mc_anns,
    )
    mc_recs = collect_bookmarked_bout_records(cast(Project, _McProj()))
    by_vid = {r.video: r for r in mc_recs}
    assert by_vid["v_none.mp4"].source == "labeled"
    assert by_vid["v_none.mp4"].class_name == "None"
    assert by_vid["v_none.mp4"].is_positive is False
    assert by_vid["v_fallback.mp4"].source == "labeled"
    assert by_vid["v_fallback.mp4"].class_name == "BodyTwitch"
    assert by_vid["v_fallback.mp4"].is_positive is True

    # Binary project with no predictions falls back to Not-<behavior>, is_positive=False
    class _BinSm:
        classifier_mode = ClassifierMode.BINARY
        behavior_names = ("HTR",)

    class _BinVm:
        videos = ("v_unpred.mp4",)

    class _BinProj:
        settings_manager = _BinSm()
        prediction_manager = _EmptyPm()
        video_manager = _BinVm()
        training_label_filter = TRAINING_FILTER

        def label_mismatch(self, _video: str) -> None:
            return None

    bin_docs = _label_documents({"v_unpred.mp4": {"unfragmented_labels": {"0": {}}}})
    bin_anns = {
        "v_unpred.mp4": [
            VideoCommentAnnotation(
                start=5,
                end=9,
                tag="unpred",
                hashtags=("unpred",),
                description="#unpred",
                identity=0,
            )
        ]
    }
    monkeypatch.setattr("jabs.continuum.cohort.load_project_annotation_docs", lambda _p: bin_docs)
    monkeypatch.setattr(
        "jabs.continuum.cohort.load_project_comment_annotations",
        lambda _p, docs=None: bin_anns,
    )
    bin_recs = collect_bookmarked_bout_records(cast(Project, _BinProj()), behavior="HTR")
    assert len(bin_recs) == 1
    assert bin_recs[0].source == "predicted"
    assert bin_recs[0].class_name == "Not-HTR"
    assert bin_recs[0].is_positive is False


def test_real_sample_pose_v6_egocentric_and_peak_motion_smoke() -> None:
    """Real sample_pose_est_v6.h5 opens cleanly through BV peak-motion and egocentric transforms."""
    pose_path = Path(__file__).resolve().parents[1] / "data" / "sample_pose_est_v6.h5"
    assert pose_path.is_file()
    with open_pose_file(pose_path) as pose:
        assert pose.num_frames > 25
        fps = float(getattr(pose, "fps", 30.0) or 30.0)
        anchor = compute_peak_motion_frame(pose, 0, 5, 20, sync_mode="peak_motion", fps=fps)
        assert 5 <= anchor <= 20
        transforms = compute_egocentric_transforms(
            pose,
            0,
            list(range(2, 24)),
            bout_start_frame=5,
            bout_end_frame=20,
            alignment_mode="onset_12h",
            crop_size_px=160.0,
            anchor_frame=anchor,
        )
        assert len(transforms) == 22
        assert any(t.valid for t in transforms)


def test_bookmarks_skip_identityless_and_use_binary_class_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Identity-less bookmarks are skipped; binary bookmarks derive polarity and P(beh) cleanly."""
    docs = _label_documents(
        {
            "v_bin.mp4": {
                "unfragmented_labels": {
                    "0": {"HTR": [{"start": 10, "end": 22, "present": True}]},
                }
            }
        }
    )
    anns = {
        "v_bin.mp4": [
            VideoCommentAnnotation(
                start=2,
                end=6,
                tag="video_note",
                hashtags=("video_note",),
                description="#video_note",
                identity=None,
            ),
            VideoCommentAnnotation(
                start=14,
                end=17,
                tag="check_manual",
                hashtags=("check_manual",),
                description="#check_manual",
                identity=0,
            ),
            VideoCommentAnnotation(
                start=30,
                end=34,
                tag="hard_neg_check",
                hashtags=("hard_neg_check",),
                description="#hard_neg_check",
                identity=0,
            ),
            VideoCommentAnnotation(
                start=45,
                end=49,
                tag="high_pos_check",
                hashtags=("high_pos_check",),
                description="#high_pos_check",
                identity=0,
            ),
        ]
    }
    preds_arr = np.full(60, TrackLabels.Label.NOT_BEHAVIOR.value, dtype=np.int8)
    preds_arr[45:50] = TrackLabels.Label.BEHAVIOR.value
    # High confidence (0.90) on NOT_BEHAVIOR frames => P(HTR) = 0.10, is_positive = False
    conf_arr = np.full(60, 0.90, dtype=np.float32)
    conf_arr[45:50] = 0.88

    class _BinSm:
        classifier_mode = ClassifierMode.BINARY
        behavior_names = ("HTR",)

    class _BinPm:
        def load_predictions(
            self, _video: str, _beh: str
        ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
            return ({0: preds_arr}, {0: conf_arr}, {})

    class _BinVm:
        videos = ("v_bin.mp4",)

    class _BinProj:
        settings_manager = _BinSm()
        prediction_manager = _BinPm()
        video_manager = _BinVm()
        training_label_filter = TRAINING_FILTER

        def label_mismatch(self, _video: str) -> None:
            return None

    monkeypatch.setattr("jabs.continuum.cohort.load_project_annotation_docs", lambda _p: docs)
    monkeypatch.setattr(
        "jabs.continuum.cohort.load_project_comment_annotations",
        lambda _p, docs=None: anns,
    )
    recs = collect_bookmarked_bout_records(cast(Project, _BinProj()), behavior="HTR")
    # Video-wide identity=None annotation was skipped cleanly
    assert len(recs) == 3

    by_start = {r.start_frame: r for r in recs}
    # Manual block bounds [10..22] adopted rather than [14..17] bookmark span
    r_man = by_start[10]
    assert r_man.source == "labeled"
    assert r_man.end_frame == 22
    assert r_man.duration_frames == 13

    # Binary negative span with 0.90 confidence -> Not-HTR and P(HTR) ~= 0.10
    r_neg = by_start[30]
    assert r_neg.source == "predicted"
    assert r_neg.class_name == "Not-HTR"
    assert r_neg.is_positive is False
    assert np.isclose(r_neg.mean_pred_prob, 0.10, atol=1e-5)

    # Binary positive span with 0.88 confidence -> HTR and P(HTR) ~= 0.88
    r_pos = by_start[45]
    assert r_pos.source == "predicted"
    assert r_pos.class_name == "HTR"
    assert r_pos.is_positive is True
    assert np.isclose(r_pos.mean_pred_prob, 0.88, atol=1e-5)
