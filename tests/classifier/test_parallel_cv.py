"""Unit tests for parallel CV execution, worker count resolution, and numpy fast paths."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from jabs.classifier import Classifier, classifier_utils, cross_validation
from jabs.classifier.cross_validation import run_leave_one_group_out_cv
from jabs.core.enums import ClassifierType
from jabs.core.utils.process_pool_manager import (
    MAX_POOL_WORKERS,
    ProcessPoolManager,
    resolve_worker_count,
)


def _reference_clean_features(features: pd.DataFrame, classifier_type: ClassifierType) -> pd.DataFrame:
    if classifier_type in (
        ClassifierType.XGBOOST,
        ClassifierType.CATBOOST,
        ClassifierType.LIGHT_GBM,
        ClassifierType.HIST_GRADIENT_BOOSTING,
        ClassifierType.CALIBRATED_ENSEMBLE,
    ):
        return features.replace([np.inf, -np.inf], np.nan)
    return features.replace([np.inf, -np.inf], 0).fillna(0)


def _reference_augment_symmetric(
    features: pd.DataFrame, labels: np.ndarray, random_str: str = "ASygRQDZJD"
) -> tuple[pd.DataFrame, np.ndarray]:
    import re

    lowercase_features = [str(x).lower() for x in features.columns.to_list()]
    reflected = features.columns.to_list()
    for i in range(len(lowercase_features)):
        reflected_feature = re.sub(r"left", random_str, lowercase_features[i])
        reflected_feature = re.sub(r"right", "left", reflected_feature)
        reflected_feature = re.sub(random_str, "right", reflected_feature)
        if reflected_feature in lowercase_features:
            reflected[lowercase_features.index(reflected_feature)] = features.columns[i]
    dup = features.copy()
    dup.columns = reflected
    return pd.concat([features, dup]), np.concatenate([labels, labels])


def test_resolve_worker_count_prefers_slurm_cpus_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_worker_count respects SLURM_CPUS_PER_TASK, explicit n_jobs, and max_cap."""
    assert resolve_worker_count(12) == 12
    assert resolve_worker_count(12, max_cap=6) == 6
    assert resolve_worker_count(1, max_cap=6) == 1

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "28")
    assert resolve_worker_count(-1) == 28
    assert resolve_worker_count(None) == 28
    assert resolve_worker_count(-1, max_cap=16) == 16

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "not-an-int")
    assert resolve_worker_count(-1) >= 1


def test_process_pool_manager_respects_cap_to_default() -> None:
    """ProcessPoolManager caps GUI pools at MAX_POOL_WORKERS unless cap_to_default=False."""
    default_pool = ProcessPoolManager(max_workers=24)
    assert default_pool.max_workers <= MAX_POOL_WORKERS
    assert default_pool._executor is None

    cli_pool = ProcessPoolManager(max_workers=24, cap_to_default=False)
    assert cli_pool.max_workers == 24
    assert cli_pool._executor is None


@pytest.mark.parametrize(
    "clf_type",
    [ClassifierType.LIGHT_GBM, ClassifierType.RANDOM_FOREST],
)
@pytest.mark.parametrize("mixed_dtypes", [False, True])
def test_clean_features_fast_paths_match_pandas_reference(
    clf_type: ClassifierType, mixed_dtypes: bool
) -> None:
    """clean_features fast numpy paths produce identical frames to pandas replace/fillna."""
    data: dict[str, object] = {
        "a": [1.0, np.inf, -np.inf, np.nan],
        "b": [0.5, -2.0, np.nan, 4.0],
    }
    if mixed_dtypes:
        data["flag"] = pd.array([0, 1, 0, 1], dtype="uint16")
    df = pd.DataFrame(data, index=[10, 11, 12, 13])

    out = classifier_utils.clean_features(df, clf_type)
    ref = _reference_clean_features(df, clf_type)
    pd.testing.assert_frame_equal(out, ref)

    clean_only = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    pd.testing.assert_frame_equal(
        classifier_utils.clean_features(clean_only, clf_type),
        _reference_clean_features(clean_only, clf_type),
    )


@pytest.mark.parametrize("mixed_dtypes", [False, True])
def test_augment_symmetric_fast_path_matches_pandas_reference(mixed_dtypes: bool) -> None:
    """augment_symmetric L<->R numpy fast path matches reference pandas concat."""
    rng = np.random.default_rng(7)
    data: dict[str, object] = {
        "left_ear": rng.normal(size=12),
        "nose": rng.normal(size=12),
        "right_ear": rng.normal(size=12),
        "LEFT_PAW": rng.normal(size=12),
        "RIGHT_PAW": rng.normal(size=12),
    }
    if mixed_dtypes:
        data["pose_id"] = pd.array(np.arange(12, dtype=np.uint16), dtype="uint16")
    df = pd.DataFrame(data, index=np.arange(100, 112))
    labels = np.array([0, 1] * 6, dtype=np.int8)

    aug_x, aug_y = classifier_utils.augment_symmetric(df, labels)
    ref_x, ref_y = _reference_augment_symmetric(df, labels)

    pd.testing.assert_frame_equal(aug_x, ref_x)
    np.testing.assert_array_equal(aug_y, ref_y)


def test_run_leave_one_group_out_cv_parallel_matches_sequential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent multi-fold LOGO CV produces the exact same fold metrics as sequential."""
    rng = np.random.default_rng(42)
    n_per_group = 60
    rows_pf = []
    rows_win = []
    labels_list = []
    groups_list = []
    group_mapping = {}

    for g in range(3):
        y_g = np.array([0] * 30 + [1] * 30, dtype=np.int8)
        sig = np.where(y_g == 1, 2.5, -2.5)
        rows_pf.append(
            pd.DataFrame(
                {
                    "left_speed": sig + rng.normal(scale=0.1, size=n_per_group),
                    "right_speed": sig + rng.normal(scale=0.1, size=n_per_group),
                    "body_len": 10.0 + y_g + rng.normal(scale=0.05, size=n_per_group),
                }
            )
        )
        rows_win.append(
            pd.DataFrame({"win_speed_mean": sig + rng.normal(scale=0.1, size=n_per_group)})
        )
        labels_list.append(y_g)
        groups_list.append(np.full(n_per_group, g, dtype=np.int64))
        group_mapping[g] = {"video": f"vid_{g}.mp4", "identity": 0}

    features = {
        "per_frame": pd.concat(rows_pf, ignore_index=True),
        "window": pd.concat(rows_win, ignore_index=True),
        "labels": np.concatenate(labels_list),
        "groups": np.concatenate(groups_list),
    }
    project = SimpleNamespace(
        settings_manager=SimpleNamespace(
            get_behavior=lambda _b: {
                "window_size": 2,
                "balance_labels": False,
                "symmetric_behavior": True,
            }
        )
    )

    random.seed(1234)
    seq_clf = Classifier(classifier=ClassifierType.RANDOM_FOREST, n_jobs=1)
    seq_res = run_leave_one_group_out_cv(
        classifier=seq_clf,
        project=project,
        features=features,
        group_mapping=group_mapping,
        behavior="Walk",
        k=3,
    )

    monkeypatch.setattr(cross_validation, "resolve_worker_count", lambda _n: 12)
    random.seed(1234)
    par_clf = Classifier(classifier=ClassifierType.RANDOM_FOREST, n_jobs=8)
    par_res = run_leave_one_group_out_cv(
        classifier=par_clf,
        project=project,
        features=features,
        group_mapping=group_mapping,
        behavior="Walk",
        k=3,
    )

    assert [r.iteration for r in seq_res] == [1, 2, 3]
    assert [r.iteration for r in par_res] == [1, 2, 3]
    assert [r.test_label for r in par_res] == [r.test_label for r in seq_res]
    for s, p in zip(seq_res, par_res, strict=True):
        assert p.accuracy == pytest.approx(s.accuracy)
        assert p.f1_behavior == pytest.approx(s.f1_behavior)
        np.testing.assert_array_equal(p.confusion_matrix, s.confusion_matrix)


def test_iter_valid_logo_split_indices_excludes_training_groups_and_validates() -> None:
    """iter_valid_logo_split_indices drops excluded_groups from training and validates args."""
    labels = np.array([0, 1] * 90, dtype=np.int8)
    groups = np.repeat(np.array([0, 1, 2], dtype=np.int64), 60)

    with pytest.raises(ValueError, match="min_test_classes"):
        list(classifier_utils.iter_valid_logo_split_indices(len(labels), labels, groups, min_test_classes=0))

    with pytest.raises(ValueError, match="unable to split data"):
        list(
            classifier_utils.iter_valid_logo_split_indices(
                len(labels), labels, groups, excluded_groups={0, 1, 2}
            )
        )

    splits = list(
        classifier_utils.iter_valid_logo_split_indices(
            len(labels), labels, groups, excluded_groups={2}
        )
    )
    assert {int(tg) for _, _, tg in splits} == {0, 1, 2}
    for tr_idx, te_idx, tg in splits:
        assert not np.any(groups[tr_idx] == 2)
        assert np.all(groups[te_idx] == tg)


def test_jabs_lightgbm_wrapper_force_col_wise_wide_matrix_threshold() -> None:
    """JabsLightGBMWrapper enables force_col_wise only for wide (>= 512 cols) multi-threaded fits."""
    from jabs.classifier.factories import JabsLightGBMWrapper

    rng = np.random.default_rng(19)
    y = np.array([0, 1] * 25, dtype=np.int8)
    X_wide = pd.DataFrame(rng.normal(size=(50, 520)).astype(np.float32))
    X_narrow = pd.DataFrame(rng.normal(size=(50, 32)).astype(np.float32))

    w_wide_mt = JabsLightGBMWrapper(n_jobs=4, n_estimators=5, num_leaves=4, random_state=42)
    assert "force_col_wise" not in w_wide_mt.get_params()
    w_wide_mt.fit(X_wide, y)
    assert w_wide_mt._model_.get_params()["force_col_wise"] is True

    w_wide_1t = JabsLightGBMWrapper(n_jobs=1, n_estimators=5, num_leaves=4, random_state=42)
    w_wide_1t.fit(X_wide, y)
    assert w_wide_1t._model_.get_params()["force_col_wise"] is False

    w_narrow_mt = JabsLightGBMWrapper(n_jobs=4, n_estimators=5, num_leaves=4, random_state=42)
    w_narrow_mt.fit(X_narrow, y)
    assert w_narrow_mt._model_.get_params()["force_col_wise"] is False


def test_evaluate_group_with_postprocessing_main_thread_prefetch_vs_worker_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Main-thread calls prefetch across videos; nested worker threads fall back sequentially."""
    import threading

    from jabs.behavior.postprocessing import PostprocessingPipeline
    from jabs.classifier.cv_postprocessing import evaluate_group_with_postprocessing
    from jabs.core.enums import CacheFormat
    from jabs.feature_extraction import IdentityFeatures as RealIdentityFeatures
    from jabs.project.track_labels import TrackLabels

    n_frames = 8
    y_by_vid = {
        "v0.avi": np.array([1, 1, 0, 0, -1, -1, 1, 0], dtype=np.int8),
        "v1.avi": np.array([0, 0, 1, 1, -1, -1, 0, 1], dtype=np.int8),
    }

    class _FakePool:
        max_workers = 4

        def __init__(self):
            self.submit_calls = 0

        def submit(self, fn, job):
            self.submit_calls += 1
            fut = SimpleNamespace(result=lambda: fn(job))
            return fut

    class _FakeAnnotationStore:
        @staticmethod
        def has_document(_video: str) -> bool:
            return True

        @staticmethod
        def ensure_local(video: str):
            return tmp_path / f"{video}.json"

    class _FakePose:
        num_frames = n_frames
        fps = 30

        def __init__(self):
            self.identities = [0]

        @staticmethod
        def identity_mask(_ident: int) -> np.ndarray:
            return np.ones(n_frames, dtype=np.uint8)

    class _FakeTrackLabels:
        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def labels_masked_to_identity(self, _mask: np.ndarray) -> np.ndarray:
            return self._arr.copy()

    class _FakeVideoLabels:
        def __init__(self, vid: str):
            self._vid = vid

        def get_track_labels(self, _ident: str, _beh: str) -> _FakeTrackLabels:
            return _FakeTrackLabels(y_by_vid[self._vid])

    def _fake_if_init(self, video: str, *_a, **_kw) -> None:
        self._vid = video

    def _fake_if_get_features(self, _w: int) -> dict:
        sig = np.where(y_by_vid[self._vid] == int(TrackLabels.Label.BEHAVIOR), 2.0, -2.0)
        return {
            "per_frame": {"sig": sig.astype(np.float32)},
            "window": {"wsig": sig.astype(np.float32)},
            "frame_indexes": np.arange(n_frames, dtype=np.int64),
        }

    class _FakeClf:
        @staticmethod
        def combine_data(per_frame_features: pd.DataFrame, window_features: pd.DataFrame) -> pd.DataFrame:
            return pd.concat([per_frame_features, window_features], axis=1)

        @staticmethod
        def predict_proba(data: pd.DataFrame, _frame_idx: np.ndarray) -> np.ndarray:
            pos = (data["sig"].to_numpy() > 0).astype(np.float32)
            return np.column_stack([1.0 - pos, pos]).astype(np.float32)

        @staticmethod
        def derive_predictions(probs: np.ndarray):
            pred = np.argmax(probs, axis=1).astype(np.int8)
            conf = np.max(probs, axis=1).astype(np.float32)
            return pred, conf

    fake_pool = _FakePool()
    fake_proj = SimpleNamespace(
        _process_pool=fake_pool,
        _annotation_store=_FakeAnnotationStore(),
        project_paths=SimpleNamespace(cache_dir=tmp_path / "cache"),
        feature_dir=tmp_path / "features",
        cache_format=CacheFormat.PARQUET,
        video_manager=SimpleNamespace(
            get_cached_pose_path=lambda v: tmp_path / f"{v}.h5",
            video_path=lambda v: tmp_path / v,
            load_video_labels=lambda v, _p: _FakeVideoLabels(v),
        ),
        load_pose_est=lambda _p: _FakePose(),
    )

    monkeypatch.setattr("jabs.project.parallel_workers.read_document", lambda p: {"file": p.name})
    monkeypatch.setattr("jabs.project.parallel_workers.open_pose_file", lambda *_a: _FakePose())
    monkeypatch.setattr(
        "jabs.project.parallel_workers.VideoLabels.load",
        lambda doc, _pose: _FakeVideoLabels(doc["file"].replace(".json", "")),
    )
    monkeypatch.setattr(RealIdentityFeatures, "__init__", _fake_if_init)
    monkeypatch.setattr(RealIdentityFeatures, "get_features", _fake_if_get_features)

    members = [("v0.avi", 0), ("v1.avi", 0)]
    pipe = PostprocessingPipeline([])

    # Sequential path (no pool)
    fake_proj._process_pool = None
    seq_eval = evaluate_group_with_postprocessing(
        _FakeClf(), fake_proj, "Walk", members, pipe, {"window_size": 2}, 2
    )

    # Main-thread prefetch path (uses pool.submit once per video)
    fake_proj._process_pool = fake_pool
    par_eval = evaluate_group_with_postprocessing(
        _FakeClf(), fake_proj, "Walk", members, pipe, {"window_size": 2}, 2
    )
    assert fake_pool.submit_calls == 2
    assert par_eval is not None and seq_eval is not None
    np.testing.assert_array_equal(par_eval.truth, seq_eval.truth)
    np.testing.assert_array_equal(par_eval.raw, seq_eval.raw)
    np.testing.assert_array_equal(par_eval.postprocessed, seq_eval.postprocessed)

    # Nested worker thread fallback (0 pool.submit calls)
    fake_pool.submit_calls = 0
    thread_evals: list[object] = []

    def _run_in_thread() -> None:
        thread_evals.append(
            evaluate_group_with_postprocessing(
                _FakeClf(), fake_proj, "Walk", members, pipe, {"window_size": 2}, 2
            )
        )

    t = threading.Thread(target=_run_in_thread)
    t.start()
    t.join()
    assert fake_pool.submit_calls == 0
    assert len(thread_evals) == 1 and thread_evals[0] is not None
    np.testing.assert_array_equal(thread_evals[0].postprocessed, seq_eval.postprocessed)


def test_run_leave_one_group_out_cv_parallel_with_postprocessing_and_multiclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parallel CV matches sequential for both binary+postprocessing and multi-class modes."""
    from jabs.classifier import MultiClassClassifier
    from jabs.classifier.cv_postprocessing import FoldPostprocessingEvaluation
    from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

    rng = np.random.default_rng(77)
    n_per_group = 60
    rows_pf = []
    rows_win = []
    labels_bin = []
    walk_arrs = []
    run_arrs = []
    none_arrs = []
    groups = []
    group_mapping = {}

    for g in range(3):
        yb = np.array([0] * 30 + [1] * 30, dtype=np.int8)
        ym_w = np.array([1] * 20 + [0] * 40, dtype=np.int8)
        ym_r = np.array([0] * 20 + [1] * 20 + [0] * 20, dtype=np.int8)
        ym_n = np.array([0] * 40 + [1] * 20, dtype=np.int8)
        sig = np.where(yb == 1, 2.0, -2.0) + ym_w * 3.0 - ym_r * 3.0
        rows_pf.append(pd.DataFrame({"s1": sig + rng.normal(scale=0.1, size=n_per_group)}))
        rows_win.append(pd.DataFrame({"w1": sig + rng.normal(scale=0.1, size=n_per_group)}))
        labels_bin.append(yb)
        walk_arrs.append(ym_w)
        run_arrs.append(ym_r)
        none_arrs.append(ym_n)
        groups.append(np.full(n_per_group, g, dtype=np.int64))
        group_mapping[g] = {"video": f"vid_{g}.mp4", "identity": 0, "members": [(f"vid_{g}.mp4", 0)]}

    pf_df = pd.concat(rows_pf, ignore_index=True)
    win_df = pd.concat(rows_win, ignore_index=True)
    grp_arr = np.concatenate(groups)

    bin_features = {
        "per_frame": pf_df,
        "window": win_df,
        "labels": np.concatenate(labels_bin),
        "groups": grp_arr,
    }
    project = SimpleNamespace(
        settings_manager=SimpleNamespace(
            get_behavior=lambda _b: {
                "window_size": 2,
                "balance_labels": False,
                "symmetric_behavior": False,
            },
            postprocessing_config=lambda _b: [
                {"stage_name": "BoutDurationFilterStage", "enabled": True, "parameters": {"min_duration": 3}}
            ],
        )
    )

    def _fake_eval_pp(
        *,
        classifier,
        project,
        behavior,
        members,
        pipeline,
        behavior_settings,
        window_size,
        **_kw,
    ):
        vid = members[0][0]
        gid = int(vid.split("_")[1].split(".")[0])
        mask = grp_arr == gid
        x_test = classifier.combine_data(pf_df[mask], win_df[mask])
        probs = classifier.predict_proba(x_test)
        preds, conf = classifier.derive_predictions(probs)
        return FoldPostprocessingEvaluation(
            truth=bin_features["labels"][mask],
            raw=preds,
            postprocessed=pipeline.run(preds, conf),
        )

    monkeypatch.setattr(cross_validation, "evaluate_group_with_postprocessing", _fake_eval_pp)

    random.seed(99)
    seq_bin = run_leave_one_group_out_cv(
        classifier=Classifier(classifier=ClassifierType.RANDOM_FOREST, n_jobs=1),
        project=project,
        features=bin_features,
        group_mapping=group_mapping,
        behavior="Walk",
        k=3,
        evaluate_postprocessing=True,
    )
    monkeypatch.setattr(cross_validation, "resolve_worker_count", lambda _n: 16)
    random.seed(99)
    par_bin = run_leave_one_group_out_cv(
        classifier=Classifier(classifier=ClassifierType.RANDOM_FOREST, n_jobs=12),
        project=project,
        features=bin_features,
        group_mapping=group_mapping,
        behavior="Walk",
        k=3,
        evaluate_postprocessing=True,
    )
    for s, p in zip(seq_bin, par_bin, strict=True):
        assert p.postprocessed is not None and s.postprocessed is not None
        assert p.postprocessed.consistency_warning is None
        assert p.postprocessed.accuracy == pytest.approx(s.postprocessed.accuracy)
        assert p.postprocessed.f1_behavior == pytest.approx(s.postprocessed.f1_behavior)

    mc_features = {
        "per_frame": pf_df,
        "window": win_df,
        "labels_by_behavior": {
            MULTICLASS_NONE_BEHAVIOR: np.concatenate(none_arrs),
            "Walk": np.concatenate(walk_arrs),
            "Run": np.concatenate(run_arrs),
        },
        "groups": grp_arr,
    }
    mc_project = SimpleNamespace(
        settings_manager=SimpleNamespace(
            behavior_names=["Walk", "Run"],
            get_behavior=lambda _b: {
                "window_size": 2,
                "balance_labels": False,
                "symmetric_behavior": False,
            },
        ),
        get_project_defaults=lambda: {
            "window_size": 2,
            "balance_labels": False,
            "symmetric_behavior": False,
        },
    )

    monkeypatch.setattr(cross_validation, "resolve_worker_count", lambda _n: 1)
    random.seed(101)
    seq_mc = run_leave_one_group_out_cv(
        classifier=MultiClassClassifier(["Walk", "Run"], classifier_type=ClassifierType.RANDOM_FOREST, n_jobs=1),
        project=mc_project,
        features=mc_features,
        group_mapping=group_mapping,
        behavior="multiclass",
        k=3,
    )
    monkeypatch.setattr(cross_validation, "resolve_worker_count", lambda _n: 16)
    random.seed(101)
    par_mc = run_leave_one_group_out_cv(
        classifier=MultiClassClassifier(["Walk", "Run"], classifier_type=ClassifierType.RANDOM_FOREST, n_jobs=12),
        project=mc_project,
        features=mc_features,
        group_mapping=group_mapping,
        behavior="multiclass",
        k=3,
    )
    assert [r.iteration for r in seq_mc] == [1, 2, 3]
    assert [r.iteration for r in par_mc] == [1, 2, 3]
    assert [r.test_label for r in par_mc] == [r.test_label for r in seq_mc]
    for s, p in zip(seq_mc, par_mc, strict=True):
        assert p.accuracy == pytest.approx(s.accuracy)
        assert p.f1_macro == pytest.approx(s.f1_macro)
        np.testing.assert_array_equal(p.confusion_matrix, s.confusion_matrix)
