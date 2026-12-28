"""Tests for built-in HistGradientBoostingClassifier support in JABS."""

import logging
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import threadpoolctl
from click.testing import CliRunner
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import NotFittedError

import jabs.scripts.cli.cli as cli_module
import jabs.scripts.cli.cross_validation as cv_module
from jabs.classifier import Classifier, MultiClassClassifier, classifier_utils, factories
from jabs.classifier.cross_validation import run_leave_one_group_out_cv
from jabs.core.constants import FINAL_TRAIN_SEED, MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    ClassifierMode,
    ClassifierType,
    CrossValidationGroupingStrategy,
    ProjectDistanceUnit,
)
from jabs.project import TrackLabels, export_training_data
from jabs.scripts import classify
from jabs.scripts.cli.cli import cli

_FEATURE_NAMES = [
    "base_features angle NOSE-BASE_NECK-CENTER_SPINE",
    "base_features window 5 mean speed",
    "social_features closest distance",
]


def _make_binary_training_data(seed: int = 0) -> dict[str, object]:
    """Create separable binary training arrays containing NaNs and infinities."""
    rng = np.random.default_rng(seed)
    n_pos = 40
    n_neg = 40
    pos = rng.normal(loc=2.0, scale=0.5, size=(n_pos, len(_FEATURE_NAMES)))
    neg = rng.normal(loc=-2.0, scale=0.5, size=(n_neg, len(_FEATURE_NAMES)))
    data = np.vstack([pos, neg])
    df = pd.DataFrame(data, columns=_FEATURE_NAMES)
    df.iloc[0, 0] = np.nan
    df.iloc[1, 1] = np.inf
    df.iloc[-1, 2] = -np.inf
    labels = np.array(
        [TrackLabels.Label.BEHAVIOR] * n_pos + [TrackLabels.Label.NOT_BEHAVIOR] * n_neg,
        dtype=np.int8,
    )
    return {
        "per_frame": df.iloc[:, :2],
        "window": df.iloc[:, 2:],
        "training_data": df,
        "training_labels": labels,
        "feature_names": list(_FEATURE_NAMES),
    }


def _make_multiclass_training_data(
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, npt.NDArray[np.int8]]]:
    """Create separable 3-class (None + 2 behaviors) features with NaNs."""
    rng = np.random.default_rng(seed)
    n_per_class = 40
    n = n_per_class * 3
    centers = [0.0, 3.0, -3.0]
    blocks = [rng.normal(loc=c, scale=0.4, size=(n_per_class, 3)) for c in centers]
    df = pd.DataFrame(np.vstack(blocks), columns=_FEATURE_NAMES)
    df.iloc[2, 0] = np.nan
    df.iloc[25, 1] = np.nan

    running = np.full(n, TrackLabels.Label.NONE, dtype=np.int8)
    grooming = np.full(n, TrackLabels.Label.NONE, dtype=np.int8)
    none_beh = np.full(n, TrackLabels.Label.NONE, dtype=np.int8)
    none_beh[0:n_per_class] = TrackLabels.Label.BEHAVIOR
    running[n_per_class : 2 * n_per_class] = TrackLabels.Label.BEHAVIOR
    grooming[2 * n_per_class :] = TrackLabels.Label.BEHAVIOR

    return (
        df.iloc[:, :2],
        df.iloc[:, 2:],
        {
            MULTICLASS_NONE_BEHAVIOR: none_beh,
            "running": running,
            "grooming": grooming,
        },
    )


class TestHistGradientBoostingFactory:
    """Verify enum registration, factory wiring, and unconditional availability."""

    def test_enum_value_and_unconditional_support(self) -> None:
        """HIST_GRADIENT_BOOSTING is always offered in both binary and multi-class modes."""
        assert ClassifierType.HIST_GRADIENT_BOOSTING.value == "HistGradientBoosting"
        for multiclass in (False, True):
            supported = factories.supported_classifier_types(multiclass=multiclass)
            assert ClassifierType.HIST_GRADIENT_BOOSTING in supported

        assert ClassifierType.HIST_GRADIENT_BOOSTING in Classifier().classifier_choices()
        assert (
            ClassifierType.HIST_GRADIENT_BOOSTING
            in MultiClassClassifier(["running", "grooming"]).classifier_choices()
        )

    def test_factory_constructs_default_sklearn_estimator(self) -> None:
        """Factory constructs HistGradientBoostingClassifier with early stopping disabled."""
        for multiclass in (False, True):
            factory = factories.get_factory(
                ClassifierType.HIST_GRADIENT_BOOSTING, multiclass=multiclass
            )
            assert factory is factories.make_hist_gradient_boosting
            estimator = factory(n_jobs=8, random_seed=17)
            assert isinstance(estimator, HistGradientBoostingClassifier)
            assert estimator.random_state == 17
            assert estimator.early_stopping is False

    def test_supports_feature_importance_property_reflects_estimator_capability(self) -> None:
        """supports_feature_importance inspects the estimator rather than hardcoding types."""
        for ct in factories.supported_classifier_types(multiclass=False):
            clf = Classifier(classifier=ct)
            expected = ct != ClassifierType.HIST_GRADIENT_BOOSTING
            assert clf.supports_feature_importance is expected

        for ct in factories.supported_classifier_types(multiclass=True):
            mc = MultiClassClassifier(["running", "grooming"], classifier_type=ct)
            expected = ct != ClassifierType.HIST_GRADIENT_BOOSTING
            assert mc.supports_feature_importance is expected

        # Verify descriptor-raising unfitted estimators (e.g., XGBoost/LightGBM semantics)
        # and post-fit instance attributes are both handled without hardcoding ClassifierType.
        class _UnfittedPropertyEstimator:
            @property
            def feature_importances_(self) -> npt.NDArray[np.float64]:
                raise NotFittedError("not fitted yet")

        class _PostFitOnlyEstimator:
            pass

        clf_unfitted = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING)
        with mock.patch.object(
            clf_unfitted, "_create_classifier", return_value=_UnfittedPropertyEstimator()
        ):
            assert clf_unfitted.supports_feature_importance is True

        clf_postfit = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING)
        fitted_est = _PostFitOnlyEstimator()
        fitted_est.feature_importances_ = np.array([1.0])  # type: ignore[attr-defined]
        clf_postfit._classifier = fitted_est
        with mock.patch.object(
            clf_postfit, "_create_classifier", return_value=_PostFitOnlyEstimator()
        ):
            assert clf_postfit.supports_feature_importance is True

    def test_hist_gradient_boosting_respects_n_jobs_openmp_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Positive/negative n_jobs cap OpenMP threads during fit/predict and restore on exit."""
        observed_limits: list[tuple[int | str | None, str | None]] = []
        observed_pool_threads: list[int] = []
        restored_pool_threads: list[list[int]] = []
        real_threadpool_limits = threadpoolctl.threadpool_limits

        def _openmp_threads() -> list[int]:
            return [
                int(info["num_threads"])
                for info in threadpoolctl.threadpool_info()
                if info.get("user_api") == "openmp"
            ]

        @contextmanager
        def recording_threadpool_limits(limits=None, user_api=None):
            observed_limits.append((limits, user_api))
            with real_threadpool_limits(limits=limits, user_api=user_api) as ctx:
                observed_pool_threads.extend(_openmp_threads())
                yield ctx
            restored_pool_threads.append(_openmp_threads())

        monkeypatch.setattr(threadpoolctl, "threadpool_limits", recording_threadpool_limits)

        baseline_openmp = _openmp_threads()
        payload = _make_binary_training_data(seed=17)
        clf = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING, n_jobs=1)
        clf.set_dict_settings({"balance_labels": False, "symmetric_behavior": False})
        clf.train(payload, random_seed=42)
        test_df: pd.DataFrame = payload["training_data"]  # type: ignore[assignment]
        _ = clf.predict(test_df)
        _ = clf.predict_proba(test_df)

        assert observed_limits == [(1, "openmp"), (1, "openmp"), (1, "openmp")]
        assert all(t <= 1 for t in observed_pool_threads)
        if baseline_openmp:
            assert restored_pool_threads[-1] == baseline_openmp

        observed_limits.clear()
        observed_pool_threads.clear()
        per_frame, window, labels_by_behavior = _make_multiclass_training_data(seed=19)
        mc = MultiClassClassifier(
            ["running", "grooming"],
            classifier_type=ClassifierType.HIST_GRADIENT_BOOSTING,
            n_jobs=2,
        )
        mc.train(
            {
                "per_frame": per_frame,
                "window": window,
                "labels_by_behavior": labels_by_behavior,
            },
            random_seed=42,
        )
        combined = pd.concat([per_frame, window], axis=1)
        _ = mc.predict(combined)
        _ = mc.predict_proba(combined)

        assert observed_limits == [(2, "openmp"), (2, "openmp"), (2, "openmp")]
        assert all(t <= 2 for t in observed_pool_threads)

        observed_limits.clear()
        for unbounded_jobs in (-1, 0):
            unbounded = Classifier(
                classifier=ClassifierType.HIST_GRADIENT_BOOSTING, n_jobs=unbounded_jobs
            )
            unbounded.set_dict_settings({"balance_labels": False, "symmetric_behavior": False})
            unbounded.train(payload, random_seed=42)
        assert observed_limits == []

        expected_minus_two = joblib.effective_n_jobs(-2)
        neg_clf = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING, n_jobs=-2)
        neg_clf.set_dict_settings({"balance_labels": False, "symmetric_behavior": False})
        neg_clf.train(payload, random_seed=42)
        assert observed_limits == [(expected_minus_two, "openmp")]

    def test_clean_features_preserves_nan_and_converts_inf(self) -> None:
        """HistGradientBoosting handles NaN natively so only infinities become NaN."""
        features = pd.DataFrame({"a": [1.5, np.nan, np.inf, -np.inf]})
        cleaned = classifier_utils.clean_features(features, ClassifierType.HIST_GRADIENT_BOOSTING)
        assert cleaned["a"].iloc[0] == pytest.approx(1.5)
        assert cleaned["a"].isna().tolist() == [False, True, True, True]


class TestBinaryHistGradientBoosting:
    """End-to-end binary Classifier tests with HistGradientBoosting."""

    def test_train_predict_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Binary train, predict, feature reordering, NaN handling, and pickle round-trip work."""
        payload = _make_binary_training_data(seed=7)
        clf = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING, n_jobs=-1)
        clf.behavior_name = "Grooming"
        clf.set_dict_settings({"balance_labels": False, "symmetric_behavior": False})
        clf.train(payload, random_seed=42)

        assert clf.classifier_name == "HistGradientBoosting"
        assert clf.behavior_name == "Grooming"
        assert clf.feature_names == _FEATURE_NAMES

        test_df = payload["training_data"].copy()
        reordered = test_df[list(reversed(_FEATURE_NAMES))].copy()
        reordered["extra_unused_col"] = 999.0

        preds = clf.predict(reordered)
        probs = clf.predict_proba(reordered)

        assert preds.shape == (len(test_df),)
        assert set(np.unique(preds)).issubset({0, 1})
        assert probs.shape == (len(test_df), 2)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert (preds == 1).sum() > 25
        assert (preds == 0).sum() > 25

        save_path = tmp_path / "histgb_binary.pickle"
        clf.save(save_path)
        loaded = Classifier.from_pickle(save_path)

        assert loaded.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
        assert loaded.classifier_name == "HistGradientBoosting"
        assert loaded.behavior_name == "Grooming"
        np.testing.assert_array_equal(loaded.predict(reordered), preds)
        np.testing.assert_allclose(loaded.predict_proba(reordered), probs)

    def test_feature_importance_returns_empty_and_logs_clear_note(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Missing feature_importances_ returns [] and logs an informative note."""
        payload = _make_binary_training_data(seed=3)
        clf = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING)
        clf.set_dict_settings({"balance_labels": False, "symmetric_behavior": False})
        clf.train(payload, random_seed=0)

        assert clf.get_feature_importance() == []
        with caplog.at_level(logging.INFO, logger="jabs.classifier.classifier"):
            clf.print_feature_importance()
        assert "Feature importances are not available for HistGradientBoosting." in caplog.text

    def test_cross_validate_logo(self) -> None:
        """Leave-one-group-out cross-validation runs cleanly and preserves empty top_features."""
        payload = _make_binary_training_data(seed=11)
        per_frame = payload["per_frame"]
        window = payload["window"]
        labels = payload["training_labels"]
        groups = np.tile([0, 1], len(labels) // 2).astype(np.int32)

        fake_project = mock.Mock()
        fake_project.settings_manager.get_behavior.return_value = {
            "balance_labels": False,
            "symmetric_behavior": False,
        }
        group_mapping = {
            0: {"video": "v0.mp4", "identity": "0"},
            1: {"video": "v1.mp4", "identity": "0"},
        }

        clf = Classifier(classifier=ClassifierType.HIST_GRADIENT_BOOSTING)
        results = run_leave_one_group_out_cv(
            classifier=clf,
            project=fake_project,
            features={
                "per_frame": per_frame,
                "window": window,
                "labels": labels,
                "groups": groups,
            },
            group_mapping=group_mapping,
            behavior="Grooming",
            k=2,
        )

        assert len(results) == 2
        for res in results:
            assert 0.0 <= res.accuracy <= 1.0
            assert 0.0 <= res.f1_behavior <= 1.0
            assert res.top_features == []

    def test_from_training_file_roundtrip(self, tmp_path: Path) -> None:
        """Exporting and loading a training HDF5 file specifying HistGradientBoosting works."""
        payload = _make_binary_training_data(seed=19)
        per_frame: pd.DataFrame = payload["per_frame"]  # type: ignore[assignment]
        window: pd.DataFrame = payload["window"]  # type: ignore[assignment]
        labels: npt.NDArray[np.int8] = payload["training_labels"]  # type: ignore[assignment]
        groups = np.tile([0, 1], len(labels) // 2).astype(np.int32)

        project = mock.MagicMock()
        project.dir = tmp_path
        project.get_labeled_features.return_value = (
            {
                "per_frame": per_frame,
                "window": window,
                "labels": labels,
                "groups": groups,
            },
            {
                0: {"video": "v0.mp4", "identity": 0},
                1: {"video": "v1.mp4", "identity": 0},
            },
        )
        project.settings_manager = SimpleNamespace(
            get_behavior=lambda _b: {
                "window_size": 5,
                "balance_labels": False,
                "symmetric_behavior": False,
                "cm_units": False,
            }
        )

        training_h5 = export_training_data(
            project,
            "Grooming",
            frozenset(),
            ClassifierType.HIST_GRADIENT_BOOSTING,
        )

        clf = Classifier.from_training_file(training_h5)
        assert clf.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
        assert clf.behavior_name == "Grooming"
        assert clf._classifier is not None
        df: pd.DataFrame = payload["training_data"]  # type: ignore[assignment]
        preds = clf.predict(df)
        assert preds.shape == (len(df),)


class TestMultiClassHistGradientBoosting:
    """End-to-end MultiClassClassifier tests with HistGradientBoosting."""

    def test_multiclass_train_predict_cv_and_pickle_roundtrip(self, tmp_path: Path) -> None:
        """MultiClassClassifier supports HistGradientBoosting across train, CV, and save/load."""
        per_frame, window, labels_by_behavior = _make_multiclass_training_data(seed=5)
        clf = MultiClassClassifier(
            ["running", "grooming"],
            classifier_type=ClassifierType.HIST_GRADIENT_BOOSTING,
            n_jobs=-1,
        )
        clf.train(
            {
                "per_frame": per_frame,
                "window": window,
                "labels_by_behavior": labels_by_behavior,
            },
            random_seed=42,
        )

        combined = pd.concat([per_frame, window], axis=1)
        reordered = combined[list(reversed(_FEATURE_NAMES))]
        probs = clf.predict_proba(reordered)
        preds = clf.predict(reordered)

        assert probs.shape == (len(combined), 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert set(np.unique(preds)).issubset({0, 1, 2})
        assert clf.get_feature_importance() == []

        save_path = tmp_path / "histgb_multiclass.pickle"
        clf.save(save_path)
        loaded = MultiClassClassifier.from_pickle(save_path)
        assert loaded.classifier_type == ClassifierType.HIST_GRADIENT_BOOSTING
        assert loaded.behavior_names == ["running", "grooming"]
        np.testing.assert_array_equal(loaded.predict(reordered), preds)

        groups = np.array([i % 2 for i in range(len(combined))], dtype=np.int32)
        fake_project = mock.Mock()
        fake_project.get_project_defaults.return_value = {
            "balance_labels": False,
            "symmetric_behavior": False,
        }
        group_mapping = {
            0: {"video": "v0.mp4", "identity": "0"},
            1: {"video": "v1.mp4", "identity": "0"},
        }
        cv_results = run_leave_one_group_out_cv(
            classifier=MultiClassClassifier(
                ["running", "grooming"], classifier_type=ClassifierType.HIST_GRADIENT_BOOSTING
            ),
            project=fake_project,
            features={
                "per_frame": per_frame,
                "window": window,
                "groups": groups,
                "labels_by_behavior": labels_by_behavior,
            },
            group_mapping=group_mapping,
            behavior="running",
            k=2,
        )
        assert len(cv_results) == 2
        for res in cv_results:
            assert 0.0 <= res.accuracy <= 1.0
            assert res.top_features == []


class TestHistGradientBoostingCLIIntegration:
    """Verify CLI flags expose and forward HistGradientBoosting properly."""

    def test_jabs_cli_cross_validation_accepts_hist_gradient_boosting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """jabs-cli cross-validation maps --classifier hist_gradient_boosting to enum."""
        spy = mock.Mock()
        monkeypatch.setattr(cli_module, "run_cross_validation", spy)

        result = CliRunner().invoke(
            cli,
            [
                "cross-validation",
                str(tmp_path),
                "--behavior",
                "Grooming",
                "--classifier",
                "hist_gradient_boosting",
            ],
        )

        assert result.exit_code == 0, result.output
        spy.assert_called_once()
        assert spy.call_args.args[2] == ClassifierType.HIST_GRADIENT_BOOSTING

    def test_jabs_cli_export_training_accepts_hist_gradient_boosting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """jabs-cli export-training accepts --classifier hist_gradient_boosting."""
        mock_project = mock.MagicMock()
        mock_project.settings_manager.classifier_mode = cli_module.ClassifierMode.BINARY
        mock_project.settings = {"behavior": {"Grooming": {}}}
        mock_project.feature_manager.capabilities = frozenset()
        monkeypatch.setattr(cli_module, "Project", mock.Mock(return_value=mock_project))
        export_spy = mock.Mock(return_value=tmp_path / "out.h5")
        monkeypatch.setattr(cli_module, "export_training_data", export_spy)

        result = CliRunner().invoke(
            cli,
            [
                "export-training",
                str(tmp_path),
                "--behavior",
                "Grooming",
                "--classifier",
                "hist_gradient_boosting",
            ],
        )

        assert result.exit_code == 0, result.output
        export_spy.assert_called_once()
        assert export_spy.call_args.args[3] == ClassifierType.HIST_GRADIENT_BOOSTING

    def test_jabs_classify_accepts_hist_gradient_boosting_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """jabs-classify classify forwards --hist-gradient-boosting to train_and_classify."""
        monkeypatch.setattr(
            "sys.argv",
            [
                "jabs-classify",
                "classify",
                "--hist-gradient-boosting",
                "--training",
                str(tmp_path / "training.h5"),
                "--input-pose",
                str(tmp_path / "video_pose_est_v6.h5"),
                "--out-dir",
                str(tmp_path),
            ],
        )
        with mock.patch.object(classify, "train_and_classify") as spy:
            classify.classify_main()

        spy.assert_called_once()
        assert spy.call_args.kwargs["classifier_type"] == ClassifierType.HIST_GRADIENT_BOOSTING

    def test_cli_cross_validation_binary_skips_final_fit_for_hist_gradient_boosting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Binary CLI cross-validation skips the redundant full-data final fit."""
        rng = np.random.default_rng(seed=11)
        rows_per_class_per_group = 25
        n_groups = 2
        n_rows = n_groups * 2 * rows_per_class_per_group
        label_cycle = np.array(
            [TrackLabels.Label.NOT_BEHAVIOR] * rows_per_class_per_group
            + [TrackLabels.Label.BEHAVIOR] * rows_per_class_per_group,
            dtype=np.int8,
        )
        labels = np.tile(label_cycle, n_groups)
        groups = np.repeat(np.arange(n_groups, dtype=np.int32), 2 * rows_per_class_per_group)
        signal = np.where(labels[:, None] == TrackLabels.Label.BEHAVIOR, 2.0, -2.0) + rng.normal(
            0.0, 0.25, size=(n_rows, len(_FEATURE_NAMES))
        )
        df = pd.DataFrame(signal, columns=_FEATURE_NAMES)
        features = {
            "per_frame": df.iloc[:, :2],
            "window": df.iloc[:, 2:],
            "labels": labels,
            "groups": groups,
            "excluded_rows": np.zeros(n_rows, dtype=bool),
        }
        group_mapping = {
            0: {"video": "vid_0.avi", "identity": "0"},
            1: {"video": "vid_1.avi", "identity": "0"},
        }
        settings = {"window_size": 5, "balance_labels": False, "symmetric_behavior": False}

        fake_project = mock.MagicMock()
        fake_project.settings_manager = SimpleNamespace(
            classifier_mode=ClassifierMode.BINARY,
            behavior_names=["Grooming"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
            cv_grouping_regex=None,
            get_behavior=lambda _behavior: dict(settings),
            evaluate_postprocessing_in_cv=lambda _behavior: False,
            is_video_excluded=lambda _video: False,
        )
        fake_project.get_project_defaults.return_value = dict(settings)
        fake_project.get_labeled_features.return_value = (features, group_mapping)
        fake_project.counts.return_value = {
            "vid_0.avi": {0: {"unfragmented_bout_counts": (2, 3)}},
            "vid_1.avi": {0: {"unfragmented_bout_counts": (1, 2)}},
        }
        fake_project.feature_manager.distance_unit = ProjectDistanceUnit.CM

        project_cls = mock.MagicMock(return_value=fake_project)
        project_cls.is_valid_project_directory.return_value = True
        monkeypatch.setattr(cv_module, "Project", project_cls)

        report_path = tmp_path / "binary_histgb_report.md"
        with mock.patch.object(
            Classifier, "train", autospec=True, side_effect=Classifier.train
        ) as train_spy:
            cv_module.run_cross_validation(
                project_dir=tmp_path,
                behavior="Grooming",
                classifier_type=ClassifierType.HIST_GRADIENT_BOOSTING,
                grouping_strategy=None,
                k=2,
                report_file=report_path,
            )

        assert train_spy.call_count == 2
        assert all(
            call.kwargs.get("random_seed") != FINAL_TRAIN_SEED for call in train_spy.call_args_list
        )
        assert fake_project.get_labeled_features.call_count == 1
        report_text = report_path.read_text()
        assert (
            "Feature importances are not natively exposed by HistGradientBoosting." in report_text
        )
        assert str(int(np.sum(labels == 1))) in report_text
        assert str(int(np.sum(labels == 0))) in report_text
        stdout = " ".join(capsys.readouterr().out.split())
        assert "skipping final full-data fit" in stdout

    def test_cli_cross_validation_multiclass_skips_final_fit_for_hist_gradient_boosting(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Multi-class CLI cross-validation skips the redundant full-data final fit."""
        rng = np.random.default_rng(seed=13)
        classes = [MULTICLASS_NONE_BEHAVIOR, "running", "grooming"]
        rows_per_class_per_group = 25
        n_groups = 2
        n_rows = n_groups * len(classes) * rows_per_class_per_group
        class_idx = np.tile(np.repeat(np.arange(len(classes)), rows_per_class_per_group), n_groups)
        groups = np.repeat(
            np.arange(n_groups, dtype=np.int32), len(classes) * rows_per_class_per_group
        )
        signal = (class_idx[:, None] * 2.5) + rng.normal(
            0.0, 0.25, size=(n_rows, len(_FEATURE_NAMES))
        )
        df = pd.DataFrame(signal, columns=_FEATURE_NAMES)
        labels_by_behavior = {}
        for idx, name in enumerate(classes):
            arr = np.full(n_rows, TrackLabels.Label.NONE, dtype=np.int8)
            arr[class_idx == idx] = TrackLabels.Label.BEHAVIOR
            labels_by_behavior[name] = arr
        features = {
            "per_frame": df.iloc[:, :2],
            "window": df.iloc[:, 2:],
            "labels_by_behavior": labels_by_behavior,
            "groups": groups,
            "excluded_rows": np.zeros(n_rows, dtype=bool),
        }
        group_mapping = {
            0: {"video": "vid_0.avi", "identity": None},
            1: {"video": "vid_1.avi", "identity": None},
        }
        settings = {"window_size": 5, "balance_labels": False, "symmetric_behavior": False}

        fake_project = mock.MagicMock()
        fake_project.settings_manager = SimpleNamespace(
            classifier_mode=ClassifierMode.MULTICLASS,
            behavior_names=["running", "grooming"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
            cv_grouping_regex=None,
            is_video_excluded=lambda _video: False,
        )
        fake_project.get_project_defaults.return_value = dict(settings)
        fake_project.get_multiclass_labeled_features.return_value = (features, group_mapping)
        fake_project.counts.return_value = {
            "vid_0.avi": {0: {"unfragmented_bout_counts": (2, 0)}},
            "vid_1.avi": {0: {"unfragmented_bout_counts": (3, 0)}},
        }
        fake_project.feature_manager.distance_unit = ProjectDistanceUnit.CM

        project_cls = mock.MagicMock(return_value=fake_project)
        project_cls.is_valid_project_directory.return_value = True
        monkeypatch.setattr(cv_module, "Project", project_cls)

        report_path = tmp_path / "multiclass_histgb_report.md"
        with (
            mock.patch.object(cv_module, "_train_final_multiclass") as final_spy,
            mock.patch.object(
                MultiClassClassifier,
                "train",
                autospec=True,
                side_effect=MultiClassClassifier.train,
            ) as train_spy,
        ):
            cv_module.run_cross_validation(
                project_dir=tmp_path,
                behavior=None,
                classifier_type=ClassifierType.HIST_GRADIENT_BOOSTING,
                grouping_strategy=None,
                k=2,
                report_file=report_path,
            )

        final_spy.assert_not_called()
        assert train_spy.call_count == 2
        assert all(
            call.kwargs.get("random_seed") != FINAL_TRAIN_SEED for call in train_spy.call_args_list
        )
        report_text = report_path.read_text()
        assert (
            "Feature importances are not natively exposed by HistGradientBoosting." in report_text
        )
        for class_name in classes:
            assert class_name in report_text
        stdout = " ".join(capsys.readouterr().out.split())
        assert "skipping final full-data fit" in stdout

    def test_cli_cross_validation_binary_runs_final_fit_when_importances_supported(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Binary CLI cross-validation still runs final full-data fit for RandomForest."""
        rng = np.random.default_rng(seed=23)
        rows_per_class_per_group = 25
        n_groups = 2
        n_rows = n_groups * 2 * rows_per_class_per_group
        label_cycle = np.array(
            [TrackLabels.Label.NOT_BEHAVIOR] * rows_per_class_per_group
            + [TrackLabels.Label.BEHAVIOR] * rows_per_class_per_group,
            dtype=np.int8,
        )
        labels = np.tile(label_cycle, n_groups)
        groups = np.repeat(np.arange(n_groups, dtype=np.int32), 2 * rows_per_class_per_group)
        signal = np.where(labels[:, None] == TrackLabels.Label.BEHAVIOR, 2.0, -2.0) + rng.normal(
            0.0, 0.25, size=(n_rows, len(_FEATURE_NAMES))
        )
        df = pd.DataFrame(signal, columns=_FEATURE_NAMES)
        features = {
            "per_frame": df.iloc[:, :2],
            "window": df.iloc[:, 2:],
            "labels": labels,
            "groups": groups,
            "excluded_rows": np.zeros(n_rows, dtype=bool),
        }
        group_mapping = {
            0: {"video": "vid_0.avi", "identity": "0"},
            1: {"video": "vid_1.avi", "identity": "0"},
        }
        settings = {"window_size": 5, "balance_labels": False, "symmetric_behavior": False}

        fake_project = mock.MagicMock()
        fake_project.settings_manager = SimpleNamespace(
            classifier_mode=ClassifierMode.BINARY,
            behavior_names=["Grooming"],
            cv_grouping_strategy=CrossValidationGroupingStrategy.VIDEO,
            cv_grouping_regex=None,
            get_behavior=lambda _behavior: dict(settings),
            evaluate_postprocessing_in_cv=lambda _behavior: False,
            is_video_excluded=lambda _video: False,
        )
        fake_project.get_project_defaults.return_value = dict(settings)
        fake_project.get_labeled_features.return_value = (features, group_mapping)
        fake_project.counts.return_value = {
            "vid_0.avi": {0: {"unfragmented_bout_counts": (2, 3)}},
            "vid_1.avi": {0: {"unfragmented_bout_counts": (1, 2)}},
        }
        fake_project.feature_manager.distance_unit = ProjectDistanceUnit.CM

        project_cls = mock.MagicMock(return_value=fake_project)
        project_cls.is_valid_project_directory.return_value = True
        monkeypatch.setattr(cv_module, "Project", project_cls)

        report_path = tmp_path / "binary_rf_report.md"
        with mock.patch.object(
            Classifier, "train", autospec=True, side_effect=Classifier.train
        ) as train_spy:
            cv_module.run_cross_validation(
                project_dir=tmp_path,
                behavior="Grooming",
                classifier_type=ClassifierType.RANDOM_FOREST,
                grouping_strategy=None,
                k=2,
                report_file=report_path,
            )

        assert train_spy.call_count == 3
        assert (
            sum(
                call.kwargs.get("random_seed") == FINAL_TRAIN_SEED
                for call in train_spy.call_args_list
            )
            == 1
        )
        assert fake_project.get_labeled_features.call_count == 2
        report_text = report_path.read_text()
        assert "Top 20 features from final model" in report_text
