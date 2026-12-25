"""Tests for next-gen JABS classifier factories: LightGBM, HistGradientBoosting, and Calibrated Ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jabs.classifier import (
    CalibratedEnsembleClassifier,
    Classifier,
    MultiClassClassifier,
    choose_auto_calibration_method,
)
from jabs.classifier.factories import (
    LIGHTGBM_AVAILABLE,
    get_factory,
    make_lightgbm,
    supported_classifier_types,
)
from jabs.core.enums import ClassifierType


def _synthetic_feature_table(
    n_samples: int = 180, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_multi = np.repeat([0, 1, 2], n_samples // 3)
    y_bin = (y_multi > 0).astype(np.int8)

    df = pd.DataFrame(
        {
            "NOSE_SPEED": rng.normal(0.0, 1.0, n_samples) + y_multi * 2.5,
            "mask_area": rng.normal(2200.0, 200.0, n_samples) - y_multi * 300.0,
            "huddle_contour_min_dist_1": rng.uniform(0.0, 30.0, n_samples)
            + (2 - y_multi) * 15.0,
            "eccentricity": rng.uniform(0.3, 0.9, n_samples),
        }
    )
    # Inject NaNs to verify native NaN support across all next-gen classifiers
    df.iloc[3:10, 0] = np.nan
    df.iloc[70:78, 2] = np.nan
    return df, y_bin, y_multi


def test_choose_auto_calibration_method() -> None:
    y_small = np.array([0] * 100 + [1] * 50)
    method_small, info_small = choose_auto_calibration_method(y_small, calibration_cv=3)
    assert method_small == "sigmoid"
    assert info_small["per_fold_per_class"] == 16

    y_large = np.array([0] * 2500 + [1] * 2000)
    method_large, info_large = choose_auto_calibration_method(y_large, calibration_cv=3)
    assert method_large == "isotonic"
    assert info_large["per_fold_per_class"] == 666


def test_lightgbm_factory_availability_and_fallback() -> None:
    supported_bin = supported_classifier_types(multiclass=False)
    assert ClassifierType.HIST_GRADIENT_BOOSTING in supported_bin
    assert ClassifierType.CALIBRATED_ENSEMBLE in supported_bin

    if not LIGHTGBM_AVAILABLE:
        with pytest.raises(RuntimeError, match="LightGBM classifier requested"):
            make_lightgbm(n_jobs=1, random_seed=42)
    else:
        assert ClassifierType.LIGHT_GBM in supported_bin


@pytest.mark.parametrize(
    "clf_type",
    [
        ClassifierType.HIST_GRADIENT_BOOSTING,
        ClassifierType.CALIBRATED_ENSEMBLE,
    ],
)
def test_nextgen_binary_and_multiclass_factories(clf_type: ClassifierType) -> None:
    df, y_bin, y_multi = _synthetic_feature_table(180, seed=19)

    # Binary factory
    bin_factory = get_factory(clf_type, multiclass=False)
    bin_model = bin_factory(1, 42)
    bin_model.fit(df, y_bin)
    bin_probs = bin_model.predict_proba(df)
    bin_preds = bin_model.predict(df)

    assert bin_probs.shape == (len(df), 2)
    assert np.all(np.isfinite(bin_probs))
    assert np.allclose(bin_probs.sum(axis=1), 1.0, atol=1e-5)
    assert bin_preds.shape == (len(df),)
    assert hasattr(bin_model, "feature_names_in_")
    assert hasattr(bin_model, "feature_importances_")
    assert len(bin_model.feature_importances_) == df.shape[1]

    # Multiclass factory
    mc_factory = get_factory(clf_type, multiclass=True)
    mc_model = mc_factory(1, 42)
    mc_model.fit(df, y_multi)
    mc_probs = mc_model.predict_proba(df)
    mc_preds = np.ravel(mc_model.predict(df))

    assert mc_probs.shape == (len(df), 3)
    assert np.all(np.isfinite(mc_probs))
    assert np.allclose(mc_probs.sum(axis=1), 1.0, atol=1e-5)
    assert mc_preds.shape == (len(df),)
    assert hasattr(mc_model, "feature_names_in_")
    assert hasattr(mc_model, "feature_importances_")
    assert len(mc_model.feature_importances_) == df.shape[1]


@pytest.mark.parametrize(
    "clf_type",
    [
        ClassifierType.HIST_GRADIENT_BOOSTING,
        ClassifierType.CALIBRATED_ENSEMBLE,
    ],
)
def test_jabs_classifier_end_to_end_with_nextgen_types(clf_type: ClassifierType) -> None:
    df, y_bin, _ = _synthetic_feature_table(150, seed=31)
    clf = Classifier(classifier=clf_type)
    clf.behavior_name = "Sniff"
    clf._project_settings = {
        "window_size": 10,
        "symmetric_behavior": False,
        "balance_labels": False,
    }
    clf.train(
        {
            "training_data": df,
            "training_labels": y_bin,
            "feature_names": list(df.columns),
        },
        random_seed=42,
    )
    preds = clf.predict(df)
    probs = clf.predict_proba(df)
    assert preds.shape == (150,)
    assert probs.shape == (150, 2)
    assert float(np.mean(preds == y_bin)) >= 0.85
