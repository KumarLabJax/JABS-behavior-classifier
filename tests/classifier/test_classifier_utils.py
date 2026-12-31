"""Tests for the shared classifier helpers in ``jabs.classifier.classifier_utils``."""

import numpy as np
import pandas as pd
import pytest
import xgboost
from sklearn.ensemble import RandomForestClassifier

from jabs.classifier import classifier_utils
from jabs.core.enums import ClassifierType

_NAN_CAPABLE = [ClassifierType.XGBOOST, ClassifierType.CATBOOST, ClassifierType.LIGHTGBM]


@pytest.fixture
def raw_features() -> pd.DataFrame:
    """A float64 feature frame with NaN and both infinities, on a non-default index."""
    return pd.DataFrame(
        {"a": [1.5, np.nan, np.inf, -np.inf], "b": [2.25, -3.5, 4.0, 0.0]},
        index=[10, 11, 12, 13],
        dtype=np.float64,
    )


@pytest.mark.parametrize("classifier_type", _NAN_CAPABLE, ids=lambda t: t.name)
def test_clean_features_nan_capable_replaces_infinities_with_nan(
    raw_features: pd.DataFrame, classifier_type: ClassifierType
) -> None:
    """Classifiers that handle NaN keep NaN and get NaN in place of infinities."""
    cleaned = classifier_utils.clean_features(raw_features, classifier_type)

    assert cleaned["a"].isna().tolist() == [False, True, True, True]
    assert cleaned.loc[10, "a"] == 1.5
    np.testing.assert_array_equal(cleaned["b"].to_numpy(), [2.25, -3.5, 4.0, 0.0])


def test_clean_features_random_forest_fills_nonfinite_with_zero(
    raw_features: pd.DataFrame,
) -> None:
    """Random forest gets 0 in place of NaN and both infinities."""
    cleaned = classifier_utils.clean_features(raw_features, ClassifierType.RANDOM_FOREST)

    np.testing.assert_array_equal(cleaned["a"].to_numpy(), [1.5, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(cleaned["b"].to_numpy(), [2.25, -3.5, 4.0, 0.0])


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("classifier_type", "missing"),
    [*((t, np.nan) for t in _NAN_CAPABLE), (ClassifierType.RANDOM_FOREST, 0.0)],
    ids=lambda v: v.name if isinstance(v, ClassifierType) else "",
)
def test_clean_features_clips_finite_values_beyond_float32_range(
    classifier_type: ClassifierType, missing: float
) -> None:
    """A finite value too large for float32 is clipped, not mistaken for a missing value."""
    largest = np.finfo(np.float32).max
    features = pd.DataFrame({"a": [1e39, -1e39, np.inf, 1.0], "b": [np.nan, 2.0, 3.0, 4.0]})

    cleaned = classifier_utils.clean_features(features, classifier_type)

    np.testing.assert_array_equal(cleaned["a"].to_numpy(), [largest, -largest, missing, 1.0])
    np.testing.assert_array_equal(cleaned["b"].to_numpy(), [missing, 2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    "classifier_type", [*_NAN_CAPABLE, ClassifierType.RANDOM_FOREST], ids=lambda t: t.name
)
def test_clean_features_returns_float32_copy_with_same_labels(
    raw_features: pd.DataFrame, classifier_type: ClassifierType
) -> None:
    """The result is float32 with the input's index and columns, and the input is untouched."""
    original = raw_features.copy()

    cleaned = classifier_utils.clean_features(raw_features, classifier_type)

    assert set(cleaned.dtypes) == {np.dtype(np.float32)}
    pd.testing.assert_index_equal(cleaned.index, raw_features.index)
    pd.testing.assert_index_equal(cleaned.columns, raw_features.columns)
    pd.testing.assert_frame_equal(raw_features, original)


def test_clean_features_copies_float32_input() -> None:
    """A float32 input is still copied, so cleaning never writes into the caller's frame."""
    features = pd.DataFrame({"a": [np.inf, 1.0]}, dtype=np.float32)

    classifier_utils.clean_features(features, ClassifierType.RANDOM_FOREST)

    assert np.isinf(features.loc[0, "a"])


def _fit_predict_proba(
    classifier_type: ClassifierType, train: pd.DataFrame, labels: np.ndarray, test: pd.DataFrame
) -> np.ndarray:
    """Fit a small estimator of the given type and return its test-set probabilities."""
    if classifier_type == ClassifierType.RANDOM_FOREST:
        estimator = RandomForestClassifier(n_estimators=20, random_state=0)
    elif classifier_type == ClassifierType.XGBOOST:
        estimator = xgboost.XGBClassifier(n_estimators=20, random_state=0)
    else:
        catboost = pytest.importorskip("catboost")
        estimator = catboost.CatBoostClassifier(
            iterations=20, random_seed=0, verbose=0, allow_writing_files=False
        )
    return estimator.fit(train, labels).predict_proba(test)


@pytest.mark.parametrize(
    "classifier_type",
    [ClassifierType.RANDOM_FOREST, ClassifierType.XGBOOST, ClassifierType.CATBOOST],
    ids=lambda t: t.name,
)
def test_float32_features_train_the_same_model(classifier_type: ClassifierType) -> None:
    """Training on the cleaned float32 copy predicts exactly what float64 input does."""
    rng = np.random.default_rng(0)
    scales = rng.uniform(0.01, 500.0, 8)
    train = pd.DataFrame(rng.standard_normal((300, 8)) * scales)
    test = pd.DataFrame(rng.standard_normal((100, 8)) * scales)
    train.iloc[::7, 2] = np.nan
    labels = (train[0].fillna(0) + train[1] > 0).to_numpy(dtype=int)
    if classifier_type == ClassifierType.RANDOM_FOREST:
        train64, test64 = train.fillna(0), test
    else:
        train64, test64 = train, test

    expected = _fit_predict_proba(classifier_type, train64, labels, test64)
    actual = _fit_predict_proba(
        classifier_type,
        classifier_utils.clean_features(train, classifier_type),
        labels,
        classifier_utils.clean_features(test, classifier_type),
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.filterwarnings("error::FutureWarning")
def test_precision_recall_score_returns_values_for_each_class() -> None:
    """Binary labels give per-class arrays, without relying on sklearn's default ``average``."""
    precision, recall, f1, support = classifier_utils.precision_recall_score(
        np.array([0, 0, 1, 1], dtype=np.int8), np.array([0, 1, 1, 1], dtype=np.int8)
    )

    np.testing.assert_allclose(precision, [1.0, 2 / 3])
    np.testing.assert_allclose(recall, [0.5, 1.0])
    np.testing.assert_allclose(f1, [2 / 3, 0.8])
    np.testing.assert_array_equal(support, [2, 2])
