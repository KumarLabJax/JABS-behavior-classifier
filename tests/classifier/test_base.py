"""Tests for loading saved classifiers whose algorithm is unavailable."""

import logging
import warnings
from collections.abc import Iterator
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost
from sklearn.ensemble import RandomForestClassifier

from jabs.classifier import Classifier, MultiClassClassifier, UnsupportedClassifierError
from jabs.classifier import base as base_module
from jabs.classifier.base import unpickle_classifier
from jabs.classifier.factories import CATBOOST_AVAILABLE
from jabs.core.enums import ClassifierType
from jabs.feature_extraction import FEATURE_VERSION
from jabs.scripts.classify import load_classifier_file


@pytest.fixture
def unknown_type_pickle(tmp_path: Path) -> Path:
    """A saved classifier whose ClassifierType value doesn't exist in this JABS version.

    Mimics a classifier trained with a JABS install that defines an extra
    classifier type (e.g. LightGBM). The replacement value has the same length
    so the pickle framing stays valid.
    """
    path = tmp_path / "classifier.pickle"
    joblib.dump(Classifier(ClassifierType.RANDOM_FOREST), path)
    data = path.read_bytes()
    assert data.count(b"Random Forest") == 1
    path.write_bytes(data.replace(b"Random Forest", b"Unknown Algo1"))
    return path


def test_load_unknown_classifier_type_raises_unsupported(unknown_type_pickle: Path) -> None:
    """An unknown enum value in the pickle raises UnsupportedClassifierError."""
    with pytest.raises(UnsupportedClassifierError) as exc_info:
        Classifier().load(unknown_type_pickle)
    assert exc_info.value.classifier_name == "Unknown Algo1"


def test_from_pickle_unknown_classifier_type_raises_unsupported(
    unknown_type_pickle: Path,
) -> None:
    """from_pickle also translates an unknown enum value."""
    with pytest.raises(UnsupportedClassifierError):
        Classifier.from_pickle(unknown_type_pickle)


def test_load_missing_package_raises_unsupported(tmp_path: Path) -> None:
    """A pickle that needs an uninstalled package raises UnsupportedClassifierError."""
    path = tmp_path / "classifier.pickle"
    joblib.dump(Classifier(), path)
    missing = ModuleNotFoundError("No module named 'lightgbm'", name="lightgbm")
    with (
        patch("jabs.classifier.base.joblib.load", side_effect=missing),
        pytest.raises(UnsupportedClassifierError) as exc_info,
    ):
        Classifier().load(path)
    assert exc_info.value.classifier_name == "lightgbm"


@pytest.mark.parametrize("cls", [Classifier, MultiClassClassifier], ids=["binary", "multi"])
def test_load_unavailable_known_type_raises_unsupported(
    cls: type[Classifier] | type[MultiClassClassifier], tmp_path: Path
) -> None:
    """A known type that's unavailable in this environment raises UnsupportedClassifierError."""
    path = tmp_path / "classifier.pickle"
    clf = Classifier() if cls is Classifier else MultiClassClassifier(["a", "b"])
    # an untrained classifier records none, and would be reported as outdated first
    clf._feature_version = FEATURE_VERSION
    joblib.dump(clf, path)
    with (
        patch.object(cls, "_supported_classifier_choices", return_value=set()),
        pytest.raises(UnsupportedClassifierError) as exc_info,
    ):
        cls.from_pickle(path)
    assert exc_info.value.classifier_name == ClassifierType.RANDOM_FOREST.value


def test_unsupported_classifier_error_is_value_error() -> None:
    """Existing callers that catch ValueError keep working."""
    assert issubclass(UnsupportedClassifierError, ValueError)


def test_load_unrelated_value_error_propagates(tmp_path: Path) -> None:
    """A ValueError unrelated to the classifier type is not reclassified."""
    path = tmp_path / "classifier.pickle"
    joblib.dump(Classifier(), path)
    with (
        patch("jabs.classifier.base.joblib.load", side_effect=ValueError("bad data")),
        pytest.raises(ValueError, match="bad data") as exc_info,
    ):
        Classifier().load(path)
    assert not isinstance(exc_info.value, UnsupportedClassifierError)


def test_load_missing_unrelated_module_propagates(tmp_path: Path) -> None:
    """A missing module that isn't an optional classifier package is not reclassified."""
    path = tmp_path / "classifier.pickle"
    joblib.dump(Classifier(), path)
    missing = ModuleNotFoundError(
        "No module named 'sklearn.ensemble._gb_losses'", name="sklearn.ensemble._gb_losses"
    )
    with (
        patch("jabs.classifier.base.joblib.load", side_effect=missing),
        pytest.raises(ModuleNotFoundError) as exc_info,
    ):
        Classifier().load(path)
    assert not isinstance(exc_info.value, UnsupportedClassifierError)


def test_cli_load_unknown_classifier_type_raises_unsupported(unknown_type_pickle: Path) -> None:
    """The jabs-classify loader also raises UnsupportedClassifierError."""
    with pytest.raises(UnsupportedClassifierError):
        load_classifier_file(unknown_type_pickle)


def test_unpickle_warnings_reach_the_caller(tmp_path: Path) -> None:
    """Warnings raised while unpickling are passed on to the caller."""

    def load_with_warning(_path: Path) -> object:
        warnings.warn("from unpickling", UserWarning, stacklevel=1)
        return object()

    with (
        patch("jabs.classifier.base.joblib.load", load_with_warning),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("default")
        unpickle_classifier(tmp_path / "classifier.pickle")

    assert [str(w.message) for w in caught] == ["from unpickling"]


class XGBoostError(ValueError):
    """Stand-in for xgboost.core.XGBoostError, which subclasses ValueError."""

    __module__ = "xgboost.core"


def test_unloadable_xgboost_library_raises_unsupported(tmp_path: Path) -> None:
    """xgboost failing to load its native library is reported as unsupported.

    On macOS without libomp, importing xgboost while unpickling raises XGBoostError.
    """
    error = XGBoostError("XGBoost Library (libxgboost.dylib) could not be loaded.")
    with (
        patch("jabs.classifier.base.joblib.load", side_effect=error),
        pytest.raises(UnsupportedClassifierError) as exc_info,
    ):
        unpickle_classifier(tmp_path / "classifier.pickle")
    assert exc_info.value.classifier_name == "xgboost"
    assert "installed but could not be loaded" in str(exc_info.value)


@pytest.fixture
def two_type_classifier() -> Iterator[Classifier]:
    """A classifier whose environment supports exactly Random Forest and XGBoost."""
    supported = {ClassifierType.RANDOM_FOREST, ClassifierType.XGBOOST}
    with patch.object(Classifier, "_supported_classifier_choices", return_value=supported):
        yield Classifier(ClassifierType.RANDOM_FOREST)


def test_training_file_type_used_when_no_override(two_type_classifier: Classifier) -> None:
    """With no override, the type recorded in the training file is applied."""
    two_type_classifier._apply_training_file_classifier_type(ClassifierType.XGBOOST, None)
    assert two_type_classifier.classifier_type is ClassifierType.XGBOOST


def test_training_file_type_override_wins(two_type_classifier: Classifier) -> None:
    """An explicit override takes precedence over the recorded type."""
    two_type_classifier._apply_training_file_classifier_type(
        ClassifierType.XGBOOST, ClassifierType.RANDOM_FOREST
    )
    assert two_type_classifier.classifier_type is ClassifierType.RANDOM_FOREST


@pytest.mark.parametrize(
    ("recorded", "override"),
    [
        (ClassifierType.LIGHTGBM, None),
        (ClassifierType.RANDOM_FOREST, ClassifierType.LIGHTGBM),
    ],
    ids=["recorded", "override"],
)
def test_unavailable_training_file_type_keeps_default(
    two_type_classifier: Classifier,
    recorded: ClassifierType,
    override: ClassifierType | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unavailable request is warned about and leaves the classifier unchanged."""
    with caplog.at_level(logging.WARNING, logger=base_module.__name__):
        two_type_classifier._apply_training_file_classifier_type(recorded, override)

    assert two_type_classifier.classifier_type is ClassifierType.RANDOM_FOREST
    assert "LIGHTGBM is unavailable" in caplog.text


@pytest.mark.parametrize(
    ("classifier_type", "estimator"),
    [
        (ClassifierType.RANDOM_FOREST, RandomForestClassifier(n_estimators=2, n_jobs=1)),
        (ClassifierType.XGBOOST, xgboost.XGBClassifier(n_estimators=2, n_jobs=1)),
    ],
    ids=["random_forest", "xgboost"],
)
def test_set_n_jobs_updates_a_trained_model(classifier_type: ClassifierType, estimator) -> None:
    """A model loaded with one thread count runs with the count set afterwards."""
    features = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    classifier = Classifier(classifier_type, n_jobs=1)
    classifier._classifier = estimator.fit(features, [0, 1, 0, 1])

    classifier.set_n_jobs(3)

    assert classifier._classifier.get_params()["n_jobs"] == 3


def test_set_n_jobs_before_training_sets_the_training_threads() -> None:
    """The thread count set before training is the one the new model is built with."""
    classifier = Classifier(ClassifierType.RANDOM_FOREST, n_jobs=1)

    classifier.set_n_jobs(4)

    assert classifier._create_classifier().n_jobs == 4


def _recording_estimator() -> mock.Mock:
    """A stand-in trained model whose predict calls can be inspected."""
    estimator = mock.Mock(spec=["get_params", "predict", "predict_proba", "feature_names_"])
    estimator.get_params.return_value = {}
    estimator.feature_names_ = ["a"]
    estimator.predict.return_value = np.zeros(2, dtype=np.int64)
    estimator.predict_proba.return_value = np.full((2, 2), 0.5)
    return estimator


@pytest.mark.skipif(not CATBOOST_AVAILABLE, reason="catboost not installed")
@pytest.mark.parametrize("cls", [Classifier, MultiClassClassifier], ids=["binary", "multi"])
def test_catboost_predicts_with_the_classifier_thread_count(cls: type) -> None:
    """CatBoost ignores its trained thread count when predicting, so each call passes it."""
    if cls is MultiClassClassifier:
        classifier = MultiClassClassifier(["Walk"], classifier_type=ClassifierType.CATBOOST)
    else:
        classifier = Classifier(ClassifierType.CATBOOST)
    estimator = _recording_estimator()
    classifier._classifier = estimator
    classifier.set_n_jobs(2)
    features = pd.DataFrame({"a": [0.0, 1.0]})

    classifier.predict(features)
    classifier.predict_proba(features)

    assert estimator.predict.call_args.kwargs == {"thread_count": 2}
    assert estimator.predict_proba.call_args.kwargs == {"thread_count": 2}


def test_other_classifiers_predict_without_extra_arguments() -> None:
    """Only CatBoost needs the thread count on each predict call."""
    classifier = Classifier(ClassifierType.RANDOM_FOREST)
    estimator = _recording_estimator()
    classifier._classifier = estimator
    features = pd.DataFrame({"a": [0.0, 1.0]})

    classifier.predict(features)
    classifier.predict_proba(features)

    assert estimator.predict.call_args.kwargs == {}
    assert estimator.predict_proba.call_args.kwargs == {}


def _xgboost_training_data() -> tuple[pd.DataFrame, np.ndarray]:
    """Float32 features with JABS-style column names, and labels that depend on them."""
    rng = np.random.default_rng(0)
    columns = ["angles angle NOSE", "point_speeds mean NOSE speed", "moments m00"]
    features = pd.DataFrame(rng.standard_normal((80, 3)).astype(np.float32), columns=columns)
    labels = (features[columns[0]] + features[columns[2]] > 0).astype(int).to_numpy()
    return features, labels


def _trained_xgboost(features: pd.DataFrame, labels: np.ndarray) -> Classifier:
    """An XGBoost Classifier trained through JABS on ``features``."""
    classifier = Classifier(ClassifierType.XGBOOST, n_jobs=1)
    classifier.set_dict_settings({})
    classifier.train({"training_data": features, "training_labels": labels}, random_seed=0)
    return classifier


def test_xgboost_fits_and_predicts_on_arrays() -> None:
    """XGBoost receives arrays, since its DataFrame conversion dominates its run time."""
    features, labels = _xgboost_training_data()
    with (
        patch.object(
            xgboost.XGBClassifier, "fit", autospec=True, side_effect=xgboost.XGBClassifier.fit
        ) as fit,
        patch.object(
            xgboost.XGBClassifier,
            "predict_proba",
            autospec=True,
            side_effect=xgboost.XGBClassifier.predict_proba,
        ) as predict_proba,
    ):
        classifier = _trained_xgboost(features, labels)
        classifier.predict_proba(features)

    assert isinstance(fit.call_args.args[1], np.ndarray)
    assert isinstance(predict_proba.call_args.args[1], np.ndarray)


def test_xgboost_booster_keeps_the_training_feature_names() -> None:
    """A model fit on an array still records the training columns, in training order."""
    features, labels = _xgboost_training_data()

    classifier = _trained_xgboost(features, labels)

    assert classifier._classifier.get_booster().feature_names == list(features.columns)


def test_xgboost_predictions_match_a_dataframe_fit() -> None:
    """Fitting on the array gives the same model as fitting on the DataFrame."""
    features, labels = _xgboost_training_data()
    reference = xgboost.XGBClassifier(n_jobs=1, random_state=0).fit(features, labels)

    classifier = _trained_xgboost(features, labels)

    np.testing.assert_array_equal(
        classifier.predict_proba(features), reference.predict_proba(features)
    )


def test_xgboost_selects_columns_by_name() -> None:
    """Columns passed in another order are put back in the model's order before predicting."""
    features, labels = _xgboost_training_data()
    classifier = _trained_xgboost(features, labels)

    reordered = features[features.columns[::-1]]

    np.testing.assert_array_equal(
        classifier.predict_proba(reordered), classifier.predict_proba(features)
    )


def test_xgboost_model_fit_on_a_dataframe_still_predicts() -> None:
    """Saved XGBoost models that were fit on DataFrames predict as before."""
    features, labels = _xgboost_training_data()
    reference = xgboost.XGBClassifier(n_jobs=1, random_state=0).fit(features, labels)
    classifier = Classifier(ClassifierType.XGBOOST, n_jobs=1)
    classifier._classifier = reference
    classifier._feature_names = list(features.columns)

    probabilities = classifier.predict_proba(features[features.columns[::-1]])

    np.testing.assert_array_equal(probabilities, reference.predict_proba(features))
