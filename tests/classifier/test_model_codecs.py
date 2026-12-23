"""Tests for converting fitted estimators to plain arrays and back."""

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from jabs.classifier import factories
from jabs.classifier.model_codecs import MODEL_CODECS
from jabs.core.enums import ClassifierType

# left out of the parametrization below only when the package is missing here
AVAILABLE_TYPES = sorted(factories.supported_classifier_types(multiclass=False))


@pytest.fixture(scope="module")
def training_data() -> tuple[pd.DataFrame, npt.NDArray[np.int64]]:
    """300 rows of features and three classes that depend on them."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.standard_normal((300, 4)), columns=["a", "b", "c", "d"])
    labels = np.digitize(features["a"] + features["b"] * features["c"], [-0.5, 0.5])
    return features, labels


@pytest.mark.parametrize("classifier_type", AVAILABLE_TYPES, ids=lambda t: t.name.lower())
def test_decode_rebuilds_the_encoded_model(
    classifier_type: ClassifierType,
    training_data: tuple[pd.DataFrame, npt.NDArray[np.int64]],
) -> None:
    """Each codec gives back a model with the original's predictions."""
    features, labels = training_data
    estimator = factories.get_factory(classifier_type, multiclass=True)(1, 1)
    estimator.fit(features, labels)
    codec = MODEL_CODECS[classifier_type]

    model = codec.encode(estimator)
    rebuilt = codec.decode(model, list(features.columns))

    assert all(isinstance(array, np.ndarray) for array in model.values())
    np.testing.assert_allclose(
        rebuilt.predict_proba(features), estimator.predict_proba(features), rtol=0, atol=1e-6
    )


def test_hist_gradient_boosting_with_categorical_features_is_refused() -> None:
    """A model with categorical splits cannot be stored, so saving it fails."""
    features = pd.DataFrame({"a": np.tile([0, 1, 2, 3], 50), "b": np.arange(200.0)})
    labels = (features["a"] % 2).to_numpy()
    estimator = HistGradientBoostingClassifier(categorical_features=[0], max_iter=5)
    estimator.fit(features, labels)

    with pytest.raises(ValueError, match="categorical features"):
        MODEL_CODECS[ClassifierType.HIST_GRADIENT_BOOSTING].encode(estimator)
