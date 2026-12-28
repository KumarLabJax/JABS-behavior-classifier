"""The model part of a saved classifier: storing it, rebuilding it and checking it.

:meth:`jabs.classifier.base.BaseClassifier.save` and ``from_file`` use this module. A
saved classifier holds the trained model as plain arrays (see
:mod:`jabs.classifier.model_codecs` and :mod:`jabs.io.trained_classifier`) together with
a few made-up input rows and the model's output for them. Replaying those rows after a
load is what makes it safe to use a model with other JABS and library versions than the
ones that trained it.
"""

from __future__ import annotations

import importlib.metadata
import logging
import typing
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from jabs.core.enums import ClassifierMode, ClassifierType
from jabs.io.trained_classifier import TrainedClassifierData
from jabs.version import version_str

from .model_codecs import MODEL_CODECS

if typing.TYPE_CHECKING:
    from .base import BaseClassifier

logger = logging.getLogger(__name__)

_N_CHECK_ROWS = 32

# Platforms round differently in the last digits of a float32 (differences up to 1e-7
# were seen between macOS and Linux); a wrongly rebuilt model is off by far more.
_CHECK_TOLERANCE = 1e-5


class ClassifierRebuildError(ValueError):
    """A saved classifier could not be turned back into the model that was saved."""


def classifier_data(
    classifier: BaseClassifier, mode: ClassifierMode, behavior_names: Sequence[str]
) -> TrainedClassifierData:
    """Return everything that has to be saved to restore a trained classifier.

    Args:
        classifier: Classifier to save.
        mode: Whether it is a binary or a multi-class classifier.
        behavior_names: Its behavior names, without the reserved "None" class.

    Raises:
        ValueError: If the classifier has not been trained, or its algorithm was
            changed after it was trained.
    """
    estimator = classifier._classifier
    feature_names = classifier.feature_names
    feature_version = classifier._feature_version
    if (
        estimator is None
        or feature_names is None
        or feature_version is None
        or not isinstance(estimator, type(classifier._create_classifier()))
    ):
        raise ValueError(
            f"The {classifier.classifier_name} classifier has not been trained, "
            "so it cannot be saved."
        )

    codec = MODEL_CODECS[classifier.classifier_type]
    check_features = _check_features(len(feature_names))
    return TrainedClassifierData(
        classifier_mode=mode,
        classifier_type=classifier.classifier_type.value,
        behavior_names=behavior_names,
        feature_names=feature_names,
        feature_version=feature_version,
        settings=classifier.project_settings,
        model=codec.encode(estimator),
        check_features=check_features,
        check_probabilities=_check_output(classifier, check_features, feature_names),
        app_version=version_str(),
        library_versions={codec.package: importlib.metadata.version(codec.package)},
        training=classifier._training,
    )


def rebuild_model(data: TrainedClassifierData, path: Path) -> typing.Any:
    """Return the fitted estimator stored in a saved classifier.

    Args:
        data: The saved classifier.
        path: File it was read from, named in the error.

    Raises:
        ClassifierRebuildError: If the installed library cannot rebuild the model.
    """
    codec = MODEL_CODECS[ClassifierType(data.classifier_type)]
    try:
        return codec.decode(data.model, data.feature_names)
    except Exception as e:
        raise ClassifierRebuildError(f"{_failure(data, path)}: {e}") from e


def check_rebuilt_classifier(
    classifier: BaseClassifier, data: TrainedClassifierData, path: Path
) -> None:
    """Verify that a restored classifier predicts what the saved one did.

    Args:
        classifier: The restored classifier.
        data: The saved classifier it was restored from.
        path: File it was read from, named in the error.

    Raises:
        ClassifierRebuildError: If predicting fails or gives other results.
    """
    try:
        output = _check_output(classifier, data.check_features, data.feature_names)
    except Exception as e:
        raise ClassifierRebuildError(f"{_failure(data, path)}: {e}") from e
    if (
        len(output) == 0  # nothing to compare, so the model was not checked
        or output.shape != data.check_probabilities.shape
        or not np.allclose(output, data.check_probabilities, rtol=0, atol=_CHECK_TOLERANCE)
    ):
        raise ClassifierRebuildError(
            f"{_failure(data, path)}: its predictions differ from the original's."
        )
    logger.debug("The model rebuilt from %s reproduces its stored predictions", path)


def _check_features(n_features: int) -> npt.NDArray[np.float32]:
    """Return made-up input rows that reach many different leaves of any model.

    Feature scales differ by orders of magnitude, so the values do too. They are drawn
    from a short list of distinct values to keep the file small, and include missing and
    infinite values, so that a JABS release that cleans features differently is noticed.
    No training data goes into the file.
    """
    magnitudes = np.logspace(-3, 4, 15, dtype=np.float32)
    values = np.concatenate([-magnitudes, magnitudes, np.float32([0, np.nan, np.inf, -np.inf])])
    return np.random.default_rng(0).choice(values, size=(_N_CHECK_ROWS, n_features))


def _check_output(
    classifier: BaseClassifier, rows: npt.NDArray[np.float32], feature_names: Sequence[str]
) -> npt.NDArray[np.float64]:
    """Return the class probabilities the classifier gives the check rows."""
    features = pd.DataFrame(rows, columns=list(feature_names))
    return np.asarray(classifier.predict_proba(features), dtype=np.float64)


def _failure(data: TrainedClassifierData, path: Path) -> str:
    """Return the start of an error message naming the file and both library versions."""
    package = MODEL_CODECS[ClassifierType(data.classifier_type)].package
    return (
        f"The {data.classifier_type} model in {Path(path).name}, trained with {package} "
        f"{data.library_versions.get(package, '(unknown version)')}, could not be rebuilt "
        f"with {package} {importlib.metadata.version(package)}"
    )
