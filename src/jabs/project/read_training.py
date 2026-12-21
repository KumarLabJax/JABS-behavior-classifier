"""Load an exported training data file for classifier training.

The file is read by :mod:`jabs.io.training_data`, which returns each feature
matrix as a mapping of feature name to column. The classifiers train on
DataFrames, so these loaders turn the two matrices into DataFrames.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from jabs.io.training_data import read_multiclass_training_data, read_training_data

logger = logging.getLogger(__name__)


def _feature_frames(features: dict[str, Any]) -> dict[str, Any]:
    """Replace the per-frame and window feature columns with DataFrames."""
    for kind in ("per_frame", "window"):
        features[kind] = pd.DataFrame(features[kind])
    return features


def load_training_data(training_file: Path) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Load binary training data from an exported HDF5 file.

    Args:
        training_file: Path to a binary training HDF5 file produced by
            ``export_training_data()``.

    Returns:
        Tuple of ``(features, group_mapping)`` as returned by
        :func:`jabs.io.training_data.read_training_data`, except that
        ``features["per_frame"]`` and ``features["window"]`` are DataFrames with
        one column per feature.

    Raises:
        TrainingFileFormatError: If the file is in a newer training file format
            than this JABS reads.
        ValueError: If the file records a classifier type that is not recognized.
    """
    features, group_mapping = read_training_data(training_file)
    return _feature_frames(features), group_mapping


def load_multiclass_training_data(
    training_file: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Load multi-class training data from an exported HDF5 file.

    Args:
        training_file: Path to a multi-class training HDF5 file produced by
            ``export_training_data_multiclass()``.

    Returns:
        Tuple of ``(features, group_mapping)`` as returned by
        :func:`jabs.io.training_data.read_multiclass_training_data`, except that
        ``features["per_frame"]`` and ``features["window"]`` are DataFrames with
        one column per feature.

    Raises:
        TrainingFileFormatError: If the file is in a newer training file format
            than this JABS reads.
        ValueError: If the file does not contain a multi-class training export.
    """
    features, group_mapping = read_multiclass_training_data(training_file)
    return _feature_frames(features), group_mapping
