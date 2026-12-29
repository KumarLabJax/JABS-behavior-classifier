"""Reading and writing saved classifiers.

To find out what a classifier file holds without loading its model::

    from jabs.io.trained_classifier import read_classifier_info

    info = read_classifier_info(path)
    info.classifier_type, info.feature_version, info.window_size  # ("XGBoost", 21, 60)

The HDF5 layout is documented in :mod:`jabs.io.trained_classifier.hdf5`.
"""

from .hdf5 import (
    FORMAT_VERSION,
    TrainedClassifierData,
    TrainedClassifierFormatError,
    TrainedClassifierInfo,
    TrainingSummary,
    read_classifier_info,
    read_trained_classifier,
    write_trained_classifier,
)

__all__ = [
    "FORMAT_VERSION",
    "TrainedClassifierData",
    "TrainedClassifierFormatError",
    "TrainedClassifierInfo",
    "TrainingSummary",
    "read_classifier_info",
    "read_trained_classifier",
    "write_trained_classifier",
]
