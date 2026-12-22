"""HDF5 layout of a saved classifier.

The file holds a trained JABS classifier as plain arrays and strings. Nothing in
it is pickled, so reading one never runs code from the file, and it does not
depend on the platform, Python version or library versions that wrote it.

Layout::

    / (root)
      attrs: file_type="trained_classifier", format_version, feature_version,
             app_version, classifier_type, classifier_mode, classifier_version
      behavior_names                   the behavior (binary), or every behavior in
                                       class-index order without "None" (multi-class)
      feature_names                    feature columns in training order
      settings/ (group)                training settings, as in a training data file
      model/<name>                     arrays that define the model; which ones
                                       depends on classifier_type
      check/features                   synthetic input rows, one column per feature
      check/probabilities              the original model's output for those rows
      library_versions/ (group)
        attrs: <package>=<version>     libraries that trained the model

``feature_version`` is the ``FEATURE_VERSION`` of the features the model was
trained on, and ``classifier_version`` the version of the JABS classifier class,
which changes when JABS prepares features for a model differently. ``library_versions`` is only for error messages: a reader decides
whether the model survived the trip by replaying ``check``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt

from jabs.core.enums import ClassifierMode

from ..training_data import read_project_settings, write_project_settings

# Version of the layout this module writes. Bump it only for a change an older
# reader would misread or fail on; added attributes and datasets need no bump.
FORMAT_VERSION = 1

FILE_TYPE = "trained_classifier"


class TrainedClassifierFormatError(ValueError):
    """The file is not a trained-classifier file this reader supports."""


@dataclass(frozen=True)
class TrainedClassifierData:
    """Contents of a saved classifier.

    Attributes:
        classifier_mode: Whether the classifier is binary or multi-class.
        classifier_type: ``ClassifierType`` value. Kept as a string so a type this
            JABS does not define can still be named in an error.
        classifier_version: Version of the JABS classifier class that was saved.
        behavior_names: The behavior (binary), or every behavior in class-index
            order without the reserved "None" class (multi-class).
        feature_names: Feature columns in training order.
        feature_version: ``FEATURE_VERSION`` of the training features.
        settings: Settings the classifier was trained with.
        model: Arrays that define the model.
        check_features: Synthetic input rows, shape ``(n_rows, n_features)``.
        check_probabilities: The original model's class probabilities for those
            rows, shape ``(n_rows, n_classes)``.
        app_version: JABS version that wrote the file.
        library_versions: Versions of the libraries that trained the model.
    """

    classifier_mode: ClassifierMode
    classifier_type: str
    classifier_version: int
    behavior_names: Sequence[str]
    feature_names: Sequence[str]
    feature_version: int
    settings: Mapping[str, Any]
    model: Mapping[str, npt.NDArray[Any]]
    check_features: npt.NDArray[np.float32]
    check_probabilities: npt.NDArray[np.float64]
    app_version: str
    library_versions: Mapping[str, str] = field(default_factory=dict)


def write_trained_classifier(path: Path, data: TrainedClassifierData) -> None:
    """Save a trained classifier.

    The file is written beside ``path`` and moved into place once complete, so a
    failed write leaves an existing file as it was.

    Args:
        path: File to write.
        data: The classifier to store.
    """
    path = Path(path)
    partial = path.with_name(f".{path.name}.partial")
    try:
        with h5py.File(partial, "w") as out_h5:
            out_h5.attrs["file_type"] = FILE_TYPE
            out_h5.attrs["format_version"] = FORMAT_VERSION
            out_h5.attrs["feature_version"] = data.feature_version
            out_h5.attrs["app_version"] = data.app_version
            out_h5.attrs["classifier_type"] = data.classifier_type
            out_h5.attrs["classifier_version"] = data.classifier_version
            out_h5.attrs["classifier_mode"] = data.classifier_mode.value
            for name in ("behavior_names", "feature_names"):
                out_h5.create_dataset(
                    name, data=list(getattr(data, name)), dtype=h5py.string_dtype()
                )
            write_project_settings(out_h5, data.settings)
            model = out_h5.create_group("model")
            for name, array in data.model.items():
                _write_array(model, name, array)
            check = out_h5.create_group("check")
            _write_array(check, "features", data.check_features)
            _write_array(check, "probabilities", data.check_probabilities)
            out_h5.create_group("library_versions").attrs.update(data.library_versions)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_trained_classifier(path: Path) -> TrainedClassifierData:
    """Read a saved classifier.

    Args:
        path: File to read.

    Returns:
        The stored classifier.

    Raises:
        TrainedClassifierFormatError: If the file is another kind of HDF5 file, or
            is in a newer format than this reader supports.
        OSError: If the file cannot be opened as HDF5.
    """
    with h5py.File(path, "r") as in_h5:
        _check_format(in_h5, path)
        return TrainedClassifierData(
            classifier_mode=ClassifierMode(in_h5.attrs["classifier_mode"]),
            classifier_type=in_h5.attrs["classifier_type"],
            classifier_version=int(in_h5.attrs["classifier_version"]),
            behavior_names=in_h5["behavior_names"].asstr()[:].tolist(),
            feature_names=in_h5["feature_names"].asstr()[:].tolist(),
            feature_version=int(in_h5.attrs["feature_version"]),
            settings=read_project_settings(in_h5["settings"]),
            model={name: dataset[()] for name, dataset in in_h5["model"].items()},
            check_features=in_h5["check/features"][:],
            check_probabilities=in_h5["check/probabilities"][:],
            app_version=in_h5.attrs["app_version"],
            library_versions=dict(in_h5["library_versions"].attrs),
        )


def read_classifier_mode(path: Path) -> ClassifierMode:
    """Return whether a saved classifier is binary or multi-class, without its model.

    Args:
        path: File to read.

    Raises:
        TrainedClassifierFormatError: As for :func:`read_trained_classifier`.
        OSError: If the file cannot be opened as HDF5.
    """
    with h5py.File(path, "r") as in_h5:
        _check_format(in_h5, path)
        return ClassifierMode(in_h5.attrs["classifier_mode"])


def _check_format(in_h5: h5py.File, path: Path) -> None:
    """Refuse an HDF5 file that is not a saved classifier in a format known here."""
    if in_h5.attrs.get("file_type") != FILE_TYPE:
        raise TrainedClassifierFormatError(f"{Path(path).name} is not a trained classifier file.")
    format_version = int(in_h5.attrs["format_version"])
    if format_version > FORMAT_VERSION:
        raise TrainedClassifierFormatError(
            f"{Path(path).name} uses trained classifier format {format_version}, but this "
            f"JABS reads formats up to {FORMAT_VERSION}. Update JABS to use it."
        )


def _write_array(group: h5py.Group, name: str, array: npt.NDArray[Any]) -> None:
    """Store an array with lossless compression."""
    group.create_dataset(name, data=array, compression="gzip", compression_opts=4, shuffle=True)
