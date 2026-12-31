"""HDF5 layout of a saved classifier.

The file holds a trained JABS classifier as plain arrays and strings. Nothing in
it is pickled, so reading one never runs code from the file, and it does not
depend on the platform, Python version or library versions that wrote it.

Layout::

    / (root)
      attrs: file_type="trained_classifier", format_version, feature_version,
             app_version, classifier_type, classifier_mode
      behavior_names                   the behavior (binary), or every behavior in
                                       class-index order without "None" (multi-class)
      feature_names                    feature columns in training order
      settings/ (group)                training settings, as in a training data file
      model/<name>                     arrays that define the model; which ones
                                       depends on classifier_type
      check/features                   synthetic input rows, one column per feature
      check/probabilities              the original model's output for those rows
      training/ (group)                what the model was trained on; an attribute is
                                       left out when it is not known
        attrs: seed, labeled_frames, n_videos, n_identities, training_file_hash,
               label_provenance (JSON)
      library_versions/ (group)
        attrs: <package>=<version>     libraries that trained the model

Everything but ``model``, ``check`` and ``feature_names`` describes the classifier and is
small, so it can be read without loading the model (:func:`read_classifier_info`).

``feature_version`` is the ``FEATURE_VERSION`` of the features the model was trained on,
and has to match the reader's. ``app_version`` and ``library_versions`` do not: any
release that computes the same features can use the file, and decides whether the model
survived the trip by replaying ``check``.
"""

import errno
import logging
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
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

logger = logging.getLogger(__name__)


class TrainedClassifierFormatError(ValueError):
    """The file is not a trained-classifier file this reader supports."""


@dataclass(frozen=True, kw_only=True)
class TrainingSummary:
    """What a classifier was trained on, for the record; loading it needs none of this.

    Attributes:
        seed: Random seed it was trained with.
        labeled_frames: Labeled frames per class, before balancing or augmentation:
            not-behavior and behavior (binary), or "None" and then each behavior in
            class-index order (multi-class).
        n_videos: Videos the labels came from.
        n_identities: Animals the labels came from, counted separately in each video.
        training_file_hash: Hash of the exported training file it was trained from.
        label_provenance: Which labels it was trained on, as JSON: the label filter, and
            the labeled frames and bouts by source (people, confirmed AI proposals,
            unconfirmed AI labels, legacy) in all and as used. See
            ``jabs.io.labels.LabelProvenance``.
    """

    seed: int | None = None
    labeled_frames: Sequence[int] | None = None
    n_videos: int | None = None
    n_identities: int | None = None
    training_file_hash: str | None = None
    label_provenance: str | None = None


@dataclass(frozen=True, kw_only=True)
class TrainedClassifierInfo:
    """Description of a saved classifier, without its model.

    Attributes:
        classifier_mode: Whether the classifier is binary or multi-class.
        classifier_type: ``ClassifierType`` value. Kept as a string so a type this
            JABS does not define can still be named in an error.
        behavior_names: The behavior (binary), or every behavior in class-index
            order without the reserved "None" class (multi-class).
        feature_version: ``FEATURE_VERSION`` of the training features.
        settings: Settings the classifier was trained with, such as the window size,
            whether distances are in cm, and which feature groups it uses.
        app_version: JABS version that wrote the file.
        library_versions: Versions of the libraries that trained the model.
        training: What the model was trained on.
    """

    classifier_mode: ClassifierMode
    classifier_type: str
    behavior_names: Sequence[str]
    feature_version: int
    settings: Mapping[str, Any]
    app_version: str
    library_versions: Mapping[str, str] = field(default_factory=dict)
    training: TrainingSummary = field(default_factory=TrainingSummary)

    @property
    def window_size(self) -> int | None:
        """Window size of the features the classifier uses, or None if not recorded."""
        return self.settings.get("window_size")


@dataclass(frozen=True, kw_only=True)
class TrainedClassifierData(TrainedClassifierInfo):
    """Complete contents of a saved classifier.

    Attributes:
        feature_names: Feature columns in training order.
        model: Arrays that define the model.
        check_features: Synthetic input rows, shape ``(n_rows, n_features)``.
        check_probabilities: The original model's class probabilities for those
            rows, shape ``(n_rows, n_classes)``.
    """

    feature_names: Sequence[str]
    model: Mapping[str, npt.NDArray[Any]]
    check_features: npt.NDArray[np.float32]
    check_probabilities: npt.NDArray[np.float64]


def write_trained_classifier(path: Path, data: TrainedClassifierData) -> None:
    """Save a trained classifier.

    The file is written beside ``path`` and moved into place once complete, so a
    failed write leaves an existing file as it was. Replacing a file keeps its
    permissions, and a symbolic link keeps pointing to the file that is replaced.

    Args:
        path: File to write.
        data: The classifier to store.

    Raises:
        PermissionError: If ``path`` is an existing file that is not writable.
        OSError: If the file cannot be written.
    """
    path = Path(path).resolve()
    if path.exists() and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    # unique, so that overlapping writes to the same path don't share a temporary file
    partial = path.with_name(f".{uuid.uuid4().hex}.partial")
    try:
        with h5py.File(partial, "w") as out_h5:
            out_h5.attrs["file_type"] = FILE_TYPE
            out_h5.attrs["format_version"] = FORMAT_VERSION
            out_h5.attrs["feature_version"] = data.feature_version
            out_h5.attrs["app_version"] = data.app_version
            out_h5.attrs["classifier_type"] = data.classifier_type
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
            out_h5.create_group("training").attrs.update(
                {name: value for name, value in asdict(data.training).items() if value is not None}
            )
        if path.exists():
            shutil.copymode(path, partial)
        partial.replace(path)
        logger.debug("Wrote trained classifier %s", path)
    finally:
        partial.unlink(missing_ok=True)


def read_trained_classifier(path: Path) -> TrainedClassifierData:
    """Read a saved classifier.

    Args:
        path: File to read.

    Returns:
        The stored classifier.

    Raises:
        TrainedClassifierFormatError: If the file is another kind of file, or is in a
            newer format than this reader supports.
        OSError: If the file cannot be read.
    """
    with _open(path) as in_h5:
        return TrainedClassifierData(
            **_read_info(in_h5),
            feature_names=in_h5["feature_names"].asstr()[:].tolist(),
            model={name: dataset[()] for name, dataset in in_h5["model"].items()},
            check_features=in_h5["check/features"][:],
            check_probabilities=in_h5["check/probabilities"][:],
        )


def read_classifier_info(path: Path) -> TrainedClassifierInfo:
    """Read what a saved classifier is and how it was trained, without its model.

    Args:
        path: File to read.

    Returns:
        The classifier's description.

    Raises:
        TrainedClassifierFormatError: As for :func:`read_trained_classifier`.
        OSError: If the file cannot be read.
    """
    with _open(path) as in_h5:
        return TrainedClassifierInfo(**_read_info(in_h5))


def _read_info(in_h5: h5py.File) -> dict[str, Any]:
    """Return the fields of :class:`TrainedClassifierInfo` from an open file."""
    # a later release may record more, without a new format version
    known = {field.name for field in fields(TrainingSummary)}
    return {
        "classifier_mode": ClassifierMode(in_h5.attrs["classifier_mode"]),
        "classifier_type": in_h5.attrs["classifier_type"],
        "behavior_names": in_h5["behavior_names"].asstr()[:].tolist(),
        "feature_version": int(in_h5.attrs["feature_version"]),
        "settings": read_project_settings(in_h5["settings"]),
        "app_version": in_h5.attrs["app_version"],
        "library_versions": dict(in_h5["library_versions"].attrs),
        "training": TrainingSummary(
            **{
                name: value.tolist() if isinstance(value, np.generic | np.ndarray) else value
                for name, value in in_h5["training"].attrs.items()
                if name in known
            }
        ),
    }


@contextmanager
def _open(path: Path) -> Iterator[h5py.File]:
    """Open a saved classifier, refusing any other file.

    Raises:
        TrainedClassifierFormatError: If the file is not a saved classifier in a format
            known here.
        OSError: If the file cannot be read.
    """
    name = Path(path).name
    if Path(path).is_file() and not h5py.is_hdf5(path):
        raise TrainedClassifierFormatError(
            f"{name} is not a portable classifier file. Classifiers saved by earlier JABS "
            "releases are pickles; convert them with jabs-cli export-classifier."
        )
    with h5py.File(path, "r") as in_h5:
        if in_h5.attrs.get("file_type") != FILE_TYPE:
            raise TrainedClassifierFormatError(f"{name} is not a trained classifier file.")
        format_version = int(in_h5.attrs["format_version"])
        if format_version > FORMAT_VERSION:
            raise TrainedClassifierFormatError(
                f"{name} uses trained classifier format {format_version}, but this "
                f"JABS reads formats up to {FORMAT_VERSION}. Update JABS to use it."
            )
        yield in_h5


def _write_array(group: h5py.Group, name: str, array: npt.NDArray[Any]) -> None:
    """Store an array with lossless compression."""
    group.create_dataset(name, data=array, compression="gzip", compression_opts=4, shuffle=True)
