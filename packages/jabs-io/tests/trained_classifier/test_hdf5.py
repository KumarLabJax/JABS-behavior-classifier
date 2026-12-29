"""Tests for the saved classifier file format."""

import dataclasses
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from jabs.core.enums import ClassifierMode
from jabs.io.trained_classifier import (
    FORMAT_VERSION,
    TrainedClassifierData,
    TrainedClassifierFormatError,
    TrainingSummary,
    hdf5,
    read_classifier_info,
    read_trained_classifier,
    write_trained_classifier,
)


@pytest.fixture
def data() -> TrainedClassifierData:
    """A small multi-class classifier with made-up model arrays."""
    return TrainedClassifierData(
        classifier_mode=ClassifierMode.MULTICLASS,
        classifier_type="Random Forest",
        behavior_names=["Rearing", "Grooming"],
        feature_names=["base_features angle NOSE", "température"],
        feature_version=21,
        settings={"window_size": 5, "social": True, "static_objects": {"lixit": False}},
        model={"threshold": np.array([0.1, -2.0]), "blob": np.arange(9, dtype=np.uint8)},
        check_features=np.array([[1.5, np.nan]], dtype=np.float32),
        check_probabilities=np.array([[0.25, 0.5, 0.25]]),
        app_version="1.2.3",
        library_versions={"scikit-learn": "1.10.0"},
        training=TrainingSummary(seed=0, labeled_frames=[30, 10, 20], n_videos=2),
    )


def test_round_trip(data: TrainedClassifierData, tmp_path: Path) -> None:
    """Every field reads back as it was written, arrays with their dtypes."""
    path = tmp_path / "classifier.h5"
    write_trained_classifier(path, data)
    result = read_trained_classifier(path)

    arrays = {"model", "check_features", "check_probabilities"}
    for field in dataclasses.fields(data):
        if field.name not in arrays:
            assert getattr(result, field.name) == getattr(data, field.name), field.name
    assert result.model.keys() == data.model.keys()
    for name, array in data.model.items():
        np.testing.assert_array_equal(result.model[name], array)
        assert result.model[name].dtype == array.dtype
    np.testing.assert_array_equal(result.check_features, data.check_features)
    np.testing.assert_array_equal(result.check_probabilities, data.check_probabilities)


def test_info_does_not_need_the_model(data: TrainedClassifierData, tmp_path: Path) -> None:
    """The description reads back complete from a file whose model is gone."""
    path = tmp_path / "classifier.h5"
    write_trained_classifier(path, data)
    with h5py.File(path, "r+") as h5:
        del h5["model"], h5["check"], h5["feature_names"]

    info = read_classifier_info(path)

    for field in dataclasses.fields(info):
        assert getattr(info, field.name) == getattr(data, field.name), field.name
    assert info.window_size == 5


def test_training_details_of_a_later_release_are_ignored(
    data: TrainedClassifierData, tmp_path: Path
) -> None:
    """A later release can record more about the training without a new format version."""
    path = tmp_path / "classifier.h5"
    write_trained_classifier(path, data)
    with h5py.File(path, "r+") as h5:
        h5["training"].attrs["added_later"] = 1

    assert read_classifier_info(path).training == data.training
    assert read_trained_classifier(path).training == data.training


def test_failed_write_keeps_the_existing_file(data: TrainedClassifierData, tmp_path: Path) -> None:
    """A write that fails partway leaves the earlier export and nothing else."""
    path = tmp_path / "classifier.h5"
    write_trained_classifier(path, data)
    before = path.read_bytes()

    broken = dataclasses.replace(data, model={"bad": np.array([object()])})
    with pytest.raises(TypeError):
        write_trained_classifier(path, broken)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_read_only_file_is_not_replaced(data: TrainedClassifierData, tmp_path: Path) -> None:
    """A classifier protected against writing is kept."""
    path = tmp_path / "classifier.h5"
    path.write_bytes(b"protected")
    path.chmod(0o444)
    if os.access(path, os.W_OK):
        pytest.skip("this user can write to read-only files")

    with pytest.raises(PermissionError, match=r"classifier\.h5"):
        write_trained_classifier(path, data)

    assert path.read_bytes() == b"protected"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX permissions and symbolic links")
def test_replacing_a_file_keeps_its_mode_and_links(
    data: TrainedClassifierData, tmp_path: Path
) -> None:
    """Saving through a symbolic link updates its target, which keeps its permissions."""
    target = tmp_path / "shared" / "classifier.h5"
    target.parent.mkdir()
    target.touch()
    target.chmod(0o660)
    link = tmp_path / "classifier.h5"
    link.symlink_to(target)

    write_trained_classifier(link, data)

    assert link.is_symlink()
    assert read_classifier_info(target).app_version == data.app_version
    assert target.stat().st_mode & 0o777 == 0o660


def test_overlapping_writes_both_succeed(
    data: TrainedClassifierData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second write to the same path during the first one breaks neither."""
    path = tmp_path / "classifier.h5"
    write_settings = hdf5.write_project_settings

    def write_during_write(*args) -> None:
        monkeypatch.setattr(hdf5, "write_project_settings", write_settings)
        write_trained_classifier(path, dataclasses.replace(data, app_version="second"))
        assert read_classifier_info(path).app_version == "second"
        write_settings(*args)

    monkeypatch.setattr(hdf5, "write_project_settings", write_during_write)
    write_trained_classifier(path, data)

    assert read_trained_classifier(path).app_version == data.app_version
    assert list(tmp_path.iterdir()) == [path]


def test_newer_format_is_refused(data: TrainedClassifierData, tmp_path: Path) -> None:
    """A file from a later format asks the user to update."""
    path = tmp_path / "classifier.h5"
    write_trained_classifier(path, data)
    with h5py.File(path, "r+") as h5:
        h5.attrs["format_version"] = FORMAT_VERSION + 1
    with pytest.raises(TrainedClassifierFormatError, match="Update JABS"):
        read_trained_classifier(path)


def test_other_hdf5_file_is_refused(tmp_path: Path) -> None:
    """An HDF5 file of another kind is refused."""
    path = tmp_path / "pose.h5"
    h5py.File(path, "w").close()
    with pytest.raises(TrainedClassifierFormatError, match="not a trained classifier"):
        read_trained_classifier(path)


def test_pickle_is_refused_without_opening_it(tmp_path: Path) -> None:
    """A file that is not HDF5 is refused with a hint about old classifiers."""
    path = tmp_path / "old.pickle"
    path.write_bytes(b"cos\nsystem\n(S'exit 1'\ntR.")
    for read in (read_classifier_info, read_trained_classifier):
        with pytest.raises(TrainedClassifierFormatError, match="export-classifier"):
            read(path)


def test_missing_file_is_reported_as_missing(tmp_path: Path) -> None:
    """A path that does not exist is not mistaken for another kind of file."""
    with pytest.raises(FileNotFoundError):
        read_classifier_info(tmp_path / "missing.h5")
