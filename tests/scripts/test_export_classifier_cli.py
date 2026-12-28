"""Tests for ``jabs-cli export-classifier``."""

from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from jabs.classifier import Classifier
from jabs.scripts.cli.cli import cli


@pytest.fixture
def saved_classifier(tmp_path: Path) -> Path:
    """A trained classifier pickled the way earlier releases saved one."""
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.standard_normal((100, 3)), columns=["a", "b", "c"])
    classifier = Classifier()
    classifier.behavior_name = "Grooming"
    classifier.set_dict_settings({"window_size": 5})
    classifier.train(
        {"training_data": features, "training_labels": (features["a"] > 0).to_numpy(np.int8)}
    )
    path = tmp_path / "Grooming.pickle"
    joblib.dump(classifier, path)
    return path


def test_default_output_is_beside_the_classifier(saved_classifier: Path) -> None:
    """Without --outfile the new file goes next to the pickle."""
    result = CliRunner().invoke(cli, ["export-classifier", str(saved_classifier)])

    out_path = saved_classifier.with_name("Grooming.h5")
    assert result.exit_code == 0, result.output
    assert str(out_path) in result.output
    assert Classifier.from_file(out_path).behavior_name == "Grooming"


def test_outfile_option(saved_classifier: Path, tmp_path: Path) -> None:
    """--outfile chooses the file to write."""
    out_path = tmp_path / "shared.h5"
    result = CliRunner().invoke(
        cli, ["export-classifier", str(saved_classifier), "--outfile", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    assert Classifier.from_file(out_path).behavior_name == "Grooming"


def test_unreadable_classifier_is_reported(tmp_path: Path) -> None:
    """A file that is not a classifier gives an error message, not a traceback."""
    path = tmp_path / "broken.pickle"
    path.write_bytes(b"not a classifier")
    result = CliRunner().invoke(cli, ["export-classifier", str(path)])
    assert result.exit_code == 1
    assert f"Unable to convert {path}" in result.output


def test_default_output_does_not_replace_a_file(saved_classifier: Path) -> None:
    """A newer classifier already saved under the default name is kept."""
    newer = saved_classifier.with_suffix(".h5")
    newer.write_bytes(b"newer")
    result = CliRunner().invoke(cli, ["export-classifier", str(saved_classifier)])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert newer.read_bytes() == b"newer"


def test_portable_input_is_refused(saved_classifier: Path, tmp_path: Path) -> None:
    """There is nothing to convert in a file this release saved."""
    path = tmp_path / "new.h5"
    Classifier.from_file(saved_classifier).save(path)
    result = CliRunner().invoke(cli, ["export-classifier", str(path)])
    assert result.exit_code == 1
    assert "already portable" in result.output


def test_other_hdf5_file_is_refused(tmp_path: Path) -> None:
    """A pose or training file is not mistaken for a portable classifier."""
    path = tmp_path / "video_pose.h5"
    h5py.File(path, "w").close()
    result = CliRunner().invoke(cli, ["export-classifier", str(path)])
    assert result.exit_code == 1
    assert "not a trained classifier" in result.output
    assert "already portable" not in result.output
