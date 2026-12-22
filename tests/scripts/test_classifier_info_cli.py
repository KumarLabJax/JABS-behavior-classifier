"""Tests for ``jabs-cli classifier-info``."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from jabs.classifier import Classifier
from jabs.feature_extraction import FEATURE_VERSION
from jabs.scripts.cli.cli import cli

SETTINGS = {
    "window_size": 60,
    "cm_units": True,
    "social": False,
    "segmentation": True,
    "static_objects": {"corners": True, "lixit": False},
    "postprocessing": [{"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 5}}],
}


@pytest.fixture
def saved_classifier(tmp_path: Path) -> Path:
    """A saved binary classifier."""
    values = np.repeat([0.0, 1.0], 20)
    classifier = Classifier()
    classifier.behavior_name = "Grooming"
    classifier.set_dict_settings(SETTINGS)
    classifier.train(
        {
            "training_data": pd.DataFrame({"a": values}),
            "training_labels": values.astype(np.int8),
        }
    )
    path = tmp_path / "Grooming.h5"
    classifier.save(path)
    return path


def test_prints_the_description_as_json(saved_classifier: Path) -> None:
    """The output is JSON that a pipeline can parse, with the settings as they were set."""
    result = CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)])

    assert result.exit_code == 0, result.output
    info = json.loads(result.output)
    assert info["behavior_names"] == ["Grooming"]
    assert info["classifier_mode"] == "binary"
    assert info["classifier_type"] == "Random Forest"
    assert info["feature_version"] == info["jabs_feature_version"] == FEATURE_VERSION
    assert info["settings"] == SETTINGS


def test_describes_a_classifier_this_jabs_cannot_use(saved_classifier: Path) -> None:
    """A classifier for other features is described, so the caller can say why it is refused."""
    with h5py.File(saved_classifier, "r+") as h5:
        h5.attrs["feature_version"] = FEATURE_VERSION + 1
    result = CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)])

    assert result.exit_code == 0, result.output
    info = json.loads(result.output)
    assert (info["feature_version"], info["jabs_feature_version"]) == (
        FEATURE_VERSION + 1,
        FEATURE_VERSION,
    )


@pytest.mark.parametrize("content", ["other-hdf5", "not-hdf5"])
def test_other_files_are_refused(tmp_path: Path, content: str) -> None:
    """A file that is not a saved classifier gives an error message, not a traceback."""
    path = tmp_path / "other"
    if content == "other-hdf5":
        h5py.File(path, "w").close()
    else:
        path.write_bytes(b"a pickle, perhaps")
    result = CliRunner().invoke(cli, ["classifier-info", str(path)])
    assert result.exit_code == 1
    assert f"Unable to read {path}" in result.output
