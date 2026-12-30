"""Tests for ``jabs-cli classifier-info``."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from jabs.classifier import Classifier
from jabs.core.enums import ClassifierMode, ProjectDistanceUnit
from jabs.core.utils import to_safe_name
from jabs.feature_extraction import FEATURE_VERSION
from jabs.io.trained_classifier import TrainedClassifierInfo, TrainingSummary
from jabs.project.prediction_manager import MULTICLASS_PREDICTION_KEY
from jabs.scripts.cli.classifier_info import describe_classifier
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
    classifier.behavior_name = "Rearing (supported)"
    classifier.set_dict_settings(SETTINGS)
    classifier.train(
        {
            "training_data": pd.DataFrame({"a": values}),
            "training_labels": values.astype(np.int8),
        },
        random_seed=7,
    )
    path = tmp_path / "Grooming.h5"
    classifier.save(path)
    return path


def test_prints_the_description_as_json(saved_classifier: Path) -> None:
    """The output is JSON that a pipeline can parse, with the settings as they were set."""
    result = CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)])

    assert result.exit_code == 0, result.output
    info = json.loads(result.output)
    assert info["behavior_names"] == ["Rearing (supported)"]
    assert info["classifier_mode"] == "binary"
    assert info["classifier_type"] == "Random Forest"
    assert info["feature_version"] == info["jabs_feature_version"] == FEATURE_VERSION
    assert info["settings"] == SETTINGS
    assert info["prediction_name"] == "Rearing_supported"
    assert info["training"] == {
        "seed": 7,
        "labeled_frames": {"not_behavior": 20, "behavior": 20},
        "videos": None,
        "identities": None,
        "training_file_hash": None,
        "label_provenance": None,
    }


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


def test_describes_a_multiclass_classifier() -> None:
    """Frame counts are given per class, and predictions have one shared name."""
    description = describe_classifier(
        TrainedClassifierInfo(
            classifier_mode=ClassifierMode.MULTICLASS,
            classifier_type="XGBoost",
            behavior_names=["Rearing", "Grooming"],
            feature_version=21,
            settings={},
            app_version="1.0",
            training=TrainingSummary(labeled_frames=[5, 3, 4]),
        )
    )
    assert description["training"]["labeled_frames"] == {"None": 5, "Rearing": 3, "Grooming": 4}
    assert description["prediction_name"] == to_safe_name(MULTICLASS_PREDICTION_KEY)


def test_cm_units_is_printed_as_a_boolean() -> None:
    """Old training files store the unit as a number, which the guide does not mention."""
    description = describe_classifier(
        TrainedClassifierInfo(
            classifier_mode=ClassifierMode.BINARY,
            classifier_type="XGBoost",
            behavior_names=["Grooming"],
            feature_version=21,
            settings={"cm_units": ProjectDistanceUnit.CM},
            app_version="1.0",
        )
    )
    assert description["settings"]["cm_units"] is True


def test_incomplete_file_is_refused(saved_classifier: Path) -> None:
    """A classifier file with a part missing gives an error message, not a traceback."""
    with h5py.File(saved_classifier, "r+") as h5:
        del h5["settings"]
    result = CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)])
    assert result.exit_code == 1
    assert f"Unable to read {saved_classifier}" in result.output


def test_verify_accepts_a_working_classifier(saved_classifier: Path) -> None:
    """--verify prints the same description when the classifier can be used."""
    plain = CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)])
    verified = CliRunner().invoke(cli, ["classifier-info", "--verify", str(saved_classifier)])
    assert verified.exit_code == 0, verified.output
    assert verified.output == plain.output


@pytest.mark.parametrize(
    ("problem", "message"),
    [("feature-version", "feature version"), ("model", "could not be rebuilt")],
)
def test_verify_refuses_a_classifier_that_does_not_work_here(
    saved_classifier: Path, problem: str, message: str
) -> None:
    """--verify fails with the reason, where the description alone still succeeds."""
    with h5py.File(saved_classifier, "r+") as h5:
        if problem == "feature-version":
            h5.attrs["feature_version"] = FEATURE_VERSION + 1
        else:
            del h5["model/threshold"]

    assert CliRunner().invoke(cli, ["classifier-info", str(saved_classifier)]).exit_code == 0
    result = CliRunner().invoke(cli, ["classifier-info", "--verify", str(saved_classifier)])
    assert result.exit_code == 1
    assert f"Unable to use {saved_classifier}" in result.output
    assert message in result.output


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
