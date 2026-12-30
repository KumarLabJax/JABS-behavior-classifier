"""Describe a saved classifier, and optionally verify that it works here."""

import json
from pathlib import Path
from typing import Any

import click

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.core.utils import to_safe_name
from jabs.feature_extraction import FEATURE_VERSION
from jabs.io.trained_classifier import TrainedClassifierInfo, read_classifier_info
from jabs.project.prediction_manager import MULTICLASS_PREDICTION_KEY
from jabs.scripts.classify import load_classifier_file


def describe_classifier(info: TrainedClassifierInfo) -> dict[str, Any]:
    """Return the description the command prints.

    Args:
        info: The saved classifier's description.
    """
    if info.classifier_mode == ClassifierMode.MULTICLASS:
        prediction_key = MULTICLASS_PREDICTION_KEY
        class_names = [MULTICLASS_NONE_BEHAVIOR, *info.behavior_names]
    else:
        prediction_key = next(iter(info.behavior_names), None)
        class_names = ["not_behavior", "behavior"]
    training = info.training
    settings = dict(info.settings)
    if "cm_units" in settings:
        # a classifier from an old training file can hold a ProjectDistanceUnit here
        settings["cm_units"] = bool(settings["cm_units"])
    return {
        "behavior_names": info.behavior_names,
        "prediction_name": None if prediction_key is None else to_safe_name(prediction_key),
        "classifier_mode": info.classifier_mode,
        "classifier_type": info.classifier_type,
        "feature_version": info.feature_version,
        "jabs_feature_version": FEATURE_VERSION,
        "settings": settings,
        "training": {
            "seed": training.seed,
            "labeled_frames": None
            if training.labeled_frames is None
            else dict(zip(class_names, training.labeled_frames, strict=True)),
            "videos": training.n_videos,
            "identities": training.n_identities,
            "training_file_hash": training.training_file_hash,
            "label_provenance": None
            if training.label_provenance is None
            else json.loads(training.label_provenance),
        },
        "app_version": info.app_version,
        "library_versions": info.library_versions,
    }


@click.command(name="classifier-info")
@click.argument(
    "classifier",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--verify",
    is_flag=True,
    help="Also load the model and check that this JABS installation can use it. Exits with "
    "an error if it cannot.",
)
def classifier_info_command(classifier: Path, verify: bool) -> None:
    """Print what a trained classifier is and how it was trained, as JSON.

    CLASSIFIER is an .h5 file saved by the JABS GUI or jabs-classify train. Its model is
    not loaded unless --verify is given. Pickles are refused without being opened.

    A classifier can only be used where feature_version, the feature version it was
    trained with, equals jabs_feature_version, the one this JABS installation computes.
    """
    try:
        description = describe_classifier(read_classifier_info(classifier))
    except (KeyError, OSError, ValueError) as e:  # KeyError: part of the file is missing
        raise click.ClickException(f"Unable to read {classifier}: {e}") from e
    if verify:
        try:
            load_classifier_file(classifier, allow_pickle=False)
        except Exception as e:
            raise click.ClickException(f"Unable to use {classifier}: {e}") from e
    click.echo(json.dumps(description, indent=2))
