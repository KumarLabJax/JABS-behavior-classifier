"""Describe a saved classifier without loading its model."""

import json
from pathlib import Path

import click

from jabs.feature_extraction import FEATURE_VERSION
from jabs.io.trained_classifier import read_classifier_info


@click.command(name="classifier-info")
@click.argument(
    "classifier",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
def classifier_info_command(classifier: Path) -> None:
    """Print what a trained classifier is and how it was trained, as JSON.

    CLASSIFIER is an .h5 file saved by the JABS GUI or jabs-classify train. Its model is
    not loaded.

    A classifier can only be used where feature_version, the feature version it was
    trained with, equals jabs_feature_version, the one this JABS installation computes.
    """
    try:
        info = read_classifier_info(classifier)
    except (OSError, ValueError) as e:
        raise click.ClickException(f"Unable to read {classifier}: {e}") from e
    click.echo(
        json.dumps(
            {
                "behavior_names": info.behavior_names,
                "classifier_mode": info.classifier_mode,
                "classifier_type": info.classifier_type,
                "feature_version": info.feature_version,
                "jabs_feature_version": FEATURE_VERSION,
                "settings": info.settings,
                "app_version": info.app_version,
                "library_versions": info.library_versions,
            },
            indent=2,
        )
    )
