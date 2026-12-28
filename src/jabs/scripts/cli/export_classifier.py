"""Convert a classifier saved by an earlier JABS release to a portable file."""

import logging
from pathlib import Path

import click
import h5py

from jabs.io.trained_classifier import read_classifier_info
from jabs.scripts.classify import load_classifier_file

logger = logging.getLogger(__name__)


@click.command(name="export-classifier")
@click.argument(
    "classifier",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--outfile",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="File to write. Default is CLASSIFIER with the suffix .h5.",
)
def export_classifier_command(classifier: Path, outfile: Path | None) -> None:
    """Convert a classifier pickle from an earlier JABS release to a portable file.

    CLASSIFIER is a .pickle file saved by an earlier release of the JABS GUI or
    jabs-classify train. Classifiers saved by this release are already portable and
    can be copied to another computer as they are.

    Run this where the pickle still loads: with the library versions that wrote it.
    """
    if h5py.is_hdf5(classifier):
        try:
            read_classifier_info(classifier)
        except (KeyError, OSError, ValueError) as e:
            raise click.ClickException(f"Unable to convert {classifier}: {e}") from e
        raise click.ClickException(
            f"{classifier} is not a pickle. Classifiers saved by this JABS release are "
            "already portable; copy the file instead."
        )
    if outfile is None:
        outfile = classifier.with_suffix(".h5")
        if outfile.exists():
            raise click.ClickException(f"{outfile} already exists. Choose a file with --outfile.")
    try:
        load_classifier_file(classifier).save(outfile)
    except Exception as e:
        raise click.ClickException(f"Unable to convert {classifier}: {e}") from e
    logger.info("Converted classifier %s to %s", classifier, outfile)
    click.echo(f"Saved classifier to {outfile}")
