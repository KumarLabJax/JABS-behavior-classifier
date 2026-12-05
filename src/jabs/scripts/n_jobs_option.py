"""The ``-j/--n-jobs`` option shared by the command-line tools that train or run a classifier.

These tools train and run classifiers on every available core by default. On a shared
machine, such as an HPC node, ``-j N`` caps classifier training and prediction at ``N``
CPU threads. ``jabs-classify`` parses its arguments
with argparse and ``jabs-cli`` with Click, so this module provides the option for both;
it lives outside the ``jabs.scripts.cli`` package so that ``jabs-classify`` can import
it without importing ``jabs-cli``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any, TypeVar

import click

#: The ``n_jobs`` value that tells the classifier libraries to use all available cores.
ALL_CORES = -1

N_JOBS_HELP = (
    "Maximum number of CPU threads for classifier training and prediction. Defaults to all "
    "available cores; set it when sharing a machine, such as an HPC node "
    "(e.g. -j $SLURM_CPUS_PER_TASK)."
)

F = TypeVar("F", bound=Callable[..., Any])


def parse_n_jobs(value: str) -> int:
    """Parse a ``-j/--n-jobs`` value for argparse.

    Args:
        value: The value given on the command line.

    Returns:
        The number of CPU threads, at least 1.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a whole number of at least 1.
    """
    try:
        n_jobs = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if n_jobs < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n_jobs}")
    return n_jobs


def add_n_jobs_argument(parser: argparse.ArgumentParser) -> None:
    """Add ``-j/--n-jobs`` to an argparse parser, defaulting to all available cores.

    Args:
        parser: The parser to add the argument to.
    """
    parser.add_argument(
        "-j",
        "--n-jobs",
        type=parse_n_jobs,
        default=ALL_CORES,
        metavar="N",
        help=N_JOBS_HELP,
    )


def n_jobs_option(func: F) -> F:
    """Add ``-j/--n-jobs`` to a Click command.

    The command receives ``n_jobs``: the number of threads given, or ``None`` when the
    option was not given; pass it through :func:`resolve_n_jobs`.

    Args:
        func: The command function to decorate.

    Returns:
        The decorated command function.
    """
    return click.option(
        "-j",
        "--n-jobs",
        "n_jobs",
        type=click.IntRange(min=1),
        default=None,
        metavar="N",
        help=N_JOBS_HELP,
    )(func)


def resolve_n_jobs(n_jobs: int | None) -> int:
    """Return the ``n_jobs`` to use for a Click ``-j/--n-jobs`` value.

    Args:
        n_jobs: The option's value, ``None`` when it was not given.

    Returns:
        ``n_jobs``, or :data:`ALL_CORES` when it was not given.
    """
    return ALL_CORES if n_jobs is None else n_jobs
