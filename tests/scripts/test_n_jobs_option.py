"""Tests for the shared ``-j/--n-jobs`` option in ``jabs.scripts.n_jobs_option``."""

import argparse

import click
import pytest
from click.testing import CliRunner

from jabs.scripts.n_jobs_option import (
    ALL_CORES,
    add_n_jobs_argument,
    n_jobs_option,
    parse_n_jobs,
    resolve_n_jobs,
)


@pytest.mark.parametrize("value", ["1", "16"])
def test_parse_n_jobs_accepts_positive_whole_numbers(value: str) -> None:
    """A whole number of at least 1 is a thread count."""
    assert parse_n_jobs(value) == int(value)


@pytest.mark.parametrize(
    ("value", "message"),
    [("0", "at least 1"), ("-1", "at least 1"), ("2.5", "whole number"), ("all", "whole number")],
)
def test_parse_n_jobs_rejects_other_values(value: str, message: str) -> None:
    """Anything else is an argparse usage error with a reason."""
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        parse_n_jobs(value)


@pytest.mark.parametrize(
    ("argv", "expected"), [([], ALL_CORES), (["-j", "3"], 3), (["--n-jobs", "5"], 5)]
)
def test_add_n_jobs_argument_defaults_to_all_cores(argv: list[str], expected: int) -> None:
    """The argparse option parses ``-j``/``--n-jobs`` and defaults to all cores."""
    parser = argparse.ArgumentParser()
    add_n_jobs_argument(parser)

    assert parser.parse_args(argv).n_jobs == expected


@pytest.mark.parametrize(("argv", "expected"), [([], "None"), (["-j", "3"], "3")])
def test_n_jobs_option_passes_the_value_or_none(argv: list[str], expected: str) -> None:
    """The Click option passes the given count, or None when it is not given."""

    @click.command()
    @n_jobs_option
    def command(n_jobs: int | None) -> None:
        click.echo(repr(n_jobs))

    result = CliRunner().invoke(command, argv)

    assert result.exit_code == 0, result.output
    assert result.output.strip() == expected


def test_n_jobs_option_rejects_zero() -> None:
    """The Click option rejects a count below 1."""

    @click.command()
    @n_jobs_option
    def command(n_jobs: int | None) -> None:
        pass

    result = CliRunner().invoke(command, ["-j", "0"])

    assert result.exit_code == 2


@pytest.mark.parametrize(("n_jobs", "expected"), [(None, ALL_CORES), (4, 4)])
def test_resolve_n_jobs(n_jobs: int | None, expected: int) -> None:
    """An option that was not given means all cores."""
    assert resolve_n_jobs(n_jobs) == expected
