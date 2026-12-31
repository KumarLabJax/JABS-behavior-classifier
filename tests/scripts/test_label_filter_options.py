"""Tests for the click options that select training labels by who made them."""

from __future__ import annotations

import json

import click
import pytest
from click.testing import CliRunner

from jabs.io.labels import AgentPolicy, Editor, LabelFilter
from jabs.scripts.cli.label_filter_options import (
    label_filter_from_options,
    label_filter_options,
)

AGENT = "claude-code/claude-opus-5-5"


@click.command()
@label_filter_options
def _show_filter(
    only_editors: tuple[str, ...],
    exclude_editors: tuple[str, ...],
    agents: str,
    exclude_legacy: bool,
) -> None:
    """Print the label filter the options describe, as JSON."""
    label_filter = label_filter_from_options(only_editors, exclude_editors, agents, exclude_legacy)
    click.echo(json.dumps(label_filter.to_dict(), sort_keys=True))


def _filter_from_command(*args: str) -> LabelFilter:
    """Run the test command with some options and return the filter it built."""
    result = CliRunner().invoke(_show_filter, list(args))
    assert result.exit_code == 0, result.output
    return LabelFilter.from_dict(json.loads(result.stdout))


def test_defaults_leave_out_unconfirmed_ai_labels() -> None:
    """With no options, the filter is the training default: no unconfirmed AI labels."""
    label_filter = label_filter_from_options((), (), "exclude", False)

    assert label_filter == LabelFilter(agents=AgentPolicy.EXCLUDE)
    assert label_filter.legacy
    assert not label_filter.accepts(Editor("alice", agent=AGENT))
    assert label_filter.accepts(Editor("alice"))
    assert label_filter.accepts(Editor("alice", proposed_by=AGENT))
    assert label_filter.accepts(Editor("alice", legacy=True))


def test_only_and_exclude_editors() -> None:
    """--only-editor and --exclude-editor select people, with their agents' labels."""
    label_filter = label_filter_from_options(("alice", "bob"), ("bob",), "include", False)

    assert label_filter.users == frozenset({"alice", "bob"})
    assert label_filter.exclude_users == frozenset({"bob"})
    assert label_filter.accepts(Editor("alice", agent=AGENT))
    assert not label_filter.accepts(Editor("bob"))
    assert not label_filter.accepts(Editor("carol"))


@pytest.mark.parametrize(
    ("agents", "policy"),
    [
        ("include", AgentPolicy.INCLUDE),
        ("INCLUDE", AgentPolicy.INCLUDE),
        ("only", AgentPolicy.ONLY),
        ("Only", AgentPolicy.ONLY),
        ("exclude", AgentPolicy.EXCLUDE),
    ],
)
def test_agents_policy_is_case_insensitive(agents: str, policy: AgentPolicy) -> None:
    """--agents takes include, exclude or only, in any case."""
    assert label_filter_from_options((), (), agents, False).agents is policy


def test_exclude_legacy() -> None:
    """--exclude-legacy leaves out labels converted from format 1."""
    label_filter = label_filter_from_options((), (), "exclude", True)

    assert not label_filter.legacy
    assert not label_filter.accepts(Editor("alice", legacy=True))
    assert label_filter.accepts(Editor("alice"))


def test_invalid_agents_value_is_a_bad_parameter() -> None:
    """An agents value that is not a policy raises click.BadParameter."""
    with pytest.raises(click.BadParameter):
        label_filter_from_options((), (), "sometimes", False)


def test_decorator_defaults_to_excluding_ai_labels() -> None:
    """The options default to leaving out unconfirmed AI labels and keeping legacy ones."""
    assert _filter_from_command() == LabelFilter(agents=AgentPolicy.EXCLUDE)


def test_decorator_passes_every_option() -> None:
    """The four options reach the filter, repeatable editor options included."""
    label_filter = _filter_from_command(
        "--only-editor",
        "alice",
        "--only-editor",
        "bob",
        "--exclude-editor",
        "carol",
        "--agents",
        "INCLUDE",
        "--exclude-legacy",
    )

    assert label_filter == LabelFilter(
        users=frozenset({"alice", "bob"}),
        exclude_users=frozenset({"carol"}),
        agents=AgentPolicy.INCLUDE,
        legacy=False,
    )


def test_decorator_refuses_an_unknown_agents_choice() -> None:
    """click refuses an --agents value that is not a choice."""
    result = CliRunner().invoke(_show_filter, ["--agents", "sometimes"])

    assert result.exit_code == 2
    assert "--agents" in result.output


def test_decorator_help_shows_the_default() -> None:
    """The help names every option and shows exclude as the default."""
    result = CliRunner().invoke(_show_filter, ["--help"])

    assert result.exit_code == 0, result.output
    for option in ("--only-editor", "--exclude-editor", "--agents", "--exclude-legacy"):
        assert option in result.output
    assert "default: exclude" in result.output
