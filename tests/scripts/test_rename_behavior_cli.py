"""Tests for the ``jabs-cli rename-behavior`` subcommand."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest
from click.testing import CliRunner

from jabs.io.annotations import LabelStoreBusy
from jabs.scripts.cli.cli import cli


@pytest.mark.parametrize("error", [KeyError, ValueError, OSError])
def test_a_refused_rename_shows_the_reason(tmp_path: Path, error: type[Exception]) -> None:
    """Every refusal ``Project.rename_behavior`` documents is an error message, not a traceback."""
    reason = "Behavior 'Run' already exists for identity '0'"
    with mock.patch("jabs.scripts.cli.cli.Project") as mock_project:
        project = mock_project.return_value
        project.settings = {"behavior": {"Walk": {}}}
        project.rename_behavior.side_effect = error(reason)
        result = CliRunner().invoke(cli, ["rename-behavior", str(tmp_path), "Walk", "Run"])

    project.rename_behavior.assert_called_once_with("Walk", "Run")
    assert result.exit_code == 1
    assert f"Error: {reason}\n" in result.output


def test_a_rename_another_program_stops_can_be_run_again(tmp_path: Path) -> None:
    """The user is told so, instead of seeing a traceback."""
    with mock.patch("jabs.scripts.cli.cli.Project") as mock_project:
        project = mock_project.return_value
        project.settings = {"behavior": {"Walk": {}}}
        project.rename_behavior.side_effect = LabelStoreBusy(Path("e.jsonl.lock"))
        result = CliRunner().invoke(cli, ["rename-behavior", str(tmp_path), "Walk", "Run"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "e.jsonl" in result.output
    assert "Run the command again" in result.output
