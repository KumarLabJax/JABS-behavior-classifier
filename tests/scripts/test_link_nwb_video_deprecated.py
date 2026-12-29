"""The deprecated ``jabs-cli link-nwb-video`` forwards to ``jabs-pose-file link-nwb-video``."""

import logging
from pathlib import Path
from unittest import mock

import pytest
from click.testing import CliRunner

from jabs.scripts.cli import link_nwb_video
from jabs.scripts.cli.cli import cli


@pytest.fixture(autouse=True)
def _nwb_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the command run whether or not the nwb extra is installed."""
    monkeypatch.setattr(link_nwb_video, "require_link_support", lambda *, verify: None)


@pytest.fixture
def forward(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Stand in for jabs-pose-file, succeeding."""
    stub = mock.Mock(return_value=0)
    monkeypatch.setattr(link_nwb_video, "pose_file_main", stub)
    return stub


def test_logs_a_deprecation_warning(
    tmp_path: Path, forward: mock.Mock, caplog: pytest.LogCaptureFixture
) -> None:
    """Running the command logs that it is deprecated and names its replacement."""
    with caplog.at_level(logging.WARNING):
        result = CliRunner().invoke(cli, ["link-nwb-video", str(tmp_path), str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert "jabs-cli link-nwb-video is deprecated" in caplog.text
    assert "jabs-pose-file link-nwb-video" in caplog.text


def test_forwards_the_defaults(tmp_path: Path, forward: mock.Mock) -> None:
    """With no options only the directories are forwarded, after ``--``."""
    CliRunner().invoke(cli, ["link-nwb-video", str(tmp_path), str(tmp_path)])

    forward.assert_called_once_with(["link-nwb-video", "--", str(tmp_path), str(tmp_path)])


def test_forwards_every_option(tmp_path: Path, forward: mock.Mock) -> None:
    """--dry-run, --no-verify and jabs-cli's --verbose all reach jabs-pose-file."""
    result = CliRunner().invoke(
        cli,
        ["--verbose", "link-nwb-video", "--dry-run", "--no-verify", str(tmp_path), str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    forward.assert_called_once_with(
        [
            "link-nwb-video",
            "--dry-run",
            "--no-verify",
            "--verbose",
            "--",
            str(tmp_path),
            str(tmp_path),
        ]
    )


def test_exit_code_is_passed_through(tmp_path: Path, forward: mock.Mock) -> None:
    """A file that could not be linked fails the command with jabs-pose-file's exit code."""
    forward.return_value = 1

    result = CliRunner().invoke(cli, ["link-nwb-video", str(tmp_path), str(tmp_path)])

    assert result.exit_code == 1


def test_forwarded_arguments_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """jabs-pose-file reads the forwarded arguments: an empty directory is its error."""
    result = CliRunner().invoke(cli, ["link-nwb-video", str(tmp_path), str(tmp_path)])

    assert result.exit_code == 1
    assert f"no .nwb files found in {tmp_path}" in result.output + capsys.readouterr().err
