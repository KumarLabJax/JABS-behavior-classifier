"""The deprecated ``jabs-cli convert-to-nwb`` forwards to ``jabs-pose-file convert-to-nwb``."""

import logging
from pathlib import Path
from unittest import mock

import pytest
from click.testing import CliRunner

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.scripts.cli.cli import cli

_FORWARD = "jabs.scripts.cli.cli.pose_file_main"


@pytest.fixture
def pose_path(tmp_path: Path) -> Path:
    """An input path that exists, as click.Path(exists=True) requires."""
    path = tmp_path / "session_pose_est_v6.h5"
    path.write_bytes(b"")
    return path


@pytest.fixture(autouse=True)
def _nwb_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the command run whether or not the nwb extra is installed."""
    for module in ("jabs.scripts.cli.cli", "jabs.io.internal.pose_file.cli"):
        monkeypatch.setattr(f"{module}.require_nwb_support", lambda **_kwargs: None)


def test_logs_a_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch, pose_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Running the command logs that it is deprecated and names its replacement."""
    monkeypatch.setattr(_FORWARD, mock.Mock(return_value=0))

    with caplog.at_level(logging.WARNING):
        result = CliRunner().invoke(cli, ["convert-to-nwb", str(pose_path), "out.nwb"])

    assert result.exit_code == 0, result.output
    assert "jabs-cli convert-to-nwb is deprecated" in caplog.text
    assert "jabs-pose-file convert-to-nwb" in caplog.text


def test_forwards_the_defaults(monkeypatch: pytest.MonkeyPatch, pose_path: Path) -> None:
    """With no options only the paths are forwarded, after ``--``."""
    forward = mock.Mock(return_value=0)
    monkeypatch.setattr(_FORWARD, forward)

    CliRunner().invoke(cli, ["convert-to-nwb", str(pose_path), "out.nwb"])

    forward.assert_called_once_with(["convert-to-nwb", "--", str(pose_path), "out.nwb"])


def test_forwards_every_option(
    monkeypatch: pytest.MonkeyPatch, pose_path: Path, tmp_path: Path
) -> None:
    """Every option reaches jabs-pose-file, values as --name=value so a leading - is safe."""
    forward = mock.Mock(return_value=0)
    monkeypatch.setattr(_FORWARD, forward)
    subjects = tmp_path / "subjects.json"
    subjects.write_text("{}")
    session = tmp_path / "session.json"
    session.write_text("{}")

    result = CliRunner().invoke(
        cli,
        [
            "convert-to-nwb",
            str(pose_path),
            "out.nwb",
            "--multisubject",
            "--session-description",
            "-a session",
            "--subjects",
            str(subjects),
            "--session-metadata",
            str(session),
            "--no-segmentation",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )

    assert result.exit_code == 0, result.output
    forward.assert_called_once_with(
        [
            "convert-to-nwb",
            "--multisubject",
            "--session-description=-a session",
            f"--subjects={subjects}",
            f"--session-metadata={session}",
            "--no-segmentation",
            f"--cache-dir={tmp_path / 'cache'}",
            "--",
            str(pose_path),
            "out.nwb",
        ]
    )


@pytest.mark.parametrize("flags", [[], ["--multisubject"]], ids=["default", "multisubject"])
def test_missing_extra_gets_the_jabs_advice(
    monkeypatch: pytest.MonkeyPatch, pose_path: Path, flags: list[str]
) -> None:
    """A missing NWB package, ndx-multisubjects included, is answered with JABS's extra."""
    forward = mock.Mock(return_value=0)
    monkeypatch.setattr(_FORWARD, forward)
    require = mock.Mock(side_effect=MissingOptionalDependencyError("missing", extra="nwb"))
    monkeypatch.setattr("jabs.scripts.cli.cli.require_nwb_support", require)

    result = CliRunner().invoke(cli, ["convert-to-nwb", str(pose_path), "out.nwb", *flags])

    assert result.exit_code == 1
    assert "jabs-behavior-classifier[nwb]" in result.output
    require.assert_called_once_with(multisubject=bool(flags))
    forward.assert_not_called()


def test_help_example_keeps_its_line_break() -> None:
    """The example in --help is the two-line command, continuation included."""
    result = CliRunner().invoke(cli, ["convert-to-nwb", "--help"])
    lines = [line.strip() for line in result.output.splitlines()]
    first = "jabs-pose-file convert-to-nwb session_pose_est_v6.h5 session.nwb \\"
    assert lines[lines.index(first) + 1] == "--subjects subjects.json"


def test_exit_code_is_passed_through(monkeypatch: pytest.MonkeyPatch, pose_path: Path) -> None:
    """A failed conversion fails the command with jabs-pose-file's exit code."""
    monkeypatch.setattr(_FORWARD, mock.Mock(return_value=1))

    result = CliRunner().invoke(cli, ["convert-to-nwb", str(pose_path), "out.nwb"])

    assert result.exit_code == 1


def test_forwarded_arguments_parse(monkeypatch: pytest.MonkeyPatch, pose_path: Path) -> None:
    """jabs-pose-file reads the forwarded arguments as the user gave them."""
    run = mock.Mock()
    monkeypatch.setattr("jabs.io.internal.pose_file.cli.run_conversion", run)

    result = CliRunner().invoke(
        cli,
        [
            "convert-to-nwb",
            str(pose_path),
            "out.nwb",
            "--session-description",
            "-a session",
            "--no-segmentation",
        ],
    )

    assert result.exit_code == 0, result.output
    kwargs = run.call_args.kwargs
    assert kwargs["input_path"] == pose_path
    assert kwargs["output_path"] == Path("out.nwb")
    assert kwargs["session_description"] == "-a session"
    assert kwargs["segmentation"] is False
    assert kwargs["multisubject"] is False
