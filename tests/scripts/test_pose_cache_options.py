"""Tests for the ``--cache-dir`` option shared by the commands that open a pose file.

The point of :mod:`jabs.scripts.cli.pose_cache_options` is that the four commands
cannot drift apart, so these tests assert exactly that: every command exposes the
flag with the same spelling, type, default and help text, and the shared decorator
builds a separate ``Option`` per command rather than handing them one object.
"""

import click
from click.testing import CliRunner

from jabs.scripts.cli.cli import cli
from jabs.scripts.cli.pose_cache_options import pose_cache_dir_option

# The jabs-cli subcommands that take --cache-dir.
POSE_CACHE_COMMANDS = ("convert-to-nwb", "compute-features", "draw-path", "export-video")


def _cache_dir_param(command: click.Command) -> click.Parameter:
    """Return the ``--cache-dir`` parameter of a command."""
    params = {param.name: param for param in command.params}
    assert "cache_dir" in params, f"{command.name} has no --cache-dir option"
    return params["cache_dir"]


def _spec(param: click.Parameter) -> tuple:
    """Summarize the parts of the option that have to agree between commands."""
    return (
        tuple(param.opts),
        tuple(param.secondary_opts),
        param.default,
        repr(param.type),
        getattr(param, "help", None),
        getattr(param, "show_default", None),
    )


def test_every_pose_command_declares_the_same_cache_dir_option() -> None:
    """The flag means the same thing in each command that opens a pose file."""
    group = cli
    assert isinstance(group, click.Group)
    specs = {}
    for name in POSE_CACHE_COMMANDS:
        command = group.get_command(click.Context(group), name)
        assert command is not None, f"{name} is not registered on jabs-cli"
        specs[name] = _spec(_cache_dir_param(command))

    assert len(set(specs.values())) == 1, f"--cache-dir differs between commands: {specs}"


def test_decorator_adds_only_the_cache_dir_option() -> None:
    """The decorator attaches exactly one parameter, named ``cache_dir``."""

    @click.command()
    @pose_cache_dir_option
    def command(cache_dir) -> None:
        """Stub command body."""

    assert [param.name for param in command.params] == ["cache_dir"]


def test_decorator_builds_a_fresh_option_per_command() -> None:
    """Sharing one decorator must not share one ``Option`` instance."""

    @click.command()
    @pose_cache_dir_option
    def first(cache_dir) -> None:
        """Stub command body."""

    @click.command()
    @pose_cache_dir_option
    def second(cache_dir) -> None:
        """Stub command body."""

    assert first.params[0] is not second.params[0]
    assert _spec(first.params[0]) == _spec(second.params[0])


def test_cache_dir_defaults_to_none_and_parses_a_path(tmp_path) -> None:
    """The option is optional and yields a ``Path`` when given."""
    seen = {}

    @click.command()
    @pose_cache_dir_option
    def command(cache_dir) -> None:
        """Stub command body."""
        seen["cache_dir"] = cache_dir

    runner = CliRunner()
    assert runner.invoke(command, []).exit_code == 0
    assert seen["cache_dir"] is None

    assert runner.invoke(command, ["--cache-dir", str(tmp_path)]).exit_code == 0
    assert seen["cache_dir"] == tmp_path
