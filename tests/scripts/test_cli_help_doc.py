"""The user guide's ``jabs-cli --help`` listing must match the real command group.

``cli-tools.md`` pastes the output of ``jabs-cli --help`` so readers can see every
subcommand without installing JABS. Nothing regenerates that block, so a command
added, renamed, or given a new summary leaves the guide describing a CLI that no
longer exists - both in the online docs and in the copy bundled with the GUI. This
test pins the pasted listing to the command group it claims to show.
"""

import re
from pathlib import Path

import click

from jabs.resources import DOCS_DIR
from jabs.scripts.cli.cli import cli

CLI_TOOLS_DOC = Path(str(DOCS_DIR / "user_guide" / "cli-tools.md"))

# A line of click's "Commands:" section: two leading spaces, the command name, at
# least two spaces, then the command's short help.
_COMMAND_LINE = re.compile(r"^ {2}(\S+) {2,}(\S.*)$")

# Click truncates a short help that does not fit the terminal; this limit is wider
# than any line the group produces, so the expected text is never truncated here.
_NO_TRUNCATION = 200


def _documented_commands() -> list[tuple[str, str]]:
    """Return the ``(name, short help)`` pairs the guide's help listing shows."""
    lines = CLI_TOOLS_DOC.read_text(encoding="utf-8").splitlines()
    start = lines.index("Commands:")
    documented = []
    for line in lines[start + 1 :]:
        match = _COMMAND_LINE.match(line)
        if match is None:
            break
        documented.append((match.group(1), match.group(2)))
    return documented


def _registered_commands() -> list[tuple[str, str]]:
    """Return the ``(name, short help)`` pairs ``jabs-cli --help`` would print."""
    ctx = click.Context(cli)
    return [
        (name, cli.get_command(ctx, name).get_short_help_str(limit=_NO_TRUNCATION))
        for name in cli.list_commands(ctx)
    ]


def test_user_guide_lists_every_jabs_cli_command() -> None:
    """Every registered subcommand appears in the guide, in the order click prints it."""
    assert [name for name, _ in _documented_commands()] == [
        name for name, _ in _registered_commands()
    ]


def test_user_guide_command_summaries_match_their_short_help() -> None:
    """Each documented summary is the command's own short help, not a stale paraphrase."""
    assert dict(_documented_commands()) == dict(_registered_commands())
