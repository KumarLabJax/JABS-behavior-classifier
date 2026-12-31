"""What the ``jabs-cli labels`` commands share: who is writing, JSON output, the project.

Every command that changes labels names its editor. The worst outcome is an agent writing
as a person, since that is what attribution exists to prevent, so a command that sees a
known agent environment marker (Claude Code sets ``CLAUDECODE=1``, for example) and was
given no agent refuses to write until it gets ``--agent`` or ``--as-human``. Detection is
best effort: it catches the honest mistake, not a determined one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, TypeVar

import click

from jabs.io.annotations import AnnotationStore
from jabs.io.labels import AGENT_ENV_VAR, Editor
from jabs.io.project import ProjectPaths, UnsupportedLabelFormatError, open_label_store

F = TypeVar("F", bound=Callable[..., Any])

AGENT_MARKERS: Final = (
    "CLAUDECODE",
    "GEMINI_CLI",
    "CODEX_SANDBOX",
    "CODEX_SANDBOX_NETWORK_DISABLED",
)
"""Environment variables that agents set in the shells they run commands in."""


def json_option(func: F) -> F:
    """Add ``--json``: print one JSON object instead of text."""
    return click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")(func)


def editor_options(func: F) -> F:
    """Add the options every command that changes labels takes."""
    options = [
        click.option(
            "--editor",
            "editor_name",
            metavar="NAME",
            help="The person accountable for the change. Default: JABS_EDITOR, the Labeler "
            "name preference, then the user name.",
        ),
        click.option(
            "--agent",
            "agent_name",
            metavar="NAME",
            help="The agent making the change for the person, such as "
            "claude-code/claude-opus-5-5. Default: JABS_AGENT.",
        ),
        click.option(
            "--as-human",
            is_flag=True,
            help="State that a person directed this change, when an agent environment is "
            "detected and no agent is given.",
        ),
        click.option(
            "--overwrite-human",
            is_flag=True,
            help="Let an agent change or remove labels a person made. Without it, an "
            "agent's change skips those frames and says how many it skipped.",
        ),
    ]
    for option in reversed(options):
        func = option(func)
    return func


def detected_agent_marker() -> str | None:
    """Return the first agent environment marker that is set, or None."""
    return next((name for name in AGENT_MARKERS if os.environ.get(name)), None)


def resolve_editor(editor_name: str | None, agent_name: str | None, as_human: bool) -> Editor:
    """Return the editor a writing command attributes its change to.

    Raises:
        click.UsageError: If an agent environment is detected and neither an agent nor
            ``--as-human`` was given, or a name is invalid.
    """
    try:
        editor = Editor.from_environment(user=editor_name, agent=agent_name)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if editor.agent is None and not as_human:
        marker = detected_agent_marker()
        if marker is not None:
            raise click.UsageError(
                f"{marker} is set, so this looks like an agent's shell. Name the agent with "
                f"--agent (or {AGENT_ENV_VAR}) so its labels are attributed to it, or pass "
                "--as-human if a person directed this change."
            )
    if editor.agent is not None and as_human:
        raise click.UsageError("--as-human and an agent cannot be given together")
    return editor


def emit(as_json: bool, data: dict[str, Any], lines: list[str]) -> None:
    """Print a result as JSON or as lines of text."""
    if as_json:
        click.echo(json.dumps(data, indent=2, sort_keys=False, default=str))
    else:
        for line in lines:
            click.echo(line)


def project_paths(directory: Path) -> ProjectPaths:
    """Return a project's paths, checking that it is a JABS project.

    Raises:
        click.ClickException: If the directory is not a JABS project.
    """
    paths = ProjectPaths(Path(directory))
    if not paths.project_file.exists():
        raise click.ClickException(f"{directory} is not a JABS project (no jabs/project.json)")
    return paths


def label_store(paths: ProjectPaths) -> AnnotationStore:
    """Open a project's label store for its label format, without opening the project.

    Raises:
        click.ClickException: If the labels are in a format this release cannot read.
    """
    try:
        return open_label_store(paths)
    except UnsupportedLabelFormatError as e:
        raise click.ClickException(str(e)) from e
