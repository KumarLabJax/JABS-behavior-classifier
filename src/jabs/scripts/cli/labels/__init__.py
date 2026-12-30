"""The ``jabs-cli labels`` command group: read, change, migrate and check labels (ADR 0004).

\b
Reading:   list, blame, summary, export
Changing:  set, clear, apply, remove, confirm, reassign
Files:     migrate, check, git-setup, git-merge-driver

Every command that changes labels takes --editor, --agent (or JABS_AGENT) and
--overwrite-human. An agent's change skips frames a person labeled unless
--overwrite-human is given, and says how many it skipped. In an agent's shell a change
without --agent is refused; pass --as-human if a person directed it.
"""

from __future__ import annotations

import click

from .edit import (
    apply_command,
    clear_command,
    confirm_command,
    reassign_command,
    remove_command,
    set_command,
)
from .files import check_command, git_merge_driver_command, git_setup_command, migrate_command
from .read import blame_command, export_command, list_command, summary_command


@click.group(
    name="labels",
    help=__doc__,
    short_help="Read, change, migrate and check a JABS project's labels.",
    context_settings={"max_content_width": 120},
)
def labels_group() -> None:
    """Read, change, migrate and check a project's labels."""


for _command in (
    list_command,
    blame_command,
    summary_command,
    export_command,
    set_command,
    clear_command,
    apply_command,
    remove_command,
    confirm_command,
    reassign_command,
    migrate_command,
    check_command,
    git_setup_command,
    git_merge_driver_command,
):
    labels_group.add_command(_command)

__all__ = ["labels_group"]
