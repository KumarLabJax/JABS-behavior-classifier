"""Click options that select training labels by who made them (ADR 0004).

``export-training``, ``cross-validation`` and ``evaluate`` fit or score models on labels,
so by default they leave out AI labels no person has confirmed. These options change that
selection, and :func:`label_filter_from_options` turns them into a ``LabelFilter``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import click

from jabs.io.labels import AgentPolicy, LabelFilter

F = TypeVar("F", bound=Callable[..., Any])


def label_filter_options(func: F) -> F:
    """Add ``--only-editor``, ``--exclude-editor``, ``--agents`` and ``--exclude-legacy``."""
    options = [
        click.option(
            "--only-editor",
            "only_editors",
            multiple=True,
            metavar="NAME",
            help="Use only labels made by this person, or by an agent for them (repeatable).",
        ),
        click.option(
            "--exclude-editor",
            "exclude_editors",
            multiple=True,
            metavar="NAME",
            help="Leave out labels made by this person, or by an agent for them (repeatable).",
        ),
        click.option(
            "--agents",
            "agents",
            type=click.Choice([p.value for p in AgentPolicy], case_sensitive=False),
            default=AgentPolicy.EXCLUDE.value,
            show_default=True,
            help="AI labels no person has confirmed: leave them out (exclude), use them "
            "too (include), or use only them (only).",
        ),
        click.option(
            "--exclude-legacy",
            "exclude_legacy",
            is_flag=True,
            help="Leave out labels converted from label format 1, whose author is unknown.",
        ),
    ]
    for option in reversed(options):
        func = option(func)
    return func


def label_filter_from_options(
    only_editors: Sequence[str],
    exclude_editors: Sequence[str],
    agents: str,
    exclude_legacy: bool,
) -> LabelFilter:
    """Return the label filter the options describe.

    Raises:
        click.BadParameter: If the options contradict each other.
    """
    try:
        return LabelFilter(
            users=frozenset(only_editors) if only_editors else None,
            exclude_users=frozenset(exclude_editors),
            agents=AgentPolicy(agents.lower()),
            legacy=not exclude_legacy,
        )
    except ValueError as e:
        raise click.BadParameter(str(e)) from e
