"""Which label format a project uses, and whether a migration between formats was interrupted.

ADR 0004 (proposed) adds label format 2, ``jabs/labels/<video>.jsonl``, beside format 1,
``jabs/annotations/<video>.json``. ``project.json``'s ``label_format`` records the format,
and its absence means 1. Migrating a project stages the new labels in
``jabs/labels.staging/``, renames that to ``jabs/labels/``, and only then records format
2, so a migration that stops partway leaves one of two states behind:

- ``jabs/labels.staging/`` without ``jabs/labels/``: the project is still in format 1,
  and recovery discards the staging directory.
- ``jabs/labels/`` without ``label_format`` 2: the new labels are in place, and recovery
  finishes the migration.

Recovering an interrupted migration happens when the project is next opened for writing
(see :mod:`jabs.io.project.migration`). This module only reports, and reads nothing but
directory entries.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.core.types import ProjectSettings

from .paths import ProjectPaths

DEFAULT_LABEL_FORMAT = 1
"""The format of a project whose ``project.json`` records none."""

READABLE_LABEL_FORMATS = frozenset({1, 2})
"""The label formats this release reads."""


class UnsupportedLabelFormatError(Exception):
    """Raised when a project keeps its labels in a format this release cannot read."""


class InterruptedMigration(enum.Enum):
    """How far an interrupted label format migration got."""

    STAGED = "staged"
    """The new labels were staged but not moved in; the project is still in format 1."""

    LABELS_IN_PLACE = "labels_in_place"
    """The new labels are in ``jabs/labels/``, but ``project.json`` does not record format 2."""


@dataclass(frozen=True, kw_only=True)
class LabelFormatStatus:
    """The label format a project records, and any migration left unfinished.

    Attributes:
        recorded_format: The value of ``label_format`` in ``project.json``, or
            :data:`DEFAULT_LABEL_FORMAT` when it records none. A value that is not a
            format number is kept as it is.
        interrupted_migration: How far an interrupted migration got, or None if no
            migration was interrupted.
    """

    recorded_format: Any
    interrupted_migration: InterruptedMigration | None

    @property
    def label_format(self) -> Any:
        """The format the labels are in: format 2 once a migration has moved them in."""
        if self.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE:
            return 2
        return self.recorded_format

    @property
    def readable(self) -> bool:
        """Whether this release can read the labels.

        A migration interrupted after the new labels were moved into place has to be
        finished before they are read.
        """
        if self.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE:
            return False
        return _is_format_number(self.label_format) and self.label_format in READABLE_LABEL_FORMATS

    def describe(self) -> str | None:
        """Describe in plain English what keeps the labels from being read as they are.

        Returns:
            The description, or None if the labels are readable and no migration was
            interrupted.
        """
        if self.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE:
            return (
                "A migration to label format 2 was interrupted after the new labels were "
                "moved into jabs/labels/. It has to be finished before the labels can be read."
            )
        if not _is_format_number(self.label_format):
            return f"project.json records an unknown label format: {self.label_format!r}."
        if not self.readable:
            return (
                f"The project's labels are in format {self.label_format}, which this "
                "version of JABS cannot read."
            )
        if self.interrupted_migration is InterruptedMigration.STAGED:
            return (
                "A migration to label format 2 was interrupted while its labels were staged "
                "in jabs/labels.staging/. The project is still in format 1."
            )
        return None

    def raise_if_unreadable(self) -> None:
        """Raise unless this release can read the labels.

        Raises:
            UnsupportedLabelFormatError: If the labels are in a format this release
                cannot read.
        """
        if not self.readable:
            raise UnsupportedLabelFormatError(self.describe())


def _is_format_number(value: Any) -> bool:
    """Return True for a positive int (JSON bools are ints in Python; reject them)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def label_format_status(paths: ProjectPaths, settings: ProjectSettings) -> LabelFormatStatus:
    """Report a project's label format and any interrupted migration.

    Args:
        paths: The project's paths.
        settings: The project's settings, as ``project.json`` holds them.

    Returns:
        The status. Nothing is written.
    """
    recorded = settings.extra.get(LABEL_FORMAT_KEY, DEFAULT_LABEL_FORMAT)
    interrupted: InterruptedMigration | None = None
    # only a format 1 project can be partway through migrating to format 2
    if _is_format_number(recorded) and recorded == 1:
        if paths.labels_dir.is_dir():
            interrupted = InterruptedMigration.LABELS_IN_PLACE
        elif paths.labels_staging_dir.is_dir():
            interrupted = InterruptedMigration.STAGED
    return LabelFormatStatus(recorded_format=recorded, interrupted_migration=interrupted)
