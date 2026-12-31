"""Tests for jabs.io.project.label_format."""

from pathlib import Path

import pytest

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.core.types import ProjectSettings
from jabs.io.project import (
    InterruptedMigration,
    ProjectPaths,
    UnsupportedLabelFormatError,
    label_format_status,
)


def _status(project_dir: Path, project_json: dict | None = None):
    """Return the label format status of ``project_dir`` with the given project.json content."""
    settings = ProjectSettings.from_dict(project_json or {})
    return label_format_status(ProjectPaths(project_dir), settings)


def test_absent_label_format_means_format_1(tmp_path: Path) -> None:
    """A project.json without label_format is in format 1, which is readable."""
    status = _status(tmp_path)

    assert status.recorded_format == 1
    assert status.label_format == 1
    assert status.interrupted_migration is None
    assert status.readable
    assert status.describe() is None
    status.raise_if_unreadable()


def test_recorded_format_2_is_readable(tmp_path: Path) -> None:
    """Format 2 is recorded, and this release reads it."""
    status = _status(tmp_path, {LABEL_FORMAT_KEY: 2})

    assert status.label_format == 2
    assert status.readable
    status.raise_if_unreadable()


def test_recorded_format_3_is_not_readable(tmp_path: Path) -> None:
    """A format newer than this release is refused, never read as format 1."""
    status = _status(tmp_path, {LABEL_FORMAT_KEY: 3})

    assert status.label_format == 3
    assert not status.readable
    with pytest.raises(UnsupportedLabelFormatError, match="format 3"):
        status.raise_if_unreadable()


def test_format_2_project_with_labels_dir_is_not_interrupted(tmp_path: Path) -> None:
    """A migrated project's jabs/labels/ is where its labels belong, not a leftover."""
    (tmp_path / "jabs" / "labels").mkdir(parents=True)

    assert _status(tmp_path, {LABEL_FORMAT_KEY: 2}).interrupted_migration is None


@pytest.mark.parametrize(
    "value",
    ["2", True, 0, -1, 1.0, None],
    ids=["str", "bool", "zero", "negative", "float", "null"],
)
def test_unknown_recorded_format_is_not_readable(tmp_path: Path, value: object) -> None:
    """A value that is not a format number is kept, and refused as unknown."""
    status = _status(tmp_path, {LABEL_FORMAT_KEY: value})

    assert status.recorded_format == value
    assert not status.readable
    assert "unknown label format" in status.describe()


def test_labels_dir_without_format_2_is_an_interrupted_migration(tmp_path: Path) -> None:
    """jabs/labels/ in a format 1 project means the new labels were moved in."""
    (tmp_path / "jabs" / "labels").mkdir(parents=True)
    (tmp_path / "jabs" / "labels.staging").mkdir()

    status = _status(tmp_path, {LABEL_FORMAT_KEY: 1})

    assert status.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE
    assert status.recorded_format == 1
    assert status.label_format == 2
    assert not status.readable
    assert "interrupted" in status.describe()


def test_staging_dir_alone_is_an_interrupted_migration_still_in_format_1(tmp_path: Path) -> None:
    """jabs/labels.staging/ alone leaves the project in format 1, which stays readable."""
    (tmp_path / "jabs" / "labels.staging").mkdir(parents=True)

    status = _status(tmp_path)

    assert status.interrupted_migration is InterruptedMigration.STAGED
    assert status.label_format == 1
    assert status.readable
    assert "jabs/labels.staging/" in status.describe()


def test_a_file_named_labels_is_not_a_migration(tmp_path: Path) -> None:
    """Only a directory counts as migrated labels."""
    (tmp_path / "jabs").mkdir()
    (tmp_path / "jabs" / "labels").write_text("not a directory")

    assert _status(tmp_path).interrupted_migration is None


def test_status_reads_only(tmp_path: Path) -> None:
    """Checking the status of a folder with no jabs directory creates nothing."""
    _status(tmp_path)

    assert list(tmp_path.iterdir()) == []
