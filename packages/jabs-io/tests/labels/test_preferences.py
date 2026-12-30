"""Tests for the Qt-free *Labeler name* preference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jabs.io.labels import read_labeler_name, write_labeler_name
from jabs.io.labels.preferences import preference_file


def test_preference_file_follows_the_config_dir_override(
    isolated_editor_environment: Path,
) -> None:
    """JABS_CONFIG_DIR moves the preference file, so tests never touch the real one."""
    assert preference_file() == isolated_editor_environment / "editor.json"


def test_unset_preference_reads_none() -> None:
    """With no preference file there is no labeler name."""
    assert read_labeler_name() is None


def test_write_then_read(isolated_editor_environment: Path) -> None:
    """A written name reads back, and the file is created with its directory."""
    write_labeler_name("gbeane")

    assert read_labeler_name() == "gbeane"
    assert json.loads((isolated_editor_environment / "editor.json").read_text()) == {
        "labeler": "gbeane"
    }


def test_write_none_clears_the_preference() -> None:
    """Writing None removes the preference."""
    write_labeler_name("gbeane")
    write_labeler_name(None)

    assert read_labeler_name() is None
    assert not preference_file().exists()


def test_write_none_without_a_file_is_fine() -> None:
    """Clearing a preference that was never set does nothing."""
    write_labeler_name(None)

    assert read_labeler_name() is None


def test_write_refuses_an_invalid_name() -> None:
    """An invalid editor name is never stored."""
    with pytest.raises(ValueError, match="invalid editor name"):
        write_labeler_name(" gbeane")

    assert not preference_file().exists()


@pytest.mark.parametrize(
    "content",
    ["not json", "[1, 2]", '{"labeler": " padded"}', '{"labeler": 5}', '{"other": "x"}'],
    ids=["garbled", "not-an-object", "invalid-name", "not-a-string", "no-key"],
)
def test_unusable_preference_reads_none(isolated_editor_environment: Path, content: str) -> None:
    """A garbled or invalid preference file is ignored rather than raising."""
    isolated_editor_environment.mkdir(parents=True)
    (isolated_editor_environment / "editor.json").write_text(content, encoding="utf-8")

    assert read_labeler_name() is None
