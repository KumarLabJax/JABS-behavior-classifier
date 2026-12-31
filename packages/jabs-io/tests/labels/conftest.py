"""Shared fixtures for the jabs.io.labels tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from jabs.io.labels import AGENT_ENV_VAR, EDITOR_ENV_VAR
from jabs.io.labels.preferences import PREFERENCE_DIR_ENV_VAR


@pytest.fixture(autouse=True)
def isolated_editor_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the developer's editor settings out of every test.

    The *Labeler name* preference is redirected to an empty directory, and
    ``JABS_EDITOR`` and ``JABS_AGENT`` are cleared.

    Returns:
        The directory the preference file is read from.
    """
    config_dir = tmp_path / "config"
    monkeypatch.setenv(PREFERENCE_DIR_ENV_VAR, str(config_dir))
    monkeypatch.delenv(EDITOR_ENV_VAR, raising=False)
    monkeypatch.delenv(AGENT_ENV_VAR, raising=False)
    return config_dir
