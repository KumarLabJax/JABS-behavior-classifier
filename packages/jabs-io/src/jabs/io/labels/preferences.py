"""The *Labeler name* preference, kept in a small user file that needs no Qt.

The GUI shows and edits this name, and :meth:`jabs.io.labels.Editor.from_environment` reads
it, so the CLI and the GUI resolve the same editor. It lives in
``<user config dir>/jabs/editor.json``, not in the GUI's ``QSettings``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Final

import platformdirs

from jabs.io._atomic import write_json

from .names import is_valid_editor_name

logger = logging.getLogger(__name__)

PREFERENCE_DIR_ENV_VAR: Final = "JABS_CONFIG_DIR"
"""Environment variable that moves the user configuration directory, mainly for tests."""

_KEY: Final = "labeler"


def preference_file() -> Path:
    """Return the path of the file that holds the *Labeler name* preference."""
    override = os.environ.get(PREFERENCE_DIR_ENV_VAR)
    base = Path(override) if override else Path(platformdirs.user_config_dir()) / "jabs"
    return base / "editor.json"


def read_labeler_name() -> str | None:
    """Return the *Labeler name* preference, or None if it is unset or unreadable."""
    path = preference_file()
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("Cannot read the labeler name preference in %s", path, exc_info=True)
        return None
    name = data.get(_KEY) if isinstance(data, dict) else None
    if name is None:
        return None
    if not is_valid_editor_name(name):
        logger.warning("Ignoring an invalid labeler name in %s: %r", path, name)
        return None
    return name


def write_labeler_name(name: str | None) -> None:
    """Set or clear the *Labeler name* preference.

    Args:
        name: The editor name, or None to clear the preference.

    Raises:
        ValueError: If the name is not a valid editor name.
        OSError: If the file cannot be written.
    """
    path = preference_file()
    if name is None:
        path.unlink(missing_ok=True)
        return
    if not is_valid_editor_name(name):
        raise ValueError(f"invalid editor name: {name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {_KEY: name})
    logger.info("Labeler name set to %s", name)
