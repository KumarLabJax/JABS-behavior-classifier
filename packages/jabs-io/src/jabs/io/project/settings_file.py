"""Read and write a JABS project's settings file, ``jabs/project.json``.

The file is written whole, but a JABS session holds it in memory for as long as the
project is open, and other writers (``jabs-cli`` commands, scripts, an MCP server) can
save it meanwhile. :func:`save_project_file` therefore saves only what the session
changed: it merges the session's changes since it last read the file into what is on
disk now, so neither writer silently undoes the other.

Every key and value is kept as it is unless the caller changed it, so a file
round-trips unchanged even when it holds keys this release does not know.
:class:`~jabs.core.types.ProjectSettings` gives a typed view of the content.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from jabs.core.constants import (
    BEHAVIORS_KEY,
    DEFAULT_WINDOW_SIZE,
    VIDEO_FILES_KEY,
    WINDOW_SIZES_KEY,
)
from jabs.core.types import ProjectSettings
from jabs.io._atomic import write_json

logger = logging.getLogger(__name__)

# stands for a key that one version of the file does not have
_MISSING = object()

# what a session fills in for a key the file lacks, which is not a change to the file
_ASSUMED: dict[str, Any] = {WINDOW_SIZES_KEY: [DEFAULT_WINDOW_SIZE]}


def read_project_file(path: Path) -> dict[str, Any]:
    """Read a project settings file.

    Args:
        path: Path to ``project.json``.

    Returns:
        The file's content, or an empty dict if the file does not exist.

    Raises:
        ValueError: If the file is not valid JSON (``json.JSONDecodeError``) or not UTF-8
            (``UnicodeDecodeError``).
        OSError: If the file exists but cannot be read.
    """
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_project_settings(path: Path) -> ProjectSettings:
    """Read a project settings file into its typed view.

    Args:
        path: Path to ``project.json``.

    Returns:
        The settings. Values JABS cannot use are listed in its ``problems``.

    Raises:
        ValueError: As for :func:`read_project_file`.
        OSError: If the file exists but cannot be read.
    """
    return ProjectSettings.from_dict(read_project_file(path))


def write_project_file(path: Path, data: Mapping[str, Any]) -> None:
    """Replace a project settings file with ``data``.

    The write is atomic (see :func:`jabs.io._atomic.write_json`) and uses the layout JABS
    has always written: two-space indent, keys sorted. The project's ``jabs`` directory is
    not created: if it is gone, the project was moved while it was open.

    Args:
        path: Path to ``project.json``.
        data: The complete content to write.

    Raises:
        OSError: If the file cannot be written.
        TypeError: If ``data`` holds a value JSON cannot represent.
    """
    write_json(path, data, sort_keys=True)


def save_project_file(
    path: Path,
    data: Mapping[str, Any],
    *,
    base: Mapping[str, Any] | None,
    check: Callable[[Mapping[str, Any], Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Save a writer's changes to a project settings file, keeping other writers' changes.

    ``base`` is the content the writer last read or wrote; ``data`` is its content now.
    If the file still holds ``base``, ``data`` is written as it is. If another writer
    changed the file since, the changes from ``base`` to ``data`` are merged into the
    file's current content (see :func:`merge_project_data`), so both sets of changes are
    kept. A file that is missing, damaged or empty has no changes to merge: it is replaced
    with ``data``.

    The file is read and replaced without a lock, so a save by another writer in the few
    milliseconds between the two can still be lost.

    Args:
        path: Path to ``project.json``.
        data: The writer's content.
        base: The content the writer last read or wrote, or None to write ``data`` as it
            is whatever the file holds.
        check: Called just before writing with the content to write and the content of the
            file it replaces (empty without a ``base``). An exception from it stops the
            save. It is what can refuse two writers' changes that don't fit together.

    Returns:
        The content written, as plain JSON values. The writer should use it as its new
        content and its new ``base``.

    Raises:
        OSError: If the file cannot be read or written.
        TypeError: If the content holds a value JSON cannot represent.
    """
    # an enum must equal the string that the file holds for it
    content: dict[str, Any] = json.loads(json.dumps(data))
    current: dict[str, Any] = {}
    if base is not None:
        current = _read_for_merge(path, base)
        if not _same(current, base):
            content = merge_project_data(
                {**_ASSUMED, **base}, {**_ASSUMED, **content}, {**_ASSUMED, **current}
            )
            logger.info("Merged changes another program saved to %s", path)
    if check is not None:
        check(content, current)
    write_project_file(path, content)
    return content


def _read_for_merge(path: Path, base: Mapping[str, Any]) -> dict[str, Any]:
    """Return the file's content, or ``base`` if the file holds no settings to merge.

    No program deletes every setting of a project, so a file without any was lost or
    damaged. Merging it would delete them from this writer's content too.

    Args:
        path: Path to ``project.json``.
        base: The content the writer last read or wrote.
    """
    try:
        current = read_project_file(path)
    except ValueError as e:
        logger.warning("Replacing %s, which is not valid JSON: %s", path, e)
        return dict(base)
    if current and isinstance(current, dict):
        return current
    if base:
        logger.warning("Replacing %s, which is missing or holds no settings", path)
    return dict(base)


def merge_project_data(
    base: Mapping[str, Any], ours: Mapping[str, Any], theirs: Mapping[str, Any]
) -> dict[str, Any]:
    """Three-way merge of two versions of a project settings file.

    Objects are merged key by key, at every depth, and the window sizes one by one. Any
    other value, other lists included, is replaced whole. For each value: if only one side changed it from ``base``, that side
    wins; if both made the same change, it is kept. If both changed it differently,
    ``ours`` wins and the key is logged as a conflict. A key removed on one side and left
    unchanged on the other is removed.

    A behavior or a video that either side removed stays removed, even if the other side
    changed it, which is logged too. A renamed behavior would otherwise come back under
    its old name, without the labels that went to the new one.

    Args:
        base: The version both sides started from.
        ours: The version being saved.
        theirs: The version on disk now.

    Returns:
        The merged content.
    """
    conflicts: list[str] = []
    merged = _merge_value(base, ours, theirs, (), conflicts)
    for conflict in conflicts:
        logger.warning(
            "Both this session and another program changed project setting %s", conflict
        )
    return dict(merged) if isinstance(merged, Mapping) else {}


def _merge_value(
    base: Any, ours: Any, theirs: Any, key_path: tuple[str, ...], conflicts: list[str]
) -> Any:
    """Merge one value; ``_MISSING`` stands for a key a version does not have.

    Args:
        base: The value both sides started from.
        ours: The value being saved.
        theirs: The value on disk now.
        key_path: Keys leading to this value, for conflict messages.
        conflicts: List to append each conflict to: its dotted key path, and what is kept.

    Returns:
        The merged value, or ``_MISSING`` if the key should be absent.
    """
    if _same(ours, base):
        return theirs
    if _same(theirs, base) or _same(ours, theirs):
        return ours
    if isinstance(ours, Mapping) and isinstance(theirs, Mapping):
        base_object = base if isinstance(base, Mapping) else {}
        merged: dict[str, Any] = {}
        for key in dict.fromkeys([*theirs, *ours]):
            value = _merge_value(
                base_object.get(key, _MISSING),
                ours.get(key, _MISSING),
                theirs.get(key, _MISSING),
                (*key_path, key),
                conflicts,
            )
            if value is not _MISSING:
                merged[key] = value
        return merged
    if key_path == (WINDOW_SIZES_KEY,) and isinstance(ours, list) and isinstance(theirs, list):
        kept = base if isinstance(base, list) else []
        return [
            *(size for size in theirs if size in ours or size not in kept),
            *(size for size in ours if size not in theirs and size not in kept),
        ]
    name = ".".join(key_path)
    is_behavior_or_video = len(key_path) == 2 and key_path[0] in (BEHAVIORS_KEY, VIDEO_FILES_KEY)
    if is_behavior_or_video and (ours is _MISSING or theirs is _MISSING):
        conflicts.append(f"{name}; it stays removed")
        return _MISSING
    conflicts.append(f"{name}; keeping this session's value")
    return ours


def _same(a: Any, b: Any) -> bool:
    """Return whether two JSON values, either of which may be ``_MISSING``, are equal.

    JSON ``true`` and ``1`` are different values here, although they compare equal in
    Python, so changing one to the other counts as a change.
    """
    if a is _MISSING or b is _MISSING:
        return a is b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return type(a) is type(b) and a == b
