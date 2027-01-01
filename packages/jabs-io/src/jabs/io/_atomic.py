"""Write JSON files so a reader never sees a half-written one."""

from __future__ import annotations

import errno
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"
# seconds to wait before each new attempt to replace a file that Windows says is in use
_REPLACE_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def replace_file(source: Path, destination: Path) -> None:
    """Rename a file over another one, or a folder to a name that is not taken.

    Windows refuses while anything has the destination open, or a file in the folder, such as
    a background scan or a worker process reading it. Readers read the file whole and close
    it, so wait briefly and try again.

    Args:
        source: File or folder to rename.
        destination: File to replace, or the folder's new path.

    Raises:
        OSError: If the file cannot be replaced.
    """
    if _IS_WINDOWS:
        for delay in _REPLACE_RETRY_DELAYS:
            try:
                source.replace(destination)
                return
            except PermissionError:
                time.sleep(delay)
    source.replace(destination)


def temporary_path(directory: Path) -> Path:
    """Return the path of a new temporary file, hidden from code that lists a directory.

    Its name is short and does not repeat another file's: a video's name can be so long that
    nothing can be added to it.

    Args:
        directory: The directory of the file it will replace.
    """
    return directory / f".{uuid.uuid4().hex[:16]}.tmp"


def discard(path: Path) -> None:
    """Delete a temporary file, if it exists. If it can't be deleted now, that is only logged."""
    try:
        delete_file(path)
    except OSError:
        logger.warning("Unable to delete the temporary file %s", path, exc_info=True)


def delete_file(path: Path) -> None:
    """Delete a file, if it exists.

    Windows refuses while anything has the file open, so wait briefly and try again, as
    :func:`replace_file` does.

    Args:
        path: File to delete.

    Raises:
        OSError: If the file cannot be deleted.
    """
    if _IS_WINDOWS:
        for delay in _REPLACE_RETRY_DELAYS:
            try:
                path.unlink(missing_ok=True)
                return
            except PermissionError:
                time.sleep(delay)
    path.unlink(missing_ok=True)


def read_file(path: Path) -> bytes:
    """Read a file whole.

    Windows can refuse for a moment, while a virus scanner has the file open or while it is
    being replaced or deleted, so wait briefly and try again, as :func:`replace_file` does.
    So does NFS, if another host replaced the file after it was opened here.

    Args:
        path: File to read.

    Raises:
        OSError: If the file cannot be read.
    """
    for delay in _REPLACE_RETRY_DELAYS:
        try:
            return path.read_bytes()
        except OSError as e:
            in_use = _IS_WINDOWS and isinstance(e, PermissionError)
            if not in_use and e.errno != errno.ESTALE:
                raise
        time.sleep(delay)
    return path.read_bytes()


def write_json(path: Path, data: Any, *, sort_keys: bool = False) -> None:
    """Write JSON to a sibling temporary file, then rename it over ``path``.

    A reader never sees a half-written file, and a failed write leaves the previous one
    intact. The parent directory must exist.

    The temporary name is **unique per write**, not a fixed ``<name>.tmp``. Two writers in
    the same project directory, such as the GUI and a ``jabs-cli`` command, would
    otherwise share one temporary file and could interleave into a published file that
    mixes both. With distinct temporary files the rename decides, so one write wins whole.

    The rename is deliberately **not** fsynced. A process crash cannot corrupt the file,
    but a power loss or kernel panic can still lose the most recent save, because the
    rename may reach disk before the data blocks do. The GUI writes label files on every
    edit, so an fsync would put disk latency directly in the labeling path.

    Args:
        path: File to write.
        data: Value to serialize.
        sort_keys: Whether to write object keys in sorted order.

    Raises:
        OSError: If the file cannot be written.
        TypeError: If ``data`` holds a value JSON cannot represent.
    """
    # Path.open rather than tempfile.mkstemp: mkstemp forces 0600, which would make the
    # file unreadable to other members of a lab sharing a project directory. A normal
    # create respects the user's umask, as JABS has always done.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=sort_keys)
        replace_file(tmp, path)
    except BaseException:
        # a unique temporary would otherwise accumulate in the directory on every failed
        # write
        tmp.unlink(missing_ok=True)
        raise
