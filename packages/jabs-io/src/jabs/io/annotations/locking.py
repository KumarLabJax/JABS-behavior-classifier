"""A lock file that makes a label save's check-and-replace atomic across processes and hosts.

The lock holds a random token, the host and the pid. It is created from a finished
temporary file with ``os.link``, which fails if the lock exists, so it never exists without
its contents. Where hard links are not supported it is created with ``O_CREAT | O_EXCL``
and then written; a lock that is still empty counts as held. Both are atomic on local
filesystems and on NFSv3 and later.

A save holds the lock for well under a second. A lock is stale if its process is gone (on
the same host), or if a waiting writer has seen the same token in it, or the same empty
file, for :data:`STALE_AFTER` seconds by its own monotonic clock. Clocks on different hosts
are never compared. That time is counted across attempts within a process, so a GUI that
retries on a timer notices a stale lock as surely as a CLI command that waits.

To break a stale lock, a writer first creates ``<lock>.reclaim`` the same way, reads the
lock again, deletes it only if it is still the one judged stale, deletes the reclaim file,
and competes for the lock like any other writer. Only one writer at a time can be
deciding. A reclaim file left by a crash is never broken automatically.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from types import TracebackType
from typing import Final

from jabs.io._atomic import delete_file

from .errors import LabelStoreBusy

logger = logging.getLogger(__name__)

LOCK_TIMEOUT: Final = 1.0
"""Seconds a writer waits for a lock before giving up with ``LabelStoreBusy``."""

STALE_AFTER: Final = 30.0
"""Seconds a waiting writer must see the same lock before it counts as stale."""

_POLL_INTERVAL: Final = 0.02
_NO_HARD_LINKS: Final = frozenset(
    {
        errno.EPERM,
        errno.ENOTSUP,
        errno.EOPNOTSUPP,
        errno.EMLINK,
        errno.ENOSYS,
        errno.EXDEV,
        errno.EINVAL,  # what Python makes of the Windows error on exFAT and some network drives
    }
)
_IS_WINDOWS: Final = sys.platform == "win32"

# lock path -> (what the lock held, monotonic time it was first seen holding it)
_observations: dict[str, tuple[str, float]] = {}
_observations_lock = threading.Lock()


def create_exclusive(path: Path, content: bytes) -> bool:
    """Create a file holding some content, failing if it already exists.

    Args:
        path: The file to create.
        content: What it holds.

    Returns:
        True if the file was created, False if it already existed.

    Raises:
        OSError: If the file cannot be created for another reason.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(content)
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError as e:
            if _being_deleted(e):
                return False
            if e.errno not in _NO_HARD_LINKS:
                raise
    finally:
        delete_file(tmp)
    # no hard links here: create empty and exclusive, then write; empty counts as held
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError:
        return False
    except PermissionError as e:
        if _being_deleted(e):
            return False
        raise
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    return True


def _being_deleted(error: OSError) -> bool:
    """Return whether an error means that a lock file still exists, but is being deleted.

    Windows keeps a deleted file until every program that has it open closes it, and refuses
    any use of its name until then. The folder is known to be writable at this point.
    """
    return _IS_WINDOWS and isinstance(error, PermissionError)


def _signature(path: Path) -> tuple[str, dict[str, object] | None] | None:
    """Return what a lock file holds, for telling whether it changed.

    Returns:
        A signature string and the parsed content (None for an empty or unreadable lock),
        or None if there is no lock.
    """
    try:
        data = path.read_bytes()
        stat = path.stat()
    except FileNotFoundError:
        return None
    except PermissionError as e:
        if _being_deleted(e):
            return "being deleted", None
        raise
    if not data:
        return f"empty:{stat.st_mtime_ns}:{stat.st_ino}", None
    try:
        content = json.loads(data)
    except ValueError:
        return f"garbled:{stat.st_mtime_ns}:{stat.st_ino}", None
    if not isinstance(content, dict) or not isinstance(content.get("token"), str):
        return f"garbled:{stat.st_mtime_ns}:{stat.st_ino}", None
    return f"token:{content['token']}", content


def _process_gone(content: dict[str, object] | None) -> bool:
    """Return whether a lock was made on this host by a process that no longer runs."""
    if content is None or _IS_WINDOWS:
        # on Windows, os.kill(pid, 0) would terminate the process
        return False
    if content.get("host") != socket.gethostname():
        return False
    pid = content.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    return False


def _seen_long_enough(path: Path, signature: str) -> bool:
    """Record a sighting of a lock, and return whether it has held the same for long enough."""
    now = time.monotonic()
    key = str(path)
    with _observations_lock:
        seen = _observations.get(key)
        if seen is None or seen[0] != signature:
            _observations[key] = (signature, now)
            return False
        return now - seen[1] >= STALE_AFTER


def _forget(path: Path) -> None:
    """Forget the sightings of a lock."""
    with _observations_lock:
        _observations.pop(str(path), None)


class LabelFileLock:
    """The lock that guards one label file's check-and-replace.

    Use it as a context manager. ``acquire`` raises
    :class:`~jabs.io.annotations.errors.LabelStoreBusy` if the lock cannot be taken in time.

    Args:
        path: The lock file, ``<stem>.jsonl.lock`` beside the label file.
        timeout: Seconds to wait for the lock, or None for :data:`LOCK_TIMEOUT`.
    """

    def __init__(self, path: Path, *, timeout: float | None = None) -> None:
        self.path = Path(path)
        self.reclaim_path = self.path.with_name(self.path.name + ".reclaim")
        self.timeout = LOCK_TIMEOUT if timeout is None else timeout
        self.token = uuid.uuid4().hex
        self._held = False

    def _content(self) -> bytes:
        """Return what this writer's lock holds."""
        return json.dumps(
            {"token": self.token, "host": socket.gethostname(), "pid": os.getpid()}
        ).encode("utf-8")

    def acquire(self) -> None:
        """Take the lock, breaking it if it is stale.

        Raises:
            LabelStoreBusy: If the lock is still held after the timeout.
            OSError: If the lock cannot be created for another reason.
        """
        deadline = time.monotonic() + self.timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            if create_exclusive(self.path, self._content()):
                self._held = True
                _forget(self.path)
                return
            if self._reclaim_if_stale():
                continue
            if time.monotonic() >= deadline:
                reclaim = self.reclaim_path if self.reclaim_path.exists() else None
                raise LabelStoreBusy(self.path, reclaim)
            time.sleep(_POLL_INTERVAL)

    def _reclaim_if_stale(self) -> bool:
        """Break the lock if it is stale.

        Returns:
            True if the lock is gone (broken here, or released meanwhile), so the caller
            should compete for it again at once.
        """
        seen = _signature(self.path)
        if seen is None:
            return True
        signature, content = seen
        if not (_process_gone(content) or _seen_long_enough(self.path, signature)):
            return False
        if not create_exclusive(self.reclaim_path, self._content()):
            # another writer is deciding, or one stopped while deciding
            return False
        try:
            again = _signature(self.path)
            if again is not None and again[0] == signature:
                delete_file(self.path)
                logger.warning("Broke a stale label lock %s (%s)", self.path, signature)
        finally:
            delete_file(self.reclaim_path)
            _forget(self.path)
        return True

    def owned(self) -> bool:
        """Return whether the lock file still holds this writer's token."""
        seen = _signature(self.path)
        return seen is not None and seen[0] == f"token:{self.token}"

    def renew(self) -> bool:
        """Put a new token in the lock, so waiting writers see that it is still in use.

        A lock held for longer than :data:`STALE_AFTER`, such as a migration's, must be
        renewed every few seconds. The renewal holds the reclaim file, which a writer must
        hold to break a stale lock, so a renewal and a break cannot interleave. If a writer
        is deciding, the renewal waits up to :data:`LOCK_TIMEOUT` for it. A reclaim file
        that stays longer was left by a crash; no writer can break the lock then either, so
        the lock is left as it is.

        Returns:
            True if the lock is still this writer's, False if it is not: someone judged it
            stale and broke it. The caller must then stop without touching it.
        """
        if not self._held:
            return False
        deadline = time.monotonic() + LOCK_TIMEOUT
        while not create_exclusive(self.reclaim_path, self._content()):
            if time.monotonic() >= deadline:
                return self.owned()
            time.sleep(_POLL_INTERVAL)
        try:
            if not self.owned():
                return False
            previous = self.token
            self.token = uuid.uuid4().hex
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                tmp.write_bytes(self._content())
                os.replace(tmp, self.path)
            except BaseException:
                # the lock still holds the previous token
                self.token = previous
                raise
            finally:
                delete_file(tmp)
            return True
        finally:
            delete_file(self.reclaim_path)

    def release(self) -> None:
        """Delete the lock if it is still this writer's.

        What the lock protected is done by now, so a lock that can't be deleted is only
        logged. Another writer breaks it once it is stale.
        """
        if self._held and self.owned():
            try:
                delete_file(self.path)
            except PermissionError:
                logger.warning("Unable to delete the label lock %s", self.path, exc_info=True)
        self._held = False

    def __enter__(self) -> LabelFileLock:
        """Take the lock."""
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Release the lock."""
        self.release()
