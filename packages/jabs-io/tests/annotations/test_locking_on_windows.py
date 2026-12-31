"""What Windows does differently when files are locked, linked and deleted.

These simulate the errors Windows reports, so they run on every system. They can't show that
Windows reports nothing else.
"""

from __future__ import annotations

import errno
import logging
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from jabs.io import _atomic
from jabs.io.annotations import LabelStoreBusy, LocalAnnotationStore, locking
from jabs.io.annotations.locking import LabelFileLock, create_exclusive
from jabs.io.labels import Editor, LabelDocument, LabelValue


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the lock and the file helpers take the paths they take on Windows."""
    monkeypatch.setattr(locking, "_IS_WINDOWS", True)
    monkeypatch.setattr(_atomic, "_IS_WINDOWS", True)
    monkeypatch.setattr(_atomic, "_REPLACE_RETRY_DELAYS", (0.001,) * 4)


def _in_use(times: int) -> Callable[..., None]:
    """Return an ``unlink`` that fails a number of times, as for a file someone has open."""
    unlink, calls = Path.unlink, []

    def fail(path: Path, missing_ok: bool = False) -> None:
        if path.suffix == ".lock" and len(calls) < times:
            calls.append(path)
            raise PermissionError(errno.EACCES, "in use by another process", str(path))
        unlink(path, missing_ok=missing_ok)

    return fail


def _document() -> LabelDocument:
    """Return labels to save."""
    document = LabelDocument("v.mp4", 100)
    document.set_label("groom", 0, 10, 20, LabelValue.BEHAVIOR, Editor("ann"))
    return document


def test_a_drive_without_hard_links_can_hold_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On exFAT, Python reports the Windows error as an invalid argument."""

    def no_links(source: Path, destination: Path) -> None:
        raise OSError(errno.EINVAL, "Incorrect function", str(source))

    monkeypatch.setattr(os, "link", no_links)
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)

    store.save_labels(_document())

    assert store.load_labels("v.mp4").behaviors() == ["groom"]
    assert [path.name for path in (tmp_path / "labels").iterdir()] == ["v.jsonl"]


@pytest.mark.usefixtures("windows")
def test_a_lock_someone_is_reading_is_deleted_a_moment_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A waiting program opens the lock every few milliseconds to see whether it changed."""
    monkeypatch.setattr(Path, "unlink", _in_use(3))
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)

    store.save_labels(_document())

    assert not store.lock_path("v.mp4").exists()


@pytest.mark.usefixtures("windows")
def test_a_save_that_worked_is_not_reported_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only the lock could not be deleted, and the next program breaks it when it is stale."""
    monkeypatch.setattr(Path, "unlink", _in_use(1000))
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)
    document = _document()

    with caplog.at_level(logging.WARNING):
        version = store.save_labels(document)

    assert version == store.label_version("v.mp4") == document.version
    assert "Unable to delete the label lock" in caplog.text


@pytest.mark.usefixtures("windows")
def test_a_lock_that_is_being_deleted_still_counts_as_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses any use of the name until whoever has the file open closes it."""
    lock = tmp_path / "v.jsonl.lock"
    lock.write_text("{}")
    refused = PermissionError(errno.EACCES, "delete pending", str(lock))

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise refused

    monkeypatch.setattr(os, "link", refuse)
    read_bytes = Path.read_bytes
    monkeypatch.setattr(
        Path, "read_bytes", lambda path: refuse() if path == lock else read_bytes(path)
    )

    assert create_exclusive(lock, b"mine") is False
    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock, timeout=0.05).acquire()


def test_a_folder_that_cannot_be_written_is_not_called_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Elsewhere a permission error means what it says."""

    def refuse(source: Path, destination: Path) -> None:
        raise PermissionError(errno.EACCES, "Permission denied", str(destination))

    monkeypatch.setattr(os, "link", refuse)
    monkeypatch.setattr(locking, "_IS_WINDOWS", False)

    with pytest.raises(PermissionError):
        create_exclusive(tmp_path / "v.jsonl.lock", b"mine")
