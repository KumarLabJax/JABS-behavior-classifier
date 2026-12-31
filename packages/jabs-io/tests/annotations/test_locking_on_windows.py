"""What Windows does differently when files are locked, linked and deleted.

These simulate the errors Windows reports, so they run on every system. They can't show that
Windows reports nothing else.
"""

from __future__ import annotations

import errno
import logging
import os
import time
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


@pytest.mark.usefixtures("windows")
@pytest.mark.parametrize("timeout", [0, 0.1])
def test_a_drive_that_refuses_links_and_locks_does_not_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: float
) -> None:
    """Refused like a lock that is being deleted, though there is none."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(os, "link", refuse)
    monkeypatch.setattr(os, "open", refuse)
    started = time.monotonic()

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(tmp_path / "v.jsonl.lock", timeout=timeout).acquire()

    assert time.monotonic() - started < 2


@pytest.mark.usefixtures("windows")
def test_a_share_that_refuses_only_links_can_hold_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some network shares answer that access is denied."""

    def refuse(source: Path, destination: Path) -> None:
        raise PermissionError(errno.EACCES, "Access is denied", str(destination))

    monkeypatch.setattr(os, "link", refuse)
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)

    store.save_labels(_document())

    assert [path.name for path in (tmp_path / "labels").iterdir()] == ["v.jsonl"]


@pytest.mark.usefixtures("windows")
def test_a_temporary_file_that_stays_does_not_cost_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock was taken, so it has to be known as taken, and released."""
    unlink = Path.unlink

    def fail_for_temporary(path: Path, missing_ok: bool = False) -> None:
        if path.suffix == ".tmp":
            raise PermissionError(errno.EACCES, "in use", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_for_temporary)

    with LabelFileLock(tmp_path / "v.jsonl.lock") as lock:
        assert lock.owned()
    assert not lock.path.exists()


def _refuse_reads(monkeypatch: pytest.MonkeyPatch, lock: Path, times: int) -> Callable[[], int]:
    """Make reading a lock fail a number of times, and return a function that counts them."""
    read_bytes, refused = Path.read_bytes, []

    def read(path: Path) -> bytes:
        if path == lock and len(refused) < times:
            refused.append(path)
            raise PermissionError(errno.EACCES, "in use", str(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    return lambda: len(refused)


@pytest.mark.usefixtures("windows")
def test_a_scanner_reading_the_lock_does_not_make_its_owner_lose_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner looks again a moment later, and deletes the lock when it is done."""
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)
    refused = _refuse_reads(monkeypatch, store.lock_path("v.mp4"), 3)

    store.save_labels(_document())

    assert refused() == 3
    assert not store.lock_path("v.mp4").exists()


@pytest.mark.usefixtures("windows")
def test_sightings_of_an_unreadable_lock_never_make_it_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They can be of different locks, and say nothing about how long one was held."""
    lock = tmp_path / "v.jsonl.lock"
    lock.write_text("{}")
    _refuse_reads(monkeypatch, lock, 10**6)
    monkeypatch.setattr(locking, "STALE_AFTER", 0.0)

    for _attempt in range(3):
        with pytest.raises(LabelStoreBusy):
            LabelFileLock(lock, timeout=0).acquire()

    assert lock.exists()


@pytest.mark.usefixtures("windows")
def test_renewing_waits_for_someone_reading_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every waiting program reads it, and a migration must not stop for that."""
    replace, refused = Path.replace, []

    def refuse_once(source: Path, destination: Path) -> Path:
        if not refused:
            refused.append(source)
            raise PermissionError(errno.EACCES, "in use", str(destination))
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", refuse_once)

    with LabelFileLock(tmp_path / "v.jsonl.lock") as lock:
        assert lock.renew()
        assert lock.owned()
    assert refused


@pytest.mark.usefixtures("windows")
def test_a_label_file_someone_is_reading_is_deleted_a_moment_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as a program that extracts features."""
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)
    store.save_labels(_document())
    unlink, refused = Path.unlink, []

    def refuse_once(path: Path, missing_ok: bool = False) -> None:
        if path.suffix == ".jsonl" and not refused:
            refused.append(path)
            raise PermissionError(errno.EACCES, "in use", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse_once)

    assert store.delete_document("v.mp4") is True
    assert refused and not store.has_document("v.mp4")
    assert store.delete_document("v.mp4") is False
