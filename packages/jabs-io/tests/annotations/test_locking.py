"""Tests for the lock file that guards a label save's check-and-replace."""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from io import FileIO
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from jabs.io._atomic import replace_file
from jabs.io.annotations import BUSY_TIMEOUT, LabelFileLock, LabelStoreBusy, locking
from jabs.io.annotations.locking import _machine, create_exclusive

checks_processes = pytest.mark.skipif(
    sys.platform == "win32", reason="on Windows every lock left behind waits for STALE_AFTER"
)


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    """A lock file path beside a label file."""
    return tmp_path / "video1.jsonl.lock"


def _dead_pid() -> int:
    """Return the pid of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def _write_lock(path: Path, *, pid: int, host: str | None = None, token: str | None = None) -> str:
    """Write a lock file as another writer would, and return its token."""
    token = token or uuid.uuid4().hex
    content = {
        "token": token,
        "host": host or socket.gethostname(),
        "pid": pid,
        "machine": "elsewhere" if host else _machine(),
    }
    path.write_text(json.dumps(content))
    return token


# ---- create_exclusive -------------------------------------------------------------------


def test_create_exclusive_creates_once(tmp_path: Path) -> None:
    """The file is created with its content, and a second attempt fails without changing it."""
    path = tmp_path / "x.lock"

    assert create_exclusive(path, b"first") is True
    assert create_exclusive(path, b"second") is False

    assert path.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["x.lock"]


def test_create_exclusive_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where hard links are not supported, O_CREAT | O_EXCL is used instead."""
    path = tmp_path / "x.lock"

    def no_links(source: object, destination: object) -> None:
        raise OSError(errno.EPERM, "hard links not supported")

    monkeypatch.setattr(locking.os, "link", no_links)

    assert create_exclusive(path, b"first") is True
    assert create_exclusive(path, b"second") is False
    assert path.read_bytes() == b"first"
    assert [p.name for p in tmp_path.iterdir()] == ["x.lock"]


def test_create_exclusive_propagates_other_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error that is not about hard links is raised, and the temporary file is removed."""

    def denied(source: object, destination: object) -> None:
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(locking.os, "link", denied)

    with pytest.raises(OSError, match="disk error"):
        create_exclusive(tmp_path / "x.lock", b"content")
    assert list(tmp_path.iterdir()) == []


# ---- taking and releasing ---------------------------------------------------------------


def test_lock_holds_token_host_and_pid(lock_path: Path) -> None:
    """While held, the lock names this writer; it is removed on release."""
    lock = LabelFileLock(lock_path)

    with lock:
        content = json.loads(lock_path.read_text())
        assert content == {
            "token": lock.token,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "machine": _machine(),
        }
        assert lock.owned()

    assert not lock_path.exists()
    assert not lock.owned()
    assert lock.reclaim_path == lock_path.with_name("video1.jsonl.lock.reclaim")


def test_lock_creates_its_directory(tmp_path: Path) -> None:
    """The labels directory need not exist before the first save."""
    path = tmp_path / "jabs" / "labels" / "v.jsonl.lock"

    with LabelFileLock(path):
        assert path.exists()


def test_each_lock_has_its_own_token(lock_path: Path) -> None:
    """Two writers never share a token."""
    assert LabelFileLock(lock_path).token != LabelFileLock(lock_path).token


def test_held_lock_times_out(lock_path: Path) -> None:
    """A second writer raises LabelStoreBusy after its timeout, leaving the lock alone."""
    with LabelFileLock(lock_path) as holder:
        waiter = LabelFileLock(lock_path, timeout=0.15)
        started = time.monotonic()
        with pytest.raises(LabelStoreBusy) as excinfo:
            waiter.acquire()
        assert time.monotonic() - started >= 0.15
        assert holder.owned()

    assert excinfo.value.lock_path == lock_path
    assert excinfo.value.reclaim_path is None
    assert "video1.jsonl" in str(excinfo.value)


def test_release_leaves_another_writers_lock(lock_path: Path) -> None:
    """A writer whose lock was broken and retaken does not delete the new holder's lock."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    other_token = _write_lock(lock_path, pid=os.getpid())

    lock.release()

    assert json.loads(lock_path.read_text())["token"] == other_token


def test_released_lock_can_be_taken_again(lock_path: Path) -> None:
    """After a release, the next writer takes the lock at once."""
    with LabelFileLock(lock_path):
        pass

    # with STALE_AFTER at 30 s, only a released lock can be taken within this timeout
    with LabelFileLock(lock_path, timeout=0.1) as lock:
        assert lock.owned()


# ---- stale locks --------------------------------------------------------------------------


@checks_processes
def test_lock_of_a_dead_process_on_this_host_is_broken(lock_path: Path) -> None:
    """A lock whose process is gone is stale at once, and no reclaim file is left."""
    _write_lock(lock_path, pid=_dead_pid())
    # with STALE_AFTER at 30 s, only the dead pid can make the lock stale within the timeout
    lock = LabelFileLock(lock_path, timeout=0.5)

    with lock:
        assert lock.owned()

    assert not lock.reclaim_path.exists()


def test_lock_of_a_live_process_is_not_broken_by_pid(lock_path: Path) -> None:
    """A lock whose process still runs is held."""
    _write_lock(lock_path, pid=os.getpid())

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.1).acquire()


def test_lock_from_another_host_is_not_broken_by_pid(lock_path: Path) -> None:
    """Pids are not compared across hosts."""
    token = _write_lock(lock_path, pid=_dead_pid(), host="another-host.example")

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.1).acquire()
    assert json.loads(lock_path.read_text())["token"] == token


@pytest.mark.parametrize(
    "content",
    [b"", b"not json", b'{"host": "x", "pid": 1}', b'["token"]'],
    ids=["empty", "garbled", "no-token", "not-an-object"],
)
def test_lock_without_a_token_is_broken_after_stale_after(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    """A lock with no token, empty or not, goes stale after STALE_AFTER by the waiter's clock."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.15)
    lock_path.write_bytes(content)

    started = time.monotonic()
    with LabelFileLock(lock_path, timeout=3.0):
        assert time.monotonic() - started >= 0.15


def test_token_lock_is_broken_after_stale_after(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same token seen for STALE_AFTER seconds counts as stale, even from a live process."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.15)
    _write_lock(lock_path, pid=os.getpid(), host="another-host.example")

    started = time.monotonic()
    with LabelFileLock(lock_path, timeout=3.0) as lock:
        assert time.monotonic() - started >= 0.15
        assert lock.owned()


def test_lock_is_not_stale_before_stale_after(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A waiter gives up with LabelStoreBusy before it has watched the lock long enough."""
    monkeypatch.setattr(locking, "STALE_AFTER", 5.0)
    lock_path.write_bytes(b"")

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.2).acquire()
    assert lock_path.exists()


def test_stale_time_counts_across_attempts(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that retries on a timer notices a stale lock as surely as one that waits."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.4)
    _write_lock(lock_path, pid=os.getpid(), host="another-host.example")

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.3).acquire()
    # a new attempt, each shorter than STALE_AFTER, but together longer
    with LabelFileLock(lock_path, timeout=0.35) as lock:
        assert lock.owned()


def test_a_lock_that_keeps_changing_is_never_stale(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the same token seen for STALE_AFTER is stale; a busy lock changes token."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.3)
    stop = threading.Event()

    def busy_writer() -> None:
        while not stop.is_set():
            tmp = lock_path.with_name(f"busy.{uuid.uuid4().hex}.tmp")
            tmp.write_text(json.dumps({"token": uuid.uuid4().hex, "host": "h", "pid": 1}))
            replace_file(tmp, lock_path)
            time.sleep(0.02)

    _write_lock(lock_path, pid=1, host="h")
    thread = threading.Thread(target=busy_writer)
    thread.start()
    try:
        with pytest.raises(LabelStoreBusy):
            LabelFileLock(lock_path, timeout=0.9).acquire()
    finally:
        stop.set()
        thread.join()


def test_leftover_reclaim_file_blocks_and_is_named(lock_path: Path) -> None:
    """A reclaim file left by a crash is never broken automatically, and the error names it."""
    _write_lock(lock_path, pid=_dead_pid())
    reclaim = lock_path.with_name(lock_path.name + ".reclaim")
    reclaim.write_bytes(b"")

    with pytest.raises(LabelStoreBusy) as excinfo:
        LabelFileLock(lock_path, timeout=0.2).acquire()

    assert excinfo.value.reclaim_path == reclaim
    assert str(reclaim) in str(excinfo.value)
    assert reclaim.exists()
    assert lock_path.exists()


def test_new_lock_taken_while_deciding_is_left_alone(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale lock is deleted only if it is still the one judged stale."""
    stale = _write_lock(lock_path, pid=os.getpid())
    monkeypatch.setattr(locking, "_process_gone", lambda lock: lock["token"] == stale)
    real_create = locking.create_exclusive
    newcomer: list[str] = []

    def race(path: Path, content: bytes) -> bool:
        if path.name.endswith(".reclaim") and not newcomer:
            # between the judgment and the deletion, someone else breaks it and takes it
            lock_path.unlink()
            newcomer.append(_write_lock(lock_path, pid=os.getpid()))
        return real_create(path, content)

    monkeypatch.setattr(locking, "create_exclusive", race)

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.3).acquire()

    assert json.loads(lock_path.read_text())["token"] == newcomer[0]
    assert not lock_path.with_name(lock_path.name + ".reclaim").exists()


@checks_processes
def test_writers_waiting_on_a_stale_lock_take_it_one_at_a_time(lock_path: Path) -> None:
    """Several writers waiting on a stale lock break it once and then hold it in turn."""
    _write_lock(lock_path, pid=_dead_pid())
    inside = 0
    most_inside = 0
    acquired = 0
    guard = threading.Lock()
    errors: list[BaseException] = []
    start = threading.Barrier(6)

    def writer() -> None:
        nonlocal inside, most_inside, acquired
        try:
            start.wait()
            for _ in range(5):
                with LabelFileLock(lock_path, timeout=10.0):
                    with guard:
                        inside += 1
                        most_inside = max(most_inside, inside)
                        acquired += 1
                    time.sleep(0.002)
                    with guard:
                        inside -= 1
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=writer) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert acquired == 30
    assert most_inside == 1
    assert not lock_path.exists()
    assert not lock_path.with_name(lock_path.name + ".reclaim").exists()


def test_writers_waiting_on_an_empty_stale_lock_take_it_one_at_a_time(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty stale lock is broken once while others wait, and they then take turns."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.1)
    lock_path.write_bytes(b"")
    inside = 0
    most_inside = 0
    acquired = 0
    guard = threading.Lock()
    errors: list[BaseException] = []

    def writer() -> None:
        nonlocal inside, most_inside, acquired
        try:
            with LabelFileLock(lock_path, timeout=10.0):
                with guard:
                    inside += 1
                    most_inside = max(most_inside, inside)
                    acquired += 1
                time.sleep(0.005)
                with guard:
                    inside -= 1
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=writer) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert acquired == 5
    assert most_inside == 1
    assert not lock_path.exists()


def test_default_lock_timeout_is_one_second() -> None:
    """A writer waits one second by default before LabelStoreBusy."""
    assert locking.LOCK_TIMEOUT == 1.0
    assert LabelFileLock(Path("x.lock")).timeout == 1.0


def test_lock_timeout_follows_the_module_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests shorten the lock wait by setting the LOCK_TIMEOUT module constant."""
    monkeypatch.setattr(locking, "LOCK_TIMEOUT", 0.1)

    assert LabelFileLock(tmp_path / "x.lock").timeout == 0.1


# ---- renewal ----------------------------------------------------------------------------


def test_renew_puts_a_new_token_in_the_lock(lock_path: Path) -> None:
    """A renewal changes the token, so waiting writers see the lock is in use, and keeps it."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    before = lock.token

    assert lock.renew() is True

    assert lock.token != before
    assert json.loads(lock_path.read_text())["token"] == lock.token
    assert not lock.reclaim_path.exists()
    lock.release()


def test_renew_of_a_broken_lock_returns_false_and_leaves_it(lock_path: Path) -> None:
    """A lock someone broke and took is not renewed, and the new holder's lock is untouched."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    lock_path.unlink()
    other = _write_lock(lock_path, pid=os.getpid())

    assert lock.renew() is False

    assert json.loads(lock_path.read_text())["token"] == other
    assert not lock.reclaim_path.exists()


def test_renew_waits_for_a_writer_deciding_whether_the_lock_is_stale(lock_path: Path) -> None:
    """While a writer holds the reclaim file, a renewal waits for it rather than racing it."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    first_token = lock.token
    assert create_exclusive(lock.reclaim_path, b"deciding")
    seen_while_deciding: list[str] = []

    def release_soon() -> None:
        time.sleep(0.2)
        seen_while_deciding.append(json.loads(lock_path.read_text())["token"])
        lock.reclaim_path.unlink()

    thread = threading.Thread(target=release_soon)
    thread.start()
    renewed = lock.renew()
    thread.join()

    assert seen_while_deciding == [first_token]
    assert renewed is True
    assert lock.token != first_token
    assert json.loads(lock_path.read_text())["token"] == lock.token
    lock.release()


def test_renew_waits_for_a_break_and_then_returns_false(lock_path: Path) -> None:
    """A renewal that waited for a writer that broke the lock does not put it back."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    assert create_exclusive(lock.reclaim_path, b"deciding")

    def break_soon() -> None:
        time.sleep(0.2)
        lock_path.unlink()
        lock.reclaim_path.unlink()

    thread = threading.Thread(target=break_soon)
    thread.start()
    renewed = lock.renew()
    thread.join()

    assert renewed is False
    assert not lock_path.exists()


def test_renew_with_a_reclaim_file_left_by_a_crash_keeps_the_lock(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No writer can break the lock past a stuck reclaim file, so the lock is still held."""
    monkeypatch.setattr(locking, "LOCK_TIMEOUT", 0.1)
    lock = LabelFileLock(lock_path)
    lock.acquire()
    token = lock.token
    lock.reclaim_path.write_bytes(b"left by a crash")

    assert lock.renew() is True

    assert lock.token == token
    assert json.loads(lock_path.read_text())["token"] == token
    assert lock.reclaim_path.read_bytes() == b"left by a crash"


def test_a_link_whose_answer_was_lost_was_still_made(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS sends the request again, and the second one finds the lock that the first made."""
    link = os.link

    def link_twice(source: Path, destination: Path) -> None:
        link(source, destination)
        link(source, destination)

    monkeypatch.setattr(os, "link", link_twice)

    with LabelFileLock(lock_path) as lock:
        assert lock.owned()
    assert not lock_path.exists()


def test_a_lock_that_cannot_be_written_is_not_left_empty(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a full drive without hard links, an empty lock would keep everyone out."""

    def no_links(*_args: object) -> None:
        raise OSError(errno.ENOTSUP, "no links")

    class FullDrive(FileIO):
        def write(self, _data: object) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", no_links)
    monkeypatch.setattr(os, "fdopen", FullDrive)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with pytest.raises(OSError, match="No space"):
        create_exclusive(lock_path, b"mine")

    assert list(lock_path.parent.iterdir()) == []


@pytest.mark.parametrize("machine", ["another container", None])
def test_a_process_of_another_container_is_not_called_dead(
    lock_path: Path, machine: str | None
) -> None:
    """It can share this host's name, and its process id means nothing here."""
    content = {"token": "theirs", "host": socket.gethostname(), "pid": _dead_pid()}
    if machine is not None:
        content["machine"] = machine
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(content))

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.05).acquire()

    assert json.loads(lock_path.read_text()) == content


def test_a_lock_another_host_deleted_while_it_was_read_is_gone(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS reports a stale file handle, which is not a disk failure."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("{}")
    read_bytes, stale = Path.read_bytes, []

    def deleted_meanwhile(path: Path) -> bytes:
        if path == lock_path and not stale:
            stale.append(path)
            path.unlink()
            raise OSError(errno.ESTALE, "Stale NFS file handle")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", deleted_meanwhile)

    with LabelFileLock(lock_path, timeout=0) as lock:
        assert lock.owned()
    assert stale


# ---- whose lock it is ------------------------------------------------------------------------


@pytest.mark.parametrize("error", [PermissionError, OSError])
def test_a_lock_of_another_users_program_is_not_called_dead(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    """On a shared server its process can't be signaled, which means that it is running."""
    token = _write_lock(lock_path, pid=os.getpid())
    monkeypatch.setattr(locking.os, "kill", mock.Mock(side_effect=error))
    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0).acquire()
    assert json.loads(lock_path.read_text())["token"] == token


@pytest.mark.parametrize("pid", [None, "12", 1.5, True, 0, -1])
def test_a_lock_without_a_process_id_waits_like_any_other(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, pid: object
) -> None:
    """Zero and negative numbers name groups of processes, and must not be signaled."""
    kill = mock.Mock(side_effect=ProcessLookupError)
    monkeypatch.setattr(locking.os, "kill", kill)
    _write_lock(lock_path, pid=pid)  # type: ignore[arg-type]
    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0).acquire()
    kill.assert_not_called()
    assert lock_path.exists()


@checks_processes
def test_a_dead_processes_lock_is_taken_without_time_to_wait(lock_path: Path) -> None:
    """The main window saves with no time to wait, and must not say that the file is in use."""
    _write_lock(lock_path, pid=_dead_pid())
    lock = LabelFileLock(lock_path, timeout=0)
    lock.acquire()
    assert lock.owned()


@pytest.mark.parametrize("known", ["boot_id", "pid"])
def test_containers_on_one_host_are_told_apart(
    monkeypatch: pytest.MonkeyPatch, known: str
) -> None:
    """They have one host name, but not each other's processes. Only Linux can say so."""
    seen = {"boot_id": "one", "pid": "one"}
    monkeypatch.setattr(Path, "read_text", lambda self: seen[self.name])
    monkeypatch.setattr(locking.os, "readlink", lambda path: seen[Path(path).name])
    first = _machine.__wrapped__()
    assert _machine.__wrapped__() == first
    seen[known] = "two"
    assert _machine.__wrapped__() != first


# ---- errors that are not about someone else's lock ----------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="Windows says this of a file in use")
def test_a_lock_that_may_not_be_read_is_an_error_and_stays(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling it busy, or gone, would hide the real problem or break the lock."""
    _write_lock(lock_path, pid=os.getpid())
    monkeypatch.setattr(locking, "read_file", mock.Mock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        LabelFileLock(lock_path, timeout=0).acquire()
    assert lock_path.exists()


def test_a_full_disk_is_not_called_busy(lock_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also where there are no hard links."""
    monkeypatch.setattr(locking.os, "link", mock.Mock(side_effect=OSError(errno.EPERM, "links")))
    monkeypatch.setattr(locking.os, "open", mock.Mock(side_effect=OSError(errno.ENOSPC, "full")))
    with pytest.raises(OSError, match="full"):
        create_exclusive(lock_path, b"content")


def test_a_renewal_that_fails_keeps_the_lock(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise its owner could not release it, and everyone would wait until it is stale."""
    lock = LabelFileLock(lock_path)
    lock.acquire()
    with monkeypatch.context() as patch:
        patch.setattr(
            locking, "replace_file", mock.Mock(side_effect=OSError(errno.ENOSPC, "full"))
        )
        with pytest.raises(OSError, match="full"):
            lock.renew()
    assert lock.owned()
    assert [p.name for p in lock_path.parent.iterdir()] == [lock_path.name]
    lock.release()
    assert not lock_path.exists()


@pytest.mark.parametrize("deleted_by", ["the user", "the program that left it"])
def test_a_lock_that_could_not_be_renewed_is_not_stale_yet(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, deleted_by: str
) -> None:
    """A reclaim file left behind keeps the owner, such as a migration, from renewing its lock.

    Once the file is gone, the owner needs the time to do that before anyone breaks the lock.
    """
    monkeypatch.setattr(locking, "STALE_AFTER", 0.5)
    monkeypatch.setattr(locking, "LOCK_TIMEOUT", 0.06)
    owner, waiting = LabelFileLock(lock_path), LabelFileLock(lock_path, timeout=0)
    # what each of the two programs remembers
    owners: dict[str, str] = {}
    waitings: dict[str, str] = {}

    def waits() -> None:
        with monkeypatch.context() as patch, pytest.raises(LabelStoreBusy):
            patch.setattr(locking, "_undeleted", waitings)
            waiting.acquire()

    monkeypatch.setattr(locking, "_undeleted", owners)
    owner.acquire()
    owner.reclaim_path.write_text('{"token": "left"}')
    for _ in range(10):
        assert owner.renew()
        waits()

    if deleted_by == "the user":
        owner.reclaim_path.unlink()
    else:
        waitings[str(owner.reclaim_path)] = "token:left"
    waits()
    assert not owner.reclaim_path.exists()
    token = owner.token
    assert owner.renew() and owner.token != token
    waits()

    # a lock that nobody renews is still broken in the end
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            waiting.acquire()
            break
        except LabelStoreBusy:
            time.sleep(0.02)
    assert waiting.owned() and not owner.owned()


# ---- files a program could not delete ----------------------------------------------------------


def _fail(patch: pytest.MonkeyPatch, operation: str, suffix: str, error: int = errno.EIO) -> None:
    """Make an operation fail for every file with a suffix."""
    working = getattr(Path, operation)

    def fail(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.suffix == suffix:
            raise OSError(error, "drive error", str(path))
        return working(path, *args, **kwargs)

    patch.setattr(Path, operation, fail)


def _leave_reclaim_file(lock: LabelFileLock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Renew a held lock while its reclaim file can't be deleted."""
    with monkeypatch.context() as patch:
        _fail(patch, "unlink", ".reclaim")
        assert lock.renew()
    assert lock.reclaim_path.exists()


def test_a_reclaim_file_left_behind_is_deleted_with_the_lock(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command exits after its save, so there is no later time for it to try again."""
    with LabelFileLock(lock_path) as lock:
        _leave_reclaim_file(lock, monkeypatch)

    assert list(lock_path.parent.iterdir()) == []


def test_a_reclaim_file_left_behind_is_not_forgotten_after_another_error(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forgotten, it would keep every later stale lock of the video from being broken."""
    monkeypatch.setattr(locking, "LOCK_TIMEOUT", 0.05)
    lock = LabelFileLock(lock_path)
    lock.acquire()
    _leave_reclaim_file(lock, monkeypatch)
    with monkeypatch.context() as patch:
        _fail(patch, "read_bytes", ".reclaim")
        assert lock.renew()
    assert lock.reclaim_path.exists()

    assert lock.renew()

    assert not lock.reclaim_path.exists()


@pytest.mark.parametrize("timeout", [0, 1.0])
def test_a_program_does_not_wait_for_a_lock_it_left_behind(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: float
) -> None:
    """It names a process that still runs, so it would be held against itself for 30 seconds."""
    with monkeypatch.context() as patch:
        _fail(patch, "unlink", ".lock")
        with LabelFileLock(lock_path):
            pass
    assert lock_path.exists()

    with LabelFileLock(lock_path, timeout=timeout) as lock:
        assert lock.owned()

    assert list(lock_path.parent.iterdir()) == []


def test_a_lock_taken_since_by_someone_else_is_not_the_one_left_behind(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another program broke the one left behind, and holds its own now."""
    with monkeypatch.context() as patch:
        _fail(patch, "unlink", ".lock")
        with LabelFileLock(lock_path):
            pass
    _write_lock(lock_path, pid=os.getpid(), token="another")

    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0).acquire()

    assert json.loads(lock_path.read_text())["token"] == "another"


def test_a_lock_taken_again_is_not_the_one_left_behind(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the same token, another thread would break it while it is in use."""
    lock = LabelFileLock(lock_path)
    with monkeypatch.context() as patch:
        _fail(patch, "unlink", ".lock")
        with lock:
            pass
    lock_path.unlink()  # another program broke it

    with lock:
        with pytest.raises(LabelStoreBusy):
            LabelFileLock(lock_path, timeout=0).acquire()
        assert lock.owned()


@pytest.mark.parametrize("error", [errno.EACCES, errno.EIO, errno.ENAMETOOLONG])
def test_a_busy_lock_is_busy_also_if_its_reclaim_file_cannot_be_examined(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    """Called a drive error, the save would not be tried again."""
    stat = os.stat

    def fail(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path).endswith(".reclaim"):
            raise OSError(error, "can't be examined", str(path))
        return stat(path, *args, **kwargs)

    with LabelFileLock(lock_path):
        monkeypatch.setattr(os, "stat", fail)
        with pytest.raises(LabelStoreBusy) as busy:
            LabelFileLock(lock_path, timeout=0).acquire()
        monkeypatch.undo()

    assert busy.value.reclaim_path is None


@pytest.mark.parametrize("error", [errno.EBUSY, errno.EIO])
@pytest.mark.parametrize("suffixes", [(".lock",), (".lock", ".reclaim")])
def test_a_lock_left_behind_that_still_cannot_be_deleted_is_busy(
    lock_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    suffixes: tuple[str, ...],
    error: int,
) -> None:
    """Called a drive error, the save would not be tried again, though the fault may pass."""
    monkeypatch.setattr(locking, "RETRY_DELAYS", (0.5,))
    with monkeypatch.context() as patch:
        for suffix in suffixes:
            _fail(patch, "unlink", suffix, error)
        with LabelFileLock(lock_path):
            pass
        with pytest.raises(LabelStoreBusy):
            LabelFileLock(lock_path, timeout=0.2).acquire()
    assert caplog.text.count("Unable to delete") == len(suffixes)

    with LabelFileLock(lock_path, timeout=5.0) as lock:
        assert lock.owned()

    assert list(lock_path.parent.iterdir()) == []


def test_other_programs_get_time_to_break_a_lock_left_behind() -> None:
    """They need a gap between two tries that is longer than STALE_AFTER, before they give up."""
    *first, last = locking.RETRY_DELAYS
    assert last > locking.STALE_AFTER
    assert sum(first) + locking.STALE_AFTER < BUSY_TIMEOUT


def test_a_lock_left_behind_is_tried_again_soon_and_then_rarely(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most faults pass quickly, but each try makes the programs that wait start counting again."""
    monkeypatch.setattr(locking, "RETRY_DELAYS", (0.1, 0.3, 60.0))
    # its own count must not make it try again either
    monkeypatch.setattr(locking, "STALE_AFTER", 0.05)
    tries = []

    def count(path: Path, content: bytes) -> bool:
        if path.suffix == ".reclaim":
            tries.append(path)
        return create_exclusive(path, content)

    monkeypatch.setattr(locking, "create_exclusive", count)
    _fail(monkeypatch, "unlink", ".lock")
    with LabelFileLock(lock_path):
        pass

    for _save in range(4):
        with pytest.raises(LabelStoreBusy):
            LabelFileLock(lock_path, timeout=0.3).acquire()

    # at once, and after each of the two short delays
    assert len(tries) == 3


def test_waiting_does_not_fill_the_folder_when_nothing_can_be_deleted(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every temporary file would stay, and be logged, many times a second."""
    for suffix in (".lock", ".reclaim", ".tmp"):
        _fail(monkeypatch, "unlink", suffix)
    with LabelFileLock(lock_path):
        pass
    with pytest.raises(LabelStoreBusy):
        LabelFileLock(lock_path, timeout=0.3).acquire()

    # one for the lock and one for the reclaim file
    assert len(list(lock_path.parent.glob(".*.tmp"))) == 2
    assert len(caplog.records) == 4


def test_a_program_deletes_its_reclaim_file_when_it_exits(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody else would, and no other program could break the lock it left behind."""
    program = """
import errno, sys
from pathlib import Path
from jabs.io.annotations import LabelFileLock, LabelStoreBusy

unlink = Path.unlink

def fail(path, missing_ok=False):
    if path.suffix in (".lock", ".reclaim"):
        raise OSError(errno.EIO, "drive error", str(path))
    unlink(path, missing_ok=missing_ok)

lock = Path(sys.argv[1])
Path.unlink = fail
with LabelFileLock(lock):
    pass
try:
    LabelFileLock(lock, timeout=0).acquire()
except LabelStoreBusy as e:
    assert e.reclaim_path.exists()
else:
    sys.exit("took the lock")
Path.unlink = unlink
"""
    subprocess.run([sys.executable, "-c", program, str(lock_path)], check=True, timeout=60)

    assert list(lock_path.parent.iterdir()) == [lock_path]
    monkeypatch.setattr(locking, "STALE_AFTER", 0.05)
    with LabelFileLock(lock_path) as lock:
        assert lock.owned()
