"""Tests for the local store's label format 2 documents: versions and the locked compare-and-swap."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from jabs.core.exceptions import ProjectReadOnlyError
from jabs.io.annotations import (
    AnnotationConflict,
    AnnotationStoreError,
    LabelFileLock,
    LabelStoreBusy,
    LocalAnnotationStore,
    PoseConflictError,
    ProjectMigratedError,
    ReadOnlyAnnotationStore,
    WrongLabelFormatError,
    locking,
)
from jabs.io.annotations import local as local_module
from jabs.io.annotations.locking import _machine
from jabs.io.labels import (
    ABSENT,
    AgentEditError,
    Editor,
    LabelDocument,
    LabelFormatError,
    LabelValue,
    encode_jsonl,
    merge3,
    write_labels,
)
from jabs.io.labels import AnnotationStoreError as LabelsAnnotationStoreError

VIDEO = "video1.mp4"
ALICE = Editor("alice")
BOB = Editor("bob")
B = LabelValue.BEHAVIOR


@pytest.fixture
def labels_dir(tmp_path: Path) -> Path:
    """Where a format 2 project keeps its label files; not created yet."""
    return tmp_path / "jabs" / "labels"


@pytest.fixture
def store(labels_dir: Path) -> LocalAnnotationStore:
    """A format 2 store with a short lock timeout, so busy-lock tests are quick."""
    return LocalAnnotationStore(labels_dir, label_format=2, lock_timeout=0.2)


def _document(frames: tuple[int, int] = (10, 20), editor: Editor = ALICE) -> LabelDocument:
    """Return a new document for VIDEO with one grooming label."""
    document = LabelDocument.new(VIDEO, 100)
    document.set_label("grooming", 0, *frames, B, editor)
    return document


def _dead_pid() -> int:
    """Return the pid of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def _write_lock(path: Path, *, pid: int, host: str | None = None, token: str = "foreign") -> None:
    """Write a lock file as another writer would have left it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "token": token,
        "host": host or socket.gethostname(),
        "pid": pid,
        "machine": "elsewhere" if host else _machine(),
    }
    path.write_text(json.dumps(content))


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- paths and formats ----------------------------------------------------------------


def test_format_2_paths(store: LocalAnnotationStore, labels_dir: Path) -> None:
    """A format 2 document is <stem>.jsonl, and its lock is <stem>.jsonl.lock beside it."""
    assert store.label_format == 2
    assert store.document_path(VIDEO) == labels_dir / "video1.jsonl"
    assert store.document_path("video1.jsonl") == labels_dir / "video1.jsonl"
    assert store.lock_path(VIDEO) == labels_dir / "video1.jsonl.lock"
    assert store.ensure_local(VIDEO) == store.document_path(VIDEO)


def test_unknown_label_format_is_refused(labels_dir: Path) -> None:
    """Only formats 1 and 2 exist."""
    with pytest.raises(ValueError):
        LocalAnnotationStore(labels_dir, label_format=3)


def test_dict_methods_refuse_format_2(store: LocalAnnotationStore) -> None:
    """On a v2 project the v1 dict methods raise an error."""
    with pytest.raises(WrongLabelFormatError):
        store.load_document(VIDEO)
    with pytest.raises(WrongLabelFormatError):
        store.save_document(VIDEO, {"version": 1, "file": VIDEO, "num_frames": 10})


def test_save_labels_refuses_format_1(tmp_path: Path) -> None:
    """A v1 project keeps the dict-level path until it migrates."""
    store = LocalAnnotationStore(tmp_path, label_format=1)

    with pytest.raises(WrongLabelFormatError):
        store.save_labels(_document())


def test_format_1_load_labels_reads_through_from_v1(tmp_path: Path) -> None:
    """load_labels reads a v1 project's files as legacy labels, with a content version."""
    store = LocalAnnotationStore(tmp_path, label_format=1)
    store.save_document(
        VIDEO,
        {
            "version": 1,
            "file": VIDEO,
            "num_frames": 100,
            "labeler": "gbeane",
            "unfragmented_labels": {"0": {"grooming": [{"start": 1, "end": 5, "present": True}]}},
        },
    )

    document = store.load_labels(VIDEO)

    assert document is not None
    assert [(r.start, r.end, r.editor) for r in document.runs()] == [
        (1, 5, Editor("gbeane", legacy=True))
    ]
    assert document.version == store.label_version(VIDEO) == _sha256(store.document_path(VIDEO))
    assert document.base is not None and document.base.content_equals(document)
    assert store.load_labels("other.mp4") is None


def test_document_filenames_lists_only_label_files(
    store: LocalAnnotationStore, labels_dir: Path
) -> None:
    """Lock, reclaim, temporary and v1 files are not label documents."""
    store.save_labels(_document())
    store.save_labels(LabelDocument.new("a.mp4", 10))
    for name in ("x.jsonl.lock", "x.jsonl.lock.reclaim", "x.jsonl.123.abc.tmp", "old.json"):
        (labels_dir / name).write_text("{}")

    assert store.document_filenames() == ["a.jsonl", "video1.jsonl"]


def test_exclusive_is_passed_to_loaded_documents(store: LocalAnnotationStore) -> None:
    """A store knows whether the project is multi-class, and its documents say so."""
    store.save_labels(_document())

    assert not store.load_labels(VIDEO).exclusive  # type: ignore[union-attr]
    store.exclusive = True
    assert store.load_labels(VIDEO).exclusive  # type: ignore[union-attr]
    assert LocalAnnotationStore(store.annotations_dir, label_format=2, exclusive=True).exclusive


# ---- versions --------------------------------------------------------------------------


def test_absent_video(store: LocalAnnotationStore) -> None:
    """A video without labels has no document and the version ABSENT."""
    assert store.load_labels(VIDEO) is None
    assert store.label_version(VIDEO) == ABSENT
    assert not store.has_document(VIDEO)


def test_first_save(store: LocalAnnotationStore, labels_dir: Path) -> None:
    """A first save creates the directory, writes canonical bytes and returns their hash."""
    document = _document()
    assert document.version == ABSENT

    token = store.save_labels(document)

    path = labels_dir / "video1.jsonl"
    assert path.read_bytes() == encode_jsonl(document).encode("utf-8")
    assert token == _sha256(path)
    assert token != ABSENT
    assert document.version == token
    assert document.base is not None
    assert document.base is not document
    assert document.base.content_equals(document)
    assert sorted(p.name for p in labels_dir.iterdir()) == ["video1.jsonl"]


def test_load_sets_version_and_an_unchanging_base(store: LocalAnnotationStore) -> None:
    """load_labels sets the stored version and a copy of it as the merge base."""
    token = store.save_labels(_document())

    document = store.load_labels(VIDEO)

    assert document is not None
    assert document.version == token == store.label_version(VIDEO)
    base = document.base
    assert base is not None
    document.set_label("grooming", 0, 50, 60, B, BOB)
    assert not base.content_equals(document)
    assert base.content_equals(_document())


def test_tokens_are_content_hashes(tmp_path: Path) -> None:
    """The same content has the same version in any store, and a change changes it."""
    one = LocalAnnotationStore(tmp_path / "one", label_format=2)
    two = LocalAnnotationStore(tmp_path / "two", label_format=2)

    assert one.save_labels(_document()) == two.save_labels(_document())
    document = one.load_labels(VIDEO)
    assert document is not None
    document.set_label("grooming", 0, 50, 60, B, BOB)
    assert one.save_labels(document) != two.label_version(VIDEO)


def test_save_after_load_succeeds_and_updates_version(store: LocalAnnotationStore) -> None:
    """A save against the version it loaded succeeds, and the document moves to the new one."""
    store.save_labels(_document())
    document = store.load_labels(VIDEO)
    assert document is not None
    document.set_label("grooming", 0, 50, 60, B, BOB)

    token = store.save_labels(document)

    assert document.version == token == store.label_version(VIDEO)
    assert document.base is not None and document.base.content_equals(document)
    # a second edit saves against the new version
    document.set_label("grooming", 0, 70, 80, B, BOB)
    store.save_labels(document)


def test_conflict_when_someone_else_saved(store: LocalAnnotationStore) -> None:
    """A save raises AnnotationConflict, with the stored labels, if the version moved."""
    store.save_labels(_document())
    first = store.load_labels(VIDEO)
    second = store.load_labels(VIDEO)
    assert first is not None and second is not None
    first.set_label("grooming", 0, 50, 60, B, BOB)
    winner = store.save_labels(first)
    loaded_version = second.version
    second.set_label("grooming", 0, 70, 80, B, ALICE)

    with pytest.raises(AnnotationConflict) as excinfo:
        store.save_labels(second)

    conflict = excinfo.value
    assert conflict.video == VIDEO
    assert conflict.version == winner
    assert conflict.current is not None
    assert conflict.current.content_equals(first)
    assert conflict.current.version == winner
    assert second.version == loaded_version
    assert store.label_version(VIDEO) == winner


def test_conflict_when_the_file_appeared(store: LocalAnnotationStore) -> None:
    """With ABSENT, a conflict means the file now exists."""
    late = _document((50, 60), BOB)
    store.save_labels(_document())

    with pytest.raises(AnnotationConflict) as excinfo:
        store.save_labels(late)

    assert excinfo.value.current is not None
    assert excinfo.value.current.content_equals(_document())
    assert late.version == ABSENT


def test_conflict_when_the_file_was_deleted(store: LocalAnnotationStore) -> None:
    """A document whose file was deleted conflicts, with no current document."""
    store.save_labels(_document())
    document = store.load_labels(VIDEO)
    assert document is not None
    assert store.delete_document(VIDEO) is True

    with pytest.raises(AnnotationConflict) as excinfo:
        store.save_labels(document)

    assert excinfo.value.current is None
    assert excinfo.value.version == ABSENT
    assert not store.has_document(VIDEO)


def test_unconditional_save_skips_the_check(store: LocalAnnotationStore) -> None:
    """Migration and labels check --fix overwrite whatever is stored."""
    store.save_labels(_document())
    stale = _document((50, 60), BOB)

    token = store.save_labels(stale, unconditional=True)

    assert stale.version == token == store.label_version(VIDEO)
    assert store.load_labels(VIDEO).content_equals(stale)  # type: ignore[union-attr]


def test_non_canonical_file_is_canonicalized_by_the_next_save(
    store: LocalAnnotationStore,
) -> None:
    """A clean git merge can leave valid, non-canonical text; the next save rewrites it."""
    path = store.document_path(VIDEO)
    path.parent.mkdir(parents=True)
    path.write_bytes(
        b'{"jabs_labels":2,"video":"video1.mp4","num_frames":100}\r\n'
        b'{"behavior":"grooming","identity":0,"start":15,"end":20,"present":true,"editor":"alice"}\r\n'
        b'{"behavior":"grooming","identity":0,"start":10,"end":14,"present":true,"editor":"alice"}\r\n'
    )
    document = store.load_labels(VIDEO)
    assert document is not None
    assert document.version == _sha256(path)

    token = store.save_labels(document)

    assert path.read_bytes() == encode_jsonl(_document()).encode("utf-8")
    assert token == _sha256(path) == document.version


def test_unchanged_save_writes_nothing(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving content that is already stored does not touch the file."""
    store.save_labels(_document())
    path = store.document_path(VIDEO)
    before = path.stat()
    document = store.load_labels(VIDEO)
    assert document is not None
    spy = mock.Mock(wraps=local_module.replace_file)
    monkeypatch.setattr(local_module, "replace_file", spy)

    token = store.save_labels(document)

    spy.assert_not_called()
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert token == document.version


def test_same_content_saved_by_someone_else_is_not_a_conflict(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the stored file already holds exactly what we would write, the save just succeeds."""
    store.save_labels(_document())
    first = store.load_labels(VIDEO)
    second = store.load_labels(VIDEO)
    assert first is not None and second is not None
    first.set_label("grooming", 0, 50, 60, B, BOB)
    second.set_label("grooming", 0, 50, 60, B, BOB)
    token = store.save_labels(first)
    spy = mock.Mock(wraps=local_module.replace_file)
    monkeypatch.setattr(local_module, "replace_file", spy)

    assert store.save_labels(second) == token
    spy.assert_not_called()
    assert second.version == token


def test_save_removes_its_lock(store: LocalAnnotationStore) -> None:
    """The lock exists only during a save."""
    store.save_labels(_document())

    assert not store.lock_path(VIDEO).exists()


def test_delete_document_format_2(store: LocalAnnotationStore) -> None:
    """Deleting a label file reports whether one existed, and takes the lock."""
    store.save_labels(_document())

    assert store.delete_document(VIDEO) is True
    assert store.delete_document(VIDEO) is False
    assert not store.lock_path(VIDEO).exists()


def test_delete_document_waits_for_the_lock(store: LocalAnnotationStore) -> None:
    """A delete is refused while another writer holds the lock."""
    store.save_labels(_document())

    with LabelFileLock(store.lock_path(VIDEO)), pytest.raises(LabelStoreBusy):
        store.delete_document(VIDEO)
    assert store.has_document(VIDEO)


def test_invalid_file_raises_label_format_error(store: LocalAnnotationStore) -> None:
    """A damaged label file is reported as a format error, with its path."""
    path = store.document_path(VIDEO)
    path.parent.mkdir(parents=True)
    path.write_text('{"jabs_labels":2,"video":"video1.mp4","num_frames":10}\n{"behavior":1}\n')

    with pytest.raises(LabelFormatError) as excinfo:
        store.load_labels(VIDEO)
    assert excinfo.value.line == 2
    assert str(path) in str(excinfo.value)

    path.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(LabelFormatError):
        store.load_labels(VIDEO)


# ---- the lock --------------------------------------------------------------------------


def test_busy_lock_raises_label_store_busy(store: LocalAnnotationStore) -> None:
    """A writer that cannot take the lock in time raises LabelStoreBusy, and saves nothing."""
    store.save_labels(_document())
    document = store.load_labels(VIDEO)
    assert document is not None
    version = document.version
    document.set_label("grooming", 0, 50, 60, B, BOB)
    before = store.document_path(VIDEO).read_bytes()

    with LabelFileLock(store.lock_path(VIDEO)) as holder:
        started = time.monotonic()
        with pytest.raises(LabelStoreBusy) as excinfo:
            store.save_labels(document)
        elapsed = time.monotonic() - started
        assert holder.owned()

    busy = excinfo.value
    assert busy.lock_path == store.lock_path(VIDEO)
    assert busy.reclaim_path is None
    assert elapsed >= 0.2
    assert store.document_path(VIDEO).read_bytes() == before
    assert document.version == version


def test_store_errors_are_not_os_errors() -> None:
    """Existing code treats an OSError as a disk failure, so these must not be OSErrors."""
    assert AnnotationStoreError is LabelsAnnotationStoreError
    for error_type in (
        AnnotationConflict,
        LabelStoreBusy,
        PoseConflictError,
        WrongLabelFormatError,
        AgentEditError,
    ):
        assert issubclass(error_type, AnnotationStoreError)
        assert issubclass(error_type, RuntimeError)
        assert not issubclass(error_type, OSError)


def test_store_errors_can_be_sent_from_a_worker_process(store: LocalAnnotationStore) -> None:
    """One that can't be unpickled breaks the whole process pool."""
    lock = store.lock_path(VIDEO)
    errors = [
        AnnotationConflict(VIDEO, _document(), "abc"),
        AnnotationConflict(VIDEO, None, ABSENT),
        LabelStoreBusy(lock),
        LabelStoreBusy(lock, lock.with_name("left.reclaim")),
        PoseConflictError(VIDEO, "a", None),
        PoseConflictError(VIDEO, "a", "b", message="saved meanwhile"),
        ProjectMigratedError("migrated"),
        WrongLabelFormatError("format 1"),
        AgentEditError("a person's"),
    ]
    assert {type(e) for e in errors} == set(_subclasses(AnnotationStoreError))

    for error in errors:
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error) and str(copy) == str(error)
        assert vars(copy).keys() == vars(error).keys()
        for name, value in vars(error).items():
            if isinstance(value, LabelDocument):
                assert copy.current.content_equals(value)
            else:
                assert getattr(copy, name) == value


def _subclasses(error: type[Exception]) -> list[type[Exception]]:
    """Return every error JABS derives from another, at any depth."""
    direct = [e for e in error.__subclasses__() if e.__module__.startswith("jabs.")]
    return direct + [e for sub in direct for e in _subclasses(sub)]


@pytest.mark.parametrize("operation", ["unlink", "read_bytes"])
def test_a_save_that_worked_is_not_reported_as_failed(
    store: LocalAnnotationStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    """A network drive fails on the lock when the labels are in place already.

    Called a failure, the next save would conflict with this one.
    """
    document = _document()
    path, lock = store.document_path(VIDEO), store.lock_path(VIDEO)
    working = getattr(Path, operation)

    def fail(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == lock and path.exists():
            raise OSError(errno.EIO, "Input/output error", str(self))
        return working(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, operation, fail)
        version = store.save_labels(document)

    assert version == document.version == store.label_version(VIDEO)
    lock.unlink(missing_ok=True)
    document.set_label("grooming", 1, 0, 5, B, BOB)
    store.save_labels(document)
    if operation == "unlink":
        assert "Unable to delete the label lock" in caplog.text


def test_a_failed_lock_cleanup_does_not_hide_a_conflict(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller has to learn that someone else saved, and not that a drive failed."""
    store.save_labels(_document())
    unlink = Path.unlink

    def fail(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".lock":
            raise OSError(errno.EIO, "Input/output error", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail)

    with pytest.raises(AnnotationConflict):
        store.save_labels(_document((30, 40)))


def test_labels_another_host_replaced_while_they_were_read_are_read_again(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS reports a stale file handle, which is not a disk failure."""
    store.save_labels(_document())
    read_bytes, stale = Path.read_bytes, []

    def replaced_meanwhile(self: Path) -> bytes:
        if self.suffix == ".jsonl" and not stale:
            stale.append(self)
            raise OSError(errno.ESTALE, "Stale NFS file handle", str(self))
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", replaced_meanwhile)

    assert store.load_labels(VIDEO).content_equals(_document())
    assert stale


@pytest.mark.skipif(
    sys.platform == "win32", reason="on Windows every lock left behind waits for STALE_AFTER"
)
def test_stale_lock_of_a_dead_process_is_broken(
    store: LocalAnnotationStore, caplog: pytest.LogCaptureFixture
) -> None:
    """A lock left by a process that is gone, on this host, is broken at once."""
    _write_lock(store.lock_path(VIDEO), pid=_dead_pid())

    # with STALE_AFTER at 30 s, only the dead pid lets the save through within its timeout
    token = store.save_labels(_document())

    assert store.label_version(VIDEO) == token
    assert not store.lock_path(VIDEO).exists()
    assert not store.lock_path(VIDEO).with_name("video1.jsonl.lock.reclaim").exists()
    assert "stale" in caplog.text


def test_lock_from_another_host_is_not_judged_by_pid(store: LocalAnnotationStore) -> None:
    """A pid means nothing on another host, so its lock waits for STALE_AFTER."""
    _write_lock(store.lock_path(VIDEO), pid=_dead_pid(), host="some-other-host.example")

    with pytest.raises(LabelStoreBusy):
        store.save_labels(_document())
    assert store.lock_path(VIDEO).exists()


def test_stale_lock_is_broken_after_stale_after(
    labels_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock seen holding the same token for STALE_AFTER seconds is broken."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.15)
    store = LocalAnnotationStore(labels_dir, label_format=2, lock_timeout=3.0)
    _write_lock(store.lock_path(VIDEO), pid=os.getpid(), token="held-by-a-live-process")

    started = time.monotonic()
    store.save_labels(_document())

    assert time.monotonic() - started >= 0.15
    assert store.has_document(VIDEO)
    assert not store.lock_path(VIDEO).exists()


def test_empty_lock_is_broken_after_stale_after(
    labels_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty lock has no token, so a waiting writer goes by how long it has seen it."""
    monkeypatch.setattr(locking, "STALE_AFTER", 0.15)
    store = LocalAnnotationStore(labels_dir, label_format=2, lock_timeout=3.0)
    labels_dir.mkdir(parents=True)
    store.lock_path(VIDEO).write_bytes(b"")

    started = time.monotonic()
    store.save_labels(_document())

    assert time.monotonic() - started >= 0.15
    assert store.has_document(VIDEO)


def test_leftover_reclaim_file_is_named_and_never_removed(store: LocalAnnotationStore) -> None:
    """A reclaim file left by a crash blocks breaking the lock; LabelStoreBusy names it."""
    lock = store.lock_path(VIDEO)
    reclaim = lock.with_name(lock.name + ".reclaim")
    _write_lock(lock, pid=_dead_pid())
    reclaim.write_text('{"token":"crashed"}')

    for _ in range(2):
        with pytest.raises(LabelStoreBusy) as excinfo:
            store.save_labels(_document())
        assert excinfo.value.reclaim_path == reclaim
        assert str(reclaim) in str(excinfo.value)

    assert reclaim.read_text() == '{"token":"crashed"}'
    assert lock.exists()
    assert not store.has_document(VIDEO)


def test_writer_that_lost_its_lock_before_writing_starts_again(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the lock no longer holds this writer's token before the replace, the save restarts."""
    lock = store.lock_path(VIDEO)
    real_version = store.label_version
    calls: list[str] = []

    def version_then_lose_the_lock(video: str) -> str:
        calls.append(video)
        if len(calls) == 1:
            lock.unlink()  # another writer judged it stale and broke it
        return real_version(video)

    monkeypatch.setattr(store, "label_version", version_then_lose_the_lock)
    spy = mock.Mock(wraps=local_module.replace_file)
    monkeypatch.setattr(local_module, "replace_file", spy)
    document = _document()

    token = store.save_labels(document)

    assert len(calls) == 2
    spy.assert_called_once()
    assert token == real_version(VIDEO) == document.version
    assert not lock.exists()


def test_writer_that_lost_its_lock_after_writing_checks_again(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the lock was lost during the replace, the save starts again to see who won."""
    lock = store.lock_path(VIDEO)
    real_write = local_module.replace_file
    writes: list[Path] = []

    def write_then_lose_the_lock(source: Path, path: Path) -> None:
        writes.append(path)
        real_write(source, path)
        lock.unlink()

    monkeypatch.setattr(local_module, "replace_file", write_then_lose_the_lock)
    document = _document()

    token = store.save_labels(document)

    assert len(writes) == 1
    assert token == store.label_version(VIDEO) == document.version


def test_writer_that_keeps_losing_its_lock_gives_up_with_a_conflict(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save that never keeps its lock does not write, and reports a conflict."""
    lock = store.lock_path(VIDEO)
    real_version = store.label_version

    def always_lose(video: str) -> str:
        lock.unlink(missing_ok=True)
        return real_version(video)

    monkeypatch.setattr(store, "label_version", always_lose)

    with pytest.raises(AnnotationConflict):
        store.save_labels(_document())
    assert not store.has_document(VIDEO)


# ---- the read-only wrapper ---------------------------------------------------------------


def test_read_only_store_reads_labels_and_refuses_saves(store: LocalAnnotationStore) -> None:
    """A read-only project reads labels through the wrapped store and refuses to save them."""
    token = store.save_labels(_document())
    read_only = ReadOnlyAnnotationStore(store)

    document = read_only.load_labels(VIDEO)

    assert document is not None and document.version == token
    assert read_only.label_version(VIDEO) == token
    assert read_only.label_format == 2
    read_only.exclusive = True
    assert store.exclusive
    document.set_label("grooming", 0, 50, 60, B, BOB)
    with pytest.raises(ProjectReadOnlyError):
        read_only.save_labels(document)
    assert store.label_version(VIDEO) == token


# ---- videos whose files were renamed --------------------------------------------------


def test_labels_of_a_renamed_video_are_saved_to_the_file_they_were_read_from(
    store: LocalAnnotationStore, labels_dir: Path
) -> None:
    """The document takes the video's current name, and the next save records it."""
    store.save_labels(_document())
    (labels_dir / "video1.jsonl").rename(labels_dir / "renamed.jsonl")

    document = store.load_labels("renamed.avi")
    assert document is not None
    assert document.video == "renamed.avi"
    assert document.base is not None
    assert document.base.video == "renamed.avi"
    document.set_label("grooming", 0, 40, 50, B, ALICE)
    store.save_labels(document)

    assert [path.name for path in labels_dir.glob("*.jsonl")] == ["renamed.jsonl"]
    saved = store.load_labels("renamed.jsonl")
    assert saved is not None
    assert saved.video == "renamed.avi"
    assert [(run.start, run.end) for run in saved.runs()] == [(10, 20), (40, 50)]


def test_loading_by_document_filename_names_the_video_of_that_file(
    store: LocalAnnotationStore, labels_dir: Path
) -> None:
    """With a header that names another video, that video's labels would be reported twice."""
    store.save_labels(_document())
    (labels_dir / "video1.jsonl").rename(labels_dir / "take.2.jsonl")

    document = store.load_labels("take.2.jsonl")

    assert document is not None
    assert document.video == "take.2.mp4"
    assert store.document_path(document.video) == labels_dir / "take.2.jsonl"


@pytest.mark.parametrize("label_format", [1, 2])
def test_hidden_files_are_not_label_files(tmp_path: Path, label_format: int) -> None:
    """macOS leaves them beside every file it copies to an exFAT drive."""
    suffix = ".json" if label_format == 1 else ".jsonl"
    for name in (f"a{suffix}", f"._a{suffix}"):
        (tmp_path / name).write_bytes(b"\x00\x05\x16\x07")

    store = LocalAnnotationStore(tmp_path, label_format=label_format)

    assert store.document_filenames() == [f"a{suffix}"]


def test_save_can_try_a_busy_lock_once(store: LocalAnnotationStore) -> None:
    """A timer in the GUI's thread must not wait for another writer."""
    document = _document()
    _write_lock(store.lock_path(VIDEO), pid=1, host="elsewhere")
    store._lock_timeout = 30.0
    started = time.monotonic()

    with pytest.raises(LabelStoreBusy):
        store.save_labels(document, lock_timeout=0)

    assert time.monotonic() - started < 5


def test_loading_by_document_filename_keeps_the_video_name(store: LocalAnnotationStore) -> None:
    """A document filename does not say what the video is called, so the header's name stays."""
    store.save_labels(_document())

    document = store.load_labels("video1.jsonl")

    assert document is not None
    assert document.video == VIDEO


def test_a_lock_lost_while_the_data_is_written_stops_the_replace(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a slow drive, someone else can break the lock and save before the data is written."""
    store.save_labels(_document())
    mine, others = store.load_labels(VIDEO), store.load_labels(VIDEO)
    mine.set_label("grooming", 0, 50, 60, B, BOB)
    others.set_label("grooming", 0, 70, 80, B, BOB)
    lock, write_bytes = store.lock_path(VIDEO), Path.write_bytes
    slow: list[Path] = []

    def write_slowly(path: Path, data: bytes) -> int:
        written = write_bytes(path, data)
        if data == encode_jsonl(mine).encode("utf-8") and not slow:
            slow.append(path)
            lock.unlink()
            store.save_labels(others)
        return written

    monkeypatch.setattr(Path, "write_bytes", write_slowly)

    with pytest.raises(AnnotationConflict) as conflict:
        store.save_labels(mine)

    assert store.label_version(VIDEO) == others.version == conflict.value.version
    assert conflict.value.current.content_equals(others)
    assert [p.name for p in lock.parent.iterdir()] == ["video1.jsonl"]


def test_a_conflicts_version_is_that_of_its_labels(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever merges with those labels saves against that version.

    Here the save gave up because it kept losing its lock, so nothing stops others from saving.
    """
    store.save_labels(_document())
    stale, load = store.load_labels(VIDEO), store.load_labels
    stale.set_label("grooming", 0, 50, 60, B, BOB)
    newer = load(VIDEO)
    newer.set_label("grooming", 0, 70, 80, B, BOB)
    store.save_labels(newer)

    def load_then_someone_saves(video: str) -> LabelDocument:
        loaded = load(video)
        store.document_path(VIDEO).write_text(encode_jsonl(_document()))
        return loaded

    monkeypatch.setattr(store, "load_labels", load_then_someone_saves)
    monkeypatch.setattr(local_module, "_LOST_LOCK_ATTEMPTS", 0)
    with pytest.raises(AnnotationConflict) as conflict:
        store.save_labels(stale)

    assert conflict.value.version == conflict.value.current.version == newer.version


def test_a_damaged_stored_file_is_reported_and_left_alone(store: LocalAnnotationStore) -> None:
    """A git merge can leave conflict markers in a file whose labels are open."""
    document = _document()
    store.save_labels(document)
    path = store.document_path(VIDEO)
    damaged = b"<<<<<<< ours\n" + path.read_bytes()
    path.write_bytes(damaged)
    document.set_label("grooming", 0, 50, 60, B, BOB)

    with pytest.raises(LabelFormatError, match="jsonl"):
        store.save_labels(document)

    assert path.read_bytes() == damaged


@pytest.mark.parametrize("name", ["/", ".", "v\ud800.mp4", ""])
def test_a_format_1_file_that_names_no_video_is_an_invalid_label_file(
    tmp_path: Path, name: str
) -> None:
    """Code that skips invalid files has to recognize it."""
    (tmp_path / "v.json").write_text(json.dumps({"file": name, "num_frames": 5, "labels": {}}))
    store = LocalAnnotationStore(tmp_path)

    with pytest.raises(LabelFormatError, match=r"v\.json"):
        store.load_labels("v.json")


def test_a_video_with_a_name_as_long_as_format_1_allows(tmp_path: Path) -> None:
    """Nothing longer than the lock's own name is added to it."""
    video = "v" * 235 + ".mp4"
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)
    document = LabelDocument(video, 100)
    document.set_label("grooming", 0, 0, 9, B, BOB)

    store.save_labels(document)

    assert store.load_labels(video).behaviors() == ["grooming"]


def test_a_save_that_someone_wrote_over_is_a_conflict(
    store: LocalAnnotationStore, labels_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They broke the lock during the replace, so this save's labels are not in the file."""
    theirs = _document((50, 60), BOB)
    real_replace = local_module.replace_file

    def replace_and_be_overwritten(source: Path, path: Path) -> None:
        real_replace(source, path)
        store.lock_path(VIDEO).unlink()
        path.write_text(encode_jsonl(theirs), encoding="utf-8")

    monkeypatch.setattr(local_module, "replace_file", replace_and_be_overwritten)
    document = _document()

    with pytest.raises(AnnotationConflict) as excinfo:
        store.save_labels(document)

    assert document.version == ABSENT
    assert excinfo.value.current is not None
    assert excinfo.value.current.content_equals(theirs)
    assert [p.name for p in labels_dir.iterdir()] == ["video1.jsonl"]


def test_a_store_waits_for_a_lock_as_long_as_it_was_told_to(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The time given to a save counts over the store's, and both over the default."""
    waited: list[float | None] = []

    class Lock(LabelFileLock):
        def __init__(self, path: Path, *, timeout: float | None = None) -> None:
            waited.append(timeout)
            super().__init__(path, timeout=timeout)

    monkeypatch.setattr(local_module, "LabelFileLock", Lock)
    document = _document()
    store.save_labels(document)
    store.save_labels(document, lock_timeout=0)
    store.delete_document(VIDEO)
    assert waited == [0.2, 0, 0.2]


def test_labels_are_never_loaded_for_another_videos_file(store: LocalAnnotationStore) -> None:
    """Without an extension, the part after a dot in the file's name would be taken for one."""
    path = store.document_path("take.2.mp4")
    path.parent.mkdir(parents=True)
    document = _document()
    for video in ("other", "other.avi", "take.2", "take.2.mp4"):
        document.rename_video(video)
        write_labels(path, document)
        if video == "other":
            with pytest.raises(LabelFormatError, match=r"take\.2\.jsonl.*extension"):
                store.load_labels(path.name)
        else:
            assert store.document_path(store.load_labels(path.name).video) == path
        assert store.load_labels("take.2.mp4").video == "take.2.mp4"


def test_busy_after_the_labels_were_written_lets_nothing_get_lost(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever broke the lock can have checked the version before, and still write over them.

    Called a success, these labels would be gone. Busy, they are saved again, and merged.
    """
    store.save_labels(_document())
    alice, bob = store.load_labels(VIDEO), store.load_labels(VIDEO)
    alice.set_label("grooming", 0, 50, 60, B, ALICE)
    bob.set_label("grooming", 0, 80, 90, B, BOB)
    lock, path = store.lock_path(VIDEO), store.document_path(VIDEO)
    replace = local_module.replace_file

    def lose_the_lock(source: Path, destination: Path) -> None:
        replace(source, destination)
        lock.write_text('{"token": "bob"}')

    with monkeypatch.context() as patch:
        patch.setattr(local_module, "replace_file", lose_the_lock)
        with pytest.raises(LabelStoreBusy):
            store.save_labels(alice, lock_timeout=0)
    path.write_text(encode_jsonl(bob), encoding="utf-8")
    lock.unlink()

    with pytest.raises(AnnotationConflict) as conflict:
        store.save_labels(alice)
    merged = merge3(alice.base, alice, conflict.value.current)
    assert merged.conflicts == []
    assert [(r.start, r.end) for r in merged.document.runs()] == [(10, 20), (50, 60), (80, 90)]


def test_a_lock_lost_during_the_replace_is_logged(
    store: LocalAnnotationStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Another program's save can be overwritten then, which nothing else would show."""
    replace = local_module.replace_file

    def lose_the_lock(source: Path, destination: Path) -> None:
        replace(source, destination)
        store.lock_path(VIDEO).unlink(missing_ok=True)

    monkeypatch.setattr(local_module, "replace_file", lose_the_lock)

    store.save_labels(_document())

    [record] = caplog.records
    assert record.levelname == "WARNING" and "may have been overwritten" in record.getMessage()
