"""Tests for edit_labels: load, change and save, applying the edit again after a conflict."""

from __future__ import annotations

import functools
import json
import multiprocessing
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from jabs.io.annotations import (
    EDIT_ATTEMPTS,
    AnnotationConflict,
    LabelFileLock,
    LabelStoreBusy,
    LocalAnnotationStore,
    edit_labels,
    locking,
)
from jabs.io.annotations import local as local_module
from jabs.io.annotations.locking import _machine
from jabs.io.labels import Editor, EditResult, LabelDocument, LabelValue, TimelineAnnotation

VIDEO = "video1.mp4"
NUM_FRAMES = 1000
B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR
ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor.agent_for(agent="claude-code/claude-opus-5-5", user="alice")


@pytest.fixture
def store(tmp_path: Path) -> LocalAnnotationStore:
    """A format 2 store with a short lock timeout."""
    return LocalAnnotationStore(tmp_path / "labels", label_format=2, lock_timeout=0.05)


def _new_document() -> LabelDocument:
    """Make the document for a video with no labels, as a caller with its pose would."""
    return LabelDocument.new(VIDEO, NUM_FRAMES)


def _label_span(
    document: LabelDocument, start: int, end: int, value: LabelValue, editor: Editor
) -> EditResult:
    """Label a span of grooming for identity 0."""
    return document.set_label("grooming", 0, start, end, value, editor)


def _person_saves(store: LocalAnnotationStore, start: int, end: int) -> None:
    """Save a person's label as another writer, behind the editing caller's back."""
    document = store.load_labels(VIDEO) or _new_document()
    document.set_label("grooming", 0, start, end, B, ALICE)
    store.save_labels(document)


def _runs(store: LocalAnnotationStore) -> list[tuple[int, int, LabelValue, Editor]]:
    """Return the stored grooming runs of identity 0."""
    document = store.load_labels(VIDEO)
    assert document is not None
    return [(r.start, r.end, r.value, r.editor) for r in document.runs("grooming", 0)]


def test_edit_labels_loads_edits_and_saves(store: LocalAnnotationStore) -> None:
    """The edit is applied to the stored labels and saved, and its result returned."""
    store.save_labels(_new_document())

    result = edit_labels(
        store, VIDEO, functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE)
    )

    assert result == EditResult(frames_changed=10)
    assert _runs(store) == [(0, 9, B, ALICE)]


def test_edit_labels_makes_a_new_document(store: LocalAnnotationStore) -> None:
    """For a video with no labels, new_document makes the document to edit."""
    calls: list[int] = []

    def new_document() -> LabelDocument:
        calls.append(1)
        return _new_document()

    edit_labels(
        store,
        VIDEO,
        functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE),
        new_document=new_document,
    )
    edit_labels(
        store,
        VIDEO,
        functools.partial(_label_span, start=20, end=29, value=B, editor=ALICE),
        new_document=new_document,
    )

    assert calls == [1]
    assert _runs(store) == [(0, 9, B, ALICE), (20, 29, B, ALICE)]


def test_edit_labels_without_labels_or_a_factory(store: LocalAnnotationStore) -> None:
    """A video with no labels and no way to make a document is an error."""
    with pytest.raises(FileNotFoundError):
        edit_labels(
            store, VIDEO, functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE)
        )


def test_edit_is_applied_again_after_a_conflict(store: LocalAnnotationStore) -> None:
    """After a conflict the edit is applied to the labels as they are now, not merged."""
    store.save_labels(_new_document())
    calls: list[int] = []

    def agent_edit(document: LabelDocument) -> EditResult:
        calls.append(len(calls))
        if len(calls) == 1:
            # a person labels frames 10-19 while the agent is working
            _person_saves(store, 10, 19)
            # this attempt's own mark, which must not survive
            document.set_label("first-attempt", 0, 0, 0, B, AGENT)
        return document.set_label("grooming", 0, 0, 29, NB, AGENT)

    result = edit_labels(store, VIDEO, agent_edit)

    assert calls == [0, 1]
    assert result == EditResult(frames_changed=20, frames_skipped=10)
    assert _runs(store) == [(0, 9, NB, AGENT), (10, 19, B, ALICE), (20, 29, NB, AGENT)]
    assert store.load_labels(VIDEO).behaviors() == ["grooming"]  # type: ignore[union-attr]


def test_edit_labels_gives_up_after_its_attempts(store: LocalAnnotationStore) -> None:
    """If every attempt conflicts, AnnotationConflict is raised and nothing of ours is saved."""
    store.save_labels(_new_document())
    calls: list[int] = []

    def always_raced(document: LabelDocument) -> EditResult:
        calls.append(1)
        _person_saves(store, len(calls) * 10, len(calls) * 10 + 5)
        return document.set_label("grooming", 0, 900, 999, B, AGENT)

    with pytest.raises(AnnotationConflict) as excinfo:
        edit_labels(store, VIDEO, always_raced, attempts=3)

    assert len(calls) == 3
    assert excinfo.value.current is not None
    assert all(editor == ALICE for *_, editor in _runs(store))


def test_edit_labels_default_attempts(store: LocalAnnotationStore) -> None:
    """By default the edit is tried five times."""
    store.save_labels(_new_document())
    calls: list[int] = []

    def always_raced(document: LabelDocument) -> EditResult:
        calls.append(1)
        _person_saves(store, len(calls) * 10, len(calls) * 10 + 5)
        return EditResult()

    with pytest.raises(AnnotationConflict):
        edit_labels(store, VIDEO, always_raced)

    assert EDIT_ATTEMPTS == 5
    assert len(calls) == 5


def test_edit_labels_raises_busy_after_busy_timeout(store: LocalAnnotationStore) -> None:
    """While another writer holds the lock, edit_labels retries until busy_timeout."""
    store.save_labels(_new_document())

    with LabelFileLock(store.lock_path(VIDEO)):
        started = time.monotonic()
        with pytest.raises(LabelStoreBusy):
            edit_labels(
                store,
                VIDEO,
                functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE),
                busy_timeout=0.3,
            )
        assert time.monotonic() - started >= 0.3

    assert _runs(store) == []


def test_edit_labels_waits_out_a_short_busy_lock(store: LocalAnnotationStore) -> None:
    """A lock released within busy_timeout delays the save but does not fail it."""
    store.save_labels(_new_document())
    holder = LabelFileLock(store.lock_path(VIDEO))
    holder.acquire()
    timer = threading.Timer(0.3, holder.release)
    timer.start()
    try:
        result = edit_labels(
            store,
            VIDEO,
            functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE),
            busy_timeout=10.0,
        )
    finally:
        timer.join()

    assert result.frames_changed == 10
    assert _runs(store) == [(0, 9, B, ALICE)]


# ---- several processes ----------------------------------------------------------------------

WORKERS = 4
EDITS_PER_WORKER = 15
FRAMES_PER_WORKER = 200


def _worker(
    directory: str, worker: int, stale_after: float, start_barrier: Any, results: Any
) -> None:
    """Apply this worker's edits through edit_labels, each to its own frames."""
    # runs in a spawned process, so the test's monkeypatch does not reach it
    locking.STALE_AFTER = stale_after
    store = LocalAnnotationStore(Path(directory), label_format=2)
    editor = Editor.agent_for(agent=f"worker-{worker}", user="alice")
    start_barrier.wait()
    done = []
    for i in range(EDITS_PER_WORKER):
        start = worker * FRAMES_PER_WORKER + i * 10
        result = edit_labels(
            store,
            VIDEO,
            functools.partial(_label_span, start=start, end=start + 4, value=B, editor=editor),
            new_document=_new_document,
            attempts=1000,
        )
        done.append(result.frames_changed)
    results.put((worker, done))


def _dead_pid() -> int:
    """Return the pid of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.mark.parametrize("left_behind", [None, "dead-process", "empty"])
def test_several_processes_writing_at_once_lose_no_edit(
    tmp_path: Path, left_behind: str | None
) -> None:
    """Concurrent writers through edit_labels each land every edit on one shared track.

    The writers may start behind a stale lock, which one of them breaks while the
    others wait for it.
    """
    directory = tmp_path / "labels"
    lock = directory / "video1.jsonl.lock"
    directory.mkdir()
    if left_behind == "dead-process":
        lock.write_text(
            json.dumps(
                {
                    "token": "gone",
                    "host": socket.gethostname(),
                    "pid": _dead_pid(),
                    "machine": _machine(),
                }
            )
        )
    elif left_behind == "empty":
        lock.write_bytes(b"")
    context = multiprocessing.get_context("spawn")
    start_barrier = context.Barrier(WORKERS)
    results = context.Queue()
    processes = [
        context.Process(target=_worker, args=(str(directory), w, 0.3, start_barrier, results))
        for w in range(WORKERS)
    ]
    for process in processes:
        process.start()
    finished = dict(results.get(timeout=120) for _ in processes)
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0

    assert finished == {w: [5] * EDITS_PER_WORKER for w in range(WORKERS)}
    store = LocalAnnotationStore(directory, label_format=2)
    expected = [
        (
            w * FRAMES_PER_WORKER + i * 10,
            w * FRAMES_PER_WORKER + i * 10 + 4,
            B,
            Editor.agent_for(agent=f"worker-{w}", user="alice"),
        )
        for w in range(WORKERS)
        for i in range(EDITS_PER_WORKER)
    ]
    assert _runs(store) == expected
    assert sorted(p.name for p in directory.iterdir()) == ["video1.jsonl"]


def test_an_edit_that_leaves_nothing_makes_no_label_file(tmp_path: Path) -> None:
    """An empty file would make the video look labeled, and replace labels when copied."""
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2)

    result = edit_labels(
        store,
        "v.mp4",
        lambda document: document.clear("groom", 0, 0, 9, Editor("ann")),
        new_document=lambda: LabelDocument("v.mp4", 100),
    )

    assert result.frames_changed == 0
    assert not store.has_document("v.mp4")


def test_the_first_labels_of_a_multi_class_video_follow_its_rules(tmp_path: Path) -> None:
    """Whoever makes the new document need not know which kind of project it is for."""
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2, exclusive=True)

    def label_twice(document: LabelDocument) -> None:
        for behavior in ("groom", "rear"):
            document.set_label(behavior, 0, 0, 9, LabelValue.BEHAVIOR, Editor("ann"))

    edit_labels(store, "v.mp4", label_twice, new_document=lambda: LabelDocument("v.mp4", 100))

    assert store.load_labels("v.mp4").behaviors() == ["rear"]


def test_an_edit_applied_again_to_its_own_change_adds_nothing(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a lost lock, another program can have saved on top of the change already.

    So a new annotation needs an id made outside the edit, as the docstring says.
    """
    store.save_labels(_new_document())
    annotation = TimelineAnnotation("made-before", 1, 2, "note", "#fff")
    replace, calls = local_module.replace_file, []

    def lose_the_lock(source: Path, destination: Path) -> None:
        replace(source, destination)
        if len(calls) == 1:
            calls.append("bob")
            store.lock_path(VIDEO).unlink()
            _person_saves(store, 50, 60)

    def edit(document: LabelDocument) -> None:
        calls.append("edit")
        document.upsert_annotation(annotation, BOB)

    monkeypatch.setattr(local_module, "replace_file", lose_the_lock)

    edit_labels(store, VIDEO, edit)

    assert calls == ["edit", "bob", "edit"]
    assert [a.id for a in store.load_labels(VIDEO).annotations()] == ["made-before"]


def test_a_slow_edit_still_waits_for_a_busy_lock(store: LocalAnnotationStore) -> None:
    """Only time spent waiting for the lock counts, and the edit is not made again for it."""
    store.save_labels(_new_document())
    holder = LabelFileLock(store.lock_path(VIDEO))
    timer = threading.Timer(0.1, holder.release)
    calls = []

    def edit(document: LabelDocument) -> EditResult:
        calls.append(1)
        time.sleep(1.0)
        holder.acquire()
        timer.start()
        return _label_span(document, 0, 9, B, ALICE)

    try:
        edit_labels(store, VIDEO, edit, busy_timeout=0.9)
    finally:
        timer.join()

    assert len(calls) == 1
    assert _runs(store) == [(0, 9, B, ALICE)]


@pytest.mark.parametrize("lock_timeout", [0.05, 5.0], ids=["several-saves", "one-save"])
def test_a_conflict_after_waiting_for_the_lock_is_not_an_attempt(
    tmp_path: Path, lock_timeout: float
) -> None:
    """Whoever holds the lock is usually saving, so waiting for it often ends in a conflict."""
    store = LocalAnnotationStore(tmp_path / "labels", label_format=2, lock_timeout=lock_timeout)
    store.save_labels(_new_document())
    other = LocalAnnotationStore(tmp_path / "other", label_format=2)
    _person_saves(other, 10, 19)
    holder = LabelFileLock(store.lock_path(VIDEO))
    timer = threading.Timer(0.1, holder.release)
    calls = []

    def edit(document: LabelDocument) -> EditResult:
        calls.append(1)
        if len(calls) == 1:
            holder.acquire()
            store.document_path(VIDEO).write_bytes(other.document_path(VIDEO).read_bytes())
            timer.start()
        return _label_span(document, 0, 9, B, BOB)

    try:
        edit_labels(store, VIDEO, edit, attempts=1)
    finally:
        timer.join()

    assert len(calls) == 2
    assert _runs(store) == [(0, 9, B, BOB), (10, 19, B, ALICE)]


def test_waiting_for_the_lock_is_limited_over_all_attempts(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each wait is short enough, but not all of them together."""
    store.save_labels(_new_document())
    saves = []

    def busy_then_changed(document: LabelDocument, **_kwargs: object) -> None:
        saves.append(1)
        if len(saves) % 2:
            time.sleep(0.15)
            raise LabelStoreBusy(store.lock_path(VIDEO))
        raise AnnotationConflict(VIDEO, None, "changed")

    monkeypatch.setattr(store, "save_labels", busy_then_changed)

    with pytest.raises(LabelStoreBusy):
        edit_labels(
            store,
            VIDEO,
            functools.partial(_label_span, start=0, end=9, value=B, editor=ALICE),
            attempts=20,
            busy_timeout=0.4,
        )

    assert len(saves) > 2


def test_conflicts_after_waiting_are_limited_too(
    store: LocalAnnotationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If others save all the time, a slow edit must not be applied again for an hour."""
    store.save_labels(_new_document())
    waited, edits = [], []

    def busy_then_changed(document: LabelDocument, *, lock_timeout: float | None) -> None:
        if lock_timeout == 0:
            waited.append(1)
            raise LabelStoreBusy(store.lock_path(VIDEO))
        raise AnnotationConflict(VIDEO, None, "changed")

    def edit(document: LabelDocument) -> EditResult:
        edits.append(1)
        assert len(edits) < 50, "the edit never gives up"
        return _label_span(document, 0, 9, B, ALICE)

    monkeypatch.setattr(store, "save_labels", busy_then_changed)

    with pytest.raises(AnnotationConflict):
        edit_labels(store, VIDEO, edit, attempts=3)

    assert len(edits) == len(waited) == 6
