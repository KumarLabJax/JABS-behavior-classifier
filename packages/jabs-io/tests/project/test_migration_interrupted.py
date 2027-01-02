"""A migration stopped at every file operation, one after the other, loses no labels.

The process is killed: nothing after the stop runs, not even the code that cleans up. Then
the project is opened again, with or without an older JABS saving labels in between.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.io.annotations import LocalAnnotationStore
from jabs.io.labels import Editor, LabelValue
from jabs.io.project import (
    InterruptedMigration,
    ProjectPaths,
    label_format_status,
    load_project_settings,
    migrate_project,
    migration,
    recover_migration,
)

OPERATIONS = ("replace", "rename", "link", "unlink", "remove", "mkdir", "rmdir")
VIDEOS = ("a", "b", "c")

Labels = dict[str, list[tuple[int, int, str]]]


class _Killed(BaseException):
    """Stands in for the process being killed."""


@contextmanager
def _killed_at(operation: int) -> Iterator[list[str]]:
    """Kill the process at one of its file operations: that one and all later ones fail.

    Yields:
        The operations asked for so far.
    """
    asked: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        for name in OPERATIONS:
            real = getattr(os, name)

            def call(*args: object, _name: str = name, _real=real, **kwargs: object) -> object:
                asked.append(f"{_name} {args}")
                if len(asked) > operation:
                    raise _Killed(asked[operation])
                return _real(*args, **kwargs)

            patch.setattr(os, name, call)
        yield asked


def _save_v1(paths: ProjectPaths, video: str, start: int, end: int) -> None:
    """Save a video's labels as an older JABS does, which first makes the directory."""
    paths.annotations_dir.mkdir(parents=True, exist_ok=True)
    blocks = {"0": {"groom": [{"start": start, "end": end, "present": True}]}}
    document = {
        "version": 1,
        "file": f"{video}.mp4",
        "num_frames": 100,
        "labeler": "ann",
        "labels": blocks,
        "unfragmented_labels": blocks,
    }
    (paths.annotations_dir / f"{video}.json").write_text(json.dumps(document))


def _project(directory: Path) -> tuple[ProjectPaths, Labels]:
    """Return a format 1 project, and the labels it holds."""
    paths = ProjectPaths(directory)
    paths.jabs_dir.mkdir(parents=True)
    paths.project_file.write_text(json.dumps({"behavior": {"groom": {}}, "kept": 1}))
    labels: Labels = {}
    for i, video in enumerate(VIDEOS):
        _save_v1(paths, video, 10 * i, 10 * i + 5)
        labels[video] = [(10 * i, 10 * i + 5, "ann")]
    return paths, labels


def _reopen(paths: ProjectPaths) -> int:
    """Recover the project as the next session to open it does, and return its label format.

    The dead process's locks are gone, as they are once another session breaks them.
    """
    for name in (migration.MIGRATION_LOCK, f"{migration.MIGRATION_LOCK}.reclaim"):
        (paths.jabs_dir / name).unlink(missing_ok=True)
    recover_migration(paths, lock_timeout=0)
    status = label_format_status(paths, load_project_settings(paths.project_file))
    assert status.interrupted_migration is None
    assert not paths.labels_staging_dir.exists()
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert json.loads(paths.project_file.read_text())["kept"] == 1
    return status.recorded_format


def _labels(paths: ProjectPaths, label_format: int) -> Labels:
    """Return every label the project holds in its format."""
    directory = paths.annotations_dir if label_format == 1 else paths.labels_dir
    store = LocalAnnotationStore(directory, label_format=label_format)
    found: Labels = {}
    for name in store.document_filenames():
        document = store.load_labels(name)
        assert document is not None
        found[Path(name).stem] = [(r.start, r.end, r.editor.user) for r in document.runs()]
    return found


def _edit(paths: ProjectPaths, label_format: int, labels: Labels) -> None:
    """Label more of one video, in the format the project is in now."""
    if label_format == 1:
        _save_v1(paths, "a", 60, 65)
        labels["a"] = [(60, 65, "ann")]
        return
    store = LocalAnnotationStore(paths.labels_dir, label_format=2)
    document = store.load_labels("a.mp4")
    assert document is not None
    document.set_label("groom", 0, 60, 65, LabelValue.BEHAVIOR, Editor("bob"))
    store.save_labels(document)
    labels["a"] = [*labels["a"], (60, 65, "bob")]


def _operations(tmp_path: Path) -> int:
    """Return how many file operations a whole migration takes."""
    paths, _labels_there = _project(tmp_path / "count")
    with _killed_at(10_000) as asked:
        migrate_project(paths)
    return len(asked)


@pytest.mark.parametrize("older_version_saves", [False, True])
def test_a_migration_killed_at_any_point_loses_nothing(
    tmp_path: Path, older_version_saves: bool
) -> None:
    """The project is then in one format or the other, whole, and stays as it is edited."""
    formats = []
    for operation in range(_operations(tmp_path)):
        paths, labels = _project(tmp_path / str(operation))
        with _killed_at(operation) as asked, pytest.raises(_Killed):
            migrate_project(paths, lock_timeout=0)
        where = asked[operation]
        if older_version_saves and not paths.annotations_dir.is_file():
            # in a jabs/annotations it makes again it sees no labels, so they are kept
            if paths.annotations_dir.is_dir():
                labels["b"] = [(70, 75, "ann")]
            _save_v1(paths, "b", 70, 75)

        label_format = _reopen(paths)
        formats.append(label_format)

        assert _labels(paths, label_format) == labels, where
        _edit(paths, label_format, labels)
        assert _reopen(paths) == label_format, where
        assert _labels(paths, label_format) == labels, where
        migrate_project(paths, lock_timeout=0)
        assert _labels(paths, 2) == labels, where
        assert paths.annotations_dir.is_file(), where
    # it stays in format 1 up to the point of no return, and is in format 2 after it
    assert formats == sorted(formats)
    assert set(formats) == {1, 2}


def test_a_recovery_killed_at_any_point_can_be_done_again(tmp_path: Path) -> None:
    """Wherever the migration stopped, and wherever its recovery did."""
    seen = set()
    for operation in range(0, _operations(tmp_path), 3):
        for again in range(100):
            paths, labels = _project(tmp_path / f"{operation}-{again}")
            with _killed_at(operation), pytest.raises(_Killed):
                migrate_project(paths, lock_timeout=0)
            if not paths.annotations_dir.is_file():
                if paths.annotations_dir.is_dir():
                    labels["b"] = [(70, 75, "ann")]
                _save_v1(paths, "b", 70, 75)
            status = label_format_status(paths, load_project_settings(paths.project_file))
            seen.add(status.interrupted_migration)
            for name in (migration.MIGRATION_LOCK, f"{migration.MIGRATION_LOCK}.reclaim"):
                (paths.jabs_dir / name).unlink(missing_ok=True)
            try:
                with _killed_at(again):
                    recover_migration(paths, lock_timeout=0)
                finished = True
            except _Killed:
                finished = False
            label_format = _reopen(paths)
            assert _labels(paths, label_format) == labels, (operation, again)
            if finished:
                break
        assert finished
    assert seen == {None, *InterruptedMigration}


def test_archiving_files_that_came_back_can_stop_at_any_point(tmp_path: Path) -> None:
    """Format 1 files are back in a migrated project. Older JABS must not open it afterwards."""
    for operation in range(100):
        paths, _labels_there = _project(tmp_path / str(operation))
        migrate_project(paths)
        labels = _labels(paths, 2)
        paths.annotations_dir.unlink()
        _save_v1(paths, "b", 70, 75)
        try:
            with _killed_at(operation):
                recover_migration(paths, lock_timeout=0)
            finished = True
        except _Killed:
            finished = False

        assert _reopen(paths) == 2
        assert paths.annotations_dir.is_file(), operation
        assert _labels(paths, 2) == labels
        if finished:
            break
    assert finished and operation > 3


def test_the_settings_say_format_2_only_when_the_labels_are_there(tmp_path: Path) -> None:
    """A session that reads project.json at any moment finds the labels where it says."""
    for operation in range(_operations(tmp_path)):
        paths, labels = _project(tmp_path / str(operation))
        with _killed_at(operation), pytest.raises(_Killed):
            migrate_project(paths, lock_timeout=0)
        if json.loads(paths.project_file.read_text()).get(LABEL_FORMAT_KEY) == 2:
            assert _labels(paths, 2) == labels
        elif not paths.labels_dir.exists():
            assert _labels(paths, 1) == labels
