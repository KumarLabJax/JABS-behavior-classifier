"""Tests for migrating a project's labels from label format 1 to label format 2 (ADR 0004)."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.io import _atomic
from jabs.io.annotations import LabelFileLock, LocalAnnotationStore, locking
from jabs.io.annotations.locking import _machine
from jabs.io.labels import Editor, LabelValue, encode_jsonl, read_labels
from jabs.io.project import (
    GITATTRIBUTES,
    InterruptedMigration,
    MigrationError,
    MigrationLockLost,
    MigrationResult,
    ProjectBeingMigratedError,
    ProjectPaths,
    label_format_status,
    load_project_settings,
    migrate_project,
    migration,
    migration_in_progress,
    recover_migration,
    write_format_2_markers,
)

PROJECT_JSON: dict[str, Any] = {
    "behavior": {"grooming": {}},
    "custom": {"kept": True},
    "version": "0.54.0",
}

ARCHIVE_NAME = re.compile(r"annotations-v1-\d{8}T\d{6}Z-[0-9a-f]{8}")

ANNOTATION = {"start": 5, "end": 8, "tag": "odd_posture", "color": "#FF0000", "identity": 0}


class _Crash(Exception):
    """Stands in for the process stopping part way through a migration."""


def _v1(
    video: str,
    labeler: Any = "alice",
    blocks: list[tuple[int, int, bool]] | None = None,
    *,
    num_frames: int = 100,
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a format 1 label document labeling identity 0's grooming with some blocks."""
    spans = [(10, 20, True)] if blocks is None else blocks
    grooming = [{"start": s, "end": e, "present": p} for s, e, p in spans]
    document: dict[str, Any] = {
        "version": 1,
        "file": video,
        "num_frames": num_frames,
        "labels": {"0": {"grooming": grooming}},
        "unfragmented_labels": {"0": {"grooming": grooming}},
        "metadata": {"project": {}, "video": {}},
    }
    if labeler is not None:
        document["labeler"] = labeler
    if annotations is not None:
        document["annotations"] = annotations
    return document


def _write_v1(paths: ProjectPaths, document: dict[str, Any]) -> Path:
    """Write a format 1 document into ``jabs/annotations/`` and return its path."""
    path = paths.annotations_dir / f"{Path(document['file']).stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def _tree(directory: Path) -> dict[str, bytes]:
    """Return every file under a directory, by relative path, with its bytes."""
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _project_json(paths: ProjectPaths) -> dict[str, Any]:
    """Return the content of ``project.json``."""
    return json.loads(paths.project_file.read_text(encoding="utf-8"))


def _runs(path: Path) -> list[tuple[str, int, int, int, LabelValue, Editor]]:
    """Return the runs of a format 2 label file as plain tuples."""
    return [
        (r.behavior, r.identity, r.start, r.end, r.value, r.editor)
        for r in read_labels(path).runs()
    ]


def _archives(paths: ProjectPaths) -> list[Path]:
    """Return the archived format 1 label directories."""
    if not paths.archive_dir.is_dir():
        return []
    return sorted(p for p in paths.archive_dir.iterdir() if p.name.startswith("annotations-v1-"))


def _migrate_until(
    paths: ProjectPaths, stop: Callable[[], bool], assume_editor: Editor | None = None
) -> None:
    """Run a migration that stops, as if its process died, at the first check where stop() holds."""
    original = migration._MigrationSession.check

    def check(session: migration._MigrationSession) -> None:
        if stop():
            raise _Crash("the process stopped")
        original(session)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(migration._MigrationSession, "check", check)
        with pytest.raises(_Crash):
            migrate_project(paths, assume_editor=assume_editor)


def _stopped_after_staging(paths: ProjectPaths) -> Callable[[], bool]:
    """Return a stop condition that holds once every file is staged, before the rename."""
    return lambda: (paths.jabs_dir / migration.HASH_RECORD).exists()


def _stopped_with_labels_in_place(paths: ProjectPaths) -> Callable[[], bool]:
    """Return a stop condition that holds once the labels are moved in, before archiving."""
    return lambda: paths.labels_dir.is_dir() and paths.annotations_dir.is_dir()


def _stopped_after_archiving(paths: ProjectPaths) -> Callable[[], bool]:
    """Return a stop condition that holds once ``jabs/annotations`` is the marker file."""
    return lambda: paths.annotations_dir.is_file()


def _dead_pid() -> int:
    """Return the pid of a process that has exited."""
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def _lock_content(token: str, *, dead: bool = False) -> bytes:
    """Return another session's lock file: on another host, or here by a process that is gone."""
    content = {"token": token, "host": "another-host", "pid": 1, "machine": "elsewhere"}
    if dead:
        content = {**content, "pid": _dead_pid(), "machine": _machine()}
    return json.dumps(content).encode("utf-8")


@pytest.fixture
def paths(tmp_path: Path) -> ProjectPaths:
    """A format 1 project with two label files: a.json by alice and b.json by bob."""
    project = ProjectPaths(tmp_path / "project")
    project.jabs_dir.mkdir(parents=True)
    project.project_file.write_text(json.dumps(PROJECT_JSON), encoding="utf-8")
    _write_v1(project, _v1("a.avi", annotations=[ANNOTATION]))
    _write_v1(project, _v1("b.avi", "bob", [(0, 4, False), (30, 39, True)]))
    return project


# ---- a migration that runs to the end -------------------------------------------------


def test_migrate_skips_hidden_files(paths: ProjectPaths) -> None:
    """macOS leaves a ._a.json beside a.json on a drive that can't hold its attributes."""
    (paths.annotations_dir / "._a.json").write_bytes(b"\x00\x05\x16\x07\xff")

    migrate_project(paths)

    assert sorted(p.name for p in paths.labels_dir.glob("*.jsonl")) == ["a.jsonl", "b.jsonl"]


def test_migrate_converts_every_file_and_marks_it_legacy(paths: ProjectPaths) -> None:
    """Every format 1 file becomes a canonical jabs/labels/<stem>.jsonl with legacy runs."""
    result = migrate_project(paths)

    assert result.migrated
    assert sorted(r.video for r in result.reports) == ["a.avi", "b.avi"]
    assert result.reconverted == []
    a_path = paths.labels_dir / "a.jsonl"
    b_path = paths.labels_dir / "b.jsonl"
    assert _runs(a_path) == [
        ("grooming", 0, 10, 20, LabelValue.BEHAVIOR, Editor("alice", legacy=True))
    ]
    assert _runs(b_path) == [
        ("grooming", 0, 0, 4, LabelValue.NOT_BEHAVIOR, Editor("bob", legacy=True)),
        ("grooming", 0, 30, 39, LabelValue.BEHAVIOR, Editor("bob", legacy=True)),
    ]
    a = read_labels(a_path)
    assert a.migrated_from == {"version": 1, "labeler": "alice"}
    assert a.pose is None
    [annotation] = a.annotations()
    assert (annotation.start, annotation.end, annotation.tag) == (5, 8, "odd_posture")
    assert annotation.editor == Editor("alice", legacy=True)
    for path in (a_path, b_path):
        text = path.read_text(encoding="utf-8")
        assert encode_jsonl(read_labels(path)) == text


def test_migrate_archives_format_1_labels_and_writes_marker_file(paths: ProjectPaths) -> None:
    """jabs/annotations moves into the archive unchanged, and a marker file takes its place."""
    before = _tree(paths.annotations_dir)

    result = migrate_project(paths)

    [archive] = _archives(paths)
    assert ARCHIVE_NAME.fullmatch(archive.name)
    assert result.archives == [archive]
    assert _tree(archive) == before
    assert paths.annotations_dir.is_file()
    assert "jabs/labels/" in paths.annotations_dir.read_text(encoding="utf-8")
    assert (paths.labels_dir / ".gitattributes").read_text(encoding="utf-8") == GITATTRIBUTES
    assert GITATTRIBUTES == "*.jsonl text eol=lf merge=jabs-labels\n"


def test_migrate_records_format_2_and_keeps_other_settings(paths: ProjectPaths) -> None:
    """project.json gets "label_format": 2 and keeps every other key as it was."""
    migrate_project(paths)

    assert _project_json(paths) == {**PROJECT_JSON, LABEL_FORMAT_KEY: 2}
    status = label_format_status(paths, load_project_settings(paths.project_file))
    assert status.recorded_format == 2
    assert status.interrupted_migration is None


def test_migrate_leaves_no_staging_hash_record_or_lock(paths: ProjectPaths) -> None:
    """A finished migration deletes its staging directory, hash record and lock."""
    migrate_project(paths)

    assert not paths.labels_staging_dir.exists()
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert not (paths.jabs_dir / migration.MIGRATION_LOCK).exists()
    assert not migration_in_progress(paths)


def test_older_versions_cannot_create_the_annotations_directory(paths: ProjectPaths) -> None:
    """Older JABS fails to open a migrated project, since jabs/annotations is a file."""
    migrate_project(paths)

    with pytest.raises(FileExistsError):
        paths.create_directories(validate=False)


def test_migrate_attributes_files_without_a_valid_labeler(paths: ProjectPaths) -> None:
    """--assume-editor takes the place of a missing or invalid labeler, and is reported."""
    _write_v1(paths, _v1("c.avi", labeler=None))
    _write_v1(paths, _v1("d.avi", labeler=" not valid "))

    result = migrate_project(paths, assume_editor=Editor("carol"))

    editors = {
        stem: {run[5] for run in _runs(paths.labels_dir / f"{stem}.jsonl")}
        for stem in ("a", "c", "d")
    }
    assert editors == {
        "a": {Editor("alice", legacy=True)},
        "c": {Editor("carol", legacy=True)},
        "d": {Editor("carol", legacy=True)},
    }
    reports = {r.video: r for r in result.reports}
    assert not reports["c.avi"].invalid_labeler
    assert reports["d.avi"].invalid_labeler
    assert any("' not valid '" in line and "'carol'" in line for line in result.messages())
    # migrated_from keeps the labeler as it was
    assert read_labels(paths.labels_dir / "d.jsonl").migrated_from == {
        "version": 1,
        "labeler": " not valid ",
    }


def test_migrate_without_assume_editor_attributes_to_unknown(paths: ProjectPaths) -> None:
    """A file that names no valid labeler is attributed to the reserved editor unknown."""
    _write_v1(paths, _v1("c.avi", labeler=None))

    migrate_project(paths)

    assert {run[5] for run in _runs(paths.labels_dir / "c.jsonl")} == {
        Editor("unknown", legacy=True)
    }


def test_migrate_reports_progress(paths: ProjectPaths) -> None:
    """The progress callback hears about every file converted."""
    calls: list[tuple[int, int]] = []

    migrate_project(paths, progress=lambda done, total: calls.append((done, total)))

    assert calls == [(1, 2), (2, 2)]


def test_migrate_project_without_labels(tmp_path: Path) -> None:
    """A project with no jabs/annotations at all still ends in format 2 with its marker."""
    paths = ProjectPaths(tmp_path / "project")
    paths.jabs_dir.mkdir(parents=True)
    paths.project_file.write_text("{}", encoding="utf-8")

    result = migrate_project(paths)

    assert result.migrated
    assert result.reports == []
    assert result.archives == []
    assert paths.annotations_dir.is_file()
    assert (paths.labels_dir / ".gitattributes").exists()
    assert _project_json(paths) == {LABEL_FORMAT_KEY: 2}


def test_migrate_format_2_project_only_writes_its_markers(tmp_path: Path) -> None:
    """Migrating a project already in format 2 changes no labels and archives nothing."""
    paths = ProjectPaths(tmp_path / "project")
    paths.labels_dir.mkdir(parents=True)
    paths.project_file.write_text(json.dumps({LABEL_FORMAT_KEY: 2}), encoding="utf-8")

    result = migrate_project(paths)

    assert result.migrated
    assert result.reports == []
    assert result.archives == []
    assert paths.annotations_dir.is_file()
    assert (paths.labels_dir / ".gitattributes").read_text(encoding="utf-8") == GITATTRIBUTES


@pytest.mark.parametrize(
    "recorded",
    [3, "two", True, 1.0, 2.0],
    ids=["newer", "not-a-number", "true", "one-point-oh", "two-point-oh"],
)
def test_migrate_refuses_a_label_format_it_does_not_know(
    paths: ProjectPaths, recorded: object
) -> None:
    """A project.json naming another label format is never migrated as if it were format 1."""
    paths.project_file.write_text(
        json.dumps({**PROJECT_JSON, LABEL_FORMAT_KEY: recorded}), encoding="utf-8"
    )
    before = _tree(paths.project_dir)

    with pytest.raises(MigrationError, match=re.escape(repr(recorded))):
        migrate_project(paths)

    assert _tree(paths.project_dir) == before


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (json.dumps({"file": "c.avi"}).encode(), "num_frames"),
        (json.dumps([1, 2]).encode(), "JSON object"),
    ],
    ids=["invalid-json", "not-utf8", "no-num-frames", "not-an-object"],
)
def test_a_file_that_cannot_be_converted_stops_the_migration_and_changes_nothing(
    paths: ProjectPaths, content: bytes, message: str
) -> None:
    """One unconvertible file stops the migration in step 1, before anything moves."""
    (paths.annotations_dir / "c.json").write_bytes(content)
    before = _tree(paths.project_dir)

    with pytest.raises(MigrationError, match=message) as raised:
        migrate_project(paths)

    assert "c.json" in str(raised.value)
    assert _tree(paths.project_dir) == before
    assert paths.annotations_dir.is_dir()
    assert not paths.labels_dir.exists()
    assert not paths.labels_staging_dir.exists()
    assert not (paths.jabs_dir / migration.MIGRATION_LOCK).exists()


@pytest.mark.parametrize(
    ("settings", "explicit", "expected"),
    [
        ({"classifier_mode": "multiclass"}, None, True),
        ({"classifier_mode": "binary"}, None, False),
        ({"classifier_mode": "multiclass"}, False, False),
    ],
    ids=["multiclass", "binary", "explicit"],
)
def test_migrate_converts_in_the_projects_classifier_mode(
    paths: ProjectPaths,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, str],
    explicit: bool | None,
    expected: bool,
) -> None:
    """A multi-class project's labels are converted as exclusive documents unless told otherwise."""
    paths.project_file.write_text(
        json.dumps({**PROJECT_JSON, "settings": settings}), encoding="utf-8"
    )
    seen: list[bool] = []
    original = migration.from_v1

    def spy(content: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["exclusive"])
        return original(content, **kwargs)

    monkeypatch.setattr(migration, "from_v1", spy)

    migrate_project(paths, exclusive=explicit)

    assert seen == [expected, expected]


def test_migration_result_messages() -> None:
    """messages() lists every conversion change and every file converted again."""
    from jabs.io.labels import MigrationReport

    report = MigrationReport(video="a.avi", overlaps=["block 1-2 overlaps"])
    result = MigrationResult(reports=[report], reconverted=["b.json"])

    assert result.messages() == [
        "a.avi: block 1-2 overlaps",
        "b.json: saved during the migration; converted again",
    ]


# ---- files saved while a migration runs -----------------------------------------------


def test_a_file_saved_after_it_was_staged_is_converted_again(paths: ProjectPaths) -> None:
    """Step 4 converts again a format 1 file another session saved after step 1 read it."""

    def another_session_saves(done: int, total: int) -> None:
        if done == total:
            _write_v1(paths, _v1("a.avi", "dave", [(50, 60, True)]))

    result = migrate_project(paths, progress=another_session_saves)

    assert result.reconverted == ["a.json"]
    assert "a.json: saved during the migration; converted again" in result.messages()
    assert _runs(paths.labels_dir / "a.jsonl") == [
        ("grooming", 0, 50, 60, LabelValue.BEHAVIOR, Editor("dave", legacy=True))
    ]
    assert _runs(paths.labels_dir / "b.jsonl")[0][5] == Editor("bob", legacy=True)
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_a_file_saved_during_the_migration_that_cannot_be_converted_is_reported(
    paths: ProjectPaths,
) -> None:
    """Past the point of no return it must not stop the migration, or every later recovery."""

    def another_session_saves(done: int, total: int) -> None:
        if done == total:
            # no num_frames
            (paths.annotations_dir / "a.json").write_text('{"file": "a.avi"}', encoding="utf-8")
            (paths.annotations_dir / "c.json").write_text('{"file": "c.avi"}', encoding="utf-8")
            # too deep for the JSON parser: RecursionError, not MigrationError
            (paths.annotations_dir / "d.json").write_text("[" * 100_000, encoding="utf-8")

    result = migrate_project(paths, progress=another_session_saves)

    assert result.migrated
    assert result.not_converted == ["a.json", "c.json", "d.json"]
    assert "c.json: archived, not converted; nothing in jabs/labels/ was replaced" in (
        result.messages()
    )
    assert _runs(paths.labels_dir / "a.jsonl")[0][2:4] == (10, 20)
    assert not (paths.labels_dir / "c.jsonl").exists()
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2
    assert recover_migration(paths) is None


def test_an_older_version_recreating_jabs_annotations_is_archived_too(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory an older JABS creates between archiving and the marker is archived as well.

    That older JABS could not see the labels, so its file for a video with labels is reported
    and not converted, and its file for a new video is converted.
    """
    original = migration.create_exclusive
    recreated: list[Path] = []

    def older_jabs_saves_first(path: Path, content: bytes) -> bool:
        if path == paths.annotations_dir and not recreated:
            recreated.append(path)
            _write_v1(paths, _v1("a.avi", "dave", [(50, 60, True)]))
            _write_v1(paths, _v1("c.avi", "erin", [(1, 2, True)]))
        return original(path, content)

    monkeypatch.setattr(migration, "create_exclusive", older_jabs_saves_first)

    result = migrate_project(paths)

    assert len(result.archives) == 2
    assert _archives(paths) == sorted(result.archives)
    assert paths.annotations_dir.is_file()
    assert result.reconverted == ["c.json"]
    assert result.not_converted == ["a.json"]
    assert _runs(paths.labels_dir / "a.jsonl") == [
        ("grooming", 0, 10, 20, LabelValue.BEHAVIOR, Editor("alice", legacy=True))
    ]
    assert _runs(paths.labels_dir / "c.jsonl") == [
        ("grooming", 0, 1, 2, LabelValue.BEHAVIOR, Editor("erin", legacy=True))
    ]
    assert _runs(paths.labels_dir / "b.jsonl")[0][5] == Editor("bob", legacy=True)


# ---- recovering an interrupted migration ----------------------------------------------


def test_recover_returns_none_when_no_migration_was_interrupted(paths: ProjectPaths) -> None:
    """Recovery does nothing to a format 1 project, or to one that finished migrating."""
    before = _tree(paths.project_dir)
    assert recover_migration(paths) is None
    assert _tree(paths.project_dir) == before

    migrate_project(paths)
    after = _tree(paths.project_dir)
    assert recover_migration(paths) is None
    assert _tree(paths.project_dir) == after


def test_recover_discards_staging_and_the_project_stays_format_1(paths: ProjectPaths) -> None:
    """With only jabs/labels.staging/ left, recovery deletes it and the hash record."""
    annotations = _tree(paths.annotations_dir)
    _migrate_until(paths, _stopped_after_staging(paths))
    assert paths.labels_staging_dir.is_dir()
    assert (paths.jabs_dir / migration.HASH_RECORD).exists()
    status = label_format_status(paths, load_project_settings(paths.project_file))
    assert status.interrupted_migration is InterruptedMigration.STAGED
    assert status.readable

    result = recover_migration(paths)

    assert result is not None
    assert result.discarded_staging
    assert not result.migrated
    assert not paths.labels_staging_dir.exists()
    assert not paths.labels_dir.exists()
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert _tree(paths.annotations_dir) == annotations
    assert _project_json(paths) == PROJECT_JSON


def test_recover_discards_a_hash_record_left_without_staging(paths: ProjectPaths) -> None:
    """A record alone in a format 1 project is deleted; there is no migration to finish."""
    before = _tree(paths.project_dir)
    _migrate_until(paths, _stopped_after_staging(paths))
    shutil.rmtree(paths.labels_staging_dir)
    assert (paths.jabs_dir / migration.HASH_RECORD).exists()

    assert recover_migration(paths) is None

    assert _tree(paths.project_dir) == before
    assert migrate_project(paths).migrated


def test_discarding_staging_can_stop_part_way(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recovery that stops while it deletes the staged files is run again by the next open."""
    before = _tree(paths.project_dir)
    _migrate_until(paths, _stopped_after_staging(paths))
    with monkeypatch.context() as patch:
        patch.setattr(migration.shutil, "rmtree", mock.Mock(side_effect=_Crash))
        with pytest.raises(_Crash):
            recover_migration(paths)

    result = recover_migration(paths)

    assert result is not None
    assert result.discarded_staging
    assert _tree(paths.project_dir) == before


def test_migrate_starts_over_after_an_interrupted_staging(paths: ProjectPaths) -> None:
    """Migrating again after a stop in step 1 discards the old staging and finishes."""
    _migrate_until(paths, _stopped_after_staging(paths))
    (paths.labels_staging_dir / "stale.jsonl").write_text("left over", encoding="utf-8")

    result = migrate_project(paths)

    assert result.migrated
    assert sorted(p.name for p in paths.labels_dir.glob("*.jsonl")) == ["a.jsonl", "b.jsonl"]
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_recover_finishes_a_migration_stopped_with_labels_in_place(paths: ProjectPaths) -> None:
    """With jabs/labels/ in place but jabs/annotations/ not archived, recovery finishes."""
    annotations = _tree(paths.annotations_dir)
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    status = label_format_status(paths, load_project_settings(paths.project_file))
    assert status.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE
    assert not status.readable

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert result.reconverted == []
    [archive] = _archives(paths)
    assert _tree(archive) == annotations
    assert paths.annotations_dir.is_file()
    assert _project_json(paths) == {**PROJECT_JSON, LABEL_FORMAT_KEY: 2}
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert _runs(paths.labels_dir / "a.jsonl")[0][5] == Editor("alice", legacy=True)


def test_recover_finishes_a_migration_stopped_after_archiving(paths: ProjectPaths) -> None:
    """With the labels archived but label_format not written, recovery writes it."""
    _migrate_until(paths, _stopped_after_archiving(paths))
    assert LABEL_FORMAT_KEY not in _project_json(paths)
    assert (paths.jabs_dir / migration.HASH_RECORD).exists()
    labels = _tree(paths.labels_dir)

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert result.archives == []
    assert len(_archives(paths)) == 1
    assert _project_json(paths) == {**PROJECT_JSON, LABEL_FORMAT_KEY: 2}
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert _tree(paths.labels_dir) == labels


@pytest.mark.parametrize("again", [recover_migration, migrate_project])
def test_a_hash_record_left_behind_is_deleted(
    paths: ProjectPaths, again: Callable[[ProjectPaths], MigrationResult]
) -> None:
    """A hash record left after label_format was written is deleted, changing no labels.

    Kept, it would have old files converted over newer labels if label_format is ever lost.
    """
    migrate_project(paths)
    [archive] = _archives(paths)
    record = {
        "files": {
            name: migration.content_hash((archive / name).read_bytes())
            for name in ("a.json", "b.json")
        },
        "archives": [archive.name],
    }
    (paths.jabs_dir / migration.HASH_RECORD).write_text(json.dumps(record), encoding="utf-8")
    labels = _tree(paths.labels_dir)

    result = again(paths)

    assert result is not None
    assert result.migrated
    assert result.reconverted == []
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()
    assert _tree(paths.labels_dir) == labels
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_recover_keeps_labels_edited_since_format_2_was_recorded(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file converted twice by the migration is not converted again after that."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    # another session saves the video while the migration runs
    _write_v1(paths, _v1("a.avi", blocks=[(50, 55, True)]))
    unlink = Path.unlink

    def stop_at_the_record(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.name == migration.HASH_RECORD:
            raise _Crash("the process stopped")
        unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", stop_at_the_record)
        with pytest.raises(_Crash):
            recover_migration(paths)
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2
    store = LocalAnnotationStore(paths.labels_dir, label_format=2)
    document = store.load_labels("a.avi")
    assert document is not None
    document.set_label("grooming", 0, 80, 90, LabelValue.BEHAVIOR, Editor("bob"))
    store.save_labels(document)

    result = recover_migration(paths)

    assert result is not None
    assert result.reconverted == []
    assert [run[2:4] for run in _runs(paths.labels_dir / "a.jsonl")] == [(50, 55), (80, 90)]
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()


def test_recover_finds_labels_archived_just_before_a_stop(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels saved during the migration are converted even if it stops as they are archived."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    _write_v1(paths, _v1("a.avi", blocks=[(50, 55, True)]))
    replace = os.replace

    def stop_after_archiving(source: Any, target: Any) -> None:
        replace(source, target)
        if Path(source) == paths.annotations_dir:
            raise _Crash("the process stopped")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop_after_archiving)
        with pytest.raises(_Crash):
            recover_migration(paths)

    result = recover_migration(paths)

    assert result is not None
    assert result.reconverted == ["a.json"]
    assert [run[2:4] for run in _runs(paths.labels_dir / "a.jsonl")] == [(50, 55)]


def test_recover_restores_a_missing_label_format(paths: ProjectPaths) -> None:
    """With the hash record already gone, only label_format needs restoring."""
    migrate_project(paths)
    paths.project_file.write_text(json.dumps(PROJECT_JSON), encoding="utf-8")
    labels = _tree(paths.labels_dir)

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert result.reconverted == []
    assert len(_archives(paths)) == 1
    assert _tree(paths.labels_dir) == labels
    assert _project_json(paths) == {**PROJECT_JSON, LABEL_FORMAT_KEY: 2}


@pytest.mark.parametrize("stops", [False, True], ids=["at-once", "after-a-stop"])
@pytest.mark.parametrize("again", [recover_migration, migrate_project])
def test_format_1_files_that_come_back_never_replace_newer_labels(
    paths: ProjectPaths,
    monkeypatch: pytest.MonkeyPatch,
    again: Callable[[ProjectPaths], MigrationResult],
    stops: bool,
) -> None:
    """A copy that was never migrated is merged or copied over a migrated project."""
    old = _tree(paths.annotations_dir)
    migrate_project(paths)
    store = LocalAnnotationStore(paths.labels_dir, label_format=2)
    document = store.load_labels("a.avi")
    assert document is not None
    document.set_label("grooming", 0, 50, 60, LabelValue.BEHAVIOR, Editor("bob"))
    store.save_labels(document)
    labels = _tree(paths.labels_dir)
    paths.annotations_dir.unlink()
    paths.annotations_dir.mkdir()
    for name, data in old.items():
        (paths.annotations_dir / name).write_bytes(data)
    paths.project_file.write_text(json.dumps(PROJECT_JSON), encoding="utf-8")

    if stops:
        with monkeypatch.context() as patch:
            patch.setattr(migration, "_record_format_2", mock.Mock(side_effect=_Crash))
            with pytest.raises(_Crash):
                again(paths)
    result = again(paths)

    assert _tree(paths.labels_dir) == labels
    assert result.migrated
    assert result.reconverted == []
    assert result.not_converted == sorted(old)
    assert len(result.messages()) == len(old)
    assert _tree(_archives(paths)[-1]) == old or _tree(_archives(paths)[0]) == old
    assert paths.annotations_dir.is_file()
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2
    assert not (paths.jabs_dir / migration.HASH_RECORD).exists()


@pytest.mark.parametrize("again", [recover_migration, migrate_project])
def test_format_1_files_back_in_a_format_2_project_are_archived_and_reported(
    paths: ProjectPaths, again: Callable[[ProjectPaths], MigrationResult]
) -> None:
    """A copy that was never migrated, put back without its project.json, as older JABS opens."""
    old = _tree(paths.annotations_dir)
    migrate_project(paths)
    labels = _tree(paths.labels_dir)
    paths.annotations_dir.unlink()
    paths.annotations_dir.mkdir()
    for name, data in old.items():
        (paths.annotations_dir / name).write_bytes(data)

    result = again(paths)

    assert result is not None
    assert result.migrated
    assert result.not_converted == sorted(old)
    assert len(result.archives) == 1
    assert _tree(result.archives[0]) == old
    assert paths.annotations_dir.is_file()
    assert _tree(paths.labels_dir) == labels
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_recover_restores_a_missing_marker(paths: ProjectPaths) -> None:
    """Without it, older JABS makes jabs/annotations again and shows the project as unlabeled."""
    migrate_project(paths)
    labels = _tree(paths.labels_dir)
    paths.annotations_dir.unlink()

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert result.messages() == []
    assert paths.annotations_dir.is_file()
    assert _tree(paths.labels_dir) == labels
    assert recover_migration(paths) is None


def test_a_format_2_project_whose_annotations_is_a_link_still_opens(
    tmp_path: Path,
) -> None:
    """Recovery refuses a link only when it has something to do."""
    paths = _format_2_project(tmp_path / "project")
    (tmp_path / "shared").mkdir()
    try:
        paths.annotations_dir.symlink_to(tmp_path / "shared", target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")

    assert recover_migration(paths) is None


def test_recover_restores_a_missing_label_format_of_a_project_without_labels(
    tmp_path: Path,
) -> None:
    """With no labels in either format, an empty jabs/labels/ is what a finished migration left."""
    paths = ProjectPaths(tmp_path / "project")
    paths.jabs_dir.mkdir(parents=True)
    paths.project_file.write_text(json.dumps(PROJECT_JSON), encoding="utf-8")
    migrate_project(paths)
    paths.project_file.write_text(json.dumps(PROJECT_JSON), encoding="utf-8")

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_recover_converts_a_file_saved_between_the_stop_and_the_recovery(
    paths: ProjectPaths,
) -> None:
    """An older JABS can still save format 1 labels before the archive; recovery converts them."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    _write_v1(paths, _v1("a.avi", "dave", [(50, 60, True)]))

    result = recover_migration(paths)

    assert result is not None
    assert result.reconverted == ["a.json"]
    assert _runs(paths.labels_dir / "a.jsonl") == [
        ("grooming", 0, 50, 60, LabelValue.BEHAVIOR, Editor("dave", legacy=True))
    ]


def test_recover_attributes_labels_as_the_migration_was_told_to(paths: ProjectPaths) -> None:
    """The next session to open the project does not know who was named on the command line."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths), assume_editor=Editor("carol"))
    _write_v1(paths, _v1("a.avi", None, [(50, 60, True)]))

    recover_migration(paths)

    [run] = _runs(paths.labels_dir / "a.jsonl")
    assert run[-1] == Editor("carol", legacy=True)


def test_recover_breaks_the_lock_of_a_session_that_died(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A migration lock whose process is gone does not keep the project from being recovered."""
    # Windows can't tell that the process is gone, and waits for this long
    monkeypatch.setattr(locking, "STALE_AFTER", 0.2)
    _migrate_until(paths, _stopped_after_staging(paths))
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    lock.write_bytes(_lock_content("dead", dead=True))

    result = recover_migration(paths, lock_timeout=5.0)

    assert result is not None
    assert result.discarded_staging
    assert not lock.exists()


# ---- more than one session ------------------------------------------------------------


def test_a_second_session_is_told_the_project_is_being_migrated(paths: ProjectPaths) -> None:
    """While another session holds the migration lock, migrating or recovering waits, then fails."""
    _migrate_until(paths, _stopped_after_staging(paths))
    held = LabelFileLock(paths.jabs_dir / migration.MIGRATION_LOCK, timeout=1.0)
    held.acquire()
    before = _tree(paths.project_dir)
    try:
        assert migration_in_progress(paths)
        with pytest.raises(ProjectBeingMigratedError):
            migrate_project(paths, lock_timeout=0.1)
        with pytest.raises(ProjectBeingMigratedError):
            recover_migration(paths, lock_timeout=0.1)
        assert _tree(paths.project_dir) == before
    finally:
        held.release()


def test_two_sessions_migrating_at_once_the_second_finds_it_done(paths: ProjectPaths) -> None:
    """A session that waited for the lock finds the project migrated, and changes nothing."""
    started = threading.Event()
    proceed = threading.Event()
    results: dict[str, MigrationResult] = {}
    errors: list[BaseException] = []

    def first_progress(done: int, total: int) -> None:
        started.set()
        assert proceed.wait(10)

    def run(name: str, **kwargs: Any) -> None:
        try:
            results[name] = migrate_project(paths, **kwargs)
        except BaseException as e:  # reported by the main thread
            errors.append(e)

    first = threading.Thread(target=run, args=("first",), kwargs={"progress": first_progress})
    first.start()
    assert started.wait(10)
    assert migration_in_progress(paths)
    second = threading.Thread(target=run, args=("second",), kwargs={"lock_timeout": 10.0})
    second.start()
    time.sleep(0.2)
    assert second.is_alive()
    proceed.set()
    first.join(10)
    second.join(10)

    assert errors == []
    assert len(results["first"].reports) == 2
    assert results["second"].migrated
    assert results["second"].reports == []
    assert results["second"].archives == []
    assert len(_archives(paths)) == 1
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


def test_a_session_whose_lock_was_taken_stops_without_touching_it(paths: ProjectPaths) -> None:
    """MigrationLockLost: the session stops, and the other session's lock stays as it is."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    theirs = _lock_content("other-session")

    def taken_over(done: int, total: int) -> None:
        # another session judged this one's lock stale while it slept, and took it
        lock.write_bytes(theirs)

    with pytest.raises(MigrationLockLost):
        migrate_project(paths, progress=taken_over)

    assert lock.read_bytes() == theirs
    assert paths.annotations_dir.is_dir()
    assert not paths.labels_dir.exists()
    assert _project_json(paths) == PROJECT_JSON


def test_a_session_that_lost_its_lock_after_the_rename_leaves_recovery_to_the_holder(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session that loses the lock past the point of no return stops; the holder finishes."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    theirs = _lock_content("other-session", dead=True)
    original = migration._MigrationSession.check

    def check(session: migration._MigrationSession) -> None:
        if paths.labels_dir.is_dir() and lock.read_bytes() != theirs:
            lock.write_bytes(theirs)
        original(session)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(migration._MigrationSession, "check", check)
        with pytest.raises(MigrationLockLost):
            migrate_project(paths)

    assert lock.read_bytes() == theirs
    assert paths.annotations_dir.is_dir()
    assert LABEL_FORMAT_KEY not in _project_json(paths)

    # the other session's process is gone, so the next session to open the project recovers it,
    # on Windows after this long
    monkeypatch.setattr(locking, "STALE_AFTER", 0.2)
    result = recover_migration(paths, lock_timeout=5.0)

    assert result is not None
    assert result.migrated
    assert paths.annotations_dir.is_file()
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


@pytest.mark.parametrize("error", [None, FileNotFoundError], ids=["lock-lost", "another-error"])
def test_a_session_that_lost_its_lock_leaves_the_new_holders_staging_alone(
    paths: ProjectPaths, error: type[Exception] | None
) -> None:
    """After losing its lock in step 1, a session does not delete what the new holder staged.

    Nor when what stops it is not the lost lock, such as a file the new holder moved away.
    """
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    record = paths.jabs_dir / migration.HASH_RECORD

    def taken_over(done: int, total: int) -> None:
        # the new holder discarded this session's staging and started staging its own
        lock.write_bytes(_lock_content("other-session"))
        for path in paths.labels_staging_dir.iterdir():
            path.unlink()
        (paths.labels_staging_dir / "a.jsonl").write_text("theirs", encoding="utf-8")
        record.write_text(json.dumps({"files": {}, "archives": []}), encoding="utf-8")
        if error is not None:
            raise error("moved away")

    with pytest.raises(error or MigrationLockLost):
        migrate_project(paths, progress=taken_over)

    assert (paths.labels_staging_dir / "a.jsonl").read_text(encoding="utf-8") == "theirs"
    assert record.exists()


@pytest.mark.parametrize("lost", ["while-converting", "after-the-last-file"])
def test_a_session_that_loses_its_lock_while_staging_writes_nothing_more(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch, lost: str
) -> None:
    """Its file and its record would not match the ones that the new holder staged."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    record = paths.jabs_dir / migration.HASH_RECORD
    convert = migration._convert

    def take_over() -> None:
        lock.write_bytes(_lock_content("other-session"))
        for name in ("a.jsonl", "b.jsonl"):
            (paths.labels_staging_dir / name).write_text("theirs", encoding="utf-8")
        record.write_text("theirs", encoding="utf-8")

    def convert_slowly(*args: Any) -> Any:
        converted = convert(*args)
        take_over()
        return converted

    def progress(done: int, total: int) -> None:
        if done == total:
            take_over()

    if lost == "while-converting":
        monkeypatch.setattr(migration, "_convert", convert_slowly)
    with pytest.raises(MigrationLockLost):
        migrate_project(paths, progress=progress)

    for path in (*paths.labels_staging_dir.glob("*.jsonl"), record):
        assert path.read_text(encoding="utf-8") == "theirs"


def test_a_session_that_loses_its_lock_while_converting_again_replaces_no_newer_labels(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A laptop slept meanwhile. Another session finished the migration, and someone labeled."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    _write_v1(paths, _v1("a.avi", blocks=[(50, 55, True)]))
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    convert = migration._convert

    def sleep_after_converting(*args: Any) -> Any:
        converted = convert(*args)
        lock.write_bytes(_lock_content("other-session"))
        (paths.labels_dir / "a.jsonl").write_text("newer", encoding="utf-8")
        return converted

    monkeypatch.setattr(migration, "_convert", sleep_after_converting)
    with pytest.raises(MigrationLockLost):
        recover_migration(paths)

    assert (paths.labels_dir / "a.jsonl").read_text(encoding="utf-8") == "newer"
    assert not list(paths.labels_dir.glob(".*.tmp"))


def test_the_lock_is_renewed_just_before_the_point_of_no_return(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Then no other session can take it, and stage its own labels, before the rename."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    seen: dict[str, str] = {}
    replace = migration.replace_file

    def spy(source: Path, target: Path) -> None:
        if source == paths.labels_staging_dir:
            seen["at the rename"] = lock.read_text()
        replace(source, target)

    monkeypatch.setattr(migration, "replace_file", spy)

    migrate_project(paths, progress=lambda done, total: seen.update(staged=lock.read_text()))

    assert seen["staged"] != seen["at the rename"]


def test_a_migration_renews_its_lock(paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    """A long migration puts a new token in its lock, so waiting sessions see it is alive."""
    monkeypatch.setattr(migration, "_RENEW_EVERY", 0.0)
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    tokens: list[str] = []

    migrate_project(paths, progress=lambda done, total: tokens.append(lock.read_text()))

    assert len(tokens) == 2
    assert tokens[0] != tokens[1]
    assert json.loads(tokens[0])["pid"] == os.getpid()


def test_a_stale_migration_lock_is_taken_over(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock nobody renewed for STALE_AFTER seconds is broken, and the migration runs."""
    monkeypatch.setattr("jabs.io.annotations.locking.STALE_AFTER", 0.05)
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    lock.write_bytes(_lock_content("stopped-on-another-host"))

    result = migrate_project(paths, lock_timeout=5.0)

    assert result.migrated
    assert not lock.exists()


def test_migration_in_progress(paths: ProjectPaths) -> None:
    """Only a lock renewed within STALE_AFTER seconds says a migration is running."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    assert not migration_in_progress(paths)

    lock.write_bytes(_lock_content("running"))
    assert migration_in_progress(paths)

    old = time.time() - 2 * migration.STALE_AFTER
    os.utime(lock, (old, old))
    assert not migration_in_progress(paths)


def test_migration_in_progress_while_the_lock_cannot_be_read(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses while the lock is being renewed: it is in use, not an error."""
    lock = paths.jabs_dir / migration.MIGRATION_LOCK
    lock.write_bytes(_lock_content("running"))
    stat = Path.stat

    def refuse(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if path == lock:
            raise PermissionError(errno.EACCES, "in use by another process", str(path))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", refuse)

    assert migration_in_progress(paths)


# ---- the files every format 2 project has ---------------------------------------------


def _format_2_project(directory: Path) -> ProjectPaths:
    """Return a new project whose project.json records label format 2."""
    paths = ProjectPaths(directory)
    paths.jabs_dir.mkdir(parents=True)
    paths.project_file.write_text(json.dumps({LABEL_FORMAT_KEY: 2}), encoding="utf-8")
    return paths


def test_write_format_2_markers_on_a_new_project(tmp_path: Path) -> None:
    """A new format 2 project gets jabs/labels/.gitattributes and the jabs/annotations file."""
    paths = _format_2_project(tmp_path / "project")

    write_format_2_markers(paths)

    assert (paths.labels_dir / ".gitattributes").read_text(encoding="utf-8") == GITATTRIBUTES
    assert paths.annotations_dir.is_file()
    assert paths.annotations_dir.read_text(encoding="utf-8") == migration.marker_text()


def test_write_format_2_markers_keeps_what_is_there(tmp_path: Path) -> None:
    """An existing .gitattributes is kept, and a jabs/annotations directory is not replaced."""
    paths = _format_2_project(tmp_path / "project")
    paths.labels_dir.mkdir()
    (paths.labels_dir / ".gitattributes").write_text("custom\n", encoding="utf-8")
    paths.annotations_dir.mkdir()

    write_format_2_markers(paths)
    write_format_2_markers(paths)

    assert (paths.labels_dir / ".gitattributes").read_text(encoding="utf-8") == "custom\n"
    assert paths.annotations_dir.is_dir()


def test_write_format_2_markers_twice(tmp_path: Path) -> None:
    """Writing the markers again leaves the marker file as it is."""
    paths = _format_2_project(tmp_path / "project")
    write_format_2_markers(paths)
    paths.annotations_dir.write_text("edited", encoding="utf-8")

    write_format_2_markers(paths)

    assert paths.annotations_dir.read_text(encoding="utf-8") == "edited"


def test_write_format_2_markers_refuses_a_format_1_project(paths: ProjectPaths) -> None:
    """Its jabs/labels/ directory would make recovery migrate the project without its labels."""
    before = _tree(paths.project_dir)

    with pytest.raises(MigrationError, match="does not record label format 2"):
        write_format_2_markers(paths)

    assert _tree(paths.project_dir) == before
    assert not paths.labels_dir.exists()


def test_an_empty_labels_directory_in_a_format_1_project_is_not_migrated(
    paths: ProjectPaths,
) -> None:
    """Without a hash record it is not taken for a finished migration whose labels moved in."""
    paths.labels_dir.mkdir()
    (paths.labels_dir / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    before = _tree(paths.project_dir)

    for run in (recover_migration, migrate_project):
        with pytest.raises(MigrationError, match="holds no labels"):
            run(paths)

    assert _tree(paths.project_dir) == before
    assert paths.annotations_dir.is_dir()


def test_text_that_cannot_be_stored_is_replaced_and_reported(paths: ProjectPaths) -> None:
    """JSON escapes can spell half a character. One must not keep a project from migrating."""
    _write_v1(paths, _v1("bad.mp4", annotations=[{**ANNOTATION, "description": "\ud800"}]))

    result = migrate_project(paths)

    [annotation] = read_labels(paths.labels_dir / "bad.jsonl").annotations()
    assert annotation.description == "\N{REPLACEMENT CHARACTER}"
    assert any("not valid Unicode" in line for line in result.messages())


def test_a_file_left_by_a_crash_is_named(paths: ProjectPaths) -> None:
    """Nothing removes it automatically, so waiting for the other session would never end."""
    lock = LabelFileLock(paths.jabs_dir / migration.MIGRATION_LOCK, timeout=1.0)
    lock.acquire()
    lock.reclaim_path.write_text("{}")
    try:
        with pytest.raises(ProjectBeingMigratedError, match="delete .*reclaim"):
            migrate_project(paths, lock_timeout=0.1)
    finally:
        lock.release()


@pytest.mark.parametrize("run", [migrate_project, recover_migration])
def test_a_link_to_the_labels_is_refused(
    paths: ProjectPaths, tmp_path: Path, run: Callable[[ProjectPaths], object]
) -> None:
    """The archive would get the link and not the labels, which someone else may use too."""
    if run is recover_migration:
        _migrate_until(paths, _stopped_with_labels_in_place(paths))
    elsewhere = tmp_path / "shared"
    paths.annotations_dir.rename(elsewhere)
    try:
        paths.annotations_dir.symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")
    before = _tree(elsewhere)

    with pytest.raises(MigrationError, match="is a symbolic link"):
        run(paths)

    assert paths.annotations_dir.is_symlink()
    assert _tree(elsewhere) == before
    assert LABEL_FORMAT_KEY not in _project_json(paths)


@pytest.mark.parametrize("dangling", [False, True], ids=["to-a-folder", "dangling"])
def test_a_link_made_while_the_migration_runs_stops_it(
    paths: ProjectPaths, tmp_path: Path, dangling: bool
) -> None:
    """Step 3 refuses it, as the start of a migration does, and does not wait for it forever."""
    try:
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")
    elsewhere = tmp_path / "shared"

    def replaced_by_a_link(done: int, total: int) -> None:
        if done == total:
            paths.annotations_dir.rename(elsewhere)
            target = tmp_path / "gone" if dangling else elsewhere
            paths.annotations_dir.symlink_to(target, target_is_directory=True)

    raised: list[BaseException] = []

    def migrate() -> None:
        try:
            migrate_project(paths, progress=replaced_by_a_link)
        except BaseException as e:
            raised.append(e)

    thread = threading.Thread(target=migrate, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert isinstance(raised[0], MigrationError)
    assert "is a symbolic link" in str(raised[0])
    assert LABEL_FORMAT_KEY not in _project_json(paths)


def test_a_marker_file_that_cannot_be_created_stops_the_migration(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is in the way, so trying again would never end."""
    monkeypatch.setattr(migration, "create_exclusive", lambda path, content: False)
    raised: list[BaseException] = []

    def migrate() -> None:
        try:
            migrate_project(paths)
        except BaseException as e:
            raised.append(e)

    thread = threading.Thread(target=migrate, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert isinstance(raised[0], MigrationError)
    assert "Unable to create" in str(raised[0])


def test_the_labels_are_on_the_disk_before_each_step_that_cannot_be_undone(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A power loss after the rename, or after format 2 is recorded, must not leave empty files."""
    events: list[tuple[str, Path | None]] = []
    sync, replace, record = migration._sync, migration.replace_file, migration._record_format_2

    def flushed(path: Path) -> None:
        events.append(("sync", path))
        sync(path)

    def renamed(source: Path, target: Path) -> None:
        events.append(("rename", source))
        if source.suffix == ".tmp" and ("sync", source) in events:
            # what it holds was flushed before it got its name
            events.append(("sync", target))
        replace(source, target)

    def recorded(project: ProjectPaths) -> None:
        events.append(("format 2", None))
        record(project)

    def another_session_saves(done: int, total: int) -> None:
        if done == total:
            _write_v1(paths, _v1("a.avi", "dave", [(50, 60, True)]))

    monkeypatch.setattr(migration, "_sync", flushed)
    monkeypatch.setattr(migration, "replace_file", renamed)
    monkeypatch.setattr(migration, "_record_format_2", recorded)

    migrate_project(paths, progress=another_session_saves)

    rename = events.index(("rename", paths.labels_staging_dir))
    format_2 = events.index(("format 2", None))
    before_rename = {path for kind, path in events[:rename] if kind == "sync"}
    before_format_2 = {path for kind, path in events[rename:format_2] if kind == "sync"}
    staging, labels = paths.labels_staging_dir, paths.labels_dir
    assert before_rename >= {
        staging / "a.jsonl",
        staging / "b.jsonl",
        staging,
        paths.jabs_dir / migration.HASH_RECORD,
        paths.jabs_dir,
    }
    assert before_format_2 >= {labels / "a.jsonl", labels, paths.archive_dir, paths.jabs_dir}


def test_what_a_recovery_needs_is_on_the_disk_before_the_next_step(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record names an archive before it is made, and outlives the old project.json."""
    record = paths.jabs_dir / migration.HASH_RECORD
    events: list[tuple[str, Path]] = []
    sync, replace, unlink = migration._sync, os.replace, Path.unlink

    def flushed(path: Path) -> None:
        events.append(("sync", path))
        sync(path)

    def renamed(source: Any, target: Any) -> None:
        source, target = Path(source), Path(target)
        if source == paths.annotations_dir:
            events.append(("archive", source))
        elif target in (record, paths.project_file):
            # flushed before the rename, or by its own name after it
            events.append(("flushed write" if ("sync", source) in events else "write", target))
        replace(source, target)

    def deleted(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == record:
            events.append(("delete", path))
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(migration, "_sync", flushed)
    monkeypatch.setattr(os, "replace", renamed)
    monkeypatch.setattr(Path, "unlink", deleted)

    migrate_project(paths)

    def assert_on_the_disk(path: Path, before: int) -> None:
        written = max(i for i, e in enumerate(events[:before]) if e[1] == path and e[0] != "sync")
        since = events[written + 1 : before]
        assert events[written][0] == "flushed write" or ("sync", path) in since
        assert ("sync", paths.jabs_dir) in since

    assert_on_the_disk(record, events.index(("archive", paths.annotations_dir)))
    assert_on_the_disk(paths.project_file, events.index(("delete", record)))


def test_only_a_directory_that_cannot_be_flushed_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Some network file systems refuse to flush a directory; a file that can't be is an error."""
    file = tmp_path / "a.jsonl"
    file.write_text("x")
    flushed: list[int] = []
    monkeypatch.setattr(os, "fsync", flushed.append)
    migration._sync(file)
    assert len(flushed) == 1
    migration._sync(tmp_path)
    assert len(flushed) == (1 if sys.platform == "win32" else 2)

    monkeypatch.setattr(os, "fsync", mock.Mock(side_effect=OSError(errno.EINVAL, "refused")))
    migration._sync(tmp_path)
    with pytest.raises(OSError, match="refused"):
        migration._sync(file)


def test_an_archive_on_another_drive_is_refused_before_anything_changes(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The format 1 labels could not be renamed into it after the point of no return."""
    paths.archive_dir.mkdir()
    before = _tree(paths.project_dir)
    stat = Path.stat

    def on_another_drive(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        result = stat(path, *args, **kwargs)
        if path != paths.archive_dir:
            return result
        fields = list(result)
        fields[2] += 1  # st_dev
        return os.stat_result(fields)

    monkeypatch.setattr(Path, "stat", on_another_drive)

    with pytest.raises(MigrationError, match="on another drive"):
        migrate_project(paths)

    assert _tree(paths.project_dir) == before
    assert paths.annotations_dir.is_dir()
    assert not paths.labels_dir.exists()
    assert not paths.labels_staging_dir.exists()


def test_a_damaged_record_is_named_and_can_be_deleted(paths: ProjectPaths) -> None:
    """Nothing is guessed: the labels already moved in stay as they are either way."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    labels = _tree(paths.labels_dir)
    record = paths.jabs_dir / migration.HASH_RECORD
    for damaged in (
        "{",
        "[]",
        "",
        '{"files": null, "archives": []}',
        '{"files": {}, "archives": null}',
        '{"files": {}, "archives": [1]}',
        '{"files": {}, "archives": [], "assume_editor": 1}',
    ):
        record.write_text(damaged)
        with pytest.raises(MigrationError, match=r"migration-v1\.json is damaged"):
            recover_migration(paths)
        assert paths.annotations_dir.is_dir()
    record.unlink()

    result = recover_migration(paths)

    assert result is not None
    assert result.not_converted == ["a.json", "b.json"]
    assert _tree(paths.labels_dir) == labels
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2


@pytest.mark.parametrize("own", [None, "*.jsonl text\n"], ids=["missing", "their-own"])
def test_recover_writes_git_attributes_only_if_there_are_none(
    paths: ProjectPaths, own: str | None
) -> None:
    """Without them git merges the files line by line; a team's own are theirs."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    attributes = paths.labels_dir / ".gitattributes"
    attributes.unlink()
    if own is not None:
        attributes.write_text(own)
    recover_migration(paths)
    assert attributes.read_text() == (own or GITATTRIBUTES)


def test_what_converting_a_file_again_changed_is_reported(paths: ProjectPaths) -> None:
    """The first report was about the file as it was before."""
    _migrate_until(paths, _stopped_with_labels_in_place(paths))
    _write_v1(paths, _v1("a.avi", blocks=[(10, 20, True), (15, 25, False)]))
    result = recover_migration(paths)
    assert result is not None
    assert any("overlaps an earlier block" in line for line in result.messages())


# ---- files that other programs have open -----------------------------------------------------


@pytest.mark.parametrize("folder", ["labels.staging", "annotations"])
def test_a_folder_in_use_on_windows_is_moved_a_moment_later(
    paths: ProjectPaths, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    """Windows refuses to rename a folder while a file in it is open, as in a virus scan."""
    monkeypatch.setattr(_atomic, "_IS_WINDOWS", True)
    monkeypatch.setattr(_atomic, "_REPLACE_RETRY_DELAYS", (0.001,) * 4)
    replace, refused = os.replace, []

    def refuse_twice(source: Any, target: Any) -> None:
        if Path(source).name == folder and len(refused) < 2:
            refused.append(source)
            raise PermissionError(errno.EACCES, "in use by another process", str(source))
        replace(source, target)

    monkeypatch.setattr(os, "replace", refuse_twice)

    assert migrate_project(paths).migrated

    assert len(refused) == 2
    assert _project_json(paths)[LABEL_FORMAT_KEY] == 2
    assert len(_runs(paths.labels_dir / "a.jsonl")) == 1


def test_a_label_file_open_for_a_moment_does_not_stop_the_migration(paths: ProjectPaths) -> None:
    """The same with a file that is really open, which matters only on Windows."""
    reader = (paths.annotations_dir / "a.json").open("rb")
    closing = threading.Timer(0.3, reader.close)

    def start_closing(done: int, total: int) -> None:
        if done == total:
            closing.start()

    try:
        assert migrate_project(paths, progress=start_closing).migrated
    finally:
        closing.join()
        reader.close()
    assert [a.name for a in _archives(paths)[0].iterdir() if a.suffix == ".json"]
    assert paths.annotations_dir.is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses")
def test_a_label_file_that_stays_open_stops_the_migration_until_it_is_closed(
    paths: ProjectPaths,
) -> None:
    """The new labels are in place by then, so the next session to open it finishes it."""
    with (paths.annotations_dir / "a.json").open("rb"), pytest.raises(PermissionError):
        migrate_project(paths)
    assert LABEL_FORMAT_KEY not in _project_json(paths)

    result = recover_migration(paths)

    assert result is not None
    assert result.migrated
    assert result.reconverted == result.not_converted == []
    assert len(_runs(paths.labels_dir / "a.jsonl")) == 1
