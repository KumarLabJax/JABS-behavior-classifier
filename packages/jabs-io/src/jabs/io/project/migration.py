"""Migrating a project's labels from label format 1 to label format 2 (ADR 0004).

Migration is explicit, project-wide and one way, because older JABS cannot read format 2.
It runs in five steps, under ``jabs/.migrate.lock`` from before the first until after the
last, so one session at a time can migrate or recover a project:

1. Convert every ``jabs/annotations/<video>.json`` into ``jabs/labels.staging/``, record
   each format 1 file's hash in ``jabs/migration-v1.json``, and validate all of it. Any
   failure stops here and changes nothing.
2. Rename the staging directory to ``jabs/labels/``. This is the point of no return.
3. Move ``jabs/annotations/`` into ``jabs/archive/annotations-v1-<UTC time>-<random>/``
   and write a small text file named ``jabs/annotations`` in its place, so older JABS
   versions fail to open the project instead of showing it as unlabeled. An older version
   that creates the directory again in between has it archived the same way. It could not
   see the labels then, so its files are converted only for videos that have none.
4. Compare the archived files with the recorded hashes, and convert again any that differ
   or are not in the record, because another session saved them meanwhile. One that cannot
   be converted is reported, and the labels staged for it are kept.
5. Record ``"label_format": 2`` in ``project.json``, and delete the hash record.

An interrupted migration is recovered when the project is next opened for writing: if
only the staging directory exists it is discarded and the project stays in format 1; if
``jabs/labels/`` exists the remaining steps are run. The format 2 labels are in place
before the format 1 labels move, so a project never opens without labels.

The hash record is deleted last, so without it the migration was complete and the labels may
have been edited since. Then nothing is converted again, which would replace those edits: any
format 1 files that are back, from a copy of the project that was never migrated, are only
archived and reported.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from jabs.core.constants import LABEL_FORMAT_KEY
from jabs.core.enums import ClassifierMode
from jabs.io._atomic import discard, replace_file, temporary_path
from jabs.io.annotations.errors import LabelStoreBusy
from jabs.io.annotations.local import visible_files
from jabs.io.annotations.locking import STALE_AFTER, LabelFileLock, create_exclusive
from jabs.io.labels import (
    Editor,
    MigrationReport,
    content_hash,
    decode_jsonl,
    encode_jsonl,
    from_v1,
)

from .label_format import InterruptedMigration, label_format_status
from .paths import ProjectPaths
from .settings_file import load_project_settings, read_project_file, save_project_file

logger = logging.getLogger(__name__)

MIGRATION_LOCK: Final = ".migrate.lock"
"""The lock file, in ``jabs/``, held while a session migrates or recovers a project."""

HASH_RECORD: Final = "migration-v1.json"
"""The record, in ``jabs/``, of each format 1 file's hash while a migration runs."""

GITATTRIBUTES: Final = "*.jsonl text eol=lf merge=jabs-labels\n"
"""The ``jabs/labels/.gitattributes`` every format 2 project gets."""

_RENEW_EVERY: Final = 5.0
"""Seconds between renewals of the migration lock."""


class MigrationError(RuntimeError):
    """Raised when a migration cannot run or cannot finish."""


class ProjectBeingMigratedError(MigrationError):
    """Raised when another session holds a project's migration lock."""


class MigrationLockLost(MigrationError):
    """Raised when a session finds that its migration lock was taken from it.

    That happens when the session was suspended for longer than the lock's stale time, for
    example while a laptop slept. Whoever holds the lock now recovers the migration.
    """


@dataclass
class MigrationResult:
    """What a migration or recovery did.

    Attributes:
        migrated: Whether the project is now in label format 2.
        reports: Each converted file's report of what conversion changed or dropped.
        reconverted: Files converted again in step 4, because another session saved
            them while the migration ran.
        not_converted: Format 1 files that were archived and not converted, keeping the
            labels in ``jabs/labels/``: files found in a project whose migration was
            complete, since its labels may be newer; files an older version saved where it
            made ``jabs/annotations`` again, without seeing the labels; and files saved
            during the migration that cannot be converted.
        archives: The directories the format 1 labels were moved into.
        discarded_staging: Whether an interrupted migration's staging directory was
            discarded, leaving the project in format 1.
    """

    migrated: bool = False
    reports: list[MigrationReport] = field(default_factory=list)
    reconverted: list[str] = field(default_factory=list)
    not_converted: list[str] = field(default_factory=list)
    archives: list[Path] = field(default_factory=list)
    discarded_staging: bool = False

    def messages(self) -> list[str]:
        """Return a line for each change a conversion made, and for each file saved since."""
        lines = [m for report in self.reports for m in report.messages()]
        lines.extend(
            f"{name}: saved during the migration; converted again" for name in self.reconverted
        )
        lines.extend(
            f"{name}: archived, not converted; nothing in jabs/labels/ was replaced"
            for name in self.not_converted
        )
        return lines


def marker_text() -> str:
    """Return the text of the ``jabs/annotations`` file in a format 2 project."""
    try:
        version = metadata.version("jabs-io")
    except metadata.PackageNotFoundError:
        version = "with label format 2"
    return (
        "This JABS project keeps its labels in jabs/labels/ (label format 2, ADR 0004).\n"
        f"Open it with JABS {version} or later. This file keeps older versions of JABS from\n"
        "opening the project as if it had no labels.\n"
    )


def write_format_2_markers(paths: ProjectPaths) -> None:
    """Write the files every format 2 project has: the marker file and ``.gitattributes``.

    The marker is written only where nothing named ``jabs/annotations`` exists.

    Args:
        paths: The project's paths.

    Raises:
        MigrationError: If ``project.json`` does not record label format 2. A format 1
            project with a ``jabs/labels/`` directory would look like one whose migration
            was interrupted.
    """
    if not _is_format(load_project_settings(paths.project_file).extra.get(LABEL_FORMAT_KEY), 2):
        raise MigrationError(f"{paths.project_file} does not record label format 2")
    paths.labels_dir.mkdir(parents=True, exist_ok=True)
    attributes = paths.labels_dir / ".gitattributes"
    if not attributes.exists():
        attributes.write_text(GITATTRIBUTES, encoding="utf-8")
    if not paths.annotations_dir.exists() and not paths.annotations_dir.is_symlink():
        create_exclusive(paths.annotations_dir, marker_text().encode("utf-8"))


class _MigrationSession:
    """Holds the project's migration lock, renewing it, and checks it before each step."""

    def __init__(self, paths: ProjectPaths, timeout: float) -> None:
        self._lock = LabelFileLock(paths.jabs_dir / MIGRATION_LOCK, timeout=timeout)
        self._renewed = 0.0

    def __enter__(self) -> _MigrationSession:
        try:
            self._lock.acquire()
        except LabelStoreBusy as e:
            message = (
                "Another session is migrating this project's labels. Try again when it is done."
            )
            if e.reclaim_path is not None:
                message += (
                    f" If no other program is using the project, delete {e.reclaim_path}, which "
                    "a program left behind when it stopped."
                )
            raise ProjectBeingMigratedError(message) from e
        self._renewed = time.monotonic()
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def check(self) -> None:
        """Renew the lock if it is due, and stop if it is no longer this session's.

        Raises:
            MigrationLockLost: If another session took the lock.
        """
        if not self.owned():
            raise MigrationLockLost(
                "Another session took over this project's migration; it will finish it."
            )
        if time.monotonic() - self._renewed >= _RENEW_EVERY:
            self.renew()

    def renew(self) -> None:
        """Renew the lock now. Nobody can take it for :data:`STALE_AFTER` seconds after that.

        Raises:
            MigrationLockLost: If another session took the lock.
        """
        if not self._lock.renew():
            raise MigrationLockLost(
                "Another session took over this project's migration; it will finish it."
            )
        self._renewed = time.monotonic()

    def owned(self) -> bool:
        """Return whether the lock is still this session's."""
        return self._lock.owned()


def migration_in_progress(paths: ProjectPaths) -> bool:
    """Return whether another session seems to hold the project's migration lock.

    A lock that nobody renewed for :data:`STALE_AFTER` seconds does not count; the next
    migration or recovery takes it over, and does so at once if its process is gone.

    This is only a hint, for telling someone why a project is busy. It compares this
    computer's clock with the lock file's modification time, which another computer or the
    file server may have set by a clock that is off. A lock whose owner cannot renew it,
    because a reclaim file was left behind, also looks stale here though it is not. Only
    :func:`migrate_project` and :func:`recover_migration` decide who holds the lock.
    """
    lock = paths.jabs_dir / MIGRATION_LOCK
    try:
        age = time.time() - lock.stat().st_mtime
    except FileNotFoundError:
        return False
    except OSError:
        # Windows refuses while the lock is being renewed
        return True
    return age < STALE_AFTER


def migrate_project(
    paths: ProjectPaths,
    *,
    assume_editor: Editor | None = None,
    exclusive: bool | None = None,
    lock_timeout: float = 60.0,
    progress: Callable[[int, int], None] | None = None,
) -> MigrationResult:
    """Migrate a project's labels from format 1 to format 2.

    Args:
        paths: The project's paths.
        assume_editor: Who to attribute labels to in files that name no valid
            ``labeler``; otherwise ``unknown``. Every converted label is marked legacy.
        exclusive: Whether the project is multi-class; by default read from
            ``project.json``.
        lock_timeout: Seconds to wait for another session's migration lock.
        progress: Called with (files done, files in all) while converting.

    Returns:
        What the migration did. A project already in format 2 is left as it is.

    Raises:
        ProjectBeingMigratedError: If another session holds the migration lock.
        MigrationLockLost: If another session took the lock while this one ran.
        MigrationError: If a format 1 file cannot be converted in step 1, which changes
            nothing, or if the project is in a state the migration cannot finish from.
        OSError: If a file cannot be read or written.
    """
    if exclusive is None:
        exclusive = _is_multiclass(paths)
    _refuse_symlink(paths)
    with _MigrationSession(paths, lock_timeout) as session:
        status = label_format_status(paths, load_project_settings(paths.project_file))
        if status.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE:
            return _finish(paths, session, MigrationResult(), assume_editor, exclusive)
        if _is_format(status.recorded_format, 2):
            return _finish_format_2(paths, session)
        if not _is_format(status.recorded_format, 1):
            raise MigrationError(f"cannot migrate labels in format {status.recorded_format!r}")
        result = MigrationResult()
        if status.interrupted_migration is InterruptedMigration.STAGED:
            _discard_staging(paths)
        _refuse_another_drive(paths)
        _stage(paths, session, result, assume_editor, exclusive, progress)
        session.check()
        # so that no other session can take the lock and stage its own labels before the rename
        session.renew()
        # step 2: the point of no return
        replace_file(paths.labels_staging_dir, paths.labels_dir)
        logger.info("Migration of %s: format 2 labels moved into place", paths.project_dir)
        return _finish(paths, session, result, assume_editor, exclusive)


def recover_migration(
    paths: ProjectPaths,
    *,
    exclusive: bool | None = None,
    lock_timeout: float = 60.0,
) -> MigrationResult | None:
    """Finish or discard a migration that was interrupted, as opening a project does.

    Args:
        paths: The project's paths.
        exclusive: Whether the project is multi-class; by default read from
            ``project.json``.
        lock_timeout: Seconds to wait for another session's migration lock.

    Returns:
        What the recovery did, or None if no migration was interrupted.

    Raises:
        ProjectBeingMigratedError: If another session holds the migration lock.
        MigrationLockLost: If another session took the lock while this one ran.
        MigrationError: If the hash record is damaged, or if ``jabs/labels/`` holds no
            labels while ``jabs/annotations/`` holds format 1 labels and no migration is
            recorded.
        OSError: If a file cannot be read or written.
    """
    status = label_format_status(paths, load_project_settings(paths.project_file))
    # a recovery that stopped after archiving files that were back leaves no marker
    unmarked = not paths.annotations_dir.is_file() and not paths.annotations_dir.is_symlink()
    if (
        status.interrupted_migration is None
        and not (paths.jabs_dir / HASH_RECORD).exists()
        and not (unmarked and _is_format(status.recorded_format, 2))
    ):
        return None
    if exclusive is None:
        exclusive = _is_multiclass(paths)
    _refuse_symlink(paths)
    with _MigrationSession(paths, lock_timeout) as session:
        status = label_format_status(paths, load_project_settings(paths.project_file))
        if status.interrupted_migration is InterruptedMigration.STAGED:
            _discard_staging(paths)
            logger.warning(
                "Discarded the staged labels of a migration of %s that was interrupted; the "
                "project is still in label format 1",
                paths.project_dir,
            )
            return MigrationResult(discarded_staging=True)
        if _is_format(status.recorded_format, 2):
            # every label was converted before format 2 was recorded, and may have been edited
            # since: only the last files are left to write and delete
            return _finish_format_2(paths, session)
        if status.interrupted_migration is InterruptedMigration.LABELS_IN_PLACE:
            logger.warning("Finishing an interrupted migration of %s", paths.project_dir)
            return _finish(paths, session, MigrationResult(), None, exclusive)
        if _is_format(status.recorded_format, 1):
            # nothing is staged or in place, so there is nothing to finish: only the record
            # of a migration that was being discarded is left
            (paths.jabs_dir / HASH_RECORD).unlink(missing_ok=True)
        return None


def _is_format(recorded: Any, number: int) -> bool:
    """Return whether ``project.json`` records this label format: not ``true`` or ``1.0``."""
    return type(recorded) is int and recorded == number


def _refuse_symlink(paths: ProjectPaths) -> None:
    """Refuse a project whose ``jabs/annotations`` is a symbolic link.

    Migration moves that directory into the archive and writes a file in its place, which
    it cannot do safely through a link to somewhere else.

    Raises:
        MigrationError: If ``jabs/annotations`` is a symbolic link.
    """
    if paths.annotations_dir.is_symlink():
        raise MigrationError(
            f"{paths.annotations_dir} is a symbolic link. Replace it with a copy of the "
            "directory it points to, then migrate."
        )


def _refuse_another_drive(paths: ProjectPaths) -> None:
    """Refuse a project whose ``jabs/archive`` is on another drive than ``jabs/annotations``.

    Step 3 renames one into the other, which cannot be done across drives, and by then there
    is no going back.

    Raises:
        MigrationError: If they are on different drives.
    """
    if not paths.annotations_dir.is_dir():
        return
    paths.archive_dir.mkdir(parents=True, exist_ok=True)
    if paths.archive_dir.stat().st_dev != paths.annotations_dir.stat().st_dev:
        raise MigrationError(
            f"{paths.archive_dir} is on another drive than {paths.annotations_dir}, so the "
            f"format 1 labels cannot be moved into it. Make it a directory in "
            f"{paths.jabs_dir}, then migrate."
        )


def _is_multiclass(paths: ProjectPaths) -> bool:
    """Return whether ``project.json`` says the project is multi-class."""
    settings = load_project_settings(paths.project_file)
    return settings.classifier_mode == ClassifierMode.MULTICLASS


def _discard_staging(paths: ProjectPaths) -> None:
    """Delete an interrupted migration's staging directory and hash record.

    The record goes first: if this stops in between, the staging directory still shows what
    is left to discard.
    """
    (paths.jabs_dir / HASH_RECORD).unlink(missing_ok=True)
    shutil.rmtree(paths.labels_staging_dir, ignore_errors=True)


def _read_record(paths: ProjectPaths) -> dict[str, Any]:
    """Read the hash record, or return an empty one that says the migration was complete."""
    path = paths.jabs_dir / HASH_RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"files": {}, "archives": [], "complete": True}
    except ValueError:
        record = None
    if not _is_record(record):
        raise MigrationError(
            f"{path} is damaged. If you delete it, the migration is finished without any labels "
            f"that an older version of JABS saved while it ran; they stay in {paths.archive_dir}."
        )
    record.setdefault("files", {})
    record.setdefault("archives", [])
    return record


def _is_record(record: Any) -> bool:
    """Return whether the fields of a hash record have the types a migration writes."""
    if not isinstance(record, dict):
        return False
    archives = record.get("archives", [])
    return (
        isinstance(record.get("files", {}), dict)
        and isinstance(archives, list)
        and all(isinstance(name, str) for name in archives)
        and isinstance(record.get("assume_editor"), str | None)
    )


def _write_record(paths: ProjectPaths, session: _MigrationSession, record: dict[str, Any]) -> None:
    """Write the hash record, and wait until it is on the disk."""
    data = json.dumps(record, indent=2, sort_keys=True).encode("utf-8")
    _write_while_owned(session, paths.jabs_dir / HASH_RECORD, data)
    _sync(paths.jabs_dir)


def _write_while_owned(session: _MigrationSession, path: Path, data: bytes) -> None:
    """Replace a file, unless another session took the lock meanwhile.

    Converting and writing can take long, or the computer can sleep, and the new holder's file
    may be newer. So whether the lock is still held is checked after that, right before the rename.

    Raises:
        MigrationLockLost: If another session took the lock.
    """
    tmp = temporary_path(path.parent)
    try:
        tmp.write_bytes(data)
        _sync(tmp)
        session.check()
        replace_file(tmp, path)
    finally:
        discard(tmp)


def _convert(
    data: bytes, source: Path, assume_editor: Editor | None, exclusive: bool
) -> tuple[bytes, MigrationReport]:
    """Convert one format 1 file's bytes, and check that the result reads back unchanged."""
    try:
        content = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise MigrationError(f"{source} is not valid JSON: {e}") from e
    try:
        document, report = from_v1(content, assume_editor=assume_editor, exclusive=exclusive)
        encoded = encode_jsonl(document)
        if encode_jsonl(decode_jsonl(encoded, source=str(source))) != encoded:
            raise MigrationError(f"{source} does not convert to a stable format 2 file")
        return encoded.encode("utf-8"), report
    except ValueError as e:
        # LabelFormatError, or a value JSON or UTF-8 cannot hold, such as a lone surrogate
        raise MigrationError(f"{source} cannot be converted: {e}") from e


def _stage(
    paths: ProjectPaths,
    session: _MigrationSession,
    result: MigrationResult,
    assume_editor: Editor | None,
    exclusive: bool,
    progress: Callable[[int, int], None] | None,
) -> None:
    """Step 1: convert every format 1 file into the staging directory, and validate it."""
    staging = paths.labels_staging_dir
    sources = (
        visible_files(paths.annotations_dir, ".json") if paths.annotations_dir.is_dir() else []
    )
    # a recovery converts files saved since, and must attribute them the same way
    editor = None if assume_editor is None else assume_editor.user
    record: dict[str, Any] = {"files": {}, "archives": [], "assume_editor": editor}
    staging.mkdir(parents=True)
    try:
        for done, source in enumerate(sources):
            session.check()
            data = source.read_bytes()
            encoded, report = _convert(data, source, assume_editor, exclusive)
            _write_while_owned(session, staging / f"{source.stem}.jsonl", encoded)
            record["files"][source.name] = content_hash(data)
            result.reports.append(report)
            if progress is not None:
                progress(done + 1, len(sources))
        (staging / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
        _write_record(paths, session, record)
        # on the disk before the rename makes them the project's labels, and no later
        for path in (*staging.iterdir(), staging, paths.jabs_dir / HASH_RECORD, paths.jabs_dir):
            _sync(path)
    except BaseException:
        # the staging directory may already be a new lock holder's: leave it alone then
        if session.owned():
            _discard_staging(paths)
        raise
    logger.info("Migration of %s: %d label files staged", paths.project_dir, len(sources))


def _finish(
    paths: ProjectPaths,
    session: _MigrationSession,
    result: MigrationResult,
    assume_editor: Editor | None,
    exclusive: bool,
) -> MigrationResult:
    """Steps 3 to 5: archive the format 1 labels, convert again what changed, record format 2."""
    record = _read_record(paths)
    if (
        record.get("complete")
        and not visible_files(paths.labels_dir, ".jsonl")
        and visible_files(paths.annotations_dir, ".json")
    ):
        # a format 1 project with a jabs/labels/ directory it should not have
        raise MigrationError(
            f"{paths.labels_dir} holds no labels, but {paths.annotations_dir} holds format 1 "
            f"labels and no migration is recorded. If the project was never migrated, delete "
            f"{paths.labels_dir} and open it again."
        )
    if assume_editor is None and record.get("assume_editor") is not None:
        assume_editor = Editor(record["assume_editor"])
    session.check()
    # step 3
    _archive_annotations(paths, session, result, record)
    session.check()
    # step 4: convert again any file saved after it was staged
    archived = [paths.archive_dir / name for name in record["archives"]]
    archived = [archive for archive in archived if archive.is_dir()]
    # the first is jabs/annotations as the migration found it. An older version made any later
    # one after that was moved, so it did not see the labels: a file there replaces none
    original = {s.name: s for a in archived[:1] for s in visible_files(a, ".json")}
    recreated = {s.name: s for a in archived[1:] for s in visible_files(a, ".json")}
    labeled = original.keys() | record["files"].keys()
    newest = original | {name: s for name, s in recreated.items() if name not in labeled}
    if record.get("complete"):
        result.not_converted.extend(sorted(original | recreated))
        for name in result.not_converted:
            logger.warning("%s is from before the project was migrated; not converted", name)
        newest = {}
    else:
        for name in sorted(recreated.keys() & labeled):
            logger.warning("%s was saved where the labels could not be seen; not converted", name)
            result.not_converted.append(name)
    for name, source in sorted(newest.items()):
        session.check()
        data = source.read_bytes()
        if record["files"].get(name) == content_hash(data):
            continue
        try:
            encoded, report = _convert(data, source, assume_editor, exclusive)
        except Exception:
            # past the point of no return, where raising would stop every later recovery too
            logger.warning(
                "%s was saved during the migration; cannot convert it", name, exc_info=True
            )
            result.not_converted.append(name)
            continue
        _write_while_owned(session, paths.labels_dir / f"{source.stem}.jsonl", encoded)
        result.reports.append(report)
        result.reconverted.append(name)
        logger.warning("%s was saved during the migration; converted it again", name)
    session.check()
    # step 5, once the labels, the archive and the marker file are on the disk
    for directory in (paths.labels_dir, paths.archive_dir, paths.jabs_dir):
        if directory.is_dir():
            _sync(directory)
    _record_format_2(paths)
    attributes = paths.labels_dir / ".gitattributes"
    if not attributes.exists():
        attributes.write_text(GITATTRIBUTES, encoding="utf-8")
    # without the record, a damaged or older project.json could not be recovered from
    _sync(paths.project_file)
    _sync(paths.jabs_dir)
    (paths.jabs_dir / HASH_RECORD).unlink(missing_ok=True)
    result.migrated = True
    logger.info("Migration of %s to label format 2 is complete", paths.project_dir)
    return result


def _archive_annotations(
    paths: ProjectPaths,
    session: _MigrationSession,
    result: MigrationResult,
    record: dict[str, Any] | None,
) -> None:
    """Step 3: archive ``jabs/annotations`` and put the marker file in its place.

    It is archived again as often as an older version creates it again.

    Args:
        paths: The project's paths.
        session: Holds the migration lock.
        result: Gets each archive.
        record: The hash record, which gets each archive before it is made, or None.

    Raises:
        MigrationError: If ``jabs/annotations`` becomes a symbolic link, or if the marker
            file cannot be created.
    """
    while True:
        _refuse_symlink(paths)
        target = paths.annotations_dir
        if target.is_dir():
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            archive = paths.archive_dir / f"annotations-v1-{stamp}-{uuid.uuid4().hex[:8]}"
            paths.archive_dir.mkdir(parents=True, exist_ok=True)
            if record is not None:
                # recorded first: if this stops in between, recovery still looks in the archive
                # for labels saved during the migration, and skips one that was never made
                record["archives"].append(archive.name)
                _write_record(paths, session, record)
            replace_file(target, archive)
            result.archives.append(archive)
            logger.info(
                "Migration of %s: format 1 labels archived in %s", paths.project_dir, archive
            )
        if target.exists() and not target.is_dir():
            break
        if not target.exists():
            if create_exclusive(target, marker_text().encode("utf-8")):
                break
            if not target.exists() and not target.is_symlink():
                raise MigrationError(f"Unable to create {target}")


def _finish_format_2(paths: ProjectPaths, session: _MigrationSession) -> MigrationResult:
    """Write a format 2 project's markers, archiving a ``jabs/annotations`` directory first.

    Its format 1 files are back from a copy of the project that was never migrated. They are
    reported and not converted, since the format 2 labels may be newer. A hash record left
    behind is deleted, so that nothing is ever converted from it again.
    """
    result = MigrationResult(migrated=True)
    _archive_annotations(paths, session, result, None)
    result.not_converted = sorted(
        {source.name for archive in result.archives for source in visible_files(archive, ".json")}
    )
    for name in result.not_converted:
        logger.warning("%s is from before the project was migrated; not converted", name)
    write_format_2_markers(paths)
    (paths.jabs_dir / HASH_RECORD).unlink(missing_ok=True)
    return result


def _sync(path: Path) -> None:
    """Flush a file, or the names in a directory, to the disk.

    A migration is done once, so it waits for the disk, which saving labels does not. Windows
    cannot open a directory, and some network file systems refuse to flush one, so a directory
    is flushed only where that can be done.

    Raises:
        OSError: If a file cannot be flushed.
    """
    is_dir = path.is_dir()
    if is_dir and sys.platform == "win32":
        return
    try:
        fd = os.open(path, os.O_RDONLY if is_dir else os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        if not is_dir:
            raise
        logger.debug("Unable to flush the directory %s", path, exc_info=True)


def _record_format_2(paths: ProjectPaths) -> None:
    """Write ``"label_format": 2`` into ``project.json``, keeping everything else in it."""
    current = read_project_file(paths.project_file)
    if current.get(LABEL_FORMAT_KEY) == 2:
        return
    save_project_file(paths.project_file, {**current, LABEL_FORMAT_KEY: 2}, base=current)
