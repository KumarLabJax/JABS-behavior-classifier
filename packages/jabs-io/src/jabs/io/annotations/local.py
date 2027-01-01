"""Annotation document storage backed by a local project directory."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Final

from jabs.io._atomic import (
    delete_file,
    discard,
    read_file,
    replace_file,
    temporary_path,
    write_json,
)
from jabs.io.labels import (
    ABSENT,
    LabelDocument,
    LabelFormatError,
    content_hash,
    decode_jsonl,
    encode_jsonl,
    from_v1,
)

from .base import (
    UNVERSIONED,
    AnnotationDocument,
    AnnotationDocumentContent,
    AnnotationStore,
    annotation_filename,
)
from .errors import AnnotationConflict, WrongLabelFormatError
from .locking import LabelFileLock

logger = logging.getLogger(__name__)

_LOST_LOCK_ATTEMPTS: Final = 5
"""How many times a save starts again after finding that another writer took its lock."""


def visible_files(directory: Path, suffix: str) -> list[Path]:
    """Return the files in a directory with a suffix, sorted, without hidden ones.

    macOS leaves a hidden ``._<name>`` file beside each file it copies to a drive that can't
    hold its extra attributes. They end like label files but are not text.

    Args:
        directory: The directory; an empty list if it does not exist.
        suffix: The suffix, with its dot.
    """
    return sorted(p for p in directory.glob(f"*{suffix}") if not p.name.startswith("."))


def read_document(path: Path) -> AnnotationDocumentContent | None:
    """Read a serialized annotation document from a JSON file.

    Provided for the feature-extraction worker processes, which are handed a
    plain path rather than a store (see
    :meth:`~jabs.io.annotations.base.AnnotationStore.ensure_local`). Code that
    has a store should call its ``load_document`` instead.

    Args:
        path: Path to the annotation JSON file.

    Returns:
        The parsed document, or ``None`` if the file does not exist.

    Raises:
        json.JSONDecodeError: If the file exists but is not valid JSON.
        OSError: If the file exists but cannot be read.
    """
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def write_document(path: Path, document: AnnotationDocumentContent) -> None:
    """Write a serialized annotation document to a JSON file.

    The write is atomic, with a temporary file unique to this write, and is not
    fsynced; :func:`jabs.io._atomic.write_json` explains both. Missing parent
    directories are created.

    Args:
        path: Path to write the annotation JSON file to.
        document: Serialized document, as produced by ``VideoLabels.as_dict()``.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, document)


class LocalAnnotationStore(AnnotationStore):
    """Annotation documents stored as files in a project directory.

    In label format 1 this is the behavior JABS has always had: one
    ``<annotations_dir>/<video>.json`` file per labeled video, rewritten in full on every
    save, reported at :data:`~jabs.io.annotations.base.UNVERSIONED`, with ``base_version``
    ignored.

    In label format 2, each labeled video has a ``<labels_dir>/<video>.jsonl`` file. Its
    version is the SHA-256 of its bytes, and a save is a compare-and-swap under the
    video's lock file, ``<video>.jsonl.lock``.

    Args:
        directory: The directory holding the label files: normally
            ``<project>/jabs/annotations`` in format 1 and ``<project>/jabs/labels`` in
            format 2. It does not need to exist yet; it is created on the first save.
        label_format: The project's label format.
        exclusive: Whether the project is multi-class.
        lock_timeout: Seconds a format 2 save waits for a video's lock, or None for
            ``jabs.io.annotations.locking.LOCK_TIMEOUT``.

    Raises:
        ValueError: For an unknown label format.
    """

    def __init__(
        self,
        directory: Path,
        *,
        label_format: int = 1,
        exclusive: bool = False,
        lock_timeout: float | None = None,
    ) -> None:
        if label_format not in (1, 2):
            raise ValueError(f"unknown label format: {label_format!r}")
        self._annotations_dir = Path(directory)
        self._label_format = label_format
        self._exclusive = exclusive
        self._lock_timeout = lock_timeout

    @property
    def annotations_dir(self) -> Path:
        """Directory holding this store's label files."""
        return self._annotations_dir

    @property
    def label_format(self) -> int:
        """The label format the store keeps documents in."""
        return self._label_format

    def document_path(self, video_name: str) -> Path:
        """Return the path a video's label document occupies.

        Args:
            video_name: Video filename the document belongs to.
        """
        return self._annotations_dir / annotation_filename(video_name, self._label_format)

    def lock_path(self, video_name: str) -> Path:
        """Return the path of a video's lock file (format 2).

        Args:
            video_name: Video filename the document belongs to.
        """
        path = self.document_path(video_name)
        return path.with_name(path.name + ".lock")

    def document_filenames(self) -> list[str]:
        """Return the names of the label files in the directory, sorted.

        Returns:
            The document filenames; empty when the directory does not exist.
        """
        suffix = ".json" if self._label_format == 1 else ".jsonl"
        return sorted(path.name for path in visible_files(self._annotations_dir, suffix))

    def ensure_local(self, video_name: str) -> Path:
        """Return the document path; a local store has nothing to fetch.

        Args:
            video_name: Video filename the document belongs to.
        """
        return self.document_path(video_name)

    def delete_document(self, video_name: str) -> bool:
        """Delete a video's label file.

        In format 2 the delete happens under the video's lock.

        Args:
            video_name: Video filename the document belongs to.

        Returns:
            ``True`` if a file was deleted, ``False`` if none existed.

        Raises:
            LabelStoreBusy: If another writer holds the lock for too long (format 2).
            OSError: If the file exists but cannot be deleted.
        """
        path = self.document_path(video_name)
        if self._label_format == 2:
            with LabelFileLock(self.lock_path(video_name), timeout=self._lock_timeout):
                return self._unlink(path)
        return self._unlink(path)

    @staticmethod
    def _unlink(path: Path) -> bool:
        """Delete a file, returning whether it existed."""
        existed = path.exists()
        delete_file(path)
        if existed:
            logger.debug("Deleted annotation document %s", path)
        return existed

    def has_document(self, video_name: str) -> bool:
        """Return whether a label file exists for a video.

        Args:
            video_name: Video filename to check.
        """
        return self.document_path(video_name).exists()

    # ---- format 1: dict-level documents ---------------------------------------------

    def _require_format(self, label_format: int, method: str) -> None:
        """Refuse a method that belongs to the other label format."""
        if self._label_format != label_format:
            raise WrongLabelFormatError(
                f"{method} is for label format {label_format}, but the project's labels are "
                f"in format {self._label_format}"
            )

    def load_document(self, video_name: str) -> AnnotationDocument | None:
        """Read a video's format 1 annotation document from disk.

        Args:
            video_name: Video filename the document belongs to.

        Returns:
            The document at :data:`~jabs.io.annotations.base.UNVERSIONED`, or
            ``None`` if no annotation file exists for this video.

        Raises:
            WrongLabelFormatError: In a format 2 project.
            json.JSONDecodeError: If the annotation file is not valid JSON.
            OSError: If the annotation file cannot be read.
        """
        self._require_format(1, "load_document")
        content = read_document(self.document_path(video_name))
        if content is None:
            return None
        return AnnotationDocument(content, UNVERSIONED)

    def save_document(
        self,
        video_name: str,
        document: AnnotationDocumentContent,
        base_version: int | None = None,
    ) -> int:
        """Write a video's format 1 annotation document to disk atomically.

        Args:
            video_name: Video filename the document belongs to.
            document: Serialized document, as produced by
                ``VideoLabels.as_dict()``.
            base_version: Ignored. A format 1 project keeps no version history,
                so there is nothing to check the caller's base version against.

        Returns:
            :data:`~jabs.io.annotations.base.UNVERSIONED`.

        Raises:
            WrongLabelFormatError: In a format 2 project.
            OSError: If the annotation file cannot be written.
        """
        self._require_format(1, "save_document")
        path = self.document_path(video_name)
        write_document(path, document)
        logger.debug("Wrote annotation document %s", path)
        return UNVERSIONED

    # ---- documents with versions ----------------------------------------------------

    def label_version(self, video_name: str) -> str:
        """Return the SHA-256 of a video's label file, or ``ABSENT`` if it has none.

        Args:
            video_name: Video filename the document belongs to.

        Raises:
            OSError: If the file exists but cannot be read.
        """
        try:
            return content_hash(read_file(self.document_path(video_name)))
        except FileNotFoundError:
            return ABSENT

    def load_labels(self, video_name: str) -> LabelDocument | None:
        """Read a video's labels as a document.

        If the file still holds an earlier name of the video, because the video's files were
        renamed, the document gets ``video_name``, so that it is saved to the file it was
        read from.

        Args:
            video_name: Video filename, or a document filename. A document filename does not
                say what the video's extension is, so the document keeps the name in the
                file, or only its extension if it is for another document.

        Returns:
            The document, with ``version`` and ``base`` set, or None if the video has no
            label file.

        Raises:
            LabelFormatError: If the file is invalid.
            OSError: If the file cannot be read.
        """
        path = self.document_path(video_name)
        try:
            data = read_file(path)
        except FileNotFoundError:
            return None
        document = self._decode(data, path)
        video = Path(video_name).name
        if video == path.name:
            video = document.video
            try:
                in_place = self.document_path(video) == path
            except ValueError:
                raise LabelFormatError(
                    f"the file names no video: {video!r}", source=str(path)
                ) from None
            if not in_place:
                video = path.stem + Path(video).suffix
                if self.document_path(video) != path:
                    raise LabelFormatError(
                        f"the video the file names has no extension: {document.video!r}",
                        source=str(path),
                    )
        if video != document.video:
            document.rename_video(video)
        document.version = content_hash(data)
        document.base = document.snapshot()
        return document

    def _decode(self, data: bytes, path: Path) -> LabelDocument:
        """Decode a label file's bytes in the store's format."""
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise LabelFormatError(f"not UTF-8 text: {e}", source=str(path)) from None
        if self._label_format == 2:
            return decode_jsonl(text, source=str(path), exclusive=self._exclusive)
        try:
            content = json.loads(text)
        except ValueError as e:
            raise LabelFormatError(f"not valid JSON: {e}", source=str(path)) from None
        try:
            document, _report = from_v1(content, exclusive=self._exclusive)
        except (KeyError, TypeError, ValueError) as e:
            raise LabelFormatError(f"invalid label file: {e}", source=str(path)) from e
        return document

    def save_labels(
        self,
        document: LabelDocument,
        *,
        unconditional: bool = False,
        lock_timeout: float | None = None,
    ) -> str:
        """Save a video's labels with a locked compare-and-swap.

        Reading the stored version, comparing it with ``document.version`` and replacing
        the file all happen while this writer holds the video's lock. A save whose content
        is already stored writes nothing.

        Args:
            document: The labels. Its ``video`` names the video.
            unconditional: Skip the version check (migration).
            lock_timeout: Seconds to wait for the video's lock, or None for the store's own
                timeout. 0 tries once.

        Returns:
            The new version token.

        Raises:
            AnnotationConflict: If the stored version is no longer ``document.version``.
            LabelStoreBusy: If another writer holds the lock for longer than the timeout.
            LabelFormatError: If someone else changed the file and it is damaged now, by a git
                merge that left conflict markers in it, for example. It is left as it is.
            WrongLabelFormatError: In a format 1 project.
            OSError: If the file cannot be written.
        """
        self._require_format(2, "save_labels")
        path = self.document_path(document.video)
        data = encode_jsonl(document).encode("utf-8")
        token = content_hash(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        timeout = self._lock_timeout if lock_timeout is None else lock_timeout
        for _attempt in range(_LOST_LOCK_ATTEMPTS):
            lock = LabelFileLock(self.lock_path(document.video), timeout=timeout)
            with lock:
                current = self.label_version(document.video)
                if current != token and not unconditional and current != document.version:
                    raise self._conflict(document.video)
                if current != token and not _replace_while_owned(path, data, lock):
                    continue
                if not lock.owned():
                    # Another writer broke the lock: start again, to find out who won. If it still
                    # holds the lock, it can be about to write over these labels, so that is
                    # LabelStoreBusy and not a success: the caller then saves again and merges.
                    logger.warning(
                        "Lost the lock of %s while saving it. Labels that another program saved "
                        "at that moment may have been overwritten",
                        path,
                    )
                    continue
            document.version = token
            document.base = document.snapshot()
            logger.debug("Saved labels %s at %s", path, token[:12])
            return token
        raise self._conflict(document.video)

    def _conflict(self, video: str) -> AnnotationConflict:
        """Return the error for a save that someone else's came before.

        The version is the one of the labels it holds. Read apart, the two could be of
        different saves, and whoever merges with these labels and saves against that version
        would erase the later one.
        """
        stored = self.load_labels(video)
        return AnnotationConflict(video, stored, ABSENT if stored is None else stored.version)


def _replace_while_owned(path: Path, data: bytes, lock: LabelFileLock) -> bool:
    """Replace a file, unless another writer took the lock meanwhile.

    Writing the data can take long on a network drive, so whether the lock is still held is
    checked after that, right before the rename.

    Returns:
        Whether the file was replaced.
    """
    tmp = temporary_path(path.parent)
    try:
        tmp.write_bytes(data)
        if not lock.owned():
            return False
        replace_file(tmp, path)
        return True
    finally:
        discard(tmp)
