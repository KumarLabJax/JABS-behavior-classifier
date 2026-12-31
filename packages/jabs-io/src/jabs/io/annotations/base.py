"""Abstract interface for a JABS project's behavior annotation documents.

A JABS project keeps the behavior labels for each video in a single document: in label
format 1, ``jabs/annotations/<video>.json``; in label format 2 (ADR 0004),
``jabs/labels/<video>.jsonl``. This module defines the storage contract over those
documents so that no other part of JABS opens one directly.
:class:`~jabs.io.annotations.local.LocalAnnotationStore` backs a project
directory on disk; a Hub-backed store can cache and sync the same documents
without any caller changing.

A store has two sets of methods. The dict-level ones (``load_document``,
``save_document``) carry format 1's serialized document, the dict that
``VideoLabels.as_dict()`` produces; they are used only in a format 1 project. The
document-level ones (``load_labels``, ``save_labels``) carry a
:class:`~jabs.io.labels.LabelDocument` with an opaque version token, and the save is a
compare-and-swap: it raises
:class:`~jabs.io.annotations.errors.AnnotationConflict` if someone else saved the video
since the document was loaded. ``load_labels`` also reads a format 1 project, through
``from_v1``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

if TYPE_CHECKING:
    from jabs.io.labels import LabelDocument

AnnotationDocumentContent: TypeAlias = dict[str, Any]

UNVERSIONED = 0
"""Version reported by stores that do not track document versions.

A local project directory has no version history: the file on disk is whatever
was written last. Local stores report this constant so callers can pass a
version around uniformly, and a versioned store can be substituted later without
the call sites changing shape.
"""


class AnnotationDocument(NamedTuple):
    """A serialized annotation document together with its store version.

    Attributes:
        content: The document as stored, in the format produced by
            ``VideoLabels.as_dict()``.
        version: The version the store holds this document at, or
            :data:`UNVERSIONED` for stores without version tracking.
    """

    content: AnnotationDocumentContent
    version: int


LABEL_FORMAT_SUFFIXES: dict[int, str] = {1: ".json", 2: ".jsonl"}
"""The suffix of a label document file in each label format."""


def annotation_filename(video_name: str, label_format: int = 1) -> str:
    """Return the document filename a video's annotations are stored under.

    The name is derived from the video filename, so ``video1.avi`` and
    ``video1.mp4`` in the same project would collide. That has always been true
    of JABS projects on disk and is not introduced here.

    Args:
        video_name: Video filename. A path is accepted and reduced to its final
            component. A document filename maps to itself.
        label_format: The project's label format: 1 for ``.json``, 2 for ``.jsonl``.

    Returns:
        The document filename, e.g. ``"video1.json"``.

    Raises:
        ValueError: For an unknown label format.
    """
    try:
        suffix = LABEL_FORMAT_SUFFIXES[label_format]
    except KeyError:
        raise ValueError(f"unknown label format: {label_format!r}") from None
    return Path(Path(video_name).name).with_suffix(suffix).name


class AnnotationStore(ABC):
    """Storage for a project's per-video behavior annotation documents.

    Implementations are keyed by video filename. A store does not assume a
    document exists for every video in the project: a video that has never been
    labeled simply has no document.

    A store knows its project's label format, and whether the project is multi-class
    (:attr:`exclusive`), so the documents it loads are marked correctly. The project
    tells it when the mode changes.
    """

    _exclusive: bool = False

    @property
    def exclusive(self) -> bool:
        """Whether the project is multi-class: at most one behavior per identity and frame."""
        return self._exclusive

    @exclusive.setter
    def exclusive(self, value: bool) -> None:
        self._exclusive = bool(value)

    @property
    @abstractmethod
    def label_format(self) -> int:
        """The label format the store keeps documents in: 1 or 2."""

    @abstractmethod
    def load_labels(self, video_name: str) -> LabelDocument | None:
        """Load a video's labels as a document.

        The document's ``version`` is the stored version, and its ``base`` an unchanging
        copy of it. A format 1 document is converted through ``from_v1``, so its labels
        are marked legacy.

        Args:
            video_name: Video filename, or a document filename.

        Returns:
            The document, or None if the store holds none for this video.

        Raises:
            LabelFormatError: If the stored document is invalid.
            OSError: If it cannot be read.
        """

    @abstractmethod
    def save_labels(
        self,
        document: LabelDocument,
        *,
        unconditional: bool = False,
        lock_timeout: float | None = None,
    ) -> str:
        """Save a video's labels, if no one else saved them since ``document.version``.

        On success the document's ``version`` and ``base`` are updated to what was saved.

        Args:
            document: The labels. Its ``video`` names the video.
            unconditional: Skip the version check. Only migration uses it.
            lock_timeout: Seconds to wait for the video's lock, or None for the store's own
                timeout. 0 tries once, as a timer in the GUI's thread must.

        Returns:
            The new version token.

        Raises:
            AnnotationConflict: If the stored version is no longer ``document.version``.
            LabelStoreBusy: If another writer holds the video's lock for too long.
            LabelFormatError: If someone else changed the stored document and it is damaged now.
            WrongLabelFormatError: If the store does not keep format 2 documents.
            OSError: If the document cannot be written.
        """

    @abstractmethod
    def label_version(self, video_name: str) -> str:
        """Return the version a video's labels are stored at, or ``ABSENT`` if none.

        Args:
            video_name: Video filename, or a document filename.
        """

    @abstractmethod
    def load_document(self, video_name: str) -> AnnotationDocument | None:
        """Load the annotation document for a video.

        Args:
            video_name: Video filename the document belongs to.

        Returns:
            The document and its version, or ``None`` if the store holds no
            document for this video.
        """

    @abstractmethod
    def save_document(
        self,
        video_name: str,
        document: AnnotationDocumentContent,
        base_version: int | None = None,
    ) -> int:
        """Write the annotation document for a video.

        Args:
            video_name: Video filename the document belongs to.
            document: Serialized document, as produced by
                ``VideoLabels.as_dict()``.
            base_version: The version the caller last read, for stores that
                detect concurrent writes. Stores without version tracking
                ignore it.

        Returns:
            The version the document is now stored at, or :data:`UNVERSIONED`
            for stores without version tracking.
        """

    @abstractmethod
    def delete_document(self, video_name: str) -> bool:
        """Remove a video's annotation document from the store.

        Deleting through the store rather than unlinking
        :meth:`document_path` is what makes the removal reach the authority.
        For a remote store, unlinking the cached file would leave the
        authoritative document in place, and the next sync would bring the
        labels back.

        Args:
            video_name: Video filename the document belongs to.

        Returns:
            ``True`` if a document was removed, ``False`` if the store held
            none for this video.
        """

    @abstractmethod
    def document_filenames(self) -> list[str]:
        """Return the filenames of every annotation document the store holds, sorted.

        The names are document filenames such as ``"video1.json"``, not video
        filenames: the store does not know a video's extension. A document
        filename can be passed to :meth:`load_document` in place of a video name,
        since :func:`annotation_filename` maps it to itself. Listing reads no
        document.

        Returns:
            The document filenames, in sorted order.
        """

    @abstractmethod
    def has_document(self, video_name: str) -> bool:
        """Return whether the store holds an annotation document for a video.

        Args:
            video_name: Video filename to check.
        """

    @abstractmethod
    def document_path(self, video_name: str) -> Path:
        """Return the local path a video's annotation document occupies.

        The path is where the document lives (for a local project) or would be
        cached (for a remote one). It is returned without any I/O, so it may not
        exist. Callers that need the bytes to be present must use
        :meth:`ensure_local` instead.

        Args:
            video_name: Video filename the document belongs to.
        """

    @abstractmethod
    def ensure_local(self, video_name: str) -> Path:
        """Make a video's annotation document readable from the filesystem.

        This is the seam for code that cannot call back into the store - most
        importantly the feature-extraction worker processes, which are handed
        plain paths and must stay free of any network access.

        A remote store fetches the document into its cache; a local store has
        nothing to do. Either way the return value is the same path
        :meth:`document_path` reports, and it still will not exist if the store
        holds no document for this video.

        Args:
            video_name: Video filename the document belongs to.

        Returns:
            Path to the document on the local filesystem.
        """
