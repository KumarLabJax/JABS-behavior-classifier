"""An annotation store that reads through another store and refuses every write."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from jabs.core.exceptions import ProjectReadOnlyError

from .base import AnnotationDocument, AnnotationDocumentContent, AnnotationStore

if TYPE_CHECKING:
    from jabs.io.labels import LabelDocument


class ReadOnlyAnnotationStore(AnnotationStore):
    """Read a store's documents, and raise on any attempt to change them.

    A project opened read-only reads its labels through this store, so that a save
    raises instead of writing.

    Args:
        store: The store to read from.
    """

    def __init__(self, store: AnnotationStore) -> None:
        self._store = store

    @property
    def exclusive(self) -> bool:
        """Whether the project is multi-class, as the wrapped store says."""
        return self._store.exclusive

    @exclusive.setter
    def exclusive(self, value: bool) -> None:
        self._store.exclusive = value

    @property
    def label_format(self) -> int:
        """The wrapped store's label format."""
        return self._store.label_format

    def load_labels(self, video_name: str) -> LabelDocument | None:
        """Load a video's labels from the wrapped store."""
        return self._store.load_labels(video_name)

    def save_labels(
        self,
        document: LabelDocument,
        *,
        unconditional: bool = False,
        lock_timeout: float | None = None,
    ) -> str:
        """Refuse to save.

        Raises:
            ProjectReadOnlyError: Always.
        """
        raise ProjectReadOnlyError(
            f"Cannot save the labels of {document.video}: the project was opened read-only."
        )

    def label_version(self, video_name: str) -> str:
        """Return the version of a video's labels in the wrapped store."""
        return self._store.label_version(video_name)

    def load_document(self, video_name: str) -> AnnotationDocument | None:
        """Load a video's document from the wrapped store."""
        return self._store.load_document(video_name)

    def save_document(
        self,
        video_name: str,
        document: AnnotationDocumentContent,
        base_version: int | None = None,
    ) -> int:
        """Refuse to save.

        Raises:
            ProjectReadOnlyError: Always.
        """
        raise ProjectReadOnlyError(
            f"Cannot save the labels of {video_name}: the project was opened read-only."
        )

    def delete_document(self, video_name: str) -> bool:
        """Refuse to delete.

        Raises:
            ProjectReadOnlyError: Always.
        """
        raise ProjectReadOnlyError(
            f"Cannot delete the labels of {video_name}: the project was opened read-only."
        )

    def document_filenames(self) -> list[str]:
        """List the wrapped store's document filenames."""
        return self._store.document_filenames()

    def has_document(self, video_name: str) -> bool:
        """Return whether the wrapped store holds a document for a video."""
        return self._store.has_document(video_name)

    def document_path(self, video_name: str) -> Path:
        """Return the local path the wrapped store gives a video's document."""
        return self._store.document_path(video_name)

    def ensure_local(self, video_name: str) -> Path:
        """Make a video's document readable from the filesystem, as the wrapped store does."""
        return self._store.ensure_local(video_name)
