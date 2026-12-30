"""Storage for a JABS project's behavior annotation documents.

Every read and write of a project's ``jabs/annotations/<video>.json`` documents
goes through an :class:`AnnotationStore`, so the storage backing them can change
without the rest of JABS changing. :class:`LocalAnnotationStore` is the
project-directory implementation and is the only one today.
:class:`ReadOnlyAnnotationStore` wraps a store for a project opened read-only.
"""

from .base import (
    UNVERSIONED,
    AnnotationDocument,
    AnnotationDocumentContent,
    AnnotationStore,
    annotation_filename,
)
from .local import LocalAnnotationStore, read_document, write_document
from .read_only import ReadOnlyAnnotationStore

__all__ = [
    "UNVERSIONED",
    "AnnotationDocument",
    "AnnotationDocumentContent",
    "AnnotationStore",
    "LocalAnnotationStore",
    "ReadOnlyAnnotationStore",
    "annotation_filename",
    "read_document",
    "write_document",
]
