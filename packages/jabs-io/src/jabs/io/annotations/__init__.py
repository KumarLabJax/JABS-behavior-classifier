"""Storage for a JABS project's behavior label documents.

Every read and write of a project's label documents goes through an
:class:`AnnotationStore`, so the storage backing them can change without the rest of
JABS changing. :class:`LocalAnnotationStore` is the project-directory implementation:
``jabs/annotations/<video>.json`` in label format 1, and ``jabs/labels/<video>.jsonl``,
with a locked compare-and-swap, in label format 2 (ADR 0004).
:class:`ReadOnlyAnnotationStore` wraps a store for a project opened read-only.
"""

from .base import (
    LABEL_FORMAT_SUFFIXES,
    UNVERSIONED,
    AnnotationDocument,
    AnnotationDocumentContent,
    AnnotationStore,
    annotation_filename,
)
from .edit import BUSY_TIMEOUT, EDIT_ATTEMPTS, edit_labels
from .errors import (
    AnnotationConflict,
    AnnotationStoreError,
    LabelStoreBusy,
    PoseConflictError,
    ProjectMigratedError,
    WrongLabelFormatError,
)
from .local import LocalAnnotationStore, read_document, visible_files, write_document
from .locking import LOCK_TIMEOUT, STALE_AFTER, LabelFileLock
from .read_only import ReadOnlyAnnotationStore

__all__ = [
    "BUSY_TIMEOUT",
    "EDIT_ATTEMPTS",
    "LABEL_FORMAT_SUFFIXES",
    "LOCK_TIMEOUT",
    "STALE_AFTER",
    "UNVERSIONED",
    "AnnotationConflict",
    "AnnotationDocument",
    "AnnotationDocumentContent",
    "AnnotationStore",
    "AnnotationStoreError",
    "LabelFileLock",
    "LabelStoreBusy",
    "LocalAnnotationStore",
    "PoseConflictError",
    "ProjectMigratedError",
    "ReadOnlyAnnotationStore",
    "WrongLabelFormatError",
    "annotation_filename",
    "edit_labels",
    "read_document",
    "visible_files",
    "write_document",
]
