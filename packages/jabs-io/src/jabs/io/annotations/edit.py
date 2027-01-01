"""Changing one video's labels in a store, applying the edit again after a conflict.

Agents, CLI commands and MCP tools change labels with :func:`edit_labels`. After a
conflict it never merges: it applies the edit again to the labels as they are now, so an
agent's edit skips the frames a person labeled in the meantime, exactly as if the person
had been first. A window that holds an open document merges instead; see
``Project.save_annotations``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Final, TypeVar

from jabs.io.labels import ABSENT, LabelDocument

from .base import AnnotationStore
from .errors import AnnotationConflict, LabelStoreBusy

logger = logging.getLogger(__name__)

EDIT_ATTEMPTS: Final = 5
"""How many times :func:`edit_labels` applies an edit before giving up on conflicts."""

BUSY_TIMEOUT: Final = 60.0
"""Seconds :func:`edit_labels` keeps retrying while another writer holds the lock."""

T = TypeVar("T")


def edit_labels(
    store: AnnotationStore,
    video: str,
    edit: Callable[[LabelDocument], T],
    *,
    new_document: Callable[[], LabelDocument] | None = None,
    attempts: int = EDIT_ATTEMPTS,
    busy_timeout: float = BUSY_TIMEOUT,
) -> T:
    """Load a video's labels, change them, and save them, starting again after a conflict.

    A video without labels that the edit leaves without any gets no label file.

    Args:
        store: The label store.
        video: The video.
        edit: Changes the document it is given and returns a result, such as an
            ``EditResult``. It may be called more than once, each time on a fresh copy of
            the stored labels. In rare cases those hold its change already, so make the id of
            a new annotation outside it, or the annotation is added twice.
        new_document: Makes the document for a video that has none, since its frame count
            and pose hash come from the pose file. Whether it is a multi-class project's
            comes from the store. Without it, a video with no labels
            raises ``FileNotFoundError``.
        attempts: How many conflicts to absorb before giving up.
        busy_timeout: Seconds to keep trying to save while another writer holds the lock. The
            time the edit takes does not count.

    Returns:
        What ``edit`` returned on the attempt that was saved.

    Raises:
        AnnotationConflict: If every attempt conflicts.
        LabelStoreBusy: If the lock stays busy for ``busy_timeout`` seconds.
        FileNotFoundError: If the video has no labels and ``new_document`` is None.
    """
    conflict: AnnotationConflict | None = None
    for _attempt in range(attempts):
        document = store.load_labels(video)
        if document is None:
            if new_document is None:
                raise FileNotFoundError(f"{video} has no labels")
            document = new_document()
            document.exclusive = store.exclusive
        result = edit(document)
        if document.version == ABSENT and document.is_empty():
            # nothing to save: an empty file would make the video look labeled
            return result
        try:
            _save_when_free(store, document, busy_timeout)
        except AnnotationConflict as e:
            conflict = e
            logger.info("Labels of %s changed while editing them; applying the edit again", video)
            continue
        return result
    assert conflict is not None
    raise conflict


def _save_when_free(store: AnnotationStore, document: LabelDocument, timeout: float) -> None:
    """Save a document, trying again for a while if another writer holds the lock."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            store.save_labels(document)
            return
        except LabelStoreBusy:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.25)
