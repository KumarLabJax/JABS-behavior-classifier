"""Project-level label queries: runs, annotations and attribution across a store's videos.

The tables are dicts of equal-length numpy arrays, ready for ``pandas.DataFrame(...)`` or
``pyarrow.table(...)`` without making either a dependency. String columns are object
arrays, with None where a value is absent.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .document import LabelDocument
from .filters import LabelFilter
from .model import Editor, LabelRun, LabelValue

if TYPE_CHECKING:
    # a type only: jabs.io.annotations imports this package
    from jabs.io.annotations import AnnotationStore

logger = logging.getLogger(__name__)

Table = dict[str, npt.NDArray[Any]]
"""A columnar table: column name to a numpy array, all of one length."""


def iter_documents(
    store: AnnotationStore, *, videos: Iterable[str] | None = None
) -> Iterator[LabelDocument]:
    """Yield the label documents of a store, in document filename order.

    Args:
        store: The label store.
        videos: Only these videos, in this order, or None for every video the store holds. Of
            several that share a label file, only the first is used.
    """
    names = store.document_filenames() if videos is None else list(videos)
    read: set[Path] = set()
    for name in names:
        path = store.document_path(name)
        if path in read:
            continue
        read.add(path)
        document = store.load_labels(name)
        if document is not None:
            yield document


def iter_runs(
    store: AnnotationStore,
    *,
    videos: Iterable[str] | None = None,
    behaviors: Iterable[str] | None = None,
    label_filter: LabelFilter | None = None,
    include_cleared: bool = False,
) -> Iterator[tuple[str, LabelRun]]:
    """Yield ``(video, run)`` for every run in a store.

    Args:
        store: The label store.
        videos: Only these videos, or None for every video.
        behaviors: Only these behaviors, or None for every behavior.
        label_filter: Only runs whose editor the filter accepts.
        include_cleared: Whether to include cleared runs.
    """
    wanted = None if behaviors is None else set(behaviors)
    for document in iter_documents(store, videos=videos):
        for run in document.runs(label_filter=label_filter, include_cleared=include_cleared):
            if wanted is None or run.behavior in wanted:
                yield document.video, run


def runs_table(
    store: AnnotationStore,
    *,
    videos: Iterable[str] | None = None,
    behaviors: Iterable[str] | None = None,
    label_filter: LabelFilter | None = None,
    include_cleared: bool = False,
) -> Table:
    """Return every run in a store as columns.

    Columns: video, behavior, identity, start, end, present, editor, agent, proposed_by,
    legacy; and, with ``include_cleared``, a ``cleared`` column (``present`` is then False
    on cleared runs).

    Args:
        store: The label store.
        videos: Only these videos, or None for every video.
        behaviors: Only these behaviors, or None for every behavior.
        label_filter: Only runs whose editor the filter accepts.
        include_cleared: Whether to include cleared runs.
    """
    rows = list(
        iter_runs(
            store,
            videos=videos,
            behaviors=behaviors,
            label_filter=label_filter,
            include_cleared=include_cleared,
        )
    )
    table: Table = {
        "video": _strings(video for video, _ in rows),
        "behavior": _strings(run.behavior for _, run in rows),
        "identity": np.array([run.identity for _, run in rows], dtype=np.int64),
        "start": np.array([run.start for _, run in rows], dtype=np.int64),
        "end": np.array([run.end for _, run in rows], dtype=np.int64),
        "present": np.array([run.value is LabelValue.BEHAVIOR for _, run in rows], dtype=bool),
        **_editor_columns(run.editor for _, run in rows),
    }
    if include_cleared:
        table["cleared"] = np.array([run.cleared for _, run in rows], dtype=bool)
    return table


def annotations_table(
    store: AnnotationStore,
    *,
    videos: Iterable[str] | None = None,
    label_filter: LabelFilter | None = None,
) -> Table:
    """Return every timeline annotation in a store as columns.

    Columns: video, id, identity (-1 for a video-wide annotation), start, end, tag,
    description, editor, agent, proposed_by, legacy.

    Args:
        store: The label store.
        videos: Only these videos, or None for every video.
        label_filter: Only annotations whose editor the filter accepts.
    """
    rows = [
        (document.video, annotation)
        for document in iter_documents(store, videos=videos)
        for annotation in document.annotations(label_filter=label_filter)
    ]
    return {
        "video": _strings(video for video, _ in rows),
        "id": _strings(a.id for _, a in rows),
        "identity": np.array(
            [-1 if a.identity is None else a.identity for _, a in rows], dtype=np.int64
        ),
        "start": np.array([a.start for _, a in rows], dtype=np.int64),
        "end": np.array([a.end for _, a in rows], dtype=np.int64),
        "tag": _strings(a.tag for _, a in rows),
        "description": _strings(a.description for _, a in rows),
        **_editor_columns(a.editor for _, a in rows),
    }


@dataclass
class _Totals:
    """Running totals for one row of an attribution summary."""

    videos: set[str] = field(default_factory=set)
    labeled_frames: int = 0
    behavior_frames: int = 0
    bouts: int = 0


_SummaryKey = tuple[str, str | None, str | None, str | None, bool, bool]


def attribution_summary(
    store: AnnotationStore,
    *,
    videos: Iterable[str] | None = None,
    behaviors: Iterable[str] | None = None,
    label_filter: LabelFilter | None = None,
) -> Table:
    """Count labels per behavior and editor across a store.

    One row per (behavior, editor, agent, proposed_by, legacy), with the number of videos,
    labeled frames, behavior frames and bouts. Bouts come from ``bouts()``: a bout counts
    toward every editor with frames in it, and mixed bouts (set by more than one person or
    agent) are also counted on a row of their own, with ``mixed`` True and no editor, so
    per-editor bout counts can sum to more than the total.

    Columns: behavior, editor, agent, proposed_by, legacy, mixed, videos, labeled_frames,
    behavior_frames, bouts.

    Args:
        store: The label store.
        videos: Only these videos, or None for every video.
        behaviors: Only these behaviors, or None for every behavior.
        label_filter: Only labels whose editor the filter accepts.
    """
    wanted = None if behaviors is None else set(behaviors)
    totals: dict[_SummaryKey, _Totals] = defaultdict(_Totals)
    for document in iter_documents(store, videos=videos):
        summarize_document(document, totals, wanted, label_filter)
    keys = sorted(totals, key=lambda k: (k[0], k[5], k[1] or "", k[2] or "", k[3] or "", k[4]))
    return {
        "behavior": _strings(k[0] for k in keys),
        "editor": _strings(k[1] for k in keys),
        "agent": _strings(k[2] for k in keys),
        "proposed_by": _strings(k[3] for k in keys),
        "legacy": np.array([k[4] for k in keys], dtype=bool),
        "mixed": np.array([k[5] for k in keys], dtype=bool),
        "videos": np.array([len(totals[k].videos) for k in keys], dtype=np.int64),
        "labeled_frames": np.array([totals[k].labeled_frames for k in keys], dtype=np.int64),
        "behavior_frames": np.array([totals[k].behavior_frames for k in keys], dtype=np.int64),
        "bouts": np.array([totals[k].bouts for k in keys], dtype=np.int64),
    }


def summarize_document(
    document: LabelDocument,
    totals: dict[_SummaryKey, _Totals],
    behaviors: set[str] | None = None,
    label_filter: LabelFilter | None = None,
) -> None:
    """Add one document's labels to running attribution totals.

    Args:
        document: The document.
        totals: Totals keyed by (behavior, editor, agent, proposed_by, legacy, mixed).
        behaviors: Only these behaviors, or None for every behavior.
        label_filter: Only labels whose editor the filter accepts.
    """
    for run in document.runs(label_filter=label_filter):
        if behaviors is not None and run.behavior not in behaviors:
            continue
        row = totals[_key(run.behavior, run.editor)]
        row.videos.add(document.video)
        row.labeled_frames += run.length
        if run.value is LabelValue.BEHAVIOR:
            row.behavior_frames += run.length
    for bout in document.bouts(label_filter=label_filter):
        if behaviors is not None and bout.behavior not in behaviors:
            continue
        for editor in bout.editors:
            totals[_key(bout.behavior, editor)].bouts += 1
        if bout.mixed:
            mixed = totals[(bout.behavior, None, None, None, False, True)]
            mixed.bouts += 1
            mixed.videos.add(document.video)


def _key(behavior: str, editor: Editor) -> _SummaryKey:
    """Return the summary row key of a behavior and editor."""
    return (behavior, editor.user, editor.agent, editor.proposed_by, editor.legacy, False)


def _strings(values: Iterable[str | None]) -> npt.NDArray[np.object_]:
    """Return strings as an object array, so None stays None."""
    items = list(values)
    array = np.empty(len(items), dtype=object)
    array[:] = items
    return array


def _editor_columns(editors: Iterable[Editor]) -> Table:
    """Return the editor, agent, proposed_by and legacy columns of some editors."""
    items = list(editors)
    return {
        "editor": _strings(e.user for e in items),
        "agent": _strings(e.agent for e in items),
        "proposed_by": _strings(e.proposed_by for e in items),
        "legacy": np.array([e.legacy for e in items], dtype=bool),
    }
