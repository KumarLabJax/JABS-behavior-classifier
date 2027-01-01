"""One track of labels in memory: dense per-frame values and editors.

A track is one behavior for one identity. It stores two arrays the length of the video:
``values`` (int8 :class:`~jabs.io.labels.model.LabelValue`) and ``editor_index`` (int16, an
index into the owning document's :class:`EditorTable`, or ``-1`` where the frame was never
labeled). A cleared frame has the value NONE and the index of whoever cleared it, so labels
are always selected by ``values``, never by ``editor_index`` alone.

Tracks are changed only through their :class:`~jabs.io.labels.document.LabelDocument`, which
holds the editor table, so no frame can change without an editor.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

import numpy as np
import numpy.typing as npt

from .model import Bout, Editor, LabelRun, LabelValue, TrackKey

NEVER_LABELED = -1
"""The editor index of a frame that was never labeled."""

_MAX_EDITORS = np.iinfo(np.int16).max


class EditorTable:
    """The distinct editors of one document, each with a small integer index.

    Indices are assigned in order of first use and never change, so a track's
    ``editor_index`` array stays valid as editors are added.
    """

    def __init__(self, editors: Iterable[Editor] = ()) -> None:
        self._editors: list[Editor] = []
        self._index: dict[Editor, int] = {}
        for editor in editors:
            self.index(editor)

    def index(self, editor: Editor) -> int:
        """Return an editor's index, adding it to the table if it is new.

        Raises:
            OverflowError: If the table would hold more editors than an int16 can index.
        """
        found = self._index.get(editor)
        if found is not None:
            return found
        if len(self._editors) >= _MAX_EDITORS:
            raise OverflowError("too many distinct editors in one label document")
        index = len(self._editors)
        self._editors.append(editor)
        self._index[editor] = index
        return index

    def find(self, editor: Editor) -> int | None:
        """Return an editor's index, or None if the table does not hold it."""
        return self._index.get(editor)

    def __getitem__(self, index: int) -> Editor:
        """Return the editor at an index."""
        return self._editors[index]

    def __len__(self) -> int:
        """Return the number of editors in the table."""
        return len(self._editors)

    def __iter__(self) -> Iterator[Editor]:
        """Iterate over the editors in index order."""
        return iter(self._editors)

    def mask(self, predicate: Callable[[Editor], bool]) -> npt.NDArray[np.bool_]:
        """Evaluate a predicate on every editor.

        Args:
            predicate: Called with each editor.

        Returns:
            A bool array with one element per editor, plus one at the end that is always
            False, so indexing it with ``NEVER_LABELED`` (-1) reads False.
        """
        result = np.zeros(len(self._editors) + 1, dtype=bool)
        for i, editor in enumerate(self._editors):
            result[i] = bool(predicate(editor))
        return result

    def rank(self) -> npt.NDArray[np.int64]:
        """Rank the editors: people before agents, then by (user, agent).

        Returns:
            The rank of each editor, plus one at the end for ``NEVER_LABELED`` that is
            higher than all of them.
        """
        order = sorted(
            range(len(self._editors)),
            key=lambda i: (self._editors[i].is_agent, self._editors[i].sort_key()),
        )
        rank = np.full(len(order) + 1, len(order) + 1, dtype=np.int64)
        rank[order] = np.arange(len(order))
        return rank


def run_bounds(
    *arrays: npt.NDArray[np.generic],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Find the maximal spans over which every array is constant.

    Args:
        *arrays: One or more arrays of equal, non-zero length.

    Returns:
        The inclusive start and end frame of each span, in order.
    """
    n = len(arrays[0])
    if n == 0:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty
    change = np.zeros(n - 1, dtype=bool)
    for array in arrays:
        change |= array[1:] != array[:-1]
    boundaries = np.flatnonzero(change) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries - 1, [n - 1]))
    return starts, ends


class AttributedTrack:
    """The labels and editors of one behavior for one identity, frame by frame.

    Args:
        key: The track's behavior and identity.
        num_frames: The number of frames in the video.
        editors: The owning document's editor table.
    """

    __slots__ = ("_editor_index", "_editors", "_encoded", "_key", "_values")

    def __init__(self, key: TrackKey, num_frames: int, editors: EditorTable) -> None:
        self._key = key
        self._editors = editors
        self._values = np.full(num_frames, LabelValue.NONE, dtype=np.int8)
        self._editor_index = np.full(num_frames, NEVER_LABELED, dtype=np.int16)
        # encoded lines, kept by the codec and dropped by every change
        self._encoded: list[str] | None = None

    @property
    def key(self) -> TrackKey:
        """The track's behavior and identity."""
        return self._key

    @property
    def num_frames(self) -> int:
        """The number of frames in the track."""
        return len(self._values)

    def values(self) -> npt.NDArray[np.int8]:
        """Return the per-frame label values, as a read-only view."""
        view = self._values.view()
        view.flags.writeable = False
        return view

    def editor_index(self) -> npt.NDArray[np.int16]:
        """Return each frame's index in the document's editor table, as a read-only view.

        ``-1`` marks a frame that was never labeled.
        """
        view = self._editor_index.view()
        view.flags.writeable = False
        return view

    def is_empty(self) -> bool:
        """Return whether no frame of the track has a label or a marker."""
        return not np.any(self._editor_index != NEVER_LABELED)

    def has_labels(self) -> bool:
        """Return whether any frame of the track has a label."""
        return bool(np.any(self._values != LabelValue.NONE))

    def runs(self, *, include_cleared: bool = False) -> list[LabelRun]:
        """Return the track's runs, in frame order.

        Args:
            include_cleared: Whether to include cleared runs, with the value NONE.
        """
        return list(self._iter_runs(self._values, self._editor_index, include_cleared))

    def blame(self, frame: int) -> LabelRun | None:
        """Return the run holding a frame, including a cleared run.

        Args:
            frame: The frame.

        Returns:
            The run, or None if the frame was never labeled.

        Raises:
            IndexError: If the frame is outside the video.
        """
        if not 0 <= frame < len(self._values):
            raise IndexError(f"frame {frame} is outside the video")
        runs = self.blame_range(frame, frame)
        return runs[0] if runs else None

    def blame_range(self, start: int, end: int) -> list[LabelRun]:
        """Return the runs that hold any frame of a range, including cleared runs.

        A run that extends past the range is returned whole.

        Args:
            start: The first frame, inclusive.
            end: The last frame, inclusive.

        Raises:
            IndexError: If the range is outside the video.
        """
        n = len(self._values)
        if not 0 <= start <= end < n:
            raise IndexError(f"frames {start}-{end} are outside the video")
        # NumPy's small integers overflow where one is added to them
        start, end = int(start), int(end)
        values = self._values
        index = self._editor_index
        # widen the window to the full runs that touch it
        lo = start
        while lo > 0 and values[lo - 1] == values[start] and index[lo - 1] == index[start]:
            lo -= 1
        hi = end
        while hi < n - 1 and values[hi + 1] == values[end] and index[hi + 1] == index[end]:
            hi += 1
        runs = self._iter_runs(values[lo : hi + 1], index[lo : hi + 1], True, offset=lo)
        return list(runs)

    def bouts(
        self,
        values: npt.NDArray[np.int8] | None = None,
        editor_index: npt.NDArray[np.int16] | None = None,
        *,
        include_cleared: bool = False,
    ) -> list[Bout]:
        """Return the track's bouts: maximal spans of one value, whatever their editors.

        Args:
            values: Values to use in place of the track's, such as filtered ones.
            editor_index: Editor indices to use in place of the track's.
            include_cleared: Whether to include cleared spans, with the value NONE.
        """
        values = self._values if values is None else values
        editor_index = self._editor_index if editor_index is None else editor_index
        labeled = editor_index != NEVER_LABELED
        # a cleared span and a never-labeled span both read NONE; tell them apart
        kind = np.where(labeled, values, np.int8(-2))
        starts, ends = run_bounds(kind)
        bouts: list[Bout] = []
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
            value = int(values[start])
            if not labeled[start]:
                continue
            if value == LabelValue.NONE and not include_cleared:
                continue
            codes = np.unique(editor_index[start : end + 1])
            bouts.append(
                Bout(
                    self._key.behavior,
                    self._key.identity,
                    start,
                    end,
                    LabelValue(value),
                    frozenset(self._editors[int(c)] for c in codes),
                )
            )
        return bouts

    def _iter_runs(
        self,
        values: npt.NDArray[np.int8],
        editor_index: npt.NDArray[np.int16],
        include_cleared: bool,
        *,
        offset: int = 0,
    ) -> Iterator[LabelRun]:
        """Yield the runs of a pair of arrays."""
        starts, ends = run_bounds(values, editor_index)
        behavior, identity = self._key.behavior, self._key.identity
        for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
            code = int(editor_index[start])
            if code == NEVER_LABELED:
                continue
            value = int(values[start])
            if value == LabelValue.NONE and not include_cleared:
                continue
            yield LabelRun(
                behavior,
                identity,
                start + offset,
                end + offset,
                LabelValue(value),
                self._editors[code],
            )

    # ---- mutation, for the owning document only ------------------------------------

    def _write(
        self,
        frames: npt.NDArray[np.bool_] | slice,
        values: npt.NDArray[np.int8] | int,
        editor_index: npt.NDArray[np.int16] | int,
    ) -> None:
        """Set values and editor indices on the selected frames, and drop the line cache."""
        self._values[frames] = values
        self._editor_index[frames] = editor_index
        self._encoded = None

    def _arrays(self) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.int16]]:
        """Return the writable arrays. The caller must drop the line cache if it writes."""
        return self._values, self._editor_index

    def _touch(self) -> None:
        """Drop the encoded line cache after a direct change to the arrays."""
        self._encoded = None

    def _copy(self, editors: EditorTable, key: TrackKey | None = None) -> AttributedTrack:
        """Return a copy that uses another editor table holding the same editors.

        Args:
            editors: The table of the document the copy belongs to. It must give every
                editor of this track the same index, as a copy of this track's table does.
            key: A new key for the copy, or None to keep this one.
        """
        copy = AttributedTrack(key or self._key, len(self._values), editors)
        copy._values[:] = self._values
        copy._editor_index[:] = self._editor_index
        if key is None:
            copy._encoded = self._encoded
        return copy
