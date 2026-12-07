"""Run-length helpers for per-frame boolean masks.

Per-frame work all over JABS - predicted bouts, search hits, trim suggestions -
reduces to the same question: which stretches of frames satisfy some condition?
The answer is always a list of inclusive ``(start, end)`` frame ranges, and the
numpy idiom that produces it is fiddly enough (pad, diff, shift the ends by one)
that every hand-written copy is a chance to get the boundaries wrong.

Keeping the rule here gives those callers one definition to share, so a run can
not be computed one way in one module and another way in the next.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["contiguous_true_runs"]


def contiguous_true_runs(mask: npt.ArrayLike) -> list[tuple[int, int]]:
    """Return the inclusive index ranges of each contiguous run of ``True`` in ``mask``.

    Args:
        mask: One-dimensional per-frame mask. Any dtype that converts to bool is
            accepted, so an integer mask of 0/1 works as well as a bool array.

    Returns:
        One ``(start, end)`` pair per run, in increasing order of ``start``. Both
        ends are inclusive, so a run of a single ``True`` has ``end == start`` and
        a run spans ``end - start + 1`` frames. An empty mask, or one with no
        ``True`` value, yields an empty list. The indices are Python ``int`` s, so
        they are directly usable as slice bounds and are JSON serializable.

    Raises:
        ValueError: If ``mask`` is not one-dimensional.
    """
    flags = np.asarray(mask, dtype=bool)
    if flags.ndim != 1:
        raise ValueError(f"Expected a 1-D mask, got an array with shape {flags.shape}")
    if flags.size == 0:
        return []

    # pad with False at both ends so a run touching either end still produces a
    # rising and a falling edge in the difference
    padded = np.empty(flags.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = flags

    edges = np.diff(padded)
    # padded[i] == mask[i - 1], so a rising edge at i starts a run at mask index i
    # and a falling edge at i ends one at mask index i - 1
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]
