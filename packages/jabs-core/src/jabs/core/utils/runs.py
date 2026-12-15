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

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

__all__ = ["contiguous_true_runs", "dilate_mask", "merge_runs", "runs_to_mask"]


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


def merge_runs(runs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent inclusive ``(start, end)`` frame ranges.

    Args:
        runs: Inclusive ``(start, end)`` frame ranges, in any order. Inverted
            ranges with ``start > end`` are ignored.

    Returns:
        Sorted, disjoint, non-adjacent inclusive ``(start, end)`` ranges.
    """
    ordered = sorted((int(s), int(e)) for s, e in runs if int(s) <= int(e))
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def runs_to_mask(runs: Sequence[tuple[int, int]], n_frames: int) -> npt.NDArray[np.bool_]:
    """Return a per-frame mask that is ``True`` inside the given inclusive ranges.

    The inverse of :func:`contiguous_true_runs`. Ranges are clipped to the mask.

    Args:
        runs: Inclusive ``(start, end)`` frame ranges.
        n_frames: Length of the mask; a negative length gives an empty mask.

    Returns:
        A bool array of length ``n_frames``.
    """
    mask = np.zeros(max(0, int(n_frames)), dtype=bool)
    for s, e in runs:
        lo = max(0, int(s))
        hi = min(n_frames, int(e) + 1)
        if hi > lo:
            mask[lo:hi] = True
    return mask


def dilate_mask(mask: npt.NDArray[np.bool_], pad: int) -> npt.NDArray[np.bool_]:
    """Grow each run of ``True`` in a per-frame mask by ``pad`` frames on each side.

    Args:
        mask: One-dimensional bool mask.
        pad: Frames to add on each side of every run.

    Returns:
        The dilated mask, the same length as ``mask``; ``mask`` itself when there
        is nothing to dilate (``pad <= 0``, an empty mask, or no ``True`` value).
    """
    if pad <= 0 or mask.size == 0 or not np.any(mask):
        return mask
    kernel = np.ones(2 * pad + 1, dtype=np.int32)
    # mode="same" returns the longer input's length, so a mask shorter than the
    # kernel would grow; the centered slice of the full convolution never does.
    counts = np.convolve(mask.astype(np.int32, copy=False), kernel, mode="full")
    return counts[pad : pad + mask.size] > 0
