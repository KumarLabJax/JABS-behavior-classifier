"""Tests for :func:`jabs.core.utils.contiguous_true_runs`."""

import itertools

import numpy as np
import pytest

from jabs.core.utils import contiguous_true_runs


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([], []),
        ([False, False, False], []),
        ([True], [(0, 0)]),
        ([False, True, False], [(1, 1)]),
        ([True, True, True], [(0, 2)]),
        ([True, True, False, True], [(0, 1), (3, 3)]),
        ([False, True, True, False, False, True], [(1, 2), (5, 5)]),
        ([True, False, True, False, True], [(0, 0), (2, 2), (4, 4)]),
    ],
    ids=[
        "empty",
        "all-false",
        "single-frame",
        "interior-single",
        "all-true",
        "run-at-both-ends",
        "leading-and-trailing-gap",
        "alternating",
    ],
)
def test_contiguous_true_runs(mask: list[bool], expected: list[tuple[int, int]]) -> None:
    """Each contiguous run of True is reported as one inclusive (start, end) pair."""
    assert contiguous_true_runs(np.array(mask, dtype=bool)) == expected


def test_runs_are_inclusive_and_cover_every_true_frame() -> None:
    """The runs reconstruct the mask exactly, and none of them are adjacent."""
    rng = np.random.default_rng(seed=42)
    mask = rng.random(500) < 0.4

    runs = contiguous_true_runs(mask)

    rebuilt = np.zeros_like(mask)
    for start, end in runs:
        # end is inclusive, so the slice needs the + 1
        rebuilt[start : end + 1] = True
    assert np.array_equal(rebuilt, mask)
    # runs are maximal: no two of them are adjacent or overlapping
    assert all(nxt[0] > cur[1] + 1 for cur, nxt in itertools.pairwise(runs))


def test_accepts_non_bool_input() -> None:
    """Any array-like that converts to bool is accepted, not just a bool array."""
    assert contiguous_true_runs(np.array([0, 1, 1, 0, 2])) == [(1, 2), (4, 4)]
    assert contiguous_true_runs([0.0, 1.5, 0.0]) == [(1, 1)]


def test_returns_python_ints() -> None:
    """Indices come back as Python ints, so they are JSON serializable."""
    ((start, end),) = contiguous_true_runs(np.array([False, True, True]))
    assert type(start) is int
    assert type(end) is int


def test_rejects_multidimensional_mask() -> None:
    """A mask that is not per-frame is a caller error, not something to flatten."""
    with pytest.raises(ValueError, match="1-D mask"):
        contiguous_true_runs(np.ones((2, 3), dtype=bool))
