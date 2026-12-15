"""Tests for :func:`jabs.core.utils.contiguous_true_runs`."""

import itertools

import numpy as np
import pytest

from jabs.core.utils import contiguous_true_runs, dilate_mask, merge_runs, runs_to_mask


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


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([], []),
        ([(5, 9), (0, 2)], [(0, 2), (5, 9)]),
        ([(0, 2), (3, 5)], [(0, 5)]),
        ([(0, 5), (2, 3)], [(0, 5)]),
        ([(0, 4), (3, 8), (10, 12)], [(0, 8), (10, 12)]),
        ([(7, 3), (1, 1)], [(1, 1)]),
    ],
    ids=["empty", "sorted", "adjacent", "contained", "overlapping", "inverted-ignored"],
)
def test_merge_runs(runs: list[tuple[int, int]], expected: list[tuple[int, int]]) -> None:
    """Overlapping and adjacent ranges merge; inverted ones are dropped."""
    assert merge_runs(runs) == expected


def test_runs_to_mask_round_trips_with_contiguous_true_runs() -> None:
    """runs_to_mask is the inverse of contiguous_true_runs."""
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    np.testing.assert_array_equal(runs_to_mask(contiguous_true_runs(mask), mask.size), mask)


def test_runs_to_mask_clips_to_the_mask() -> None:
    """Ranges past either end are clipped; a negative length gives an empty mask."""
    np.testing.assert_array_equal(
        runs_to_mask([(-3, 1), (4, 99), (8, 6)], 6), [True, True, False, False, True, True]
    )
    assert runs_to_mask([(0, 3)], -1).size == 0


def test_dilate_mask() -> None:
    """Each run grows by pad frames on each side, within the mask."""
    mask = np.array([0, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    np.testing.assert_array_equal(
        dilate_mask(mask, 2), [False, True, True, True, True, True, True, True, True]
    )


@pytest.mark.parametrize(
    ("mask", "pad", "expected"),
    [
        ([0, 1, 0], 2, [True, True, True]),
        ([1, 0, 0], 6, [True, True, True]),
        ([1], 6, [True]),
        ([0, 0, 0, 0, 1], 2, [False, False, True, True, True]),
    ],
    ids=["kernel-longer-than-mask", "run-at-start", "one-frame", "kernel-equals-mask"],
)
def test_dilate_mask_keeps_the_length_of_a_short_mask(
    mask: list[int], pad: int, expected: list[bool]
) -> None:
    """A mask shorter than the 2 * pad + 1 kernel keeps its length."""
    result = dilate_mask(np.array(mask, dtype=bool), pad)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("mask", "pad"),
    [
        (np.array([0, 1, 0], dtype=bool), 0),
        (np.zeros(0, dtype=bool), 2),
        (np.zeros(4, dtype=bool), 2),
    ],
    ids=["no-pad", "empty", "no-runs"],
)
def test_dilate_mask_returns_the_mask_when_nothing_to_do(mask: np.ndarray, pad: int) -> None:
    """With nothing to dilate, the same array is returned."""
    assert dilate_mask(mask, pad) is mask
