"""Guarded BALE label edits (``jabs.bale.relabel_guard``)."""

import pytest

from jabs.bale.relabel_guard import split_gap_frames


@pytest.mark.parametrize(
    ("split_frame", "expected"),
    [(20, (19, 21)), (11, (11, 12)), (10, (11, 11)), (29, (28, 29)), (30, (29, 29))],
    ids=["middle", "next-to-start", "at-start", "next-to-end", "at-end"],
)
def test_split_gap_frames(split_frame: int, expected: tuple[int, int]) -> None:
    """The gap is the split frame and its neighbors, off the bout's first and last frames."""
    assert split_gap_frames(10, 30, split_frame) == expected
