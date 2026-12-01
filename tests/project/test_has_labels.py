"""Tests for the shared "does this video hold any labels" predicate."""

import pytest

from jabs.project import has_labels


def _counts(
    fragmented_frames: tuple[int, int],
    unfragmented_frames: tuple[int, int],
) -> dict[str, tuple[int, int]]:
    """Build one identity's entry in a ``Project.load_counts`` result.

    Args:
        fragmented_frames: ``(behavior, not behavior)`` frame counts with the
            frames an identity is absent from removed.
        unfragmented_frames: ``(behavior, not behavior)`` frame counts as labeled.

    Returns:
        The four count tuples ``load_counts`` reports for one identity. Bout
        counts are derived from the frame counts: one bout per labeled class.
    """
    return {
        "fragmented_frame_counts": fragmented_frames,
        "fragmented_bout_counts": tuple(1 if n else 0 for n in fragmented_frames),
        "unfragmented_frame_counts": unfragmented_frames,
        "unfragmented_bout_counts": tuple(1 if n else 0 for n in unfragmented_frames),
    }


def test_has_labels_empty_counts() -> None:
    """A video with no annotation document reports no labels."""
    assert has_labels({}) is False


def test_has_labels_all_zero() -> None:
    """An identity present in the document but with no labeled frames counts as unlabeled."""
    assert has_labels({0: _counts((0, 0), (0, 0))}) is False


@pytest.mark.parametrize(
    ("unfragmented_frames", "expected"),
    [((10, 0), True), ((0, 10), True), ((3, 4), True), ((0, 0), False)],
    ids=["behavior-only", "not-behavior-only", "both", "neither"],
)
def test_has_labels_counts_either_class(
    unfragmented_frames: tuple[int, int], expected: bool
) -> None:
    """Labels of either class count: a not-behavior label is still a label."""
    assert has_labels({0: _counts(unfragmented_frames, unfragmented_frames)}) is expected


def test_has_labels_any_identity() -> None:
    """One labeled identity is enough, whichever identity it is."""
    counts = {0: _counts((0, 0), (0, 0)), 1: _counts((5, 0), (5, 0))}
    assert has_labels(counts) is True


def test_has_labels_ignores_identity_dropout() -> None:
    """Labels that fall entirely on frames the identity is absent from still count.

    Those frames are removed from the fragmented counts but not the unfragmented
    ones, and the user did label them, so the video is not unlabeled.
    """
    assert has_labels({0: _counts((0, 0), (10, 0))}) is True
