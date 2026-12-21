"""Tests for jabs.behavior.tables.bouts."""

import numpy as np
import pytest

from jabs.behavior.tables import FrameDistances, identity_bouts, validate_classes


def test_identity_bouts_one_row_per_run() -> None:
    """Every run of a class is a row, covering the whole video."""
    classes = np.array([-1, -1, 0, 1, 1, 1, 0, 0], dtype=np.int8)

    columns = identity_bouts(classes)

    assert list(columns) == ["start", "duration", "is_behavior"]
    np.testing.assert_array_equal(columns["start"], [0, 2, 3, 6])
    np.testing.assert_array_equal(columns["duration"], [2, 1, 3, 2])
    np.testing.assert_array_equal(columns["is_behavior"], [-1, 0, 1, 0])


def test_identity_bouts_empty() -> None:
    """No frames means no rows."""
    columns = identity_bouts(np.array([], dtype=np.int8))

    assert all(len(values) == 0 for values in columns.values())


def test_identity_bouts_distances() -> None:
    """With distances, each row holds the distance traveled during it."""
    classes = np.array([0, 0, 1, 1, 1])
    distances = FrameDistances(
        distance=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        distance_threshold=np.array([0.0, 0.0, 3.0, 0.0, 5.0]),
        distance_seg=None,
    )

    columns = identity_bouts(classes, distances)

    np.testing.assert_allclose(columns["distance"], [3.0, 12.0])
    np.testing.assert_allclose(columns["distance_threshold"], [0.0, 8.0])
    assert np.isnan(columns["distance_seg"]).all()


def test_identity_bouts_distance_length_mismatch() -> None:
    """Distances must cover the same frames as the classes."""
    distances = FrameDistances(np.zeros(2), np.zeros(2), None)

    with pytest.raises(ValueError, match="distances cover 2 frames"):
        identity_bouts(np.zeros(3, dtype=int), distances)


@pytest.mark.parametrize(
    ("classes", "match"),
    [
        (np.zeros((2, 3), dtype=int), "one-dimensional"),
        (np.array([0, 1, 2]), "binary predictions"),
    ],
    ids=["two-dimensional", "multi-class"],
)
def test_validate_classes_rejects(classes: np.ndarray, match: str) -> None:
    """Only one-dimensional binary predictions are accepted."""
    with pytest.raises(ValueError, match=match):
        validate_classes(classes)
