"""Tests for excluded-video handling in leave-one-group-out cross-validation.

Excluded videos' rows may be part of the held-out test group but are never part
of a training fold.
"""

import numpy as np
import pandas as pd
import pytest

from jabs.classifier import classifier_utils


def _binary_logo_data():
    """Three groups (0, 1, 2), each with 25 positive and 25 negative labels.

    Each group individually meets the per-class LABEL_THRESHOLD (20), so every
    group is a valid test split when no groups are excluded.
    """
    groups = np.repeat([0, 1, 2], 50)
    labels = np.tile(np.array([1] * 25 + [0] * 25, dtype=np.int8), 3)
    n = len(labels)
    per_frame = pd.DataFrame({"f1": np.arange(n, dtype=float)})
    window = pd.DataFrame({"f2": np.arange(n, dtype=float)})
    return per_frame, window, labels, groups


def test_count_valid_logo_splits_without_exclusion():
    """All three groups are valid test splits when none are excluded."""
    _, _, labels, groups = _binary_logo_data()
    assert classifier_utils.count_valid_logo_splits(labels, groups) == 3


def test_count_valid_logo_splits_excluded_rows_drop_invalid_folds():
    """Excluding whole groups removes their rows from training folds.

    With groups 1 and 2 excluded, holding out group 0 leaves an empty training
    pool (its only other rows came from the excluded groups), so that fold is no
    longer valid; holding out group 1 or 2 still trains on group 0.
    """
    _, _, labels, groups = _binary_logo_data()
    excluded_rows = groups != 0
    assert (
        classifier_utils.count_valid_logo_splits(labels, groups, excluded_rows=excluded_rows) == 2
    )


def test_leave_one_group_out_excludes_rows_from_training_but_allows_test():
    """An excluded group never appears in a training fold but can be the holdout."""
    per_frame, window, labels, groups = _binary_logo_data()
    splits = list(
        classifier_utils.leave_one_group_out(
            per_frame, window, labels, groups, excluded_rows=groups == 2
        )
    )

    # the excluded group is still eligible as the held-out test group
    test_groups = {s["test_group"] for s in splits}
    assert 2 in test_groups

    # the excluded group's rows never appear in any training fold
    for split in splits:
        train_groups = set(np.unique(groups[split["training_idx"]]).tolist())
        assert 2 not in train_groups


def test_partly_excluded_group_trains_on_its_included_rows_only():
    """Only the excluded rows of a group are kept out of training; all of it is tested on."""
    per_frame, window, labels, groups = _binary_logo_data()
    # the second half of group 1, e.g. one of two videos from the same cage
    excluded_rows = np.zeros(len(groups), dtype=bool)
    excluded_rows[75:100] = True

    splits = {
        split["test_group"]: split
        for split in classifier_utils.leave_one_group_out(
            per_frame, window, labels, groups, excluded_rows=excluded_rows
        )
    }

    assert set(splits) == {0, 1, 2}
    np.testing.assert_array_equal(splits[1]["test_idx"], np.flatnonzero(groups == 1))
    for held_out in (0, 2):
        np.testing.assert_array_equal(
            np.sort(splits[held_out]["training_idx"]),
            np.flatnonzero((groups != held_out) & ~excluded_rows),
        )


def test_count_valid_logo_splits_ignores_excluded_rows_of_a_kept_group():
    """A fold whose training classes come only from excluded rows is not counted.

    With groups 0 and 2 excluded entirely and group 1's negative rows excluded, no fold
    has negative rows left to train on.
    """
    _, _, labels, groups = _binary_logo_data()
    excluded_rows = (groups != 1) | (labels == 0)
    assert (
        classifier_utils.count_valid_logo_splits(labels, groups, excluded_rows=excluded_rows) == 0
    )


def test_an_excluded_row_mask_of_another_length_is_refused() -> None:
    """A mask that doesn't have one entry per row would exclude the wrong rows."""
    per_frame, window, labels, groups = _binary_logo_data()
    short_mask = np.zeros(len(groups) - 1, dtype=bool)

    with pytest.raises(ValueError, match="excluded_rows has 149 entries for 150 rows"):
        classifier_utils.count_valid_logo_splits(labels, groups, excluded_rows=short_mask)
    with pytest.raises(ValueError, match="excluded_rows has 149 entries for 150 rows"):
        next(
            classifier_utils.leave_one_group_out(
                per_frame, window, labels, groups, excluded_rows=short_mask
            )
        )
