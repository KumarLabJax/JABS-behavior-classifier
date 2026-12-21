"""Tests for the training data exporters' helpers."""

import numpy as np
import pandas as pd
import pytest

from jabs.project.export_training import _feature_columns


def test_feature_columns_maps_each_column() -> None:
    """Each column becomes one entry, keyed by its name, in column order."""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

    columns = _feature_columns(frame)

    assert list(columns) == ["a", "b"]
    np.testing.assert_array_equal(columns["b"], [3.0, 4.0])


def test_feature_columns_rejects_duplicate_names() -> None:
    """Duplicate column names raise instead of keeping only the last column."""
    frame = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["a", "b", "a"])

    with pytest.raises(ValueError, match=r"duplicate feature column names: \['a'\]"):
        _feature_columns(frame)
