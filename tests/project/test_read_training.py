"""Tests for loading binary training data exported by ``export_training_data``.

The file format itself is tested with :mod:`jabs.io.training_data` in jabs-io.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from jabs.core.enums import ClassifierType
from jabs.feature_extraction import FEATURE_VERSION
from jabs.project import export_training_data
from jabs.project.read_training import load_training_data


def _make_binary_project(tmp_path: Path, group_mapping: dict[int, dict]) -> MagicMock:
    """Build a minimal Project-like mock for binary export tests."""
    n_rows = 2 * len(group_mapping)
    features = {
        "per_frame": pd.DataFrame({"feat_a": np.arange(n_rows, dtype=np.float32)}),
        "window": pd.DataFrame({"feat_b": np.arange(n_rows, dtype=np.float32) * 0.1}),
        "labels": np.tile(np.array([1, 0], dtype=np.int8), len(group_mapping)),
        "groups": np.repeat(np.array(sorted(group_mapping), dtype=np.int32), 2),
    }

    project = MagicMock()
    project.dir = tmp_path
    project.get_labeled_features.return_value = (features, group_mapping)
    settings = {"window_size": 5, "balance_labels": False}
    project.settings_manager = SimpleNamespace(get_behavior=lambda _: settings)
    return project


def test_load_training_data_returns_feature_frames(tmp_path: Path) -> None:
    """The exported feature matrices load back as DataFrames with the same columns."""
    project = _make_binary_project(tmp_path, {0: {"video": "vid_a.mp4", "identity": 0}})
    out = export_training_data(project, "Walk", frozenset(), ClassifierType.RANDOM_FOREST)

    features, _ = load_training_data(out)

    exported, _ = project.get_labeled_features.return_value
    pd.testing.assert_frame_equal(features["per_frame"], exported["per_frame"])
    pd.testing.assert_frame_equal(features["window"], exported["window"])


def test_load_training_data_feature_version_is_current_for_new_exports(tmp_path: Path) -> None:
    """A fresh export records the current FEATURE_VERSION."""
    project = _make_binary_project(tmp_path, {0: {"video": "vid_a.mp4", "identity": 0}})
    out = export_training_data(project, "Walk", frozenset(), ClassifierType.RANDOM_FOREST)

    features, _ = load_training_data(out)

    assert features["feature_version"] == FEATURE_VERSION
