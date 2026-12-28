"""Tests for the training data exporters."""

from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import jabs.scripts.cli.cli as cli_module
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode, ClassifierType
from jabs.project import export_training_data, export_training_data_multiclass
from jabs.project.export_training import _feature_columns, _without_excluded_rows
from jabs.project.read_training import load_multiclass_training_data, load_training_data
from jabs.scripts.cli.cli import cli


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


def _project(tmp_path: Path, excluded: list[int]) -> MagicMock:
    """Build a Project-like mock with two labeled rows in each of three groups.

    Args:
        tmp_path: Project directory.
        excluded: Indices of the rows excluded from training.
    """
    shared = {
        "per_frame": pd.DataFrame({"feat_a": np.arange(6, dtype=np.float32)}),
        "window": pd.DataFrame({"feat_b": np.arange(6, dtype=np.float32) * 10}),
        "groups": np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
        "excluded_rows": np.isin(np.arange(6), excluded),
    }
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    group_mapping = {gid: {"video": f"vid_{gid}.mp4", "identity": 0} for gid in range(3)}

    project = MagicMock()
    project.dir = tmp_path
    project.get_labeled_features.return_value = ({**shared, "labels": labels}, group_mapping)
    project.get_multiclass_labeled_features.return_value = (
        {
            **shared,
            "labels_by_behavior": {MULTICLASS_NONE_BEHAVIOR: 1 - labels, "Walk": labels},
        },
        group_mapping,
    )
    project.settings_manager.behavior_names = ["Walk"]
    project.settings_manager.get_behavior.return_value = {"window_size": 5}
    project.get_project_defaults.return_value = {"window_size": 5}
    return project


def _export_binary(project: MagicMock) -> Path:
    """Export the mock project's "Walk" behavior."""
    return export_training_data(project, "Walk", frozenset(), ClassifierType.RANDOM_FOREST)


def _export_multiclass(project: MagicMock) -> Path:
    """Export the mock project as multi-class training data."""
    return export_training_data_multiclass(project, frozenset(), ClassifierType.RANDOM_FOREST)


_Export: TypeAlias = Callable[[MagicMock], Path]
_Load: TypeAlias = Callable[[Path], tuple[dict, dict]]

_EXPORTERS = pytest.mark.parametrize(
    ("export", "load"),
    [
        (_export_binary, load_training_data),
        (_export_multiclass, load_multiclass_training_data),
    ],
    ids=["binary", "multiclass"],
)


def _label_arrays(features: dict) -> list[np.ndarray]:
    """Return a loaded training file's label arrays, for either classifier mode."""
    if "labels_by_behavior" in features:
        return list(features["labels_by_behavior"].values())
    return [features["labels"]]


@_EXPORTERS
def test_export_leaves_out_videos_excluded_from_training(
    tmp_path: Path, export: _Export, load: _Load
) -> None:
    """Rows and groups of excluded videos are not written, and the other rows stay aligned."""
    features, group_mapping = load(export(_project(tmp_path, excluded=[2, 3])))

    np.testing.assert_array_equal(features["per_frame"]["feat_a"], [0, 1, 4, 5])
    np.testing.assert_array_equal(features["window"]["feat_b"], [0, 10, 40, 50])
    np.testing.assert_array_equal(features["groups"], [0, 0, 2, 2])
    for labels in _label_arrays(features):
        assert sorted(labels.tolist()) == [0, 0, 1, 1]
        assert labels[0] != labels[1]
    assert {info["video"] for info in group_mapping.values()} == {"vid_0.mp4", "vid_2.mp4"}


@_EXPORTERS
def test_export_keeps_the_included_rows_of_a_partly_excluded_group(
    tmp_path: Path, export: _Export, load: _Load
) -> None:
    """A group with excluded and included videos keeps only the included videos' rows."""
    features, group_mapping = load(export(_project(tmp_path, excluded=[3])))

    np.testing.assert_array_equal(features["per_frame"]["feat_a"], [0, 1, 2, 4, 5])
    np.testing.assert_array_equal(features["groups"], [0, 0, 1, 2, 2])
    assert len(group_mapping) == 3


@_EXPORTERS
def test_export_keeps_every_row_when_nothing_is_excluded(
    tmp_path: Path, export: _Export, load: _Load
) -> None:
    """A project with no excluded videos exports all of its labeled rows."""
    features, group_mapping = load(export(_project(tmp_path, excluded=[])))

    np.testing.assert_array_equal(features["per_frame"]["feat_a"], np.arange(6))
    np.testing.assert_array_equal(features["groups"], [0, 0, 1, 1, 2, 2])
    assert len(group_mapping) == 3


@_EXPORTERS
def test_export_refuses_when_every_labeled_video_is_excluded(
    tmp_path: Path, export: _Export, load: _Load
) -> None:
    """An export with no rows left to train on raises instead of writing an unusable file."""
    with pytest.raises(ValueError, match="excluded from training"):
        export(_project(tmp_path, excluded=list(range(6))))

    assert not list(tmp_path.glob("*.h5"))


@pytest.mark.parametrize("mode", list(ClassifierMode))
def test_cli_reports_an_export_with_nothing_to_train_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: ClassifierMode
) -> None:
    """``jabs-cli export-training`` reports the refusal as an error, not a traceback."""
    project = _project(tmp_path, excluded=list(range(6)))
    project.settings_manager.classifier_mode = mode
    project.settings = {"behavior": {"Walk": {}}}
    monkeypatch.setattr(cli_module, "Project", MagicMock(return_value=project))

    result = CliRunner().invoke(cli, ["export-training", str(tmp_path), "--behavior", "Walk"])

    assert result.exit_code == 1
    assert "Error: " in result.output
    assert "excluded from training" in result.output


def test_filtered_features_mark_none_of_their_rows_excluded(tmp_path: Path) -> None:
    """The returned mask has one entry per remaining row, so it can't misalign them."""
    project = _project(tmp_path, excluded=[2, 3])

    features, _ = _without_excluded_rows(*project.get_labeled_features("Walk"))

    np.testing.assert_array_equal(features["excluded_rows"], np.zeros(4, dtype=bool))
