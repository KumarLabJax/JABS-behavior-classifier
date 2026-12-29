"""Tests for binary-project handling in ``jabs.scripts.cli.cross_validation``."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import jabs.scripts.cli.cross_validation as cv_module
from jabs.classifier import Classifier
from jabs.core.enums import (
    ClassifierMode,
    ClassifierType,
    CrossValidationGroupingStrategy,
    ProjectDistanceUnit,
)
from jabs.project.track_labels import TrackLabels

VIDEOS = ["cage_1_a.avi", "cage_1_b.avi", "cage_2_a.avi", "cage_3_a.avi"]
EXCLUDED_VIDEO = "cage_1_b.avi"
ROWS_PER_CLASS = 25
SETTINGS = {"window_size": 5, "balance_labels": False, "symmetric_behavior": False}


@pytest.fixture
def project() -> mock.MagicMock:
    """A binary Project-like mock whose first cage has an included and an excluded video.

    The ``row`` feature holds each row's index, so a test can tell which rows a
    classifier was trained on.
    """
    n_rows = len(VIDEOS) * 2 * ROWS_PER_CLASS
    video_labels = np.repeat(
        [TrackLabels.Label.NOT_BEHAVIOR, TrackLabels.Label.BEHAVIOR], ROWS_PER_CLASS
    )
    row_videos = np.repeat(VIDEOS, 2 * ROWS_PER_CLASS)
    features = {
        "per_frame": pd.DataFrame({"row": np.arange(n_rows, dtype=np.float32)}),
        "window": pd.DataFrame({"signal": np.tile(video_labels, len(VIDEOS)).astype(np.float32)}),
        "labels": np.tile(video_labels, len(VIDEOS)).astype(np.int8),
        "groups": np.repeat([0, 0, 1, 2], 2 * ROWS_PER_CLASS),
        "excluded_rows": row_videos == EXCLUDED_VIDEO,
    }
    group_mapping = {
        gid: {"video": None, "identity": None, "label": f"cage_{gid + 1}"} for gid in range(3)
    }

    fake = mock.MagicMock()
    fake.settings_manager = SimpleNamespace(
        classifier_mode=ClassifierMode.BINARY,
        behavior_names=["Walk"],
        cv_grouping_strategy=CrossValidationGroupingStrategy.FILENAME_PATTERN,
        cv_grouping_regex=r"cage_\d+",
        get_behavior=lambda _behavior: dict(SETTINGS),
        evaluate_postprocessing_in_cv=lambda _behavior: False,
        is_video_excluded=lambda video: video == EXCLUDED_VIDEO,
    )
    fake.get_project_defaults.return_value = dict(SETTINGS)
    fake.get_labeled_features.return_value = (features, group_mapping)
    fake.counts.return_value = {
        video: {0: {"unfragmented_bout_counts": (2, 3)}} for video in VIDEOS
    }
    fake.feature_manager.distance_unit = ProjectDistanceUnit.CM
    return fake


def test_excluded_video_is_never_trained_on_or_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project: mock.MagicMock
) -> None:
    """An excluded video is tested on, but left out of every fit and the reported counts."""
    project_cls = mock.MagicMock(return_value=project)
    project_cls.is_valid_project_directory.return_value = True
    monkeypatch.setattr(cv_module, "Project", project_cls)
    report = tmp_path / "report.json"

    with mock.patch.object(
        Classifier, "train", autospec=True, side_effect=Classifier.train
    ) as train_spy:
        cv_module.run_cross_validation(
            project_dir=tmp_path,
            behavior="Walk",
            classifier_type=ClassifierType.RANDOM_FOREST,
            grouping_strategy=None,
            k=0,
            report_file=report,
        )

    rows_per_video = 2 * ROWS_PER_CLASS
    excluded_rows = set(range(rows_per_video, 2 * rows_per_video))
    trained_on = [set(call.args[1]["training_data"]["row"]) for call in train_spy.call_args_list]
    assert len(trained_on) == 4  # one fold per cage, then the final fit
    assert all(not rows & excluded_rows for rows in trained_on)
    assert trained_on[-1] == set(range(4 * rows_per_video)) - excluded_rows

    data = json.loads(report.read_text())
    assert data["frames_behavior"] == 3 * ROWS_PER_CLASS
    assert data["frames_not_behavior"] == 3 * ROWS_PER_CLASS
    assert data["bouts_behavior"] == 3 * 2
    assert data["bouts_not_behavior"] == 3 * 3
