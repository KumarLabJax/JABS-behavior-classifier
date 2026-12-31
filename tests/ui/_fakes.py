"""Shared test doubles for UI thread tests (TrainingThread, ClassifyThread).

The classifier and project test doubles diverge by which thread they support
(training vs. classification), so they remain separate classes. Co-locating
them here keeps test files focused on their assertions and provides a single
spot to extend the fakes as more UI thread tests are added.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pandas as pd

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    ClassifierMode,
    CrossValidationGroupingStrategy,
    ProjectDistanceUnit,
)
from jabs.io.labels import Editor, LabelDocument, TimelineAnnotation
from jabs.project import TimelineAnnotations, VideoLabels

# ---------------------------------------------------------------------------
# Classifier fakes
# ---------------------------------------------------------------------------


class FakeTrainingClassifier:
    """Minimal Classifier stand-in implementing the methods and attributes ``TrainingThread`` calls.

    Records ``train(...)`` calls for assertion; ``get_feature_importance`` and
    ``combine_data`` return deterministic placeholders.
    """

    def __init__(
        self,
        name: str = "random_forest",
        project_settings: dict | None = None,
    ) -> None:
        self.classifier_name = name
        self.project_settings = {} if project_settings is None else dict(project_settings)
        self.behavior_names: list[str] = ["Walk", "Run"]
        self.train_calls: list[dict] = []

    @staticmethod
    def combine_data(per_frame: pd.DataFrame, window: pd.DataFrame) -> pd.DataFrame:
        """Concatenate per-frame and window features side-by-side."""
        return pd.concat([per_frame, window], axis=1)

    def train(self, data: dict, random_seed: int | None = None) -> None:
        """Record the call payload and seed for later assertion."""
        call = dict(data)
        call["random_seed"] = random_seed
        self.train_calls.append(call)

    def set_project_settings(self, project, behavior: str | None = None) -> None:
        """Adopt the project's behavior-scoped settings, as the real classifier does."""
        self.behavior_name = behavior
        self.project_settings = dict(project.settings_manager.get_behavior(behavior))

    def set_dict_settings(self, settings: dict) -> None:
        """Adopt settings supplied directly as a dict."""
        self.project_settings = dict(settings)

    @staticmethod
    def get_feature_importance(limit: int = 20) -> list[tuple[str, float]]:
        """Return a placeholder feature-importance list capped at ``limit``."""
        return [("feat_a", 1.0)][:limit]

    def get_class_names(self) -> list[str]:
        """Return ``[MULTICLASS_NONE_BEHAVIOR, *behavior_names]`` for multi-class reporting."""
        return [MULTICLASS_NONE_BEHAVIOR, *self.behavior_names]


class FakeClassifyingClassifier:
    """Minimal Classifier stand-in implementing the methods and attributes ``ClassifyThread`` calls.

    ``predict_proba`` returns a fixed probability matrix shaped by ``multiclass``
    (binary: ``(n, 2)``; multi-class: ``(n, 3)``). ``derive_predictions`` argmax-es
    that matrix and zeroes out frames with no pose data.
    """

    def __init__(self, multiclass: bool = False) -> None:
        self._multiclass = multiclass
        self.project_settings: dict = {"window_size": 7}
        self.behavior_names: list[str] = ["Walk", "Run"]

    @staticmethod
    def combine_data(per_frame: pd.DataFrame, window: pd.DataFrame) -> pd.DataFrame:
        """Concatenate per-frame and window features side-by-side."""
        return pd.concat([per_frame, window], axis=1)

    def predict_proba(
        self,
        data: pd.DataFrame,
        frame_indexes: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.float32]:
        """Return a fixed probability matrix; zeroes rows with frame_indexes == -1."""
        n = len(data)
        if self._multiclass:
            probs = np.zeros((n, 3), dtype=np.float32)
            probs[:, 0] = 0.1
            probs[:, 1] = 0.7
            probs[:, 2] = 0.2
            probs[frame_indexes == -1] = 0.0
            return probs

        probs = np.zeros((n, 2), dtype=np.float32)
        probs[:, 0] = 0.2
        probs[:, 1] = 0.8
        return probs

    def derive_predictions(
        self,
        probabilities: npt.NDArray[np.float32],
    ) -> tuple[npt.NDArray[np.int8], npt.NDArray[np.float32]]:
        """Argmax-derived predictions and per-frame confidence, with -1 on empties."""
        predictions = np.argmax(probabilities, axis=1).astype(np.int8)
        confidence = probabilities[np.arange(len(probabilities)), predictions].astype(np.float32)
        predictions[confidence == 0] = -1
        return predictions, confidence

    @staticmethod
    def get_class_names() -> list[str]:
        """Return the ordered class names for multi-class persistence."""
        return [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]


# ---------------------------------------------------------------------------
# Project fakes
# ---------------------------------------------------------------------------


class FakeTrainingProject:
    """Minimal Project stand-in implementing the methods and attributes ``TrainingThread`` calls.

    Counts calls to ``get_labeled_features`` / ``get_multiclass_labeled_features``
    so tests can assert which mode path ran. ``save_classifier`` is a ``MagicMock``
    so call args can be checked.
    """

    _DEFAULT_BEHAVIOR_SETTINGS: ClassVar[dict] = {
        "window_size": 5,
        "balance_labels": False,
        "symmetric_behavior": False,
    }

    def __init__(
        self,
        tmp_path: Path,
        mode: ClassifierMode,
        binary_features: dict | None = None,
        multiclass_features: dict | None = None,
    ) -> None:
        self.project_paths = SimpleNamespace(training_log_dir=tmp_path)
        self.feature_manager = SimpleNamespace(distance_unit=ProjectDistanceUnit.PIXEL)
        self.session_tracker = SimpleNamespace(classifier_trained=MagicMock())
        self.settings_manager = SimpleNamespace(
            classifier_mode=mode,
            cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
            cv_grouping_regex="",
            get_behavior=lambda _behavior: dict(self._DEFAULT_BEHAVIOR_SETTINGS),
            is_video_excluded=lambda _video: False,
            postprocessing_config=lambda _behavior: [],
            evaluate_postprocessing_in_cv=lambda _behavior: False,
        )
        self._binary_features = binary_features
        self._multiclass_features = multiclass_features
        self.binary_calls = 0
        self.multiclass_calls = 0
        self.save_classifier = MagicMock()
        # every label counts toward training
        self.training_label_filter = None

    def is_trainable(self, video: str) -> bool:
        """Every video of the fake project is usable and included in training."""
        return not self.settings_manager.is_video_excluded(video)

    def get_project_defaults(self) -> dict:
        """Return the default project settings used when classifier has none."""
        return dict(self._DEFAULT_BEHAVIOR_SETTINGS)

    def get_labeled_features(
        self,
        behavior: str,
        progress_callable=None,
        should_terminate_callable=None,
    ) -> tuple[dict, dict]:
        """Return the binary feature payload and a single-identity group mapping."""
        self.binary_calls += 1
        if should_terminate_callable is not None:
            should_terminate_callable()
        if progress_callable is not None:
            progress_callable()
        features = {"bout_counts": {behavior: (3, 4)}, **self._binary_features}
        return features, {0: {"video": "video.avi", "identity": 0}}

    def get_multiclass_labeled_features(
        self,
        progress_callable=None,
        should_terminate_callable=None,
        grouping_strategy=None,
        behavior_settings=None,
    ) -> tuple[dict, dict]:
        """Return the multi-class feature payload and an empty group mapping."""
        self.multiclass_calls += 1
        if should_terminate_callable is not None:
            should_terminate_callable()
        if progress_callable is not None:
            progress_callable()
        # one bout of every class
        features = {"bout_counts": defaultdict(lambda: (1, 0)), **self._multiclass_features}
        return features, {}


class FakeClassifyingProject:
    """Minimal Project stand-in implementing the methods and attributes ``ClassifyThread`` calls.

    ``save_predictions`` is a ``MagicMock`` so tests can assert how predictions
    were persisted; ``load_pose_est`` returns a fixed five-frame pose stand-in.
    """

    def __init__(self, mode: ClassifierMode) -> None:
        self.settings_manager = SimpleNamespace(
            classifier_mode=mode,
            get_behavior=lambda _behavior: {"window_size": 5, "postprocessing": []},
            postprocessing_config=lambda _behavior: [],
            evaluate_postprocessing_in_cv=lambda _behavior: False,
        )
        self.feature_manager = SimpleNamespace(distance_unit=ProjectDistanceUnit.PIXEL)
        self.video_manager = SimpleNamespace(
            videos=["video.avi"],
            video_path=lambda _video: "video.avi",
            num_videos=1,
        )
        self.feature_dir = "feature_dir"
        self.cache_format = "hdf5"
        self.save_predictions = MagicMock()
        self._pose = SimpleNamespace(
            identities=[0],
            num_identities=1,
            num_frames=5,
            fps=30,
            capabilities=frozenset(),
            pose_file=Path("video_pose.h5"),
        )

        self.unusable_videos: dict[str, str] = {}

    def is_usable(self, video: str) -> bool:
        """Return whether the video is usable (not in ``unusable_videos``)."""
        return video not in self.unusable_videos

    def load_pose_est(self, _video_path) -> SimpleNamespace:
        """Return the fixed pose-estimation stand-in."""
        return self._pose

    @staticmethod
    def get_project_defaults() -> dict:
        """Return the default project settings used when classifier has none."""
        return {"window_size": 9}


# ---------------------------------------------------------------------------
# IdentityFeatures factory
# ---------------------------------------------------------------------------


def make_fake_identity_features() -> type:
    """Return a fresh ``IdentityFeatures`` stand-in class with isolated state.

    Tests typically ``monkeypatch.setattr(..., make_fake_identity_features())``
    onto the production import site. Each call returns a fresh class so the
    ``op_settings_seen`` record does not leak between tests.

    The returned class exposes the same surface ``ClassifyThread`` uses:
    ``__init__(*args, **kwargs)`` records the ``op_settings`` kwarg, and
    ``get_features(window_size)`` returns a fixed 5-frame feature payload.
    """

    class FakeIdentityFeatures:
        op_settings_seen: list[dict] = []  # noqa: RUF012 - per-class fresh state

        def __init__(self, *_args, **kwargs) -> None:
            self.__class__.op_settings_seen.append(kwargs.get("op_settings", {}))

        @staticmethod
        def get_features(_window_size: int) -> dict:
            return {
                "per_frame": {"a": np.arange(5, dtype=np.float32)},
                "window": {"b": np.arange(5, dtype=np.float32)},
                "frame_indexes": np.arange(5, dtype=np.intp),
            }

    return FakeIdentityFeatures


def labels_holding(annotations: TimelineAnnotations) -> VideoLabels:
    """Return a video's labels whose timeline annotations are the given instance."""
    labels = VideoLabels("vid.mp4", 1000, editor=Editor("tester"))
    labels._annotations = annotations
    return labels


def label_document_from_stub(
    video: str, data: dict | None, num_frames: int = 1000
) -> LabelDocument | None:
    """Return a label document holding the timeline annotations of a stub dict, or None.

    Stub projects in the UI tests describe a video's annotations as
    ``{"annotations": [{"start": ..., "end": ..., "tag": ..., ...}]}``; this gives them
    the color and id a saved annotation always has.

    Args:
        video: The video the labels belong to.
        data: The stub dict, or None for a video without labels.
        num_frames: The number of frames in the video.
    """
    if data is None:
        return None
    document = LabelDocument.new(video, num_frames)
    for i, entry in enumerate(data.get("annotations", [])):
        document.upsert_annotation(
            TimelineAnnotation(
                id=f"annotation-{i}",
                start=entry["start"],
                end=entry["end"],
                tag=entry["tag"],
                color=entry.get("color", "#FF0000"),
                identity=entry.get("identity"),
                description=entry.get("description"),
            ),
            Editor("tester"),
        )
    return document
