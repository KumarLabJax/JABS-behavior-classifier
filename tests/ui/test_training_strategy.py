"""Tests for training-strategy helpers (no Qt required)."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from jabs.core.enums import CrossValidationGroupingStrategy

try:
    from jabs.ui.training_strategy import (
        BinaryTrainingStrategy,
        MultiClassTrainingStrategy,
    )

    SKIP_UI_TESTS = False
    SKIP_REASON = None
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


def test_binary_prepare_final_training_applies_behavior_settings():
    """The binary strategy sets the behavior name and settings the final fit needs.

    Cross-validation folds normally do this as a side effect, so a run with zero
    folds reached the final fit with the settings unset and raised
    "Project settings for classifier unset".
    """
    classifier = SimpleNamespace(behavior_name=None, set_project_settings=MagicMock())
    project = _project_with_postprocessing(evaluate=False, stages=[])
    strategy = BinaryTrainingStrategy(classifier, project, "Walk")

    strategy.prepare_final_training()

    assert classifier.behavior_name == "Walk"
    classifier.set_project_settings.assert_called_once_with(project, "Walk")


def test_multiclass_prepare_final_training_applies_captured_settings():
    """The multi-class strategy applies the settings it captured at construction."""
    settings = {"window_size": 5}
    classifier = SimpleNamespace(project_settings=settings, set_dict_settings=MagicMock())
    strategy = MultiClassTrainingStrategy(classifier, SimpleNamespace(), "Walk")

    strategy.prepare_final_training()

    classifier.set_dict_settings.assert_called_once_with(settings)


_STITCH_STAGE = {
    "stage_name": "BoutStitchingStage",
    "enabled": True,
    "parameters": {"max_stitch_gap": 3},
}


def _project_with_postprocessing(evaluate: bool, stages: list[dict]) -> SimpleNamespace:
    """Build a project stub whose settings manager answers the postprocessing reads."""
    return SimpleNamespace(
        settings_manager=SimpleNamespace(
            evaluate_postprocessing_in_cv=lambda _behavior: evaluate,
            postprocessing_config=lambda _behavior: stages,
        )
    )


def test_binary_strategy_reports_postprocessing_from_project_settings():
    """The binary strategy sources the decision itself rather than being told."""
    project = _project_with_postprocessing(evaluate=True, stages=[_STITCH_STAGE])
    strategy = BinaryTrainingStrategy(SimpleNamespace(), project, "Walk")

    assert strategy.evaluate_postprocessing is True
    assert strategy.postprocessing_stages == [_STITCH_STAGE]


def test_binary_strategy_omits_stages_when_evaluation_is_off():
    """With the behavior's flag off, nothing is reported even if stages exist."""
    project = _project_with_postprocessing(evaluate=False, stages=[_STITCH_STAGE])
    strategy = BinaryTrainingStrategy(SimpleNamespace(), project, "Walk")

    assert strategy.evaluate_postprocessing is False
    assert strategy.postprocessing_stages is None


def test_binary_strategy_drops_disabled_stages():
    """Only enabled stages are recorded, matching what the pipeline would run."""
    project = _project_with_postprocessing(
        evaluate=True,
        stages=[{"stage_name": "GapInterpolationStage", "enabled": False}, _STITCH_STAGE],
    )
    strategy = BinaryTrainingStrategy(SimpleNamespace(), project, "Walk")

    assert strategy.postprocessing_stages == [_STITCH_STAGE]


def test_binary_strategy_keeps_the_postprocessing_config_it_captured():
    """Editing the settings after the strategy is built changes neither CV nor the report."""
    stages = [dict(_STITCH_STAGE)]
    project = _project_with_postprocessing(evaluate=True, stages=stages)
    strategy = BinaryTrainingStrategy(SimpleNamespace(), project, "Walk")

    stages[0]["enabled"] = False
    stages.append({"stage_name": "GapInterpolationStage", "enabled": True})
    project.settings_manager.evaluate_postprocessing_in_cv = lambda _behavior: False

    assert strategy.evaluate_postprocessing is True
    assert strategy.postprocessing_config == [_STITCH_STAGE]
    assert strategy.postprocessing_stages == [_STITCH_STAGE]


def test_multiclass_strategy_never_requests_postprocessing():
    """Postprocessing is binary-only, so the multi-class strategy inherits the defaults.

    The strategy type is the mode check: this is what lets ``TrainingThread``
    stay mode-agnostic instead of re-deriving ``is_multiclass`` itself.
    """
    classifier = SimpleNamespace(project_settings={"window_size": 5})
    # even a project configured to evaluate must not pull multi-class in
    project = _project_with_postprocessing(evaluate=True, stages=[_STITCH_STAGE])
    strategy = MultiClassTrainingStrategy(classifier, project, "Walk")

    assert strategy.evaluate_postprocessing is False
    assert strategy.postprocessing_stages is None


def test_binary_report_counts_the_bouts_training_used() -> None:
    """They come with the features, so labels saved during training aren't counted."""
    project = _project_with_postprocessing(evaluate=False, stages=[])
    strategy = BinaryTrainingStrategy(SimpleNamespace(classifier_name="RF"), project, "Walk")

    report = strategy.build_report_data(
        features={
            "labels": np.array([1, 1, 0], dtype=np.int8),
            "bout_counts": {"Walk": (3, 4)},
        },
        cv_results=[],
        final_top_features=[],
        elapsed_ms=1,
        timestamp=datetime(2026, 12, 30),
        cv_grouping_strategy=CrossValidationGroupingStrategy.INDIVIDUAL,
        distance_unit="cm",
        settings={"window_size": 5},
    )

    assert (report.bouts_behavior, report.bouts_not_behavior) == (3, 4)
    assert (report.frames_behavior, report.frames_not_behavior) == (2, 1)
