"""Tests for BoutConfidenceFilterStage and multi-class behavior across stages."""

import numpy as np
import pytest

from jabs.behavior.events import ClassLabels
from jabs.behavior.postprocessing import PostprocessingPipeline
from jabs.behavior.postprocessing.stages import (
    BoutConfidenceFilterStage,
    BoutDurationFilterStage,
    BoutStitchingStage,
)


class TestBoutConfidenceFilterStage:
    """Validation and filtering tests for BoutConfidenceFilterStage."""

    def test_missing_and_invalid_min_mean_prob_rejected(self) -> None:
        """Reject missing, boolean, non-finite, or out-of-range min_mean_prob values."""
        with pytest.raises(ValueError, match="min_mean_prob must be specified"):
            BoutConfidenceFilterStage()

        for bad in (0.0, -0.2, 1.01, float("nan"), float("inf"), True, False, "0.85", None):
            with pytest.raises(ValueError, match=r"min_mean_prob must be a number in \(0\.0, 1\.0\]"):
                BoutConfidenceFilterStage(min_mean_prob=bad)

        stage = BoutConfidenceFilterStage(min_mean_prob=1)
        assert stage.config == {"min_mean_prob": 1.0}

    def test_binary_filtering_drops_low_mean_prob_and_preserves_minus_one(self) -> None:
        """Remove binary bouts below threshold while preserving -1 no-pose frames."""
        classes = np.array([-1, 0, 1, 1, 1, 0, 1, 1, 0], dtype=np.int8)
        probs = np.array([0.0, 0.2, 0.90, 0.85, 0.95, 0.3, 0.60, 0.80, 0.1], dtype=np.float32)

        stage = BoutConfidenceFilterStage(min_mean_prob=0.85)
        result = stage.apply(classes, probs)

        expected = np.array([-1, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
        np.testing.assert_array_equal(result, expected)

    def test_multiclass_filtering_uses_predicted_class_probability_column(self) -> None:
        """Score each multi-class bout using its own class probability column."""
        classes = np.array([-1, 0, 1, 1, 0, 2, 2, 0], dtype=np.int8)
        probs = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.8, 0.1, 0.1],
                [0.1, 0.90, 0.0],
                [0.1, 0.86, 0.04],
                [0.7, 0.2, 0.1],
                [0.2, 0.1, 0.70],
                [0.2, 0.1, 0.75],
                [0.9, 0.05, 0.05],
            ],
            dtype=np.float32,
        )

        stage = BoutConfidenceFilterStage(min_mean_prob=0.85)
        result = stage.apply(classes, probs)

        expected = np.array([-1, 0, 1, 1, 0, 0, 0, 0], dtype=np.int8)
        np.testing.assert_array_equal(result, expected)


class TestMulticlassStageSemantics:
    """Verify BoutDurationFilterStage, BoutStitchingStage, and Pipeline in multi-class mode."""

    def test_multiclass_duration_filter_sets_short_bouts_to_zero_without_bleeding(self) -> None:
        """Set short multi-class bouts to 0 without bleeding into -1 or neighbor classes."""
        classes = np.array([-1, 1, 1, 0, 1, 1, 1, 2, 0], dtype=np.int8)
        probs = np.full((len(classes), 3), 0.9, dtype=np.float32)
        probs[0] = 0.0

        stage = BoutDurationFilterStage(min_duration=3)
        result = stage.apply(classes, probs)

        expected = np.array([-1, 0, 0, 0, 1, 1, 1, 0, 0], dtype=np.int8)
        np.testing.assert_array_equal(result, expected)

    def test_multiclass_stitching_merges_only_same_class_gaps(self) -> None:
        """Stitch short 0 gaps between matching classes only, never across distinct classes."""
        classes = np.array([1, 1, 0, 1, 0, 2, 2], dtype=np.int8)
        probs = np.full((len(classes), 3), 0.9, dtype=np.float32)

        stage = BoutStitchingStage(max_stitch_gap=2)
        result = stage.apply(classes, probs)

        expected = np.array([1, 1, 1, 1, 0, 2, 2], dtype=np.int8)
        np.testing.assert_array_equal(result, expected)

    def test_option_b_multiclass_pipeline_combines_duration_and_confidence(self) -> None:
        """Combine duration and confidence stages on a 2-D multi-class sequence."""
        classes = np.array([-1, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 0], dtype=np.int8)
        probs = np.zeros((len(classes), 3), dtype=np.float32)
        probs[1:4, 1] = 0.92
        probs[5:8, 2] = 0.72
        probs[9:11, 1] = 0.95

        pipeline = PostprocessingPipeline(
            [
                {"stage_name": "BoutDurationFilterStage", "enabled": True, "parameters": {"min_duration": 3}},
                {"stage_name": "BoutConfidenceFilterStage", "enabled": True, "parameters": {"min_mean_prob": 0.85}},
            ]
        )
        result = pipeline.run(classes, probs)

        expected = np.array([-1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
        assert int(np.sum(result == ClassLabels.BEHAVIOR)) == 3
        np.testing.assert_array_equal(result, expected)
