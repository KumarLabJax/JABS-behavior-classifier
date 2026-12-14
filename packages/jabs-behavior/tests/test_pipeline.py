import numpy as np
import pytest

from jabs.behavior.events import ClassLabels
from jabs.behavior.postprocessing import (
    PostprocessingPipeline,
    enabled_stage_configs,
    stage_enabled,
)
from jabs.behavior.postprocessing.stages import BoutDurationFilterStage, BoutStitchingStage


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ({"stage_name": "A", "parameters": {}}, True),
        ({"stage_name": "A", "enabled": True, "parameters": {}}, True),
        ({"stage_name": "A", "enabled": False, "parameters": {}}, False),
    ],
    ids=["enabled_by_default", "enabled", "disabled"],
)
def test_stage_enabled(stage: dict, expected: bool) -> None:
    """A missing "enabled" key means the stage runs."""
    assert stage_enabled(stage) is expected


@pytest.mark.parametrize(
    ("config", "expected_count"),
    [
        ([], 0),
        ([{"stage_name": "A", "enabled": False, "parameters": {}}], 0),
        ([{"stage_name": "A", "enabled": True, "parameters": {}}], 1),
        ([{"stage_name": "A", "parameters": {}}], 1),
    ],
    ids=["empty", "disabled", "enabled", "enabled_by_default"],
)
def test_enabled_stage_configs(config: list[dict], expected_count: int) -> None:
    """Only enabled stages count; a missing "enabled" key defaults to enabled."""
    assert len(enabled_stage_configs(config)) == expected_count


def test_enabled_stage_configs_preserves_order_and_identity() -> None:
    """The filtered stages are the caller's own dicts, in configuration order."""
    first = {"stage_name": "A", "parameters": {}}
    skipped = {"stage_name": "B", "enabled": False, "parameters": {}}
    last = {"stage_name": "C", "enabled": True, "parameters": {}}

    result = enabled_stage_configs([first, skipped, last])

    assert [id(stage) for stage in result] == [id(first), id(last)]


class TestPostprocessingPipeline:
    """Tests for PostprocessingPipeline."""

    def test_constructor_empty_config(self):
        """Test constructor with empty config."""
        pipeline = PostprocessingPipeline([])
        assert len(pipeline._stages) == 0

    def test_constructor_single_stage(self):
        """Test constructor with single stage."""
        config = [{"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 5}}]
        pipeline = PostprocessingPipeline(config)

        assert len(pipeline._stages) == 1
        assert isinstance(pipeline._stages[0], BoutDurationFilterStage)
        assert pipeline._stages[0].config["min_duration"] == 5

    def test_constructor_multiple_stages(self):
        """Test constructor with multiple stages."""
        config = [
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 5}},
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 3}},
        ]
        pipeline = PostprocessingPipeline(config)

        assert len(pipeline._stages) == 2
        assert isinstance(pipeline._stages[0], BoutDurationFilterStage)
        assert isinstance(pipeline._stages[1], BoutStitchingStage)

    def test_constructor_unrecognized_stage(self):
        """Test that constructor raises error for unrecognized stage."""
        config = [{"stage_name": "NonExistentStage", "parameters": {}}]
        with pytest.raises(ValueError, match="Stage 'NonExistentStage' is not recognized"):
            PostprocessingPipeline(config)

    def test_constructor_stage_with_empty_param_dict(self):
        """Test constructor when stage config has no parameters (empty dict)."""
        config = [{"stage_name": "BoutDurationFilterStage", "parameters": {}}]

        with pytest.raises(ValueError):
            # Should fail because DurationFilter requires min_duration
            PostprocessingPipeline(config)

    def test_constructor_stage_with_none_param(self):
        """Test constructor when stage config has no parameters (None)."""
        config = [{"stage_name": "BoutDurationFilterStage", "parameters": None}]

        with pytest.raises(ValueError):
            # Should fail because DurationFilter requires min_duration
            PostprocessingPipeline(config)

    def test_run_empty_pipeline(self):
        """Test run with empty pipeline."""
        pipeline = PostprocessingPipeline([])
        classes = np.array(
            [
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )

        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)
        # Should remain unchanged
        np.testing.assert_array_equal(result, classes)

    def test_run_single_stage(self):
        """Test run with single stage."""
        config = [{"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 3}}]
        pipeline = PostprocessingPipeline(config)

        classes = np.array(
            [
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,  # Short bout (2)
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )

        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)

        # Short behavior bout should be removed
        expected = np.array([ClassLabels.NOT_BEHAVIOR] * 6)
        np.testing.assert_array_equal(result, expected)

    def test_run_multiple_stages_sequential(self):
        """Test that stages are applied sequentially."""
        config = [
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 2}},
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 5}},
        ]
        pipeline = PostprocessingPipeline(config)

        # Pattern: BEHAVIOR(2), NOT_BEHAVIOR(1), BEHAVIOR(2), NOT_BEHAVIOR(5)
        classes = np.array(
            [
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )

        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)

        # First, stitching should combine first two BEHAVIOR bouts -> BEHAVIOR(5)
        # Then, duration filter should keep it (duration >= 5)
        # Final: BEHAVIOR(5), NOT_BEHAVIOR(5)
        expected = np.array(
            [
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )
        np.testing.assert_array_equal(result, expected)

    def test_run_order_matters(self):
        """Test that stage order affects results."""
        # Apply duration stage first, then stitching
        config1 = [
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 4}},
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 2}},
        ]
        pipeline1 = PostprocessingPipeline(config1)

        # Apply stitching first, then duration stage
        config2 = [
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 2}},
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 4}},
        ]
        pipeline2 = PostprocessingPipeline(config2)

        # Pattern: NOT_BEHAVIOR(2), BEHAVIOR(2), NOT_BEHAVIOR(1), BEHAVIOR(2), NOT_BEHAVIOR(2)
        # Short BEHAVIOR bouts are NOT at boundaries so they can be removed
        classes = np.array(
            [
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )

        probabilities = np.full_like(classes, 0.5, dtype=float)
        result1 = pipeline1.run(classes, probabilities)
        result2 = pipeline2.run(classes, probabilities)

        # Pipeline 1: Duration filter removes both short BEHAVIOR bouts first
        # After removal, NOT_BEHAVIOR sections merge
        expected1 = np.array([ClassLabels.NOT_BEHAVIOR] * 9)

        # Pipeline 2: Stitching only removes NOT_BEHAVIOR bouts <= 2 that separate two
        # BEHAVIOR bouts, so only index 2 is removed. The leading (index 0) and trailing
        # (index 4) NOT_BEHAVIOR bouts are not gaps between bouts and are left alone.
        # Result after stitching: NOT_BEHAVIOR(2), BEHAVIOR(5), NOT_BEHAVIOR(2)
        # Duration filter: BEHAVIOR(5) >= 4, so nothing removed
        expected2 = np.array(
            [ClassLabels.NOT_BEHAVIOR] * 2
            + [ClassLabels.BEHAVIOR] * 5
            + [ClassLabels.NOT_BEHAVIOR] * 2
        )

        np.testing.assert_array_equal(result1, expected1)
        np.testing.assert_array_equal(result2, expected2)

    def test_run_empty_array(self):
        """Test run with empty array."""
        config = [
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 5}},
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 3}},
        ]
        pipeline = PostprocessingPipeline(config)

        classes = np.array([])
        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)

        assert len(result) == 0

    def test_run_all_same_state(self):
        """Test run with array of all same state."""
        config = [
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 5}},
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 3}},
        ]
        pipeline = PostprocessingPipeline(config)

        classes = np.array([ClassLabels.BEHAVIOR] * 10)
        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)

        # Should remain unchanged
        np.testing.assert_array_equal(result, classes)

    def test_run_complex_sequence(self):
        """Test run with complex sequence of behaviors."""
        config = [
            {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 2}},
            {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 4}},
        ]
        pipeline = PostprocessingPipeline(config)

        # Complex pattern
        classes = np.array(
            [
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,  # (3)
                ClassLabels.NOT_BEHAVIOR,  # gap (1)
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,  # (2)
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,  # gap (3)
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,  # (3)
                ClassLabels.NOT_BEHAVIOR,  # gap (1)
                ClassLabels.BEHAVIOR,
                ClassLabels.BEHAVIOR,  # (2)
                ClassLabels.NOT_BEHAVIOR,
                ClassLabels.NOT_BEHAVIOR,
            ]
        )

        probabilities = np.full_like(classes, 0.5, dtype=float)
        result = pipeline.run(classes, probabilities)

        # After stitching (removes NOT_BEHAVIOR bouts <= 2 that separate two BEHAVIOR bouts):
        # Removes indices [2, 6]:
        #   - Index 6 (NOT_BEHAVIOR(1)): merges surrounding BEHAVIORs → BEHAVIOR(6)
        #   - Index 2 (NOT_BEHAVIOR(1)): merges surrounding BEHAVIORs → BEHAVIOR(6)
        # Index 0 (first) and index 8 (last) are not gaps between two BEHAVIOR bouts and
        # index 4 (NOT_BEHAVIOR(3)) is longer than max_stitch_gap, so all three are kept.
        # Result: NOT_BEHAVIOR(2), BEHAVIOR(6), NOT_BEHAVIOR(3), BEHAVIOR(6), NOT_BEHAVIOR(2)
        # After duration filter (min 4): All BEHAVIOR bouts >= 4, so nothing removed
        expected = np.array(
            [ClassLabels.NOT_BEHAVIOR] * 2
            + [ClassLabels.BEHAVIOR] * 6
            + [ClassLabels.NOT_BEHAVIOR] * 3
            + [ClassLabels.BEHAVIOR] * 6
            + [ClassLabels.NOT_BEHAVIOR] * 2
        )
        np.testing.assert_array_equal(result, expected)

    def test_constructor_skips_disabled_stages(self):
        """A disabled stage is left out, and the pipeline reports only what it built."""
        config = [
            {
                "stage_name": "BoutDurationFilterStage",
                "enabled": False,
                "parameters": {"min_duration": 5},
            },
            {
                "stage_name": "BoutStitchingStage",
                "parameters": {"max_stitch_gap": 3},
            },
        ]
        pipeline = PostprocessingPipeline(config)

        assert len(pipeline.stages) == 1
        assert isinstance(pipeline.stages[0], BoutStitchingStage)
        assert enabled_stage_configs(config) == [config[1]]

    def test_constructor_preserves_stage_config(self):
        """Test that stage configurations are properly passed to stage."""
        config = [{"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 10}}]
        pipeline = PostprocessingPipeline(config)

        assert pipeline._stages[0].config["min_duration"] == 10

    def test_schema_validation_invalid_config(self):
        """Test that invalid config raises error."""
        # Missing required "stage_name"
        invalid_config = [{"parameters": {"min_duration": 5}}]
        with pytest.raises(
            ValueError, match="Invalid config for stage 0: 'stage_name' is a required property"
        ):
            PostprocessingPipeline(invalid_config)

        # Additional property not allowed
        invalid_config = [
            {
                "stage_name": "BoutDurationFilterStage",
                "parameters": {"min_duration": 5},
                "extra": 123,
            }
        ]
        with pytest.raises(
            ValueError, match="Invalid config for stage 0: Additional properties are not allowed"
        ):
            PostprocessingPipeline(invalid_config)
