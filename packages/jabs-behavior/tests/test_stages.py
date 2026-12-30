from dataclasses import FrozenInstanceError

import pytest

from jabs.behavior.postprocessing.stages import (
    BoutDurationFilterStage,
    BoutStitchingStage,
    GapInterpolationStage,
    PostprocessingStage,
    stage_registry,
)
from jabs.behavior.postprocessing.stages.postprocessing_stage import KwargHelp, StageHelp

"""Tests for the PostprocessingStage infrastructure (registry, base classes, help system).

Individual stage implementations are tested in their own dedicated test files.
"""


class TestStageRegistry:
    """Tests for filter_registry function."""

    def test_registry_contains_duration_stage(self):
        """Test that registry contains duration stage."""
        registry = stage_registry()
        assert "BoutDurationFilterStage" in registry
        assert registry["BoutDurationFilterStage"] == BoutDurationFilterStage

    def test_registry_contains_stitching_stage(self):
        """Test that registry contains stitching stage."""
        registry = stage_registry()
        assert "BoutStitchingStage" in registry
        assert registry["BoutStitchingStage"] == BoutStitchingStage

    def test_registry_contains_interpolation_stage(self):
        """Test that registry contains interpolation stage."""
        registry = stage_registry()
        assert "GapInterpolationStage" in registry
        assert registry["GapInterpolationStage"] == GapInterpolationStage

    def test_registry_keys_match_filter_names(self):
        """Test that all registry keys match stage name attributes."""
        registry = stage_registry()

        for key, filter_class in registry.items():
            assert key == filter_class.__name__


class TestPostprocessingStage:
    """Tests for PostprocessingStage abstract class."""

    def test_base_stage_cannot_be_instantiated(self):
        """Test that PostprocessingStage cannot be instantiated directly due to abstract methods."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            PostprocessingStage()


# every stage and the positive-integer kwarg its constructor requires
_EVERY_STAGE_AND_ITS_KWARG = pytest.mark.parametrize(
    ("stage_class", "kwarg"),
    [
        (BoutDurationFilterStage, "min_duration"),
        (GapInterpolationStage, "max_interpolation_gap"),
        (BoutStitchingStage, "max_stitch_gap"),
    ],
    ids=["duration", "interpolation", "stitching"],
)


class TestRequirePositiveInt:
    """Tests for the shared positive-integer kwarg validation on the base class."""

    @_EVERY_STAGE_AND_ITS_KWARG
    def test_missing_kwarg_names_the_stage(self, stage_class, kwarg):
        """Test that a missing parameter is reported with the stage that needed it."""
        with pytest.raises(
            ValueError, match=f"{kwarg} must be specified for {stage_class.__name__}\\."
        ):
            stage_class()

    @_EVERY_STAGE_AND_ITS_KWARG
    @pytest.mark.parametrize("value", [0, -5, 5.5, "5", None, True], ids=str)
    def test_non_positive_int_rejected(self, stage_class, kwarg, value):
        """Test that every stage rejects a value that is not a positive integer."""
        with pytest.raises(ValueError, match=f"{kwarg} must be a positive integer"):
            stage_class(**{kwarg: value})

    @_EVERY_STAGE_AND_ITS_KWARG
    def test_valid_value_stored_in_config(self, stage_class, kwarg):
        """Test that a valid value ends up in the stage's config."""
        assert stage_class(**{kwarg: 4}).config == {kwarg: 4}


class TestStageHelp:
    """Tests for StageHelp dataclass."""

    def test_stage_help_is_frozen(self):
        """Test that StageHelp is immutable (frozen)."""
        help_info = StageHelp(description="Test", kwargs={})

        with pytest.raises(FrozenInstanceError):
            help_info.description = "Changed"

    def test_kwarg_help_is_frozen(self):
        """Test that KwargHelp is immutable (frozen)."""
        kwarg = KwargHelp(description="Test", type="int")

        with pytest.raises(FrozenInstanceError):
            kwarg.description = "Changed"
