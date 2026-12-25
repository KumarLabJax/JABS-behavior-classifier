"""Postprocessing stages."""

from .confidence_stage import BoutConfidenceFilterStage
from .duration_stage import BoutDurationFilterStage
from .interpolation_stage import GapInterpolationStage
from .postprocessing_stage import PostprocessingStage
from .stitching_stage import BoutStitchingStage
from .viterbi_hmm_stage import (
    ViterbiHMMStage,
    build_sticky_transition_matrix,
    fit_markov_transition_matrix,
    viterbi_decode_probabilities,
)

__all__ = [
    "BoutConfidenceFilterStage",
    "BoutDurationFilterStage",
    "BoutStitchingStage",
    "GapInterpolationStage",
    "PostprocessingStage",
    "ViterbiHMMStage",
    "build_sticky_transition_matrix",
    "fit_markov_transition_matrix",
    "stage_registry",
    "viterbi_decode_probabilities",
]

# map a stage name string to the class type of the stage implementation
_STAGE_REGISTRY: dict[str, type[PostprocessingStage]] = {
    BoutConfidenceFilterStage.__name__: BoutConfidenceFilterStage,
    BoutDurationFilterStage.__name__: BoutDurationFilterStage,
    GapInterpolationStage.__name__: GapInterpolationStage,
    BoutStitchingStage.__name__: BoutStitchingStage,
    ViterbiHMMStage.__name__: ViterbiHMMStage,
}


def stage_registry() -> dict[str, type[PostprocessingStage]]:
    """Get the stage registry.

    Returns:
        Dictionary mapping stage names to stage classes.
    """
    return _STAGE_REGISTRY
