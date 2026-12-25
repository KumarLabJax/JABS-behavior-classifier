import numpy as np

from ...events import BehaviorEvents, ClassLabels
from .postprocessing_stage import KwargHelp, PostprocessingStage, StageHelp


class BoutDurationFilterStage(PostprocessingStage):
    """Filter that removes predictions shorter than a specified duration.

    Args:
        min_duration (int): Minimum duration (in frames) for a prediction to be kept.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._config["min_duration"] = self._require_positive_int(kwargs, "min_duration")

    def apply(self, classes: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Apply the duration filter to the predictions.

        A too-short bout is normally removed by absorbing its frames into the
        neighboring bouts, which for a lone short BEHAVIOR bout means the
        surrounding NOT_BEHAVIOR state takes them over. When the whole vector is
        one too-short BEHAVIOR bout there is no neighbor to absorb it, so the
        frames are set to NOT_BEHAVIOR directly: leaving them as BEHAVIOR would
        keep a bout this filter rejected, and would make the result depend on
        whether other frames happened to be present.

        In multi-class mode (2-D probabilities or class indices > 1), short
        positive-class bouts are reassigned directly to NOT_BEHAVIOR (0) so
        adjoining missing-pose (-1) or distinct behavior bouts never absorb
        them.

        Args:
            classes (np.ndarray): The predicted classes.
            probabilities (np.ndarray): The predicted probabilities.

        Returns:
            np.ndarray: classes after applying the filter.
        """
        classes_arr = np.asarray(classes)
        probs_arr = np.asarray(probabilities)
        if probs_arr.ndim == 2 or np.any(classes_arr > ClassLabels.BEHAVIOR):
            out = classes_arr.copy()
            if out.size == 0:
                return out
            min_dur = int(self._config["min_duration"])
            rle_data = BehaviorEvents.from_vector(out)
            for start, dur, state in zip(rle_data.starts, rle_data.durations, rle_data.states, strict=True):
                if int(state) >= ClassLabels.BEHAVIOR and int(dur) < min_dur:
                    out[int(start) : int(start + dur)] = ClassLabels.NOT_BEHAVIOR
            return out

        rle_data = BehaviorEvents.from_vector(classes)

        bouts_to_remove = np.logical_and(
            rle_data.durations < self._config["min_duration"],
            rle_data.states == ClassLabels.BEHAVIOR,
        )

        if not np.any(bouts_to_remove):
            return rle_data.to_vector()

        if len(rle_data.states) == 1:
            return np.full_like(classes, ClassLabels.NOT_BEHAVIOR)

        rle_data.delete_bouts(np.where(bouts_to_remove)[0])
        return rle_data.to_vector()

    @classmethod
    def help(cls) -> StageHelp:
        """Get help information about the stage.

        Returns:
            StageHelp: Dataclass with a general description and kwarg descriptions.
        """
        return StageHelp(
            description="Removes predictions shorter than a specified duration.",
            description_long=(
                "This stage filters out behavior predictions that are shorter than the defined "
                "minimum duration, helping to eliminate spurious or brief predictions that may "
                "not represent meaningful behavior."
            ),
            kwargs={
                "min_duration": KwargHelp(
                    description="Minimum duration (in frames) for a prediction to be kept.",
                    type="int",
                    default=5,
                ),
            },
        )
