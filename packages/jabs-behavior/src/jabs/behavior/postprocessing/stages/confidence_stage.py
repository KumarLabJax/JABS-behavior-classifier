"""Postprocessing stage filtering bouts by per-bout mean prediction probability."""

from __future__ import annotations

import textwrap

import numpy as np

from ...events import BehaviorEvents, ClassLabels
from .postprocessing_stage import KwargHelp, PostprocessingStage, StageHelp


class BoutConfidenceFilterStage(PostprocessingStage):
    """Filter that removes predicted bouts whose mean probability is below a cutoff.

    Supports both binary predictions (1-D probabilities of shape ``(T,)``) and
    multi-class predictions (2-D probabilities of shape ``(T, K)``, where column
    ``k`` corresponds to class index ``k``). Bouts below ``min_mean_prob`` are
    reassigned to ``NOT_BEHAVIOR`` (``0``), while ``NONE`` (``-1``) no-pose frames
    remain untouched.

    Args:
        min_mean_prob (float): Minimum mean probability in ``(0.0, 1.0]`` required
            to keep a positive behavior bout.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._config["min_mean_prob"] = self._require_probability(kwargs, "min_mean_prob")

    def apply(self, classes: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Apply bout-level mean probability filtering to predicted classes.

        Args:
            classes (np.ndarray): Predicted class indices of shape ``(T,)``.
            probabilities (np.ndarray): Predicted probabilities of shape ``(T,)``
                in binary mode or ``(T, K)`` in multi-class mode.

        Returns:
            np.ndarray: Filtered class array with low-confidence bouts set to
                ``NOT_BEHAVIOR`` (``0``).
        """
        out = np.asarray(classes).copy()
        if out.size == 0:
            return out

        probs = np.asarray(probabilities)
        rle = BehaviorEvents.from_vector(out)
        threshold = float(self._config["min_mean_prob"])

        for start, dur, state in zip(rle.starts, rle.durations, rle.states, strict=True):
            st = int(state)
            if st < ClassLabels.BEHAVIOR:
                continue
            s = int(start)
            e = int(start + dur)
            if probs.ndim == 2:
                mean_p = float(np.mean(probs[s:e, st])) if 0 <= st < probs.shape[1] else 0.0
            else:
                mean_p = float(np.mean(probs[s:e]))
            if mean_p < threshold:
                out[s:e] = ClassLabels.NOT_BEHAVIOR

        return out

    @classmethod
    def help(cls) -> StageHelp:
        """Get help information about the stage."""
        return StageHelp(
            description="Removes predicted bouts whose mean probability is below a cutoff.",
            description_long=textwrap.dedent("""
                The Confidence Stage removes predicted behavior bouts whose mean frame probability
                falls below the configured threshold, reassigning weak bouts to Not-Behavior (0)
                while keeping missing-pose (-1) frames untouched. Supports both binary and multi-class
                predictions.
            """),
            kwargs={
                "min_mean_prob": KwargHelp(
                    description="Minimum mean probability in (0.0, 1.0] required to keep a bout.",
                    type="float",
                    default=0.85,
                ),
            },
        )
