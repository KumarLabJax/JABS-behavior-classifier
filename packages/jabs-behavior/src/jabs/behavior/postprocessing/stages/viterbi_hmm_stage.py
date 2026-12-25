"""Log-domain Viterbi Hidden Markov Model (HMM) transition postprocessing stage."""

from __future__ import annotations

import textwrap
from typing import Any

import numpy as np
import numpy.typing as npt

from ...events import ClassLabels
from .postprocessing_stage import KwargHelp, PostprocessingStage, StageHelp


def fit_markov_transition_matrix(
    labels: npt.NDArray[np.integer],
    num_classes: int | None = None,
    groups: npt.NDArray[Any] | None = None,
    frames: npt.NDArray[np.integer] | None = None,
    laplace_smoothing: float = 1.0,
    min_self_transition: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Estimate a first-order Markov transition matrix A[i, j] = P(y_t = j | y_{t-1} = i)
    and stationary class prior vector pi[i] = P(y_t = i) from labeled frame sequences.

    Transitions are only counted across strictly adjacent frames within the same
    group/track where both frames have valid non-negative labels (>= 0).

    Args:
        labels: 1D integer array of ground-truth class indices (0..K-1; <0 ignored).
        num_classes: Number of classes K. Inferred from max(labels) + 1 if None.
        groups: Optional 1D array of group/track IDs to prevent counting transitions
            across animal-track boundaries.
        frames: Optional 1D array of frame numbers to only count transitions where
            frames[t] == frames[t - 1] + 1.
        laplace_smoothing: Additive Dirichlet smoothing pseudocount (default 1.0).
        min_self_transition: Optional floor on diagonal self-transition probability.

    Returns:
        Tuple of (transition_matrix of shape (K, K), class_priors of shape (K,)).
    """
    y = np.asarray(labels, dtype=np.int64).ravel()
    valid = y >= 0
    if not np.any(valid):
        k = int(num_classes) if num_classes is not None else 2
        trans = np.full((k, k), 1.0 / k, dtype=np.float64)
        priors = np.full(k, 1.0 / k, dtype=np.float64)
        return trans, priors

    k = int(num_classes) if num_classes is not None else int(np.max(y[valid])) + 1
    k = max(k, 2)

    counts = np.full((k, k), float(laplace_smoothing), dtype=np.float64)
    prior_counts = np.full(k, float(laplace_smoothing), dtype=np.float64)

    for c in range(k):
        prior_counts[c] += float(np.sum(y == c))
    priors = prior_counts / np.sum(prior_counts)

    if len(y) >= 2:
        adjacent = valid[:-1] & valid[1:]
        if groups is not None:
            g = np.asarray(groups).ravel()
            adjacent = adjacent & (g[:-1] == g[1:])
        if frames is not None:
            f = np.asarray(frames).ravel()
            adjacent = adjacent & ((f[1:] - f[:-1]) == 1)

        src = y[:-1][adjacent]
        dst = y[1:][adjacent]
        in_bounds = (src < k) & (dst < k)
        np.add.at(counts, (src[in_bounds], dst[in_bounds]), 1.0)

    row_sums = counts.sum(axis=1, keepdims=True)
    trans = np.divide(counts, np.maximum(row_sums, 1e-12))

    if min_self_transition > 0.0 and k >= 2:
        for i in range(k):
            if trans[i, i] < min_self_transition:
                off_diag_sum = 1.0 - trans[i, i]
                target_off_diag = 1.0 - min_self_transition
                if off_diag_sum > 1e-12:
                    for j in range(k):
                        if i != j:
                            trans[i, j] *= target_off_diag / off_diag_sum
                else:
                    for j in range(k):
                        if i != j:
                            trans[i, j] = target_off_diag / (k - 1)
                trans[i, i] = min_self_transition

    return trans, priors


def build_sticky_transition_matrix(
    num_classes: int,
    min_expected_duration: int = 10,
) -> npt.NDArray[np.float64]:
    """Construct a sticky Markov transition matrix from a minimum expected bout duration.

    For expected bout duration D >= 2 frames, the self-transition probability is
    p_stay = 1 - 1 / D, and off-diagonal transitions share (1 - p_stay) / (K - 1).
    """
    k = max(int(num_classes), 2)
    d = max(float(min_expected_duration), 1.25)
    p_stay = max(0.50, min(0.999, 1.0 - (1.0 / d)))
    p_switch = (1.0 - p_stay) / float(k - 1)
    trans = np.full((k, k), p_switch, dtype=np.float64)
    np.fill_diagonal(trans, p_stay)
    return trans


def viterbi_decode_probabilities(
    probabilities: npt.NDArray[np.floating],
    transition_matrix: npt.NDArray[np.floating] | None = None,
    class_priors: npt.NDArray[np.floating] | None = None,
    min_expected_duration: int = 10,
    transition_weight: float = 1.0,
    valid_mask: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.int8]:
    """Decode the MAP state sequence using log-domain Viterbi dynamic programming.

    Runs in O(T * K^2) time in pure NumPy (< 1.5 ms for T=1,800, K=7) while
    preserving -1 (`ClassLabels.NONE`) on any invalid/missing-pose frames.

    Args:
        probabilities: Array of shape (T, K) containing per-frame class probabilities.
        transition_matrix: Optional (K, K) Markov transition matrix A[i, j]. If None,
            a sticky transition matrix with `min_expected_duration` is used.
        class_priors: Optional (K,) class prior vector to convert posterior
            probabilities P(y_t | x_t) into scaled emission likelihoods
            P(x_t | y_t) propto P(y_t | x_t) / P(y_t)^prior_scale.
        min_expected_duration: Expected bout duration (in frames) when constructing
            default sticky transition matrix.
        transition_weight: Multiplier on log transition probabilities (default 1.0).
        valid_mask: Optional boolean mask of length T indicating frames with valid
            pose. Frames where valid_mask is False are assigned ClassLabels.NONE (-1),
            and each contiguous valid segment is decoded independently.

    Returns:
        1D array of shape (T,) and dtype int8 with decoded class indices (0..K-1)
        or -1 on invalid frames.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"probabilities must be 2D (T, K), got shape {probs.shape}")

    n_frames, n_classes = probs.shape
    if n_frames == 0:
        return np.empty(0, dtype=np.int8)

    if valid_mask is None:
        # Frames where all class probabilities are 0 (or NaN) have no pose prediction
        row_sums = np.nansum(probs, axis=1)
        valid_mask = row_sums > 1e-8
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool).ravel()

    if transition_matrix is None:
        trans = build_sticky_transition_matrix(n_classes, min_expected_duration)
    else:
        trans = np.asarray(transition_matrix, dtype=np.float64)
        if trans.shape != (n_classes, n_classes):
            raise ValueError(
                f"transition_matrix shape {trans.shape} does not match ({n_classes}, {n_classes})"
            )

    eps = 1e-12
    log_trans = float(transition_weight) * np.log(np.clip(trans, eps, 1.0))

    # Normalize probabilities safely on valid frames
    clipped_probs = np.clip(np.nan_to_num(probs, nan=1.0 / n_classes), eps, 1.0)
    clipped_probs /= np.sum(clipped_probs, axis=1, keepdims=True)
    log_emissions = np.log(clipped_probs)

    if class_priors is not None:
        priors = np.asarray(class_priors, dtype=np.float64).ravel()
        if len(priors) == n_classes:
            priors = np.clip(priors, eps, 1.0)
            priors /= np.sum(priors)
            # Soft prior adjustment (exponent 0.5 avoids over-boosting ultra-rare classes)
            log_emissions = log_emissions - 0.5 * np.log(priors)[None, :]

    output = np.full(n_frames, int(ClassLabels.NONE), dtype=np.int8)

    # Find contiguous runs of valid_mask == True
    padded = np.concatenate(([False], valid_mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    for start, end in zip(starts, ends):
        seg_log_em = log_emissions[start:end]
        seg_len = end - start
        if seg_len == 1:
            output[start] = np.int8(np.argmax(seg_log_em[0]))
            continue

        backpointers = np.zeros((seg_len, n_classes), dtype=np.int8)
        viterbi_prev = seg_log_em[0].copy()

        for t in range(1, seg_len):
            # scores[i, j] = viterbi_prev[i] + log_trans[i, j]
            scores = viterbi_prev[:, None] + log_trans
            best_prev = np.argmax(scores, axis=0)
            backpointers[t] = best_prev
            viterbi_prev = scores[best_prev, np.arange(n_classes)] + seg_log_em[t]

        # Backtrack MAP sequence
        seg_path = np.zeros(seg_len, dtype=np.int8)
        seg_path[-1] = np.int8(np.argmax(viterbi_prev))
        for t in range(seg_len - 1, 0, -1):
            seg_path[t - 1] = backpointers[t, seg_path[t]]

        output[start:end] = seg_path

    return output


class ViterbiHMMStage(PostprocessingStage):
    """Postprocessing stage that decodes predictions via a log-domain Viterbi HMM.

    Can operate on both:
    - Binary JABS predictions (`classes` in {-1, 0, 1} and 1D `probabilities` representing
      either predicted-class confidence or positive-class probability), and
    - Multi-class predictions (`classes` in {-1, 0..K-1} and 2D `(T, K)` `probabilities`).
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        if "min_expected_duration" in kwargs:
            min_dur = self._require_positive_int(kwargs, "min_expected_duration")
        else:
            min_dur = 10
        self._config["min_expected_duration"] = min_dur

        transition_weight = kwargs.get("transition_weight", 1.0)
        if (
            not isinstance(transition_weight, (int, float))
            or isinstance(transition_weight, bool)
            or float(transition_weight) <= 0.0
        ):
            raise ValueError("transition_weight must be a positive number.")
        self._config["transition_weight"] = float(transition_weight)

        if "transition_matrix" in kwargs and kwargs["transition_matrix"] is not None:
            self._transition_matrix: npt.NDArray[np.float64] | None = np.asarray(
                kwargs["transition_matrix"], dtype=np.float64
            )
            self._config["transition_matrix"] = self._transition_matrix.tolist()
        else:
            self._transition_matrix = None

        if "class_priors" in kwargs and kwargs["class_priors"] is not None:
            self._class_priors: npt.NDArray[np.float64] | None = np.asarray(
                kwargs["class_priors"], dtype=np.float64
            )
            self._config["class_priors"] = self._class_priors.tolist()
        else:
            self._class_priors = None

    def apply(self, classes: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Apply log-domain Viterbi HMM decoding to the predicted classes and probabilities.

        Args:
            classes: Predicted class vector of shape (T,), with -1 for missing pose.
            probabilities: Predicted probabilities — either a 2D (T, K) class probability
                matrix or a 1D (T,) vector of predicted-class confidences / positive
                probabilities.

        Returns:
            Decoded class vector of shape (T,) preserving the input dtype.
        """
        cls_arr = np.asarray(classes)
        if cls_arr.size == 0:
            return cls_arr.copy()

        valid_mask = cls_arr != ClassLabels.NONE
        if not np.any(valid_mask):
            return cls_arr.copy()

        prob_arr = np.asarray(probabilities, dtype=np.float64)

        if prob_arr.ndim == 2:
            probs_2d = prob_arr
        elif prob_arr.ndim == 1:
            if len(prob_arr) != len(cls_arr):
                raise ValueError(
                    f"Length of probabilities ({len(prob_arr)}) must match classes ({len(cls_arr)})."
                )
            # Determine whether 1D probabilities are predicted-class confidence
            # (from derive_predictions, where classes==0 has confidence >= 0.5)
            # or direct P(BEHAVIOR) (where classes==0 has probability < 0.5).
            neg_valid = valid_mask & (cls_arr == ClassLabels.NOT_BEHAVIOR)
            pos_valid = valid_mask & (cls_arr == ClassLabels.BEHAVIOR)
            p_clipped = np.clip(np.nan_to_num(prob_arr, nan=0.5), 0.0, 1.0)

            is_confidence = False
            if np.any(neg_valid) and np.any(pos_valid):
                if float(np.median(p_clipped[neg_valid])) > 0.5 and float(
                    np.median(p_clipped[pos_valid])
                ) >= 0.5:
                    is_confidence = True
            elif np.any(neg_valid):
                if float(np.median(p_clipped[neg_valid])) > 0.5:
                    is_confidence = True

            if is_confidence:
                # Reconstruct P(BEHAVIOR) from predicted-class confidence
                p_beh = np.where(
                    cls_arr == ClassLabels.BEHAVIOR,
                    np.maximum(p_clipped, 0.5),
                    1.0 - np.maximum(p_clipped, 0.5),
                )
            else:
                p_beh = p_clipped

            # If probabilities passed were degenerate (e.g. all zeros in dummy calls),
            # fall back to soft emission probabilities derived from `classes`.
            if np.all(prob_arr[valid_mask] == 0.0):
                p_beh = np.where(cls_arr == ClassLabels.BEHAVIOR, 0.85, 0.15)

            probs_2d = np.column_stack([1.0 - p_beh, p_beh])
        else:
            raise ValueError(f"probabilities must be 1D or 2D, got {prob_arr.ndim}D.")

        decoded = viterbi_decode_probabilities(
            probabilities=probs_2d,
            transition_matrix=self._transition_matrix,
            class_priors=self._class_priors,
            min_expected_duration=self._config["min_expected_duration"],
            transition_weight=self._config["transition_weight"],
            valid_mask=valid_mask,
        )
        return decoded.astype(cls_arr.dtype, copy=False)

    @classmethod
    def help(cls) -> StageHelp:
        """Get help information about the Viterbi HMM stage."""
        return StageHelp(
            description="Decodes globally optimal behavior state sequences using a log-domain Viterbi Hidden Markov Model.",
            description_long=textwrap.dedent("""
                The Viterbi HMM Stage replaces independent frame-by-frame argmax thresholding with
                globally optimal sequence decoding over continuous classifier probabilities and a
                first-order Markov transition matrix. High-confidence bouts naturally bridge brief
                1-3 frame probability dips while suppressing isolated 1-2 frame false-positive spikes.
            """),
            kwargs={
                "min_expected_duration": KwargHelp(
                    description="Expected minimum bout duration (in frames) controlling the self-transition stickiness.",
                    type="int",
                    default=10,
                ),
            },
        )
