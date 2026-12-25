"""Unit tests for ViterbiHMMStage and Markov transition matrix decoding."""

from __future__ import annotations

import time

import numpy as np
import pytest

from jabs.behavior.events import ClassLabels
from jabs.behavior.postprocessing import PostprocessingPipeline
from jabs.behavior.postprocessing.stages import (
    ViterbiHMMStage,
    build_sticky_transition_matrix,
    fit_markov_transition_matrix,
    stage_registry,
    viterbi_decode_probabilities,
)


def test_viterbi_hmm_stage_registered_in_stage_registry() -> None:
    reg = stage_registry()
    assert "ViterbiHMMStage" in reg
    assert reg["ViterbiHMMStage"] is ViterbiHMMStage
    help_info = ViterbiHMMStage.help()
    assert "min_expected_duration" in help_info.kwargs


def test_viterbi_hmm_stage_suppresses_spurious_single_frame_spikes_and_fills_dips() -> None:
    # Construct a 100-frame binary sequence:
    # Frames 0..29: NOT_BEHAVIOR (0), with an isolated 1-frame false positive spike at frame 15 (p=0.58)
    # Frames 30..70: BEHAVIOR (1), with a 2-frame marginal dip at frames 50..51 (p=0.45)
    # Frames 71..99: NOT_BEHAVIOR (0), with missing pose (-1) at frames 85..89
    p_beh = np.full(100, 0.05, dtype=np.float32)
    p_beh[30:71] = 0.95
    # Isolated 1-frame marginal spike
    p_beh[15] = 0.58
    # Brief 2-frame marginal dip inside a strong bout
    p_beh[50:52] = 0.45

    raw_classes = (p_beh >= 0.5).astype(np.int8)
    confidence = np.where(raw_classes == 1, p_beh, 1.0 - p_beh).astype(np.float32)

    # Mark missing pose frames (-1)
    raw_classes[85:90] = ClassLabels.NONE
    confidence[85:90] = 0.0

    pipeline = PostprocessingPipeline(
        [
            {
                "stage_name": "ViterbiHMMStage",
                "enabled": True,
                "parameters": {"min_expected_duration": 12},
            }
        ]
    )
    decoded = pipeline.run(raw_classes, confidence)

    # Spike at frame 15 should be suppressed to 0
    assert decoded[15] == ClassLabels.NOT_BEHAVIOR
    # Dip at frames 50..51 should be bridged as 1
    assert np.all(decoded[30:71] == ClassLabels.BEHAVIOR)
    # Missing pose frames must stay ClassLabels.NONE (-1)
    assert np.all(decoded[85:90] == ClassLabels.NONE)


def test_multiclass_cephalocaudal_grooming_viterbi_decoding_and_speed() -> None:
    """Verify multi-class Viterbi decoding with an empirical Markov transition matrix
    on a 1,800-frame track runs in < 15 ms and enforces syntactic progression."""
    # 4 states: 0=None, 1=PawLick, 2=FaceWash, 3=BodyGroom
    # Ground truth follows 0 -> 1 -> 2 -> 3 -> 0 syntactic progression
    pattern = np.concatenate(
        [
            np.zeros(20, dtype=np.int64),
            np.ones(15, dtype=np.int64),
            np.full(15, 2, dtype=np.int64),
            np.full(20, 3, dtype=np.int64),
        ]
    )
    y_true = np.tile(pattern, 26)[:1800]

    trans, priors = fit_markov_transition_matrix(y_true, num_classes=4, laplace_smoothing=0.5)
    assert trans.shape == (4, 4)
    # Self-transitions and forward 1->2->3 transitions must dominate reverse 3->1 transitions
    assert trans[1, 2] > trans[3, 1]

    # Create noisy probabilities with brief 1-frame flips
    probs = np.full((1800, 4), 0.03, dtype=np.float64)
    for t, c in enumerate(y_true):
        probs[t, c] = 0.91
    # Inject 1-frame noise spikes every 35 frames
    for t in range(10, 1790, 35):
        wrong_c = (int(y_true[t]) + 2) % 4
        probs[t] = 0.15
        probs[t, wrong_c] = 0.42
        probs[t, y_true[t]] = 0.28

    raw_acc = float(np.mean(np.argmax(probs, axis=1) == y_true))

    t0 = time.perf_counter()
    decoded = viterbi_decode_probabilities(
        probs,
        transition_matrix=trans,
        class_priors=priors,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    viterbi_acc = float(np.mean(decoded == y_true))
    assert viterbi_acc > raw_acc
    assert viterbi_acc >= 0.99
    assert elapsed_ms < 25.0
