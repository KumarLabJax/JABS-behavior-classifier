"""Label candidates: frames worth labeling, each with the pose's prediction (KLAUS-879)."""

import itertools
import json
import math
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from jabs.io.internal.pose_file.convert import convert_legacy
from jabs.io.internal.pose_file.qc import (
    LabelCandidateLimits,
    build_verdict,
    load_qc_input,
    qc_pose_file,
)
from jabs.io.internal.pose_file.qc import inputs as qc_inputs
from jabs.io.internal.pose_file.qc.label_candidates import (
    events,
    frame_scores,
    label_candidates,
    prediction,
    select,
)
from jabs.io.internal.pose_file.reader import PoseFileError

from ..convert.conftest import generator
from .conftest import KEYPOINTS, qc_input, write_single_pose

FPS = 30.0
LIMITS = LabelCandidateLimits()


def _points(frames: int) -> npt.NDArray[np.float32]:
    """Build ``(frame, keypoint, 2)`` ``(x, y)`` points, distinct per keypoint and frame."""
    keypoint = np.arange(KEYPOINTS, dtype=np.float32)
    frame = np.arange(frames, dtype=np.float32)[:, None]
    return np.stack(
        [
            np.broadcast_to(100 + 10 * keypoint + 0.01 * frame, (frames, KEYPOINTS)),
            np.broadcast_to(300 + keypoint + 0.01 * frame, (frames, KEYPOINTS)),
        ],
        axis=-1,
    ).astype(np.float32)


def _confident(frames: int) -> npt.NDArray[np.float32]:
    """Build ``(frame, keypoint)`` confidence of 0.9 everywhere."""
    return np.full((frames, KEYPOINTS), 0.9, dtype=np.float32)


def _candidates(confidence: npt.NDArray[np.float32], **limits: float) -> list[dict]:
    """Run the selection on a confidence array with matching points."""
    return label_candidates(
        qc_input(confidence, points=_points(len(confidence))),
        threshold=0.8,
        fps=FPS,
        limits=LabelCandidateLimits(**limits),
    )


def _assert_keypoints_payload(payload: dict) -> None:
    """Assert ``payload`` would pass the Hub's ``KeypointsPayload`` validation."""
    assert payload["skeleton"] == "jabs.mouse12"
    assert len(payload["points"]) == KEYPOINTS
    assert all(
        len(point) == 2 and all(math.isfinite(v) for v in point) for point in payload["points"]
    )
    assert len(payload["point_valid"]) == KEYPOINTS
    assert all(isinstance(v, bool) for v in payload["point_valid"])
    assert len(payload["confidence"]) == KEYPOINTS
    assert all(math.isfinite(v) and v >= 0 for v in payload["confidence"])
    json.dumps(payload, allow_nan=False)


def test_frame_scores_are_zero_when_nothing_or_everything_is_lost() -> None:
    """A frame with no keypoint lost, or every keypoint lost, is never a candidate."""
    confidence = _confident(3)
    confidence[1] = 0.0
    confidence[2, :6] = 0.0

    scores = frame_scores(confidence, None, 0.8)

    assert scores[0] == 0.0
    assert scores[1] == 0.0
    assert scores[2] == pytest.approx(0.9)


def test_frame_scores_prefer_half_lost_with_a_confident_rest() -> None:
    """Half the keypoints lost beats one lost, and a confident rest beats an unsure one."""
    confidence = _confident(3)
    confidence[0, :1] = 0.0
    confidence[1, :6] = 0.0
    confidence[2, :6] = 0.0
    confidence[2, 6:] = 0.82

    scores = frame_scores(confidence, None, 0.8)

    assert scores[0] == pytest.approx(0.9 * 4 * 1 * 11 / 144)
    assert scores[1] > scores[2] > scores[0]


def test_frame_scores_weigh_lost_keypoints_by_how_far_below_the_threshold() -> None:
    """A keypoint just under the threshold counts for little; an invalid one counts fully."""
    confidence = _confident(4)
    confidence[0, :6] = 0.78
    confidence[1, :6] = 0.4
    confidence[2, :6] = 0.0
    confidence[3, :6] = np.nan
    valid = np.ones((4, KEYPOINTS), dtype=bool)

    scores = frame_scores(confidence, valid, 0.8)

    # 0.78 as float32 is not exactly 0.78.
    assert scores[0] == pytest.approx(0.9 * (1 - 0.78 / 0.8), rel=1e-5)
    assert scores[1] == pytest.approx(0.9 * 0.5)
    assert scores[2] == pytest.approx(0.9)
    assert scores[3] == pytest.approx(0.9)

    valid[0, :6] = False
    assert frame_scores(confidence, valid, 0.8)[0] == pytest.approx(0.9)


def test_events_merge_runs_within_the_gap() -> None:
    """Runs separated by at most ``max_gap`` frames are one event; farther ones are not."""
    candidate = np.zeros(30, dtype=bool)
    candidate[[2, 3, 5, 6, 20]] = True

    assert events(candidate, max_gap=1, max_span=100) == [(2, 6), (20, 20)]
    assert events(candidate, max_gap=0, max_span=100) == [(2, 3), (5, 6), (20, 20)]
    assert events(np.zeros(5, dtype=bool), max_gap=3, max_span=100) == []


def test_events_stop_merging_at_the_span_but_never_split_a_run() -> None:
    """Chained runs stop growing an event at ``max_span``; one long run stays whole."""
    flicker = np.zeros(40, dtype=bool)
    flicker[::2] = True
    long_run = np.zeros(40, dtype=bool)
    long_run[5:35] = True

    assert events(flicker, max_gap=1, max_span=10) == [(0, 8), (10, 18), (20, 28), (30, 38)]
    assert events(long_run, max_gap=1, max_span=10) == [(5, 34)]


def test_select_keeps_candidates_apart_in_time() -> None:
    """An event within ``min_separation`` of a chosen one is dropped."""
    frames = np.array([0, 50, 100])
    lost = np.eye(3, KEYPOINTS, dtype=bool)

    chosen = select(frames, np.array([0.5, 1.0, 0.9]), lost, limit=10, min_separation=60)

    assert [int(frames[i]) for i in chosen] == [50]


def test_select_prefers_different_lost_keypoints() -> None:
    """A slightly better event losing the same keypoints ranks below a different one."""
    frames = np.array([0, 1000, 2000])
    lost = np.zeros((3, KEYPOINTS), dtype=bool)
    lost[[0, 1], 0] = True
    lost[2, 5] = True

    chosen = select(frames, np.array([1.0, 0.9, 0.8]), lost, limit=10, min_separation=0)

    assert chosen == [0, 2, 1]


def test_select_stops_at_the_limit_and_breaks_ties_by_earlier_frame() -> None:
    """At most ``limit`` events are chosen, and equal scores go to the earlier frame."""
    frames = np.array([0, 1000, 2000])
    lost = np.eye(3, KEYPOINTS, dtype=bool)

    assert select(frames, np.full(3, 0.5), lost, limit=2, min_separation=0) == [0, 1]


def test_prediction_is_a_valid_keypoints_payload() -> None:
    """Invalid and non-finite points become ``[0, 0]``; a NaN or negative confidence, 0."""
    points = _points(1)[0]
    points[3] = np.nan
    valid = np.ones(KEYPOINTS, dtype=bool)
    valid[4] = False
    confidence = np.full(KEYPOINTS, 0.9, dtype=np.float32)
    confidence[5] = np.nan
    confidence[6] = -0.25

    payload = prediction(points, valid, confidence, "jabs.mouse12")

    _assert_keypoints_payload(payload)
    assert payload["points"][3] == [0.0, 0.0]
    assert payload["points"][4] == [0.0, 0.0]
    assert payload["points"][0] == [100.0, 300.0]
    assert payload["point_valid"][3] is False
    assert payload["point_valid"][4] is False
    assert payload["confidence"][5] == 0.0
    assert payload["confidence"][6] == 0.0


def test_a_long_dropout_yields_one_candidate() -> None:
    """A sustained run of loss is one event, so one candidate."""
    confidence = _confident(600)
    confidence[100:400, :2] = 0.1

    candidates = _candidates(confidence)

    assert len(candidates) == 1
    assert 100 <= candidates[0]["frame"] < 400
    assert candidates[0]["lost"] == ["NOSE", "LEFT_EAR"]


def test_flicker_yields_one_candidate() -> None:
    """A keypoint flickering on and off is one event, not one per flicker."""
    confidence = _confident(600)
    confidence[200:260:2, 11] = 0.1

    candidates = _candidates(confidence)

    assert len(candidates) == 1
    assert candidates[0]["lost"] == ["TIP_TAIL"]


def test_constant_flicker_still_spreads_candidates_across_the_video() -> None:
    """Flicker through a whole two-minute file gives several candidates, 10 s apart."""
    confidence = _confident(int(120 * FPS))
    confidence[::2, 11] = 0.1

    frames = sorted(candidate["frame"] for candidate in _candidates(confidence))

    assert len(frames) > 1
    assert all(later - earlier >= 10 * FPS for earlier, later in itertools.pairwise(frames))


def test_empty_frames_are_never_candidates() -> None:
    """Frames with every keypoint lost, such as before the mouse is placed, are skipped."""
    confidence = _confident(900)
    confidence[:300] = 0.1
    confidence[600, 4] = 0.1

    candidates = _candidates(confidence)

    assert [candidate["frame"] for candidate in candidates] == [600]
    assert all(len(candidate["lost"]) < KEYPOINTS for candidate in candidates)


def test_skip_seconds_leaves_out_the_start() -> None:
    """No candidate comes from the first ``skip_seconds``, even a better one."""
    confidence = _confident(int(120 * FPS))
    confidence[int(5 * FPS), :6] = 0.1
    confidence[int(100 * FPS), 4] = 0.1

    assert _candidates(confidence)[0]["frame"] == int(5 * FPS)
    assert [candidate["frame"] for candidate in _candidates(confidence, skip_seconds=60)] == [
        int(100 * FPS)
    ]


def test_no_qualifying_frame_gives_an_empty_list() -> None:
    """A file with only clean and empty frames has no candidates."""
    confidence = _confident(300)
    confidence[:100] = 0.0

    assert _candidates(confidence) == []


def test_candidates_are_ranked_bounded_and_valid() -> None:
    """The best candidate is first, the list stops at the limit, and each prediction is valid."""
    confidence = _confident(30 * 60 * 5)
    # One event every 20 seconds; the one at 100 s loses half the keypoints.
    for second in range(10, 300, 20):
        confidence[int(second * FPS), second % KEYPOINTS] = 0.1
    confidence[int(100 * FPS), :6] = 0.1

    candidates = _candidates(confidence, max_candidates=5)

    assert len(candidates) == 5
    assert candidates[0]["frame"] == int(100 * FPS)
    for candidate in candidates:
        assert set(candidate["predictions"]) == {"0"}
        _assert_keypoints_payload(candidate["predictions"]["0"])


@pytest.mark.parametrize(
    ("points", "skeleton", "points_skeleton"),
    [
        (None, "jabs.mouse12", "jabs.mouse12"),
        (_points(300), "other.skeleton", "jabs.mouse12"),
        (_points(300), "jabs.mouse12", "other.skeleton"),
    ],
    ids=["no-points", "other-confidence-skeleton", "other-points-skeleton"],
)
def test_no_candidates_without_mouse12_points(
    points: npt.NDArray[np.float32] | None, skeleton: str, points_skeleton: str
) -> None:
    """Predictions need jabs.mouse12 points, so a file without them has none."""
    confidence = _confident(300)
    confidence[100, :6] = 0.1

    assert (
        label_candidates(
            qc_input(
                confidence, points=points, skeleton=skeleton, points_skeleton=points_skeleton
            ),
            threshold=0.8,
            fps=FPS,
            limits=LIMITS,
        )
        == []
    )


def test_verdict_only_gains_label_candidates_when_asked() -> None:
    """Without ``candidates`` the verdict is unchanged; with it, only the key is added."""
    confidence = _confident(300)
    confidence[100, :6] = 0.1
    data = qc_input(confidence, points=_points(300))

    plain = build_verdict(data)
    with_candidates = build_verdict(data, candidates=LIMITS)

    assert "label_candidates" not in plain["metrics"]
    found = with_candidates["metrics"].pop("label_candidates")
    assert [candidate["frame"] for candidate in found] == [100]
    assert with_candidates == plain
    json.dumps(found, allow_nan=False)


def test_verdict_lists_no_candidates_as_an_empty_list() -> None:
    """``label_candidates`` is present and empty when nothing qualifies."""
    verdict = build_verdict(qc_input(_confident(60), points=_points(60)), candidates=LIMITS)

    assert verdict["metrics"]["label_candidates"] == []


def test_load_qc_input_reads_points_only_when_asked(tmp_path: Path) -> None:
    """Points are left unread by default, and read as ``(x, y)`` when asked."""
    frames = 6
    points = _points(frames)[:, None]
    path = write_single_pose(tmp_path / "pose.h5", frames=frames, points=points)

    assert load_qc_input(path).points is None
    np.testing.assert_array_equal(load_qc_input(path, with_points=True).points, points[:, 0])


def test_load_qc_input_flips_yx_points(tmp_path: Path) -> None:
    """Points declared ``yx`` are returned as ``(x, y)``."""
    frames = 6
    points = _points(frames)[:, None]
    path = write_single_pose(
        tmp_path / "pose.h5", frames=frames, points=points[..., ::-1], points_coord_order="yx"
    )

    np.testing.assert_array_equal(load_qc_input(path, with_points=True).points, points[:, 0])


def test_single_mouse_v8_input(tmp_path: Path) -> None:
    """A converted single-mouse v8 file gives xy predictions, skipping empty frames."""
    frames = 600

    def _dropout(h5: h5py.File) -> None:
        """Leave the first 60 frames empty and drop two keypoints for a while."""
        confidence = h5["poseest/confidence"][...]
        points = h5["poseest/points"][...]
        confidence[:60, 0, :] = 0
        points[:60, 0, :, :] = np.nan
        confidence[60:, 0, :] = 0.95
        confidence[300:330, 0, :2] = 0.1
        h5["poseest/confidence"][...] = confidence
        h5["poseest/points"][...] = points

    legacy = tmp_path / "single_v8.h5"
    generator().write_legacy(
        legacy,
        frames=frames,
        instances=1,
        identities=1,
        version=generator().V8,
        seg=False,
        edits=_dropout,
    )
    converted = tmp_path / "single.h5"
    convert_legacy(legacy, converted)

    verdict = qc_pose_file(converted, candidates=LIMITS)

    candidates = verdict["metrics"]["label_candidates"]
    assert candidates
    assert all(candidate["frame"] >= 60 for candidate in candidates)
    assert any(300 <= candidate["frame"] < 330 for candidate in candidates)
    for candidate in candidates:
        payload = candidate["predictions"]["0"]
        _assert_keypoints_payload(payload)
        # The legacy rows are y in [100, 400) and columns x in [420, 720).
        assert all(
            420 <= x < 720 and 100 <= y < 400
            for (x, y), valid in zip(payload["points"], payload["point_valid"], strict=True)
            if valid
        )
    json.dumps(verdict, allow_nan=False)


def test_a_non_finite_point_is_lost() -> None:
    """A keypoint with no finite point is lost, though its confidence is high."""
    confidence = _confident(300)
    points = _points(300)
    points[100, 6] = np.nan

    candidates = label_candidates(
        qc_input(confidence, points=points), threshold=0.8, fps=FPS, limits=LIMITS
    )

    assert [candidate["frame"] for candidate in candidates] == [100]
    assert candidates[0]["lost"] == ["CENTER_SPINE"]
    assert candidates[0]["predictions"]["0"]["point_valid"][6] is False


def test_a_huge_skip_gives_no_candidates_without_overflowing() -> None:
    """A skip longer than any video leaves nothing, rather than overflowing."""
    confidence = _confident(300)
    confidence[100, :6] = 0.0

    assert _candidates(confidence, skip_seconds=1e308) == []


@pytest.mark.parametrize(
    "settings",
    [
        {"max_candidates": 0},
        {"max_candidates": 2.5},
        {"max_candidates": True},
        {"skip_seconds": -1.0},
        {"event_gap_seconds": float("nan")},
        {"max_event_seconds": float("inf")},
        {"min_separation_seconds": -5.0},
    ],
    ids=["zero", "float", "bool", "negative-skip", "nan-gap", "inf-span", "negative-separation"],
)
def test_limits_reject_unusable_settings(settings: dict[str, object]) -> None:
    """Settings that cannot select anything sensible are refused when the limits are made."""
    with pytest.raises(ValueError, match=next(iter(settings))):
        LabelCandidateLimits(**settings)


def test_load_qc_input_refuses_points_without_two_coordinates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Points with a coord axis that is not 2 wide are a file error, not a crash later."""
    frames = 6
    path = write_single_pose(tmp_path / "pose.h5", frames=frames, points=_points(frames)[:, None])
    monkeypatch.setattr(
        qc_inputs,
        "_identity_zero_points",
        lambda reader, spec: np.zeros((frames, KEYPOINTS, 3), dtype=np.float32),
    )

    with pytest.raises(PoseFileError, match="jabs.pose.points"):
        load_qc_input(path, with_points=True)


def test_load_qc_input_refuses_confidence_with_an_extra_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confidence must be exactly frames by keypoints, whether or not points are read."""
    path = write_single_pose(tmp_path / "pose.h5", frames=6)
    zero = qc_inputs._identity_zero
    monkeypatch.setattr(
        qc_inputs, "_identity_zero", lambda reader, spec: zero(reader, spec)[..., None]
    )

    with pytest.raises(PoseFileError, match="jabs.pose.confidence"):
        load_qc_input(path)
