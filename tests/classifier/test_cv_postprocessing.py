"""Tests for postprocessed evaluation of cross-validation folds."""

import gc
import weakref

import numpy as np
import pytest

from jabs.behavior.postprocessing import PostprocessingPipeline
from jabs.behavior.postprocessing.stages import BoutStitchingStage
from jabs.classifier import cv_postprocessing
from jabs.classifier.cv_postprocessing import evaluate_group_with_postprocessing
from jabs.classifier.inference import IdentityPrediction
from jabs.io.labels import TRAINING_FILTER, Editor, LabelFilter
from jabs.project.track_labels import TrackLabels
from jabs.project.video_labels import VideoLabels

NONE = int(TrackLabels.Label.NONE)
NOT_BEHAVIOR = int(TrackLabels.Label.NOT_BEHAVIOR)
BEHAVIOR = int(TrackLabels.Label.BEHAVIOR)


class _FakeTrackLabels:
    """Stand-in for a per-identity ``TrackLabels`` holding a fixed vector.

    The aliasing behavior of the real class is reproduced deliberately:
    ``get_labels`` hands out the stored array by reference while
    ``labels_masked_to_identity`` returns a masked copy. A caller that masks
    what ``get_labels`` returns therefore corrupts this stub's stored labels,
    exactly as it would corrupt a project's annotations.
    """

    def __init__(self, labels: np.ndarray) -> None:
        self.labels = labels

    def get_labels(self) -> np.ndarray:
        return self.labels

    def labels_masked_to_identity(
        self, identity_mask: np.ndarray, label_filter: LabelFilter | None = None
    ) -> np.ndarray:
        masked = self.labels.copy()
        masked[~np.asarray(identity_mask, dtype=bool)] = NONE
        return masked


class _FakeVideoLabels:
    """Stand-in for ``VideoLabels`` keyed by ``(identity, behavior)``."""

    def __init__(self, labels_by_identity: dict[str, np.ndarray]) -> None:
        self.track_labels = {
            identity: _FakeTrackLabels(labels) for identity, labels in labels_by_identity.items()
        }
        self.requested: list[tuple[str, str]] = []

    def get_track_labels(self, identity: str, behavior: str) -> _FakeTrackLabels:
        self.requested.append((identity, behavior))
        return self.track_labels[identity]


class _FakePose:
    """Pose stand-in where every identity exists on the frames given as valid."""

    def __init__(self, num_frames: int, valid_by_identity: dict[int, np.ndarray]) -> None:
        self.num_frames = num_frames
        self.fps = 30
        self._valid_by_identity = valid_by_identity
        self.identities = sorted(valid_by_identity)

    def identity_mask(self, identity: int) -> np.ndarray:
        return self._valid_by_identity[identity].astype(np.int8)


class _FakeProject:
    """Minimal Project stand-in for the postprocessing evaluation path."""

    def __init__(
        self,
        labels_by_video: dict[str, dict[str, np.ndarray]],
        poses: dict[str, _FakePose],
    ) -> None:
        self.feature_dir = "features"
        self.training_label_filter = TRAINING_FILTER
        self.cache_format = "hdf5"
        self._poses = poses
        self.video_labels = {
            video: _FakeVideoLabels(labels) for video, labels in labels_by_video.items()
        }
        self.opened_poses: list[str] = []

        project = self

        class _VideoManager:
            @staticmethod
            def video_path(video: str) -> str:
                return video

            @staticmethod
            def load_video_labels(video: str, _pose=None):
                return project.video_labels.get(video)

        self.video_manager = _VideoManager()

    def load_pose_est(self, video_path: str) -> _FakePose:
        """Return the pose stand-in for a video, recording the open."""
        self.opened_poses.append(video_path)
        return self._poses[video_path]


def _stitching_pipeline(max_stitch_gap: int = 1) -> PostprocessingPipeline:
    """Return a pipeline with only the stitching stage enabled."""
    return PostprocessingPipeline(
        [
            {
                "stage_name": BoutStitchingStage.__name__,
                "enabled": True,
                "parameters": {"max_stitch_gap": max_stitch_gap},
            }
        ]
    )


def _patch_prediction(monkeypatch, predictions_by_identity: dict[int, np.ndarray]) -> None:
    """Patch feature loading and inference to return fixed full-length predictions."""
    monkeypatch.setattr(
        cv_postprocessing,
        "IdentityFeatures",
        lambda video, identity, *_args, **_kwargs: identity,
    )

    def _fake_predict(_classifier, identity, _window_size) -> IdentityPrediction:
        predictions = predictions_by_identity[identity].astype(np.int8)
        confidence = np.where(predictions < 0, 0.0, 0.9).astype(np.float32)
        probabilities = np.zeros((len(predictions), 2), dtype=np.float32)
        return IdentityPrediction(
            probabilities=probabilities,
            predictions=predictions,
            confidence=confidence,
        )

    monkeypatch.setattr(cv_postprocessing, "predict_identity", _fake_predict)


def test_postprocessing_uses_full_track_not_just_labeled_frames(monkeypatch) -> None:
    """Stitching must see the real frame gaps, not the gap-collapsed labeled rows.

    Frames 0-4 and 15-19 are labeled BEHAVIOR; frames 5-14 are unlabeled. The
    raw prediction is BEHAVIOR everywhere except a single NOT_BEHAVIOR frame at
    4 and another at 15, each flanked by BEHAVIOR bouts. Over the full track
    those are two separate 1-frame gaps and both stitch with
    ``max_stitch_gap=1``. If the pipeline instead ran on only the labeled rows
    the two frames would be adjacent, forming one 2-frame gap that would not
    stitch - so a perfect postprocessed score is what proves full-track
    semantics.
    """
    num_frames = 20
    labels = np.full(num_frames, NONE, dtype=np.int8)
    labels[0:5] = BEHAVIOR
    labels[15:20] = BEHAVIOR

    raw = np.full(num_frames, BEHAVIOR, dtype=np.int8)
    raw[4] = NOT_BEHAVIOR
    raw[15] = NOT_BEHAVIOR

    pose = _FakePose(num_frames, {0: np.ones(num_frames, dtype=bool)})
    project = _FakeProject(
        labels_by_video={"video.avi": {"0": labels}},
        poses={"video.avi": pose},
    )
    _patch_prediction(monkeypatch, {0: raw})

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("video.avi", 0)],
        pipeline=_stitching_pipeline(max_stitch_gap=1),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    assert evaluation is not None
    assert len(evaluation.truth) == 10
    assert evaluation.truth.tolist() == [BEHAVIOR] * 10
    # raw got frames 4 and 15 wrong
    assert evaluation.raw.tolist() == [1, 1, 1, 1, 0, 0, 1, 1, 1, 1]
    # stitching recovered both, which is only possible on the full track
    assert evaluation.postprocessed.tolist() == [BEHAVIOR] * 10


def test_evaluation_excludes_frames_where_identity_is_absent(monkeypatch) -> None:
    """Labels are forced to NONE where the identity has no pose, matching CV's test rows."""
    num_frames = 6
    labels = np.array([BEHAVIOR] * num_frames, dtype=np.int8)
    valid = np.array([True, True, True, False, False, False])

    pose = _FakePose(num_frames, {0: valid})
    project = _FakeProject(
        labels_by_video={"video.avi": {"0": labels}},
        poses={"video.avi": pose},
    )
    raw = np.array([BEHAVIOR, BEHAVIOR, BEHAVIOR, -1, -1, -1], dtype=np.int8)
    _patch_prediction(monkeypatch, {0: raw})

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("video.avi", 0)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    assert evaluation is not None
    assert len(evaluation.truth) == 3
    assert evaluation.raw.tolist() == [BEHAVIOR] * 3


def test_evaluation_does_not_mutate_stored_labels(monkeypatch) -> None:
    """Masking to the identity must not edit the annotations it was read from.

    ``TrackLabels.get_labels`` returns the stored array by reference, so
    clearing the absent frames on it would leave the project's in-memory
    annotations permanently missing those labels.
    """
    num_frames = 6
    labels = np.array([BEHAVIOR] * num_frames, dtype=np.int8)
    valid = np.array([True, True, True, False, False, False])

    project = _FakeProject(
        labels_by_video={"video.avi": {"0": labels}},
        poses={"video.avi": _FakePose(num_frames, {0: valid})},
    )
    _patch_prediction(monkeypatch, {0: np.full(num_frames, BEHAVIOR, dtype=np.int8)})

    evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("video.avi", 0)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    stored = project.video_labels["video.avi"].track_labels["0"].labels
    assert stored.tolist() == [BEHAVIOR] * num_frames


def test_evaluation_spans_all_group_members_and_opens_each_pose_once(monkeypatch) -> None:
    """A group with several identities across videos is concatenated, pose files opened once."""
    labels = np.array([BEHAVIOR, NOT_BEHAVIOR], dtype=np.int8)
    valid = np.ones(2, dtype=bool)

    project = _FakeProject(
        labels_by_video={
            "a.avi": {"0": labels, "1": labels},
            "b.avi": {"0": labels},
        },
        poses={
            "a.avi": _FakePose(2, {0: valid, 1: valid}),
            "b.avi": _FakePose(2, {0: valid}),
        },
    )
    _patch_prediction(monkeypatch, {0: labels, 1: labels})

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("a.avi", 0), ("b.avi", 0), ("a.avi", 1)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    assert evaluation is not None
    assert len(evaluation.truth) == 6
    assert project.opened_poses == ["a.avi", "b.avi"]


def test_features_released_before_next_identity(monkeypatch) -> None:
    """One identity's features object is freed before the next one is built.

    The function's docstring claims a one-identity-at-a-time memory bound; a
    full-video feature matrix is large enough that holding the previous
    identity's reference past the point inference is done with it would let
    two coexist at the loop boundary, defeating that bound.
    """
    labels = np.array([BEHAVIOR, BEHAVIOR], dtype=np.int8)
    valid = np.ones(2, dtype=bool)
    project = _FakeProject(
        labels_by_video={"video.avi": {"0": labels, "1": labels}},
        poses={"video.avi": _FakePose(2, {0: valid, 1: valid})},
    )

    class _FakeFeatures:
        """Stand-in whose instances can be weakly referenced."""

    created_refs: list[weakref.ReferenceType] = []

    def _make_features(_video, _identity, *_args, **_kwargs):
        obj = _FakeFeatures()
        created_refs.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(cv_postprocessing, "IdentityFeatures", _make_features)

    def _fake_predict(_classifier, _features, _window_size) -> IdentityPrediction:
        predictions = np.array([BEHAVIOR, BEHAVIOR], dtype=np.int8)
        return IdentityPrediction(
            probabilities=np.zeros((2, 2), dtype=np.float32),
            predictions=predictions,
            confidence=np.array([0.9, 0.9], dtype=np.float32),
        )

    monkeypatch.setattr(cv_postprocessing, "predict_identity", _fake_predict)

    first_identity_alive_at_second: list[bool] = []

    def _status_callback(msg: str) -> None:
        if "[1]" in msg:
            gc.collect()
            first_identity_alive_at_second.append(created_refs[0]() is not None)

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("video.avi", 0), ("video.avi", 1)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
        status_callback=_status_callback,
    )

    assert evaluation is not None
    assert len(created_refs) == 2
    assert first_identity_alive_at_second == [False]


def test_evaluation_returns_none_when_no_labeled_frames(monkeypatch) -> None:
    """A group whose members have no labeled frames yields nothing to score."""
    num_frames = 4
    labels = np.full(num_frames, NONE, dtype=np.int8)
    project = _FakeProject(
        labels_by_video={"video.avi": {"0": labels}},
        poses={"video.avi": _FakePose(num_frames, {0: np.ones(num_frames, dtype=bool)})},
    )
    _patch_prediction(monkeypatch, {0: np.zeros(num_frames, dtype=np.int8)})

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("video.avi", 0)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    assert evaluation is None


def test_evaluation_skips_videos_without_annotations(monkeypatch) -> None:
    """A member whose video has no annotation file is skipped, not fatal."""
    labels = np.array([BEHAVIOR, NOT_BEHAVIOR], dtype=np.int8)
    valid = np.ones(2, dtype=bool)
    project = _FakeProject(
        labels_by_video={"a.avi": {"0": labels}},
        poses={"a.avi": _FakePose(2, {0: valid}), "missing.avi": _FakePose(2, {0: valid})},
    )
    _patch_prediction(monkeypatch, {0: labels})

    evaluation = evaluate_group_with_postprocessing(
        classifier=object(),
        project=project,
        behavior="Walk",
        members=[("a.avi", 0), ("missing.avi", 0)],
        pipeline=_stitching_pipeline(),
        behavior_settings={"window_size": 5},
        window_size=5,
    )

    assert evaluation is not None
    assert len(evaluation.truth) == 2


def test_evaluation_honors_terminate_callback(monkeypatch) -> None:
    """The terminate callback is given a chance to abort before each identity."""
    labels = np.array([BEHAVIOR, NOT_BEHAVIOR], dtype=np.int8)
    project = _FakeProject(
        labels_by_video={"a.avi": {"0": labels}},
        poses={"a.avi": _FakePose(2, {0: np.ones(2, dtype=bool)})},
    )
    _patch_prediction(monkeypatch, {0: labels})

    def _terminate() -> None:
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        evaluate_group_with_postprocessing(
            classifier=object(),
            project=project,
            behavior="Walk",
            members=[("a.avi", 0)],
            pipeline=_stitching_pipeline(),
            behavior_settings={"window_size": 5},
            window_size=5,
            terminate_callback=_terminate,
        )


@pytest.mark.parametrize(
    ("label_filter", "scored"),
    [(TRAINING_FILTER, [BEHAVIOR] * 3), (LabelFilter(), [BEHAVIOR] * 3 + [NOT_BEHAVIOR] * 4)],
    ids=["people-only", "with-ai"],
)
def test_only_labels_training_uses_are_scored(
    monkeypatch: pytest.MonkeyPatch, label_filter: LabelFilter, scored: list[int]
) -> None:
    """AI labels no person has confirmed are ground truth only if training includes them."""
    labels = VideoLabels("a.avi", 10, editor=Editor("alice"))
    labels.get_track_labels("0", "Walk").label_behavior(0, 2)
    labels.editor = Editor("alice", agent="claude-code/claude-opus-5-5")
    labels.get_track_labels("0", "Walk").label_not_behavior(5, 8)
    project = _FakeProject({}, {"a.avi": _FakePose(10, {0: np.ones(10, dtype=bool)})})
    project.video_labels["a.avi"] = labels
    project.training_label_filter = label_filter
    _patch_prediction(monkeypatch, {0: np.full(10, BEHAVIOR, dtype=np.int8)})

    evaluation = evaluate_group_with_postprocessing(
        classifier=None,
        project=project,
        behavior="Walk",
        members=[("a.avi", 0)],
        pipeline=_stitching_pipeline(),
        behavior_settings={},
        window_size=5,
    )

    assert evaluation is not None
    assert evaluation.truth.tolist() == scored
    assert len(evaluation.raw) == len(evaluation.postprocessed) == len(scored)
