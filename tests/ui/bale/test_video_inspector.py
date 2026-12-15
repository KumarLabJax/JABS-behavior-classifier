"""The Videos inspector card text (``jabs.ui.bale.video_inspector``)."""

from typing import Any

import pytest

from jabs.bale.video_screener import VideoFocalEvent, VideoSummaryRecord
from jabs.ui.bale.video_inspector import (
    inspect_predictions_tooltip,
    video_card_meta,
    video_diagnosis_text,
)

FOCAL = VideoFocalEvent(identity=1, start_frame=120, end_frame=150, reason="longest")


def _video(**kw: Any) -> VideoSummaryRecord:
    """Build one video summary with predictions."""
    return VideoSummaryRecord(video="cage1_v1.mp4", has_predictions=True, **kw)


def _diagnosis(rec: VideoSummaryRecord, comment_tags: str = "") -> list[str]:
    """Return the diagnosis lines for ``rec`` at 30 fps."""
    return video_diagnosis_text(
        rec,
        source="predictions",
        fps=30.0,
        focal=FOCAL,
        focal_animal="Mouse B",
        comment_tags=comment_tags,
    ).split("\n")


def test_video_card_meta() -> None:
    """The meta line lists frames, bouts, the longest bout and animals."""
    rec = _video(
        pred_pos_frames=1500,
        pred_pos_pct=4.25,
        pred_bout_count=1,
        pred_max_bout_frames=60,
        n_animals=3,
    )
    assert video_card_meta(rec, source="predictions", fps=30.0) == (
        "1,500f (4.2% • 50.0s)  •  1 bout  •  Max 60f (2.0s)  •  3 animals"
    )


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (
            {"pred_low_conf_none_spans": 2, "pred_low_conf_none_frames": 45},
            "Zero behavior • 2 near-miss spans (1.5s) may hide missed bouts",
        ),
        (
            {"pred_mean_none_prob": 0.975, "valid_frames": 9000},
            "Zero behavior • 97.5% Not-Behavior conf (9,000 valid frames)",
        ),
        ({}, "Zero behavior frames and 0 bouts recorded"),
    ],
    ids=["near-misses", "none-confidence", "nothing"],
)
def test_diagnosis_zero_behavior(kw: dict[str, Any], expected: str) -> None:
    """A video with no behavior names near-misses or its Not-Behavior confidence."""
    assert _diagnosis(_video(**kw))[0] == expected


def test_diagnosis_signals() -> None:
    """A video with behavior lists each signal that applies."""
    rec = _video(
        pred_pos_frames=300,
        pred_bout_count=5,
        pred_mean_prob=0.82,
        pred_bouts_per_min=1.25,
        pred_low_conf_pos_bouts=2,
        pred_min_bout_prob=0.41,
        pred_low_conf_none_spans=1,
        pred_low_conf_none_frames=30,
        pred_postproc_fragility=0.35,
        pred_chiral_asymmetry=0.7,
    )
    assert _diagnosis(rec)[0] == (
        "Pred conf 82% (1.2 bouts/min) • Uncertain: 2 bouts (min 0.41) • "
        "Possible misses: 1 spans (1.0s) • Filter shift: 35% raw vs smoothed • "
        "Left/right skew 70%"
    )


def test_diagnosis_without_signals() -> None:
    """A video with behavior but no signal says the summary is ready."""
    assert _diagnosis(_video(pred_pos_frames=10, pred_bout_count=1))[0] == (
        "Whole-video summary ready"
    )


def test_diagnosis_labels_focal_and_tags() -> None:
    """The second line gives labels and the focal event; comments follow."""
    rec = _video(has_labels=True, label_pos_bouts=3, label_neg_bouts=1, label_dual_class_tracks=1)
    assert _diagnosis(rec, comment_tags="#x note") == [
        "Zero behavior frames and 0 bouts recorded",
        "Labels: 3+ / 1\u2212 (1 CV track)  •  Focal: Mouse B @ frame 120 (longest)",
        "Comments / #Tags:",
        "#x note",
    ]
    assert _diagnosis(_video())[1] == "Unlabeled  •  Focal: Mouse B @ frame 120 (longest)"


@pytest.mark.parametrize(
    ("bouts", "unlabeled", "all_labeled"),
    [(4, 0, True), (4, 2, False), (0, 0, False)],
    ids=["all-labeled", "some-unlabeled", "no-predictions"],
)
def test_inspect_predictions_tooltip(bouts: int, unlabeled: int, all_labeled: bool) -> None:
    """The tooltip explains when every predicted bout is already labeled."""
    tip = inspect_predictions_tooltip(
        _video(pred_bout_count=bouts, unlabeled_pred_bouts=unlabeled)
    )
    assert tip.startswith("All predicted bouts") is all_labeled
