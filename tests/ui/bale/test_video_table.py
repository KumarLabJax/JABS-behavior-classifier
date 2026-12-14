"""The Videos table's cells (``jabs.ui.bale.video_table``)."""

from typing import Any

from jabs.bale.comment_tags import VideoCommentAnnotation
from jabs.bale.video_screener import VideoSummaryRecord
from jabs.ui.bale.video_table import (
    FAINT_HEX,
    LABELED_HEX,
    MUTED_HEX,
    NEAR_MISS_HEX,
    UNCERTAIN_HEX,
    VideoCell,
    video_row_cells,
)


def _cells(**kw: Any) -> list[VideoCell]:
    """Return the cells of one video at 30 fps."""
    args: dict[str, Any] = {"video": "/data/cage1_2024-01-02_v1.mp4", "has_predictions": True}
    args.update(kw)
    return video_row_cells(VideoSummaryRecord(**args), source="predictions", fps=30.0)


def test_nine_columns() -> None:
    """A row has a cell for every column but Seen."""
    assert len(_cells()) == 9


def test_video_cell() -> None:
    """The video cell shows the short name, its first tag and how many more there are."""
    ann = VideoCommentAnnotation(start=0, end=5, tag="x", hashtags=("x", "y"))
    cell = _cells(comment_tags=("x", "y", "z"), comment_annotations=(ann,), n_animals=2)[0]
    assert cell.text.endswith("  #x +2")
    assert cell.tooltip is not None
    assert cell.tooltip.startswith("/data/cage1_2024-01-02_v1.mp4 (2 animal tracks)")


def test_bucket_cell() -> None:
    """The bucket cell shows the display name, emphasized and marked unless Normal."""
    cell = _cells(
        primary_bucket="E3a Low-Conf Beh", outlier_tags=["E3a_low_conf_pos"], outlier_score=0.7
    )[1]
    assert (cell.text, cell.weight, cell.severity) == ("Uncertain Bouts", "medium", "error")
    assert cell.tooltip == "Uncertain Bouts (E3a_low_conf_pos)"
    normal = _cells()[1]
    assert (normal.weight, normal.severity, normal.tooltip) == ("normal", "neutral", "Normal")


def test_count_cells() -> None:
    """Frames, bouts and longest bout show counts; zero counts are muted."""
    frames, bouts, longest = _cells(
        pred_pos_frames=300, pred_pos_pct=12.5, pred_bout_count=4, pred_max_bout_frames=90
    )[2:5]
    assert (frames.text, frames.color) == ("300f (12.5%)", None)
    assert (bouts.text, bouts.color) == ("4", None)
    assert longest.text == "90f (3.0s)"
    frames, bouts, longest = _cells()[2:5]
    assert (frames.text, frames.color, bouts.color, longest.text) == (
        "0f (0.0%)",
        MUTED_HEX,
        MUTED_HEX,
        "—",
    )


def test_low_confidence_cell() -> None:
    """Low-confidence bouts are counted with their lowest confidence and emphasized."""
    cell = _cells(pred_low_conf_pos_bouts=2, pred_min_bout_prob=0.41)[5]
    assert (cell.text, cell.color, cell.weight) == ("2 (0.41)", UNCERTAIN_HEX, "medium")
    tagged = _cells(outlier_tags=["E3a_low_conf_pos"], pred_min_bout_prob=0.41)[5]
    assert (tagged.text, tagged.color) == ("min 0.41", UNCERTAIN_HEX)
    empty = _cells()[5]
    assert (empty.text, empty.color, empty.weight, empty.tooltip) == ("—", FAINT_HEX, None, None)


def test_near_miss_cell() -> None:
    """Near-miss spans show their count and length in seconds."""
    cell = _cells(pred_low_conf_none_spans=3, pred_low_conf_none_frames=75)[6]
    assert (cell.text, cell.color, cell.weight) == ("3 (2.5s)", NEAR_MISS_HEX, "medium")
    assert _cells()[6].text == "—"


def test_confidence_cell() -> None:
    """Confidence shows behavior probability, else None probability, else a dash."""
    assert _cells(pred_pos_frames=5, pred_mean_prob=0.87)[7].text == "87%"
    assert _cells(pred_mean_none_prob=0.9)[7].text == "90% None"
    assert _cells()[7].text == "—"
    assert _cells(has_predictions=False)[7].text == "No Preds"


def test_labels_cell() -> None:
    """Labels show positive and negative bouts and dual-class tracks."""
    cell = _cells(
        has_labels=True, label_pos_bouts=3, label_neg_bouts=1, label_dual_class_tracks=2
    )[8]
    assert (cell.text, cell.color, cell.weight) == ("3+ / 1\u2212 (2 CV)", LABELED_HEX, "medium")
    unlabeled = _cells()[8]
    assert (unlabeled.text, unlabeled.color, unlabeled.tooltip) == ("Unlabeled", MUTED_HEX, None)
