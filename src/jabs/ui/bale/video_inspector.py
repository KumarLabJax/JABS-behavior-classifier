"""The text of the Videos tab's inspector card for the selected video."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

from jabs.bale import frames_to_seconds

from .display_labels import plural

if TYPE_CHECKING:
    from jabs.bale.video_screener import VideoFocalEvent, VideoMetricSource, VideoSummaryRecord

logger = logging.getLogger(__name__)

# Shown in the card when no video matches the filters.
NO_MATCH_TITLE = "No videos match current filter"
NO_MATCH_META = "Choose 'All Videos', uncheck 'To Do', or clear search"
NO_MATCH_SUMMARY = "No videos match filter"
NO_MATCH_DETAIL = (
    "Zero videos match the active filter. Switch to 'All Videos' above, "
    "uncheck 'To Do', or uncheck 'Unlabeled Only' to inspect the full project."
)


def video_card_meta(rec: VideoSummaryRecord, *, source: VideoMetricSource, fps: float) -> str:
    """Return the card's one-line behavior summary: frames, bouts, longest bout, animals.

    Args:
        rec: The video's summary.
        source: Whether metrics come from predictions or labels.
        fps: The video's frame rate, for durations in seconds.

    Returns:
        The summary line.
    """
    src = source
    vid_fps = fps
    f_cnt = rec.active_frames(src)
    pct = rec.active_pct(src)
    b_cnt = rec.active_bouts(src)
    max_b = rec.active_max_bout(src)
    return (
        f"{f_cnt:,}f ({pct:.1f}% • {frames_to_seconds(f_cnt, vid_fps):.1f}s)  •  {plural(b_cnt, 'bout')}  •  "
        f"Max {max_b}f ({frames_to_seconds(max_b, vid_fps):.1f}s)  •  {plural(rec.n_animals, 'animal')}"
    )


def video_diagnosis_text(
    rec: VideoSummaryRecord,
    *,
    source: VideoMetricSource,
    fps: float,
    focal: VideoFocalEvent,
    focal_animal: str,
    comment_tags: str,
) -> str:
    """Return the card's diagnosis: the video's signals, its labels and the focal event.

    Args:
        rec: The video's summary.
        source: Whether metrics come from predictions or labels.
        fps: The video's frame rate, for durations in seconds.
        focal: The event the card jumps to.
        focal_animal: The display name of the focal event's animal.
        comment_tags: The video's comments and tags, one per line, or ``""``.

    Returns:
        Two lines (signals; labels and focal event), plus the comments and tags
        when there are any.
    """
    src = source
    vid_fps = fps
    f_cnt = rec.active_frames(src)
    b_cnt = rec.active_bouts(src)
    multi_tags = comment_tags

    # Build crisp 2-line plain-English summary (Line 1: signals; Line 2: labels & focal jump)
    line1_parts: list[str] = []
    if f_cnt == 0 and b_cnt == 0:
        if rec.pred_low_conf_none_spans > 0:
            line1_parts.append(
                f"Zero behavior • {plural(rec.pred_low_conf_none_spans, 'near-miss span')} "
                f"({frames_to_seconds(rec.pred_low_conf_none_frames, vid_fps):.1f}s) may hide missed bouts"
            )
        elif rec.has_predictions and math.isfinite(rec.pred_mean_none_prob):
            line1_parts.append(
                f"Zero behavior • {rec.pred_mean_none_prob * 100:.1f}% Not-Behavior conf "
                f"({rec.valid_frames:,} valid frames)"
            )
        else:
            line1_parts.append("Zero behavior frames and 0 bouts recorded")
    else:
        if rec.has_predictions and math.isfinite(rec.pred_mean_prob):
            line1_parts.append(
                f"Pred conf {rec.pred_mean_prob * 100:.0f}% ({rec.pred_bouts_per_min:.1f} bouts/min)"
            )
        if rec.pred_low_conf_pos_bouts > 0:
            line1_parts.append(
                f"Uncertain: {rec.pred_low_conf_pos_bouts} bouts (min {rec.pred_min_bout_prob:.2f})"
            )
        if rec.pred_low_conf_none_spans > 0:
            line1_parts.append(
                f"Possible misses: {rec.pred_low_conf_none_spans} spans "
                f"({frames_to_seconds(rec.pred_low_conf_none_frames, vid_fps):.1f}s)"
            )
        if rec.pred_postproc_fragility >= 0.35:
            line1_parts.append(
                f"Filter shift: {rec.pred_postproc_fragility * 100:.0f}% raw vs smoothed"
            )
        if math.isfinite(rec.pred_chiral_asymmetry) and rec.pred_chiral_asymmetry >= 0.70:
            line1_parts.append(f"Left/right skew {rec.pred_chiral_asymmetry * 100:.0f}%")

    if rec.has_labels:
        cv_part = (
            f" ({plural(rec.label_dual_class_tracks, 'CV track')})"
            if rec.label_dual_class_tracks > 0
            else ""
        )
        lbl_summary = f"Labels: {rec.label_pos_bouts}+ / {rec.label_neg_bouts}\u2212{cv_part}"
    else:
        lbl_summary = "Unlabeled"
    focal_summary = f"Focal: {focal_animal} @ frame {focal.start_frame} ({focal.reason})"
    line1 = " • ".join(line1_parts) if line1_parts else "Whole-video summary ready"
    line2 = f"{lbl_summary}  •  {focal_summary}"

    diag_text = f"{line1}\n{line2}"
    if multi_tags:
        diag_text = f"{diag_text}\nComments / #Tags:\n{multi_tags}"
    return diag_text


def inspect_predictions_tooltip(rec: VideoSummaryRecord) -> str:
    """Return the tooltip of the card's Inspect Predictions button.

    Args:
        rec: The video's summary.

    Returns:
        Why the button is disabled when every predicted bout is labeled, otherwise
        what it does.
    """
    if rec.pred_bout_count > 0 and rec.unlabeled_pred_bouts == 0:
        return "All predicted bouts in this video are already labeled (inspect on the Labels tab)"
    return "Filter the Predictions tab to inspect predicted bouts in this video"
