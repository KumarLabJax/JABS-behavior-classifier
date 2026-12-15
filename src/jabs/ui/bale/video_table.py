"""The text, sort keys, tooltips and emphasis of the Videos table's cells."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from jabs.bale import frames_to_seconds
from jabs.bale.comment_tags import format_comment_summary

from .display_labels import (
    VIDEO_BUCKET_SEVERITY,
    display_video_bucket,
    plural,
    short_video_name,
)

if TYPE_CHECKING:
    from jabs.bale.video_screener import VideoMetricSource, VideoSummaryRecord

    from .theme import IssueSeverity

logger = logging.getLogger(__name__)

# Text colors for empty, flagged and labeled cells.
MUTED_HEX = "#64748B"
FAINT_HEX = "#94A3B8"
UNCERTAIN_HEX = "#991B1B"
NEAR_MISS_HEX = "#92400E"
LABELED_HEX = "#166534"


@dataclass(frozen=True)
class VideoCell:
    """One cell of the Videos table.

    Attributes:
        text: The cell text.
        sort_key: The value the column sorts by.
        tooltip: The tooltip, or None for none.
        color: The text color as hex, or None for the default.
        weight: ``"medium"`` or ``"normal"`` to set the font weight, or None to leave it.
        severity: The screening severity whose dot and color mark the cell, or None.
    """

    text: str
    sort_key: Any
    tooltip: str | None = None
    color: str | None = None
    weight: Literal["medium", "normal"] | None = None
    severity: IssueSeverity | None = None


def video_row_cells(
    rec: VideoSummaryRecord, *, source: VideoMetricSource, fps: float
) -> list[VideoCell]:
    """Return the Videos table cells for one video, except the Seen column.

    Args:
        rec: The video's summary.
        source: Whether metrics come from predictions or labels.
        fps: The video's frame rate, for durations in seconds.

    Returns:
        The cells for the Video, Bucket, Frames, Bouts, Max Bout, Low-Conf, Near-Miss,
        Conf and Labels columns, in that order.
    """
    src = source
    short_vid = short_video_name(rec.video)
    # Col 0: Video (+ concise primary #hashtag badge when annotated)
    vid_cell_txt = (
        f"{short_vid}  #{rec.comment_tags[0]}"
        + (f" +{len(rec.comment_tags) - 1}" if len(rec.comment_tags) > 1 else "")
        if rec.comment_tags
        else short_vid
    )
    vid_tip = f"{rec.video} ({plural(rec.n_animals, 'animal track')})"
    if rec.comment_annotations:
        _, multi_tags = format_comment_summary(rec.comment_annotations)
        if multi_tags:
            vid_tip = f"{vid_tip}\n{multi_tags}"
    video_cell = VideoCell(
        vid_cell_txt, sort_key=(short_vid.lower(), rec.video.lower()), tooltip=vid_tip
    )

    # Col 1: Screening Bucket (quiet semantic dot + plain label, zero loud fills)
    disp_bucket = display_video_bucket(rec.primary_bucket)
    bucket_cell = VideoCell(
        disp_bucket,
        sort_key=(
            float(rec.outlier_score),
            rec.active_frames(src),
            rec.active_bouts(src),
        ),
        tooltip=f"{disp_bucket}"
        + (f" ({', '.join(rec.outlier_tags)})" if rec.outlier_tags else ""),
        weight="medium" if rec.primary_bucket != "Normal" else "normal",
        severity=VIDEO_BUCKET_SEVERITY.get(rec.primary_bucket, "neutral"),
    )

    # Col 2: Frames (%)
    f_cnt = rec.active_frames(src)
    pct = rec.active_pct(src)
    sec_tot = frames_to_seconds(f_cnt, fps)
    f_txt = f"{f_cnt:,}f ({pct:.1f}%)" if f_cnt > 0 else "0f (0.0%)"
    frames_cell = VideoCell(
        f_txt,
        sort_key=(int(f_cnt), float(pct)),
        tooltip=f"{f_cnt:,} frames ({sec_tot:.1f} s) out of {rec.valid_frames:,} valid frames",
        color=MUTED_HEX if f_cnt == 0 else None,
    )

    # Col 3: Bouts
    b_cnt = rec.active_bouts(src)
    bouts_cell = VideoCell(
        str(b_cnt),
        sort_key=(int(b_cnt), int(f_cnt)),
        tooltip=(
            f"{plural(b_cnt, 'bout')} across {plural(rec.n_animals, 'animal track')} "
            f"({rec.pred_bouts_per_min:.1f} bouts/min)"
        ),
        color=MUTED_HEX if b_cnt == 0 else None,
    )

    # Col 4: Max Bout
    max_b = rec.active_max_bout(src)
    mb_txt = f"{max_b}f ({frames_to_seconds(max_b, fps):.1f}s)" if max_b > 0 else "—"
    max_cell = VideoCell(mb_txt, sort_key=int(max_b))

    # Col 5: Low-Conf Behavior (E3a) — clean typography, no noisy cell background
    e3a_b = rec.pred_low_conf_pos_bouts
    if e3a_b > 0:
        min_p_s = (
            f" ({rec.pred_min_bout_prob:.2f})" if math.isfinite(rec.pred_min_bout_prob) else ""
        )
        e3a_txt = f"{e3a_b}{min_p_s}"
        e3a_sort: tuple[float, ...] = (
            e3a_b,
            rec.pred_low_conf_pos_frames,
            -(rec.pred_min_bout_prob if math.isfinite(rec.pred_min_bout_prob) else 1.0),
        )
    elif "E3a_low_conf_pos" in rec.outlier_tags and math.isfinite(rec.pred_min_bout_prob):
        e3a_txt = f"min {rec.pred_min_bout_prob:.2f}"
        e3a_sort = (0, 1, -rec.pred_min_bout_prob)
    else:
        e3a_txt = "—"
        e3a_sort = (0, 0, -1.0)
    if e3a_b > 0 or "E3a_low_conf_pos" in rec.outlier_tags:
        e3a_cell = VideoCell(
            e3a_txt,
            sort_key=e3a_sort,
            tooltip=(
                f"{plural(e3a_b, 'low-confidence behavior bout')} "
                f"(min bout confidence {rec.pred_min_bout_prob:.2f})"
            ),
            color=UNCERTAIN_HEX,
            weight="medium",
        )
    else:
        e3a_cell = VideoCell(e3a_txt, sort_key=e3a_sort, color=FAINT_HEX)

    # Col 6: Near-Miss Not-Behavior (E3b) — `count (seconds)` avoids `s` unit collision
    e3b_s = rec.pred_low_conf_none_spans
    if e3b_s > 0:
        e3b_sec = frames_to_seconds(rec.pred_low_conf_none_frames, fps)
        e3b_cell = VideoCell(
            f"{e3b_s} ({e3b_sec:.1f}s)",
            sort_key=(e3b_s, rec.pred_low_conf_none_frames),
            tooltip=(
                f"{plural(e3b_s, 'standalone near-miss Not-Behavior span')} "
                f"({rec.pred_low_conf_none_frames} frames = "
                f"{frames_to_seconds(rec.pred_low_conf_none_frames, fps):.1f} s)"
            ),
            color=NEAR_MISS_HEX,
            weight="medium",
        )
    else:
        e3b_cell = VideoCell("—", sort_key=(0, 0), color=FAINT_HEX)

    # Col 7: Conf (behavior prob if behavior > 0 else Not-Behavior confidence)
    if rec.has_predictions:
        if rec.pred_pos_frames > 0 and math.isfinite(rec.pred_mean_prob):
            conf_val = float(rec.pred_mean_prob)
            conf_txt = f"{conf_val * 100:.0f}%"
        elif math.isfinite(rec.pred_mean_none_prob):
            conf_val = float(rec.pred_mean_none_prob)
            conf_txt = f"{conf_val * 100:.0f}% None"
        else:
            conf_val = -1.0
            conf_txt = "—"
    else:
        conf_val = -1.0
        conf_txt = "No Preds"
    conf_cell = VideoCell(conf_txt, sort_key=conf_val)

    # Col 8: Human Labels Summary — clean text without ✓ so it never collides with Seen ✓
    if rec.has_labels:
        lbl_tot = rec.label_pos_frames + rec.label_neg_frames
        lbl_txt = f"{rec.label_pos_bouts}+ / {rec.label_neg_bouts}\u2212"
        if rec.label_dual_class_tracks > 0:
            lbl_txt += f" ({rec.label_dual_class_tracks} CV)"
        labels_cell = VideoCell(
            lbl_txt,
            sort_key=(2, rec.label_dual_class_tracks, lbl_tot),
            tooltip=(
                f"Human labels: {rec.label_pos_frames}f Pos ({plural(rec.label_pos_bouts, 'bout')}), "
                f"{rec.label_neg_frames}f Neg ({plural(rec.label_neg_bouts, 'bout')}), "
                f"{plural(rec.label_dual_class_tracks, 'dual-class CV track')}"
            ),
            color=LABELED_HEX,
            weight="medium",
        )
    else:
        labels_cell = VideoCell("Unlabeled", sort_key=(0, 0, 0), color=MUTED_HEX)

    return [
        video_cell,
        bucket_cell,
        frames_cell,
        bouts_cell,
        max_cell,
        e3a_cell,
        e3b_cell,
        conf_cell,
        labels_cell,
    ]
