"""Keeping BALE's bouts in step with label edits made in the main JABS window.

When the user labels or clears frames on the main window's timeline, BALE reads the
loaded video's live labels, works out each bout's label from them, and updates the bout
and its review state to match.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.project.track_labels import TrackLabels

if TYPE_CHECKING:
    from .examined_store import ExaminedBoutStore
    from .models import BoutRecord
    from .review_state import ReviewState

logger = logging.getLogger(__name__)

_POS_VAL = int(TrackLabels.Label.BEHAVIOR.value)
_NEG_VAL = int(TrackLabels.Label.NOT_BEHAVIOR.value)
ALL_BEHAVIORS_EDIT_MARKER: str = "*"

# Notes saved for bouts changed from the main window.
CLEARED_IN_JABS_NOTE = "○ Cleared (No Label) in JABS"


@dataclass(frozen=True)
class LiveLabel:
    """A bout's label as the main window's live labels have it.

    Attributes:
        labeled: Whether any of the bout's frames carry a label.
        behavior: The labeled behavior.
        class_name: The labeled class.
        is_positive: Whether the label is the behavior rather than not-behavior / None.
    """

    labeled: bool
    behavior: str
    class_name: str
    is_positive: bool


def annotation_signature(live_labels: Any) -> tuple[Any, ...] | None:
    """Build a comparable snapshot of `VideoLabels.timeline_annotations`."""
    t_anns = getattr(live_labels, "timeline_annotations", None)
    serialize_fn = getattr(t_anns, "serialize", None) if t_anns is not None else None
    if callable(serialize_fn):
        items = [
            (
                d.get("start"),
                d.get("end"),
                d.get("tag"),
                d.get("description"),
                d.get("identity"),
                d.get("color"),
            )
            for d in serialize_fn()
        ]
        return tuple(sorted(items, key=str))
    if isinstance(t_anns, Sized):
        return (len(t_anns),)
    return None


def infer_live_label(
    rec: BoutRecord,
    live_labels: Any,
    *,
    is_multiclass: bool,
    mc_behaviors: Sequence[str],
    report_behavior: str,
    n_frames_live: int,
) -> LiveLabel | None:
    """Return a bout's label according to the main window's live labels.

    In a multi-class project the label is the behavior (or None) labeled on the most
    of the bout's frames. In a binary project it is the bout's behavior, positive
    when at least as many frames are labeled behavior as not-behavior.

    Args:
        rec: The bout.
        live_labels: The loaded video's ``VideoLabels``.
        is_multiclass: Whether the project is multi-class.
        mc_behaviors: None and every behavior, for a multi-class project.
        report_behavior: The report's behavior, used when the bout has none.
        n_frames_live: The loaded video's frame count, or 0 when unknown.

    Returns:
        The live label (``labeled`` is False when no frame is labeled), or None when
        the bout has no frames within the video.
    """
    ident_str = str(rec.identity)
    s = max(0, int(rec.start_frame))
    e = int(rec.end_frame)
    if n_frames_live > 0:
        e = min(n_frames_live - 1, e)
    if s > e:
        return None
    pos_val = _POS_VAL
    neg_val = _NEG_VAL

    new_labeled = False
    new_is_pos = False
    new_beh = rec.behavior
    new_cls = rec.class_name

    if is_multiclass:
        best_cnt = 0
        best_name = ""
        for b_name in mc_behaviors:
            try:
                arr = live_labels.get_track_labels(ident_str, b_name).get_labels()
            except Exception:
                continue
            if len(arr) <= s:
                continue
            cnt = int(np.count_nonzero(np.asarray(arr[s : e + 1]) == pos_val))
            if cnt > best_cnt:
                best_cnt = cnt
                best_name = b_name
        if best_cnt > 0:
            new_labeled = True
            new_beh = best_name
            new_cls = best_name
            new_is_pos = best_name != MULTICLASS_NONE_BEHAVIOR
    else:
        beh_key = (
            rec.behavior
            if (rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR)
            else report_behavior
        )
        try:
            arr = live_labels.get_track_labels(ident_str, beh_key).get_labels()
        except Exception:
            arr = None
        if arr is not None and len(arr) > s:
            sl = np.asarray(arr[s : e + 1])
            n_pos = int(np.count_nonzero(sl == pos_val))
            n_neg = int(np.count_nonzero(sl == neg_val))
            if n_pos > 0 or n_neg > 0:
                new_labeled = True
                new_beh = beh_key
                new_is_pos = n_pos >= n_neg
                new_cls = beh_key if new_is_pos else f"Not-{beh_key}"

    return LiveLabel(new_labeled, new_beh, new_cls, new_is_pos)


def apply_live_label(
    rec: BoutRecord,
    live: LiveLabel,
    state: ReviewState,
    store: ExaminedBoutStore,
) -> bool:
    """Update a bout and its review state to match its live label.

    A bout labeled in the main window becomes that label. A former prediction whose
    label was cleared goes back to being a prediction. A manual label that was
    cleared becomes No Label. The store is changed in memory only.

    Args:
        rec: The bout, changed in place; its origin fields must be filled.
        live: Its live label.
        state: The review state, changed in place.
        store: The examined store, changed in memory.

    Returns:
        Whether the bout changed.
    """
    origin_src = str(getattr(rec, "origin_source", rec.source))
    new_beh, new_cls, new_is_pos = live.behavior, live.class_name, live.is_positive
    if live.labeled:
        was_same = (
            rec.source == "labeled"
            and rec.class_name == new_cls
            and rec.is_positive == new_is_pos
            and rec.bout_id not in state.unlabeled_ids
            and rec.bout_id not in state.deleted_ids
        )
        if not was_same:
            rec.source = "labeled"
            rec.behavior = new_beh
            rec.class_name = new_cls
            rec.is_positive = new_is_pos
            state.deleted_ids.discard(rec.bout_id)
            state.unlabeled_ids.discard(rec.bout_id)
            state.examined_only_ids.discard(rec.bout_id)
            state.reviewed_ids.add(rec.bout_id)
            state.pinned_ids.add(rec.bout_id)
            gui_note = f"✓ Labeled {new_cls} in JABS"
            state.notes[rec.bout_id] = gui_note
            store.mark(rec, action="gui_edit", note=gui_note, persist=False)
            return True
        return False
    if origin_src == "predicted" and rec.source == "labeled":
        rec.source = "predicted"
        rec.behavior = str(getattr(rec, "origin_behavior", rec.behavior))
        rec.class_name = str(getattr(rec, "origin_class_name", rec.class_name))
        rec.is_positive = bool(getattr(rec, "origin_is_positive", True))
        state.reviewed_ids.discard(rec.bout_id)
        state.examined_only_ids.discard(rec.bout_id)
        state.unlabeled_ids.discard(rec.bout_id)
        state.notes.pop(rec.bout_id, None)
        store.unmark(rec, persist=False)
        return True
    if (
        origin_src == "labeled"
        and rec.source == "labeled"
        and rec.bout_id not in state.unlabeled_ids
    ):
        rec.class_name = "No Label"
        rec.is_positive = False
        state.unlabeled_ids.add(rec.bout_id)
        state.examined_only_ids.discard(rec.bout_id)
        state.reviewed_ids.add(rec.bout_id)
        state.pinned_ids.add(rec.bout_id)
        state.notes[rec.bout_id] = CLEARED_IN_JABS_NOTE
        store.mark(rec, action="no_label", note=CLEARED_IN_JABS_NOTE, persist=False)
        return True
    return False


def apply_external_edit_to_selected(
    rec: BoutRecord,
    *,
    now_labeled: bool | None,
    auto_advance: bool,
    state: ReviewState,
    store: ExaminedBoutStore,
) -> bool:
    """Review the selected bout after a main-window edit on it left its label unchanged.

    Labeling it confirms its label; clearing it (with Auto-Advance on) leaves it
    unlabeled. A bout already reviewed is left as is. The store is changed in memory.

    Args:
        rec: The selected bout.
        now_labeled: Whether its live label is labeled, or None when unknown.
        auto_advance: Whether Auto-Advance is on.
        state: The review state, changed in place.
        store: The examined store, changed in memory.

    Returns:
        Whether to treat the bout as changed, so the view refreshes and Auto-Advance
        can move on.
    """
    cur_rec = rec
    if now_labeled is True:
        if cur_rec.bout_id not in state.reviewed_ids:
            state.deleted_ids.discard(cur_rec.bout_id)
            state.unlabeled_ids.discard(cur_rec.bout_id)
            state.examined_only_ids.discard(cur_rec.bout_id)
            state.reviewed_ids.add(cur_rec.bout_id)
            state.pinned_ids.add(cur_rec.bout_id)
            gui_note = f"✓ Confirmed {cur_rec.class_name} in JABS"
            state.notes[cur_rec.bout_id] = gui_note
            store.mark(cur_rec, action="confirmed", note=gui_note, persist=False)
            return True
        return auto_advance
    if now_labeled is False and auto_advance:
        if cur_rec.bout_id not in state.reviewed_ids:
            state.unlabeled_ids.add(cur_rec.bout_id)
            state.examined_only_ids.discard(cur_rec.bout_id)
            state.reviewed_ids.add(cur_rec.bout_id)
            state.pinned_ids.add(cur_rec.bout_id)
            state.notes[cur_rec.bout_id] = CLEARED_IN_JABS_NOTE
            store.mark(cur_rec, action="no_label", note=CLEARED_IN_JABS_NOTE, persist=False)
        return True
    return False


def external_edit_matches_bout(
    rec: BoutRecord,
    edited: tuple[int, str, int, int] | None,
    *,
    loaded_name: str,
    edit_seq: int | None,
    consumed_seq: int,
    consumed_range: tuple[int, str, int, int] | None,
    is_multiclass: bool,
    behavior_names: Collection[str],
    report_behavior: str,
) -> bool:
    """Return whether the main window's last, unconsumed edit was on this bout.

    Args:
        rec: The bout.
        edited: The last edit as ``(identity, behavior, start, end)``, or None.
        loaded_name: The basename of the video loaded in the main window.
        edit_seq: The last edit's sequence number, or None when not available.
        consumed_seq: The last sequence number BALE already handled.
        consumed_range: The last edit BALE already handled, for when there is no
            sequence number.
        is_multiclass: Whether the project is multi-class.
        behavior_names: The project's behaviors.
        report_behavior: The report's behavior.

    Returns:
        True when the edit is new, on the bout's video and animal, matches the
        bout's behavior (or uses ``ALL_BEHAVIORS_EDIT_MARKER`` in a multi-class
        project, or any valid behavior when the bout has none), and overlaps its
        frames.
    """
    if Path(rec.video).name != loaded_name:
        return False
    if edited is None:
        return False
    if edit_seq is not None:
        if edit_seq <= consumed_seq:
            return False
    elif edited == consumed_range:
        return False
    ed_ident, ed_behavior, ed_start, ed_end = edited
    if int(ed_ident) != int(rec.identity):
        return False
    if is_multiclass:
        if ed_behavior != ALL_BEHAVIORS_EDIT_MARKER:
            valid_behaviors = {
                MULTICLASS_NONE_BEHAVIOR,
                *list(behavior_names),
            }
            expected_beh = rec.behavior or getattr(rec, "origin_behavior", "") or report_behavior
            if (
                not ed_behavior
                or ed_behavior not in valid_behaviors
                or (expected_beh and ed_behavior != expected_beh)
            ):
                return False
    else:
        expected_beh = report_behavior or rec.behavior
        if not ed_behavior or ed_behavior != expected_beh:
            return False
    return int(ed_start) <= int(rec.end_frame) and int(ed_end) >= int(rec.start_frame)
