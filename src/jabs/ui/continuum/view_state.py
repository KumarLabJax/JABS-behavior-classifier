"""State model and plain-English readout formatters for Bout-Visualizer (BV)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import numpy.typing as npt
from PySide6 import QtWidgets

from jabs.bale.models import BoutRecord
from jabs.bale.tsv import DEFAULT_BOUTS_TSV_HEADER, format_bout_tsv_row, format_bouts_tsv
from jabs.continuum.filters import compute_filter_mask
from jabs.continuum.models import (
    ALL_BEHAVIORS_KEY,
    AlignmentMode,
    BufferWindowConfig,
    BvLensKey,
    CohortScope,
    ContinuumCohort,
    ContinuumSelectionResult,
    ContinuumViewMode,
    EmbeddingOrderMethod,
    FocusBand,
    PairedOrderMode,
    TemporalSyncMode,
    TileFrameBuffer,
)
from jabs.continuum.ordering import compute_order_scores
from jabs.continuum.representation import lens_spec_for, order_spec_for

if TYPE_CHECKING:
    from jabs.project import Project
    from jabs.ui.main_window.central_widget import CentralWidget

logger = logging.getLogger(__name__)


@dataclass
class DialogViewState:
    """Mutable mode, metric, and UI selection state for ``BoutContinuumDialog``."""

    view_mode: ContinuumViewMode = "continuum"
    pre_neighbors_mode: ContinuumViewMode = "continuum"
    focus_band: FocusBand = "border_zone"
    paired_order: PairedOrderMode = "shared_axis"
    alignment_mode: AlignmentMode = "onset_12h"
    sync_mode: TemporalSyncMode = "onset"
    scope: CohortScope = "labeled_only"
    lens_key: BvLensKey = "classifier_weighted"
    order_method: EmbeddingOrderMethod = "contrast_axis"
    filter_key: str = "all"
    review_behavior: str = ""
    review_page: int = 0
    review_descending: bool = False
    window_cfg: BufferWindowConfig = field(default_factory=BufferWindowConfig)
    zoom: float = 1.0
    blind_mode: bool = False
    arena_peek: bool = False
    selected_slot: int = 0
    selected_slots: set[int] = field(default_factory=lambda: {0})
    selection_anchor_slot: int = 0
    flagged_bouts: set[int] = field(default_factory=set)
    resample_seed: int = 0
    neighbor_anchor_idx: int | None = None
    ignoring_self_label_signal: bool = False
    suppress_external_bout_signal: bool = False
    pending_focus_bout_id: int | None = None


def format_axis_banner(
    selection: ContinuumSelectionResult,
    paired_order: PairedOrderMode,
    *,
    lens_key: BvLensKey,
    filter_label: str = "",
) -> str:
    """Format plain-English directional banner above the Y x X tile grid.

    Args:
        selection: Computed ``ContinuumSelectionResult`` for the current grid.
        paired_order: Active row pairing mode when two rows are shown.
        lens_key: Active BALE feature lens key.
        filter_label: Optional active BALE problem or hashtag filter text.

    Returns:
        Compact plain-English summary line describing the active axis and mode.
    """
    order_lbl = order_spec_for(selection.order_method).label
    lens_lbl = lens_spec_for(lens_key).label
    suffix_filter = (
        f"  [{filter_label}]" if filter_label and not filter_label.startswith("All ") else ""
    )
    if selection.mode == "review" and selection.review_meta is not None:
        m = selection.review_meta
        if m.total_bouts == 0:
            return f"Review: {m.behavior} (0 bouts){suffix_filter}"
        return ""
    if selection.mode in ("rows", "paired"):
        rows_txt = "  |  ".join(selection.row_behaviors)
        suffix = (
            "Matched Twins"
            if len(selection.row_behaviors) == 2 and paired_order == "matched_twins"
            else order_lbl
        )
        return f"Behavior Grid: {rows_txt}  [{suffix}]{suffix_filter}"
    if selection.mode == "neighbors":
        return f"Nearest Neighbors (#1 Anchor) \u00b7 {lens_lbl}{suffix_filter}"
    if selection.focus_band == "all_classes_tour":
        return f"All Active Classes \u00b7 Kinematic Tour ({lens_lbl}){suffix_filter}"
    return (
        f"{selection.class_a} ({selection.cohort_size_a})  \u2192  "
        f"{selection.class_b} ({selection.cohort_size_b}){suffix_filter}"
    )


def format_scope_summary(cohort: ContinuumCohort, scope: CohortScope) -> str:
    """Format concise source scope and total bout count for the status strip.

    Args:
        cohort: Active ``ContinuumCohort`` containing bout records.
        scope: Selected bout source scope.

    Returns:
        Human-readable source scope and bout count string.
    """
    total = len(cohort.records)
    if scope == "labeled_only":
        return f"Labels ({total} bouts)"
    if scope == "preds_only":
        return f"Predictions ({total} bouts)"
    if scope == "bookmarks":
        return f"Bookmarks ({total} bouts)"
    n_lab = sum(1 for rec in cohort.records if rec.source == "labeled")
    n_pred = total - n_lab
    return f"Both ({n_lab} labels + {n_pred} preds)"


def scope_loading_message(scope: CohortScope) -> str:
    """Return plain-English working message for background cohort loading.

    Args:
        scope: Requested bout source scope.

    Returns:
        Short progress banner string for the top working bar.
    """
    if scope == "preds_only":
        return "Loading predictions..."
    if scope == "labeled_and_preds":
        return "Loading labels + predictions..."
    if scope == "bookmarks":
        return "Loading bookmarked moments..."
    return "Loading labels..."


def format_selected_info(
    buf: TileFrameBuffer | None,
    *,
    blind_mode: bool,
    deleted_bouts: frozenset[int],
    selected_count: int = 1,
    diagnostic_hint: str = "",
) -> str:
    """Format bottom metadata readout for the active tile and multi-selection.

    Args:
        buf: Currently selected ``TileFrameBuffer``, or ``None``.
        blind_mode: When True, conceal the behavior name, provenance tag, and BALE hint.
        deleted_bouts: Set of bout IDs cleared from the active project.
        selected_count: Total number of currently selected tile slots.
        diagnostic_hint: Optional BALE triage / ``#hashtag`` hint for the focused bout.

    Returns:
        Single-line metadata summary for the playback footer.
    """
    if buf is None:
        return "No bout selected"
    rec: BoutRecord = buf.sample.record
    if blind_mode:
        cls_txt = "Hidden (Blind)"
    elif rec.bout_id in deleted_bouts:
        cls_txt = "Cleared"
    elif rec.source == "predicted":
        prob_val = rec.mean_pred_prob
        prob_txt = f" p={prob_val:.2f}" if math.isfinite(prob_val) else ""
        cls_txt = f"{rec.class_name} [Pred{prob_txt}]"
    else:
        cls_txt = f"{rec.class_name} [Label]"
    prefix = f"{selected_count} selected  |  " if selected_count > 1 else ""
    hint_suffix = f"  |  {diagnostic_hint}" if (diagnostic_hint and not blind_mode) else ""
    return (
        f"{prefix}#{buf.sample.rank}: {cls_txt}  |  {rec.video}  |  "
        f"Animal {rec.identity}  |  frames {rec.start_frame}-{rec.end_frame} "
        f"({buf.actual_fps:.1f} fps){hint_suffix}"
    )


def compute_next_selection(
    current: AbstractSet[int],
    anchor: int,
    clicked_slot: int,
    available_slots: Sequence[int],
    *,
    ctrl_or_cmd: bool = False,
    shift: bool = False,
) -> tuple[set[int], int]:
    """Update tile multi-selection set cleanly for Click, Cmd/Ctrl+Click, or Shift+Click.

    Args:
        current: Existing selected slot indices.
        anchor: Current range-selection anchor slot index.
        clicked_slot: Newly clicked slot index.
        available_slots: Ordered valid slot indices currently populated with clips.
        ctrl_or_cmd: Whether Cmd/Ctrl toggle modifier is held.
        shift: Whether Shift contiguous-range modifier is held.

    Returns:
        Tuple ``(new_selected_slots, new_anchor_slot)``.
    """
    valid = list(available_slots)
    if clicked_slot not in valid:
        return {s for s in current if s in valid}, anchor

    if shift:
        eff_anchor = anchor if anchor in valid else clicked_slot
        idx_a = valid.index(eff_anchor)
        idx_b = valid.index(clicked_slot)
        lo, hi = min(idx_a, idx_b), max(idx_a, idx_b)
        return set(valid[lo : hi + 1]), eff_anchor

    if ctrl_or_cmd:
        nxt = {s for s in current if s in valid}
        if clicked_slot in nxt:
            nxt.remove(clicked_slot)
            if clicked_slot == anchor:
                anchor = next(iter(sorted(nxt)), -1)
            return nxt, anchor
        nxt.add(clicked_slot)
        return nxt, clicked_slot

    return {clicked_slot}, clicked_slot


def clear_spinbox_focus(widget: QtWidgets.QWidget) -> None:
    """Release focus from any active spinbox so keyboard shortcuts remain responsive.

    Args:
        widget: Root dialog whose focus widget should be checked.
    """
    focused = widget.focusWidget()
    if isinstance(focused, QtWidgets.QAbstractSpinBox):
        focused.clearFocus()


def short_video_name(video: str) -> str:
    """Return a concise stem suitable for clipboard status messages.

    Args:
        video: Full video filename or path.

    Returns:
        Filename stem truncated cleanly when longer than 36 characters.
    """
    stem = Path(video).stem if video else ""
    if len(stem) <= 36:
        return stem
    return f"{stem[:33]}..."


def _read_video_external_identities(
    project: Project,
    video: str,
    ext_id_cache: dict[str, list[str] | None],
) -> list[str] | None:
    """Read ``poseest/external_identity_mapping`` from a pose HDF5 with caching."""
    if video in ext_id_cache:
        return ext_id_cache[video]
    ext_ids: list[str] | None = None
    vm = getattr(project, "video_manager", None)
    pose_path: object = None
    if vm is not None:
        if hasattr(vm, "get_cached_pose_path"):
            pose_path = vm.get_cached_pose_path(video)
        elif hasattr(vm, "pose_path"):
            pose_path = vm.pose_path(video)
    if isinstance(pose_path, str | Path) and Path(pose_path).is_file():
        try:
            with h5py.File(pose_path, "r") as pose_h5:
                if "poseest/external_identity_mapping" in pose_h5:
                    raw_ids = pose_h5["poseest/external_identity_mapping"][:]
                    if np.issubdtype(raw_ids.dtype, np.integer):
                        ext_ids = [str(x) for x in raw_ids.tolist()]
                    else:
                        ext_ids = [
                            x.decode("utf-8") if isinstance(x, bytes) else str(x)
                            for x in raw_ids.tolist()
                        ]
        except (OSError, KeyError, ValueError, RuntimeError):
            ext_ids = None
    ext_id_cache[video] = ext_ids
    return ext_ids


def resolve_animal_id(
    project: Project,
    video: str,
    identity: int,
    ext_id_cache: dict[str, list[str] | None],
    *,
    central_widget: CentralWidget | None = None,
) -> str:
    """Resolve canonical animal ID matching BALE clipboard export.

    Args:
        project: Active JABS project holding pose metadata paths.
        video: Video filename associated with the bout.
        identity: Zero-based track identity index.
        ext_id_cache: Per-dialog cache mapping video name to external identity strings.
        central_widget: Optional live ``CentralWidget`` with an already-open pose file.

    Returns:
        Canonical animal ID string (without prefix).
    """
    idx = int(identity)
    if central_widget is not None:
        loaded = getattr(central_widget, "loaded_video", None)
        pose_live = getattr(central_widget, "pose_est", None)
        if loaded is not None and pose_live is not None and Path(loaded).name == Path(video).name:
            try:
                raw_disp = pose_live.identity_index_to_display(idx)
                if isinstance(raw_disp, str | int | np.integer) and str(raw_disp).strip():
                    return str(raw_disp).strip().removeprefix("Animal ")
            except (AttributeError, IndexError, ValueError):
                pass
    ext_ids = _read_video_external_identities(project, video, ext_id_cache)
    if ext_ids and 0 <= idx < len(ext_ids) and str(ext_ids[idx]).strip():
        return str(ext_ids[idx]).strip().removeprefix("Animal ")
    return str(idx)


def format_bout_clipboard_tsv(rec: BoutRecord, animal_id: str) -> str:
    """Format one bout identically to BALE as tab-separated video, animal ID, and frames.

    Args:
        rec: Source :class:`BoutRecord` containing video and frame bounds.
        animal_id: Canonical animal ID string resolved for ``rec``.

    Returns:
        Tab-separated single-line string matching ``jabs.bale.tsv.format_bout_tsv_row``.
    """
    return format_bout_tsv_row(rec.video, animal_id, rec.start_frame, rec.end_frame)


def format_bouts_clipboard_tsv(records_with_animals: Sequence[tuple[BoutRecord, str]]) -> str:
    """Format multiple selected bouts identically to BALE's multi-row TSV export.

    Args:
        records_with_animals: Sequence of ``(BoutRecord, canonical_animal_id)`` pairs.

    Returns:
        Newline-joined TSV string with standard BALE column header.
    """
    seen_ids: set[int] = set()
    unique_pairs: list[tuple[BoutRecord, str]] = []
    for rec, anim in records_with_animals:
        if rec.bout_id in seen_ids:
            continue
        seen_ids.add(rec.bout_id)
        unique_pairs.append((rec, anim))
    ordered = sorted(
        unique_pairs,
        key=lambda pair: (
            pair[0].video,
            int(pair[0].identity),
            int(pair[0].start_frame),
            int(pair[0].end_frame),
            int(pair[0].bout_id),
        ),
    )
    rows = [(rec.video, anim, rec.start_frame, rec.end_frame) for rec, anim in ordered]
    return format_bouts_tsv(rows, header=DEFAULT_BOUTS_TSV_HEADER)


def build_clipboard_payload(
    records: Sequence[BoutRecord],
    project: Project,
    ext_id_cache: dict[str, list[str] | None],
    *,
    video_only: bool,
    central_widget: CentralWidget | None = None,
) -> tuple[str, str]:
    """Build single- or multi-bout clipboard text and matching status feedback.

    Args:
        records: Active selected ``BoutRecord`` objects to export.
        project: Active JABS project holding pose metadata paths.
        ext_id_cache: Per-dialog cache mapping video name to external identities.
        video_only: When ``True``, export unique video filename(s) instead of full TSV.
        central_widget: Optional open ``CentralWidget`` with loaded pose metadata.

    Returns:
        Tuple ``(clipboard_text, status_message)``.
    """
    if not records:
        return "", ""
    if len(records) == 1:
        rec = records[0]
        if video_only:
            return rec.video, f"Copied video name: {rec.video}"
        animal_id = resolve_animal_id(
            project,
            rec.video,
            rec.identity,
            ext_id_cache,
            central_widget=central_widget,
        )
        status = (
            f"Copied bout info: {short_video_name(rec.video)} | Animal {animal_id} | "
            f"frames {int(rec.start_frame)}-{int(rec.end_frame)}"
        )
        return format_bout_clipboard_tsv(rec, animal_id), status

    if video_only:
        vids = list(dict.fromkeys(rec.video for rec in records))
        status = f"Copied {len(vids)} unique video name(s) from {len(records)} selected bouts"
        return "\n".join(vids), status

    pairs = [
        (
            rec,
            resolve_animal_id(
                project,
                rec.video,
                rec.identity,
                ext_id_cache,
                central_widget=central_widget,
            ),
        )
        for rec in records
    ]
    status = (
        f"Copied info for {len(pairs)} selected bouts (video, animal_id, start_frame, end_frame)"
    )
    return format_bouts_clipboard_tsv(pairs), status


def _matches_location(rec: BoutRecord, target_name: str, identity: int) -> bool:
    """Return ``True`` when record matches target video basename and animal ID."""
    return Path(rec.video).name == target_name and int(rec.identity) == int(identity)


def find_matching_slot(
    buffers_by_slot: dict[int, TileFrameBuffer],
    video: str,
    identity: int,
    start_frame: int,
    end_frame: int,
) -> int | None:
    """Locate visible tile slot matching exact or overlapping bout frames.

    Args:
        buffers_by_slot: Active slot-to-buffer map.
        video: Video path or basename.
        identity: Zero-based animal identity index.
        start_frame: Bout inclusive start frame.
        end_frame: Bout inclusive end frame.

    Returns:
        Matched tile slot index, or ``None``.
    """
    target_name = Path(video).name
    overlap_slot: int | None = None
    for slot, buf in sorted(buffers_by_slot.items()):
        rec = buf.sample.record
        if not _matches_location(rec, target_name, identity):
            continue
        if int(rec.start_frame) == int(start_frame) and int(rec.end_frame) == int(end_frame):
            return slot
        if (
            overlap_slot is None
            and int(rec.start_frame) <= int(end_frame)
            and int(rec.end_frame) >= int(start_frame)
        ):
            overlap_slot = slot
    return overlap_slot


def find_matching_cohort_bout(
    cohort: ContinuumCohort,
    video: str,
    identity: int,
    start_frame: int,
    end_frame: int,
    *,
    excluded_bout_ids: AbstractSet[int] = frozenset(),
) -> BoutRecord | None:
    """Locate matching ``BoutRecord`` inside ``cohort.records``.

    Args:
        cohort: Loaded ``ContinuumCohort``.
        video: Video path or basename.
        identity: Zero-based animal identity index.
        start_frame: Bout inclusive start frame.
        end_frame: Bout inclusive end frame.
        excluded_bout_ids: Cleared bout IDs omitted from search.

    Returns:
        Matched ``BoutRecord``, or ``None``.
    """
    target_name = Path(video).name
    overlap_rec: BoutRecord | None = None
    for rec in cohort.records:
        if rec.bout_id in excluded_bout_ids or not _matches_location(rec, target_name, identity):
            continue
        if int(rec.start_frame) == int(start_frame) and int(rec.end_frame) == int(end_frame):
            return rec
        if (
            overlap_rec is None
            and int(rec.start_frame) <= int(end_frame)
            and int(rec.end_frame) >= int(start_frame)
        ):
            overlap_rec = rec
    return overlap_rec


def compute_review_page_for_bout(
    cohort: ContinuumCohort,
    rec: BoutRecord,
    *,
    behavior: str,
    order_method: EmbeddingOrderMethod,
    descending: bool,
    page_size: int,
    excluded_bout_ids: AbstractSet[int],
    filter_mask: npt.NDArray[np.bool_] | None = None,
) -> int:
    """Compute the zero-based Review Mode page index containing ``rec``.

    Args:
        cohort: Loaded ``ContinuumCohort``.
        rec: Target ``BoutRecord``.
        behavior: Active Review behavior or ``ALL_BEHAVIORS_KEY``.
        order_method: Active shared ordering metric.
        descending: Whether Review sort direction is reversed.
        page_size: Tiles per Review page.
        excluded_bout_ids: Cleared bout IDs.
        filter_mask: Optional active filter boolean mask.

    Returns:
        Zero-based page index containing ``rec``, or ``0`` if not found.
    """
    is_all = behavior == ALL_BEHAVIORS_KEY
    eff_excl = set(excluded_bout_ids)
    if filter_mask is not None and len(filter_mask) == len(cohort.records):
        for i, r in enumerate(cohort.records):
            if not bool(filter_mask[i]):
                eff_excl.add(r.bout_id)
    target_idxs = [
        i
        for i, r in enumerate(cohort.records)
        if (is_all or r.class_name == behavior) and r.bout_id not in eff_excl
    ]
    if not target_idxs:
        return 0
    eff_method: EmbeddingOrderMethod = (
        "typical_to_outlier" if order_method == "contrast_axis" else order_method
    )
    scores = compute_order_scores(cohort, order_method=eff_method, target_indices=target_idxs)
    ordered = sorted(
        target_idxs,
        key=lambda i: (
            -float(scores[i]) if descending else float(scores[i]),
            cohort.records[i].bout_id,
        ),
    )
    for rank_idx, i in enumerate(ordered):
        if cohort.records[i].bout_id == rec.bout_id:
            return rank_idx // max(1, int(page_size))
    return 0


def compute_class_counts(
    cohort: ContinuumCohort | None,
    deleted_bout_ids: AbstractSet[int],
) -> dict[str, int]:
    """Count active (non-deleted) bouts per class in the loaded cohort.

    Args:
        cohort: Loaded ``ContinuumCohort``, or ``None``.
        deleted_bout_ids: Deleted bout IDs excluded from live counts.

    Returns:
        Mapping of class name to active bout count.
    """
    if cohort is None:
        return {}
    counts: dict[str, int] = {}
    for rec in cohort.records:
        if rec.class_name and rec.bout_id not in deleted_bout_ids:
            counts[rec.class_name] = counts.get(rec.class_name, 0) + 1
    return counts


def plan_review_jump(
    cohort: ContinuumCohort,
    rec: BoutRecord,
    *,
    filter_key: str,
    flagged_bouts: AbstractSet[int],
    deleted_bout_ids: AbstractSet[int],
    review_behavior: str,
    order_method: EmbeddingOrderMethod,
    descending: bool,
    page_size: int,
) -> tuple[str, str, int]:
    """Compute target filter key, Review behavior, and page index to show ``rec``.

    Args:
        cohort: Loaded ``ContinuumCohort``.
        rec: Target ``BoutRecord``.
        filter_key: Active triage/comment filter key.
        flagged_bouts: Personal border-case bout index set.
        deleted_bout_ids: Cleared bout IDs.
        review_behavior: Current Review Mode behavior selection.
        order_method: Active shared ordering metric.
        descending: Whether Review sort direction is reversed.
        page_size: Tiles per Review page.

    Returns:
        Tuple ``(next_filter_key, next_review_behavior, next_review_page)``.
    """
    next_beh = (
        rec.class_name
        if review_behavior != ALL_BEHAVIORS_KEY and review_behavior != rec.class_name
        else review_behavior
    )
    next_filter = filter_key
    filter_mask = compute_filter_mask(
        cohort,
        next_filter,
        flagged_bout_indices=flagged_bouts,
        excluded_bout_ids=deleted_bout_ids,
    )
    rec_idx = next((i for i, r in enumerate(cohort.records) if r.bout_id == rec.bout_id), None)
    if next_filter != "all" and (rec_idx is None or not bool(filter_mask[rec_idx])):
        next_filter = "all"
        filter_mask = compute_filter_mask(
            cohort,
            "all",
            flagged_bout_indices=flagged_bouts,
            excluded_bout_ids=deleted_bout_ids,
        )
    page_idx = compute_review_page_for_bout(
        cohort,
        rec,
        behavior=next_beh,
        order_method=order_method,
        descending=descending,
        page_size=page_size,
        excluded_bout_ids=deleted_bout_ids,
        filter_mask=filter_mask,
    )
    return next_filter, next_beh, page_idx
