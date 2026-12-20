"""Non-modal 3-mode Bout-Visualizer (BV) dialog orchestrating review and comparison grids."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.bale.bout_ops import is_manual_label
from jabs.bale.models import BoutRecord
from jabs.continuum.clip_cache import DEFAULT_CLIP_CACHE_MAX_BYTES, ClipBufferCache
from jabs.continuum.filters import (
    build_filter_options,
    compute_behavior_scope_mask,
    compute_filter_mask,
    format_bout_diagnostic_hint,
)
from jabs.continuum.models import (
    ALL_BEHAVIORS_KEY,
    BvLensKey,
    CohortScope,
    ContinuumCohort,
    ContinuumCohortBundle,
    ContinuumSelectionResult,
    ContinuumViewMode,
    EmbeddingOrderMethod,
    ReviewPageMeta,
    TileFrameBuffer,
)
from jabs.continuum.ordering import select_continuum_samples
from jabs.continuum.representation import resolve_effective_lens, resolve_effective_order
from jabs.ui.dialogs.message_dialog import MessageDialog

from .controls import ZOOM_OPTIONS, ContinuumControlsBar
from .grid_panel import ContinuumGridPanel
from .playback_bar import ContinuumPlaybackBar
from .playback_controller import PlaybackController
from .relabel_controller import RelabelController
from .shortcuts import (
    ContinuumKeyHandlers,
    ContinuumSignalHandlers,
    handle_continuum_key_press,
    wire_dialog_signals,
)
from .theme import build_behavior_colors, continuum_stylesheet
from .tile_widget import BoutTileWidget
from .view_state import (
    DialogViewState,
    any_selected_unflagged,
    build_clipboard_payload,
    clear_spinbox_focus,
    compute_class_counts,
    compute_next_selection,
    find_matching_cohort_bout,
    find_matching_slot,
    format_axis_banner,
    format_empty_selection_message,
    format_selected_info,
    format_status_summary,
    plan_review_jump,
    scope_loading_message,
    short_video_name,
    step_zoom_value,
    union_available_classes,
)
from .worker_coordinator import ContinuumWorkerCoordinator

if TYPE_CHECKING:
    from jabs.project import Project
    from jabs.ui.main_window.central_widget import CentralWidget

logger = logging.getLogger(__name__)


class BoutContinuumDialog(QtWidgets.QDialog):
    """Native JABS 3-mode companion window for reviewing and comparing aligned bouts."""

    bout_focus_changed = QtCore.Signal(str, int, int, int)
    show_in_bale_requested = QtCore.Signal(str, int, int, int)

    def __init__(
        self,
        project: Project,
        *,
        central_widget: CentralWidget | None = None,
        initial_behavior: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        """Initialize the non-modal Bout-Visualizer (BV) window.

        Args:
            project: Loaded JABS ``Project`` instance.
            central_widget: Optional ``CentralWidget`` used for ``seek_to_bout`` jumps
                and live label synchronization.
            initial_behavior: Optional target behavior name for Binary projects.
            parent: Optional parent widget (defaults to ``None`` for independent window).
        """
        super().__init__(parent)
        self.setObjectName("continuumRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle("JABS - Bout-Visualizer (BV)")
        self.resize(1340, 820)

        self._project = project
        self._central_widget = central_widget
        eff_beh = initial_behavior
        if not eff_beh and central_widget is not None:
            cw_beh = getattr(central_widget, "behavior", None)
            if isinstance(cw_beh, str) and cw_beh.strip():
                eff_beh = cw_beh.strip()
        self._target_behavior: str | None = (
            eff_beh.strip()
            if isinstance(eff_beh, str) and eff_beh.strip() and eff_beh.strip() != "None"
            else None
        )
        self._is_closing = False
        self._bundle: ContinuumCohortBundle | None = None
        self._cohort: ContinuumCohort | None = None
        self._last_review_meta: ReviewPageMeta | None = None
        self._last_selection: ContinuumSelectionResult | None = None
        self._pending_filter_key: str | None = None
        self._buffers_by_slot: dict[int, TileFrameBuffer] = {}
        self._color_map = build_behavior_colors(project)
        self._clip_cache = ClipBufferCache(DEFAULT_CLIP_CACHE_MAX_BYTES)
        self._ext_id_cache: dict[str, list[str] | None] = {}
        self._state = DialogViewState()

        self._playback_ctrl = PlaybackController(self)
        self._playback_ctrl.offset_changed.connect(self._on_playback_offset_changed)

        self._coordinator = ContinuumWorkerCoordinator(project, self._clip_cache, self)
        self._coordinator.cohort_progress.connect(self._on_cohort_progress)
        self._coordinator.cohort_ready.connect(self._on_cohort_loaded)
        self._coordinator.clips_progress.connect(self._on_clips_progress)
        self._coordinator.clips_ready.connect(self._on_clips_ready)
        self._coordinator.worker_error.connect(self._on_worker_error)
        self._coordinator.worker_cancelled.connect(self._on_worker_cancelled)

        self._relabel_ctrl = RelabelController(
            project,
            central_widget=central_widget,
            target_behavior=self._target_behavior,
            suppress_self_signal=lambda flag: setattr(
                self._state, "ignoring_self_label_signal", bool(flag)
            ),
        )

        self._labels_signal_connected = False
        self._external_sync_signal_connected = False
        if self._central_widget is not None:
            self._central_widget.labels_modified.connect(self._on_external_labels_modified)
            self._labels_signal_connected = True
            if hasattr(self._central_widget, "external_labels_synced"):
                self._central_widget.external_labels_synced.connect(
                    self._on_external_labels_synced
                )
                self._external_sync_signal_connected = True

        self._build_ui()
        self.setStyleSheet(continuum_stylesheet())
        self._sync_undo_redo_ui()
        self._load_cohort_async()

    @property
    def project(self) -> Project:
        """Loaded JABS project bound to this window."""
        return self._project

    @property
    def is_closing(self) -> bool:
        """Return ``True`` once window shutdown has started."""
        return self._is_closing

    @property
    def view_state(self) -> DialogViewState:
        """Current mode, embedding, and display configuration state."""
        return self._state

    @property
    def controls_bar(self) -> ContinuumControlsBar:
        """Top control bar widget."""
        return self._controls_bar

    @property
    def grid_panel(self) -> ContinuumGridPanel:
        """Center grid panel holding active bout tiles."""
        return self._grid_panel

    @property
    def playback_bar(self) -> ContinuumPlaybackBar:
        """Bottom synchronized playback and Review pager bar."""
        return self._playback_bar

    @property
    def tiles(self) -> list[BoutTileWidget]:
        """Active stimulus tile widgets in display order."""
        return self._grid_panel.tiles

    @property
    def is_playing(self) -> bool:
        """True while synchronized playback is running."""
        return self._playback_ctrl.is_playing

    @property
    def offset_sec(self) -> float:
        """Current synchronized time offset in seconds relative to bout anchor."""
        return self._playback_ctrl.offset_sec

    def _build_ui(self) -> None:
        """Assemble the control bars, dynamic Y x X grid panel, and playback strip."""
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._controls_bar = ContinuumControlsBar(self)
        root.addWidget(self._controls_bar)

        self._grid_panel = ContinuumGridPanel(self)
        root.addWidget(self._grid_panel, 1)

        self._playback_bar = ContinuumPlaybackBar(self)
        root.addWidget(self._playback_bar)

        self._key_handlers = ContinuumKeyHandlers(
            undo=lambda: self._on_history_step(redo=False),
            redo=lambda: self._on_history_step(redo=True),
            select_all=self._select_all_visible,
            clear_selection=self._clear_multi_selection,
            set_arena_peek=self._set_arena_peek,
            toggle_play=self._playback_ctrl.toggle_play,
            step_frames=self._step_frames,
            step_page=self._step_review_page,
            toggle_blind=lambda: self._set_blind_mode(not self._state.blind_mode),
            toggle_alignment=lambda: self._controls_bar.set_alignment_mode(
                "spine_locked" if self._state.alignment_mode == "onset_12h" else "onset_12h"
            ),
            toggle_sync=lambda: self._controls_bar.set_sync_mode(
                "onset" if self._state.sync_mode == "peak_motion" else "peak_motion"
            ),
            show_neighbors=lambda: self._on_tile_neighbors_requested(self._state.selected_slot),
            resample=lambda: self._apply_state_refresh(
                resample_seed=self._state.resample_seed + 1
            ),
            toggle_flag=lambda: (
                self._on_batch_flag(
                    any_selected_unflagged(
                        self._buffers_by_slot,
                        self._state.selected_slots,
                        self._state.flagged_bouts,
                    )
                )
                if len(self._state.selected_slots) >= 2
                else self._on_tile_flag_toggled(self._state.selected_slot)
            ),
            step_zoom=lambda delta: self._set_zoom(
                step_zoom_value(self._state.zoom, delta, ZOOM_OPTIONS)
            ),
            reset_zoom=lambda: self._set_zoom(1.0),
            jump_to_selected=lambda: self._on_tile_double_clicked(self._state.selected_slot),
        )
        signal_handlers = ContinuumSignalHandlers(
            on_behavior_scope_changed=lambda reset: self._on_behavior_scope_changed(
                reset_page=reset
            ),
            on_view_mode_changed=self._on_view_mode_changed,
            refresh_selection_and_clips=self._refresh_selection_and_clips,
            apply_state_refresh=self._apply_state_refresh,
            on_scope_changed=self._on_scope_changed,
            on_filter_changed=self._on_filter_changed,
            on_metric_changed=lambda lens, order: self._on_metric_changed(
                lens_key=lens, order_method=order
            ),
            on_fixed_tile_size_toggled=lambda fixed: (
                self._grid_panel.set_fixed_tile_size(fixed)
                if self._state.view_mode == "review"
                else None
            ),
            on_resample_requested=lambda: self._apply_state_refresh(
                resample_seed=self._state.resample_seed + 1
            ),
            on_refresh_requested=lambda: self._load_cohort_async(force_reload=True),
            on_tile_clicked=self._on_tile_clicked,
            on_tile_double_clicked=self._on_tile_double_clicked,
            on_show_in_bale=self._emit_show_in_bale,
            on_tile_neighbors=self._on_tile_neighbors_requested,
            on_tile_flag=self._on_tile_flag_toggled,
            on_zoom_changed=self._set_zoom,
            on_blind_toggled=self._set_blind_mode,
            on_arena_peek_toggled=self._set_arena_peek,
            copy_clip_info=lambda slots, video_only: self._copy_clip_info(
                slots, video_only=video_only
            ),
            on_tile_edit=self._on_tile_edit,
            batch_slots=lambda: sorted(self._state.selected_slots),
            on_batch_flag=self._on_batch_flag,
            select_all_visible=self._select_all_visible,
            clear_multi_selection=self._clear_multi_selection,
            on_history_step=lambda redo: self._on_history_step(redo=redo),
            toggle_play=self._playback_ctrl.toggle_play,
            step_frames=self._step_frames,
            set_speed=self._playback_ctrl.set_speed,
            scrub_fraction=self._playback_ctrl.scrub_fraction,
            selected_slot=lambda: self._state.selected_slot,
            exit_neighbors_mode=self._exit_neighbors_mode,
            step_review_page=self._step_review_page,
        )
        wire_dialog_signals(
            self._controls_bar,
            self._grid_panel,
            self._playback_bar,
            self._playback_ctrl,
            signal_handlers,
        )

    def _emit_show_in_bale(self, slot_index: int) -> None:
        """Emit ``show_in_bale_requested`` for the bout currently displayed in ``slot_index``."""
        buf = self._buffers_by_slot.get(slot_index)
        if buf is None:
            return
        rec = buf.sample.record
        self.show_in_bale_requested.emit(
            rec.video, int(rec.identity), int(rec.start_frame), int(rec.end_frame)
        )

    def _load_cohort_async(self, *, force_reload: bool = False) -> None:
        """Start background cohort bundle loading or reuse cached scope bundle."""
        if self._is_closing:
            return
        self._controls_bar.set_refresh_visible(False)
        self._controls_bar.set_busy(True, scope_loading_message(self._state.scope))
        self._grid_panel.set_all_loading(True)
        self._controls_bar.set_status_text("Scanning project bouts...")
        self._coordinator.start_cohort_load(
            self._state.scope, behavior=self._target_behavior, force_reload=force_reload
        )

    def _rebuild_active_representation(self) -> None:
        """Materialize or retrieve cached ``ContinuumCohort`` for active BALE lens/order."""
        if self._bundle is None:
            return
        eff_lens = resolve_effective_lens(
            self._state.lens_key, has_supervised_model=self._bundle.has_supervised_model
        )
        eff_order = resolve_effective_order(
            self._state.order_method,
            mode=self._state.view_mode,
            has_supervised_model=self._bundle.has_supervised_model,
        )
        self._state.lens_key = eff_lens
        self._state.order_method = eff_order
        self._controls_bar.set_lens(eff_lens)
        self._controls_bar.set_order(eff_order)

        self._cohort = self._coordinator.get_representation_cohort(
            self._bundle,
            lens_key=eff_lens,
            need_tsne=(eff_order == "tsne"),
            need_mds=(eff_order == "mds" or eff_lens == "rf_proximity"),
        )

    def _on_cohort_progress(self, stage: str, done: int, total: int) -> None:
        """Display incremental cohort validation and feature loading progress."""
        if self._is_closing:
            return
        if stage == "poses":
            self._controls_bar.set_busy(
                True, f"Checking poses: {done}/{total}", done=done, total=total
            )
        elif stage == "features":
            self._controls_bar.set_busy(
                True, f"Loading bouts: {done}/{total} tracks", done=done, total=total
            )
        elif stage == "diagnostics":
            self._controls_bar.set_busy(True, "Computing BALE diagnostics...")

    def _on_cohort_loaded(self, cohort_or_bundle: object, maybe_cohort: object = None) -> None:
        """Bind loaded ``ContinuumCohortBundle`` (or test ``ContinuumCohort``) and refresh."""
        payload = maybe_cohort if maybe_cohort is not None else cohort_or_bundle
        if self._is_closing:
            return
        if isinstance(payload, ContinuumCohortBundle):
            self._bundle = payload
            self._coordinator.accept_bundle(payload.scope, payload)
            has_supervised = payload.has_supervised_model
        elif isinstance(payload, ContinuumCohort):
            self._bundle = None
            self._cohort = payload
            has_supervised = payload.has_supervised_model or payload.rf_proximity is not None
        else:
            return

        self._state.flagged_bouts.clear()
        self._state.selected_slots.clear()
        self._state.neighbor_anchor_idx = None
        self._state.review_page = 0
        self._controls_bar.set_scope(self._state.scope)
        self._controls_bar.set_supervised_available(has_supervised)
        self._state.lens_key = self._controls_bar.selected_lens
        self._state.order_method = self._controls_bar.selected_order
        if self._bundle is not None:
            self._rebuild_active_representation()
        if self._cohort is None:
            return
        self._relabel_ctrl.rebind_for_cohort(self._cohort.records)
        self._sync_undo_redo_ui()

        self._grid_panel.set_available_classes(self._cohort.available_classes)
        self._refresh_class_counts()
        if self._state.scope == "bookmarks":
            self._controls_bar.set_review_behavior(ALL_BEHAVIORS_KEY, emit_signal=False)
            self._state.review_behavior = ALL_BEHAVIORS_KEY
        if self._pending_filter_key:
            self._state.filter_key = self._pending_filter_key
            self._pending_filter_key = None
        self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _color_for_class(self, cls_name: str) -> QtGui.QColor:
        """Return JABS class accent color or calm cyan fallback."""
        return self._color_map.get(cls_name, QtGui.QColor("#38BDF8"))

    def _refresh_class_counts(self) -> None:
        """Propagate live class bout counts and newly populated classes to controls and grid."""
        if self._cohort is None:
            return
        counts = compute_class_counts(self._cohort, self._relabel_ctrl.deleted_bout_ids)
        classes, changed = union_available_classes(
            self._cohort.available_classes,
            counts,
            is_multiclass=self._cohort.is_multiclass,
        )
        if changed:
            self._cohort.available_classes.clear()
            self._cohort.available_classes.extend(classes)
            self._grid_panel.set_available_classes(classes)
        self._controls_bar.set_classes(classes, counts)
        self._grid_panel.set_class_metadata(counts, self._color_for_class)

    def _refresh_filter_options(self) -> None:
        """Recompute behavior-scoped BALE triage and comment filter counts cleanly."""
        if self._cohort is None:
            return
        class_a, class_b = self._controls_bar.selected_classes()
        scope_mask, scope_label = compute_behavior_scope_mask(
            self._cohort,
            mode=self._state.view_mode,
            review_behavior=self._controls_bar.review_behavior,
            class_a=class_a,
            class_b=class_b,
            focus_band=self._state.focus_band,
            row_behaviors=self._grid_panel.row_behaviors(),
        )
        options = build_filter_options(
            self._cohort,
            flagged_bout_indices=self._state.flagged_bouts,
            excluded_bout_ids=self._relabel_ctrl.deleted_bout_ids,
            scope_mask=scope_mask,
            scope_label=scope_label,
            active_filter_key=self._state.filter_key,
        )
        has_sup = self._cohort.has_supervised_model or self._cohort.rf_proximity is not None
        by_key = {opt.key: opt for opt in options}
        active_opt = by_key.get(self._state.filter_key)
        if active_opt is None or (active_opt.requires_supervised and not has_sup):
            self._state.filter_key = "all"
        self._controls_bar.set_filter_options(options, active_key=self._state.filter_key)

    def _refresh_selection_and_clips(self) -> None:
        """Recompute bout selection for current mode/metric settings and extract clips."""
        if self._is_closing or self._cohort is None:
            return
        n_rows, n_cols = self._controls_bar.grid_shape()
        if (n_rows, n_cols) != (self._grid_panel.n_rows, self._grid_panel.n_cols):
            self._playback_ctrl.pause()
            self._buffers_by_slot.clear()
            self._state.selected_slot = -1
            self._state.selected_slots.clear()
        self._grid_panel.set_grid_shape(n_rows, n_cols)

        is_rows = self._state.view_mode in ("rows", "paired")
        is_review = self._state.view_mode == "review"
        rev_beh = self._controls_bar.review_behavior
        self._state.review_behavior = rev_beh
        self._grid_panel.set_row_selectors_visible(is_rows)
        self._grid_panel.set_review_context(active=is_review, behavior=rev_beh)
        self._grid_panel.set_fixed_tile_size(is_review and self._controls_bar.is_fixed_tile_size)
        self._playback_bar.set_neighbors_back_visible(self._state.view_mode == "neighbors")

        class_a, class_b = self._controls_bar.selected_classes()
        scope_mask, _scope_lbl = compute_behavior_scope_mask(
            self._cohort,
            mode=self._state.view_mode,
            review_behavior=rev_beh,
            class_a=class_a,
            class_b=class_b,
            focus_band=self._state.focus_band,
            row_behaviors=self._grid_panel.row_behaviors(),
        )
        filter_mask = compute_filter_mask(
            self._cohort,
            self._state.filter_key,
            flagged_bout_indices=self._state.flagged_bouts,
            excluded_bout_ids=self._relabel_ctrl.deleted_bout_ids,
            scope_mask=scope_mask,
        )
        selection = select_continuum_samples(
            self._cohort,
            class_a=class_a,
            class_b=class_b,
            mode=self._state.view_mode,
            focus_band=self._state.focus_band,
            paired_order=self._state.paired_order,
            order_method=self._state.order_method,
            row_behaviors=self._grid_panel.row_behaviors(),
            n_rows=n_rows,
            n_cols=n_cols,
            anchor_bout_index=self._state.neighbor_anchor_idx,
            max_tiles=n_rows * n_cols,
            resample_seed=self._state.resample_seed,
            review_behavior=rev_beh,
            review_page=self._state.review_page,
            review_descending=self._controls_bar.is_order_reversed,
            excluded_bout_ids=self._relabel_ctrl.deleted_bout_ids,
            filter_mask=filter_mask,
        )
        self._last_review_meta = selection.review_meta
        if selection.review_meta is not None:
            self._state.review_page = selection.review_meta.page_index
            self._playback_bar.set_review_page_state(
                visible=True,
                page_index=selection.review_meta.page_index,
                page_count=selection.review_meta.page_count,
                start_rank=selection.review_meta.start_rank,
                end_rank=selection.review_meta.end_rank,
                total_bouts=selection.review_meta.total_bouts,
            )
        else:
            self._playback_bar.set_review_page_state(visible=False)

        self._last_selection = selection
        self._grid_panel.set_axis_banner_visible(not is_review or not selection.samples)
        self._grid_panel.set_axis_banner(
            format_axis_banner(
                selection,
                self._state.paired_order,
                lens_key=self._state.lens_key,
                filter_label=self._controls_bar.filter_label(),
                blind_mode=self._state.blind_mode,
            )
        )
        if not selection.samples:
            msg = format_empty_selection_message(
                scope=self._state.scope,
                cohort=self._cohort,
                filter_key=self._state.filter_key,
                filter_label=self._controls_bar.filter_label(),
                scope_label=_scope_lbl,
            )
            self._apply_empty_selection(msg)
            return

        n_total = len(selection.samples)
        self._playback_ctrl.pause()
        self._buffers_by_slot.clear()
        self._state.selected_slots.clear()
        self._ext_id_cache.clear()
        self._grid_panel.clear_all()
        self._grid_panel.set_all_loading(True)
        self._controls_bar.set_busy(True, f"Working: 0/{n_total} clips", done=0, total=n_total)
        self._controls_bar.set_status_text(f"Extracting {n_total} aligned clips...")
        self._coordinator.start_clip_extraction(
            selection.samples,
            alignment_mode=self._state.alignment_mode,
            sync_mode=self._state.sync_mode,
            window_cfg=self._state.window_cfg,
        )

    def _on_clips_progress(self, done: int, total: int, batch_obj: object) -> None:
        """Render decoded video batches incrementally while updating Working progress."""
        if self._is_closing:
            return
        self._controls_bar.set_busy(True, f"Working: {done}/{total} clips", done=done, total=total)
        raw = list(batch_obj) if isinstance(batch_obj, list) else []
        batch = [b for b in raw if isinstance(b, TileFrameBuffer)]
        if not batch:
            return
        partial = self._grid_panel.apply_partial_buffers(
            batch,
            color_for_class=self._color_for_class,
            flagged_bouts=self._state.flagged_bouts,
            deleted_bouts=self._relabel_ctrl.deleted_bout_ids,
        )
        self._buffers_by_slot.update(partial)
        active = list(self._buffers_by_slot.values())
        rel_mins = [float(b.relative_time_sec[0]) for b in active if len(b.relative_time_sec) > 0]
        rel_maxs = [float(b.relative_time_sec[-1]) for b in active if len(b.relative_time_sec) > 0]
        if rel_mins and rel_maxs:
            self._playback_ctrl.set_bounds(min(rel_mins), max(rel_maxs))
            self._grid_panel.set_time_bounds(min(rel_mins), max(rel_maxs))
        if self._state.selected_slot < 0 and self._buffers_by_slot:
            first = min(self._buffers_by_slot.keys())
            self._state.selected_slot = first
            self._state.selected_slots = {first}
            self._state.selection_anchor_slot = first
        self._on_playback_offset_changed(self._playback_ctrl.offset_sec)

    def _sync_selection_visuals(self) -> None:
        """Push active multi-selection highlights and batch context counts to all tiles."""
        valid_sel = {s for s in self._state.selected_slots if s in self._buffers_by_slot}
        self._state.selected_slots = valid_sel
        if valid_sel and self._state.selected_slot not in valid_sel:
            self._state.selected_slot = min(valid_sel)
        elif not valid_sel:
            self._state.selected_slot = -1

        manual_cnt = sum(
            1
            for s in valid_sel
            if is_manual_label(
                self._buffers_by_slot[s].sample.record,
                self._relabel_ctrl.deleted_bout_ids,
            )
        )
        any_unflagged = any(
            self._buffers_by_slot[s].sample.bout_index not in self._state.flagged_bouts
            for s in valid_sel
        )
        self._grid_panel.set_selection_state(
            valid_sel, manual_count=manual_cnt, any_unflagged=any_unflagged
        )
        cur_manual_cls = (
            self._buffers_by_slot[self._state.selected_slot].sample.record.class_name
            if len(valid_sel) == 1 and manual_cnt == 1
            else None
        )
        self._playback_bar.set_relabel_selection(
            selected_count=len(valid_sel),
            manual_count=manual_cnt,
            current_manual_class=cur_manual_cls,
            blind_mode=self._state.blind_mode,
        )

    def _on_clips_ready(self, buffers_obj: object, maybe_buffers: object = None) -> None:
        """Bind completed clip buffers to tiles and start lockstep playback."""
        if self._is_closing:
            return
        payload = maybe_buffers if maybe_buffers is not None else buffers_obj
        raw = list(payload) if isinstance(payload, list) else []
        buffers = [b for b in raw if isinstance(b, TileFrameBuffer)]
        self._controls_bar.set_busy(False)
        self._grid_panel.set_all_loading(False)
        self._buffers_by_slot = self._grid_panel.apply_buffers(
            buffers,
            color_for_class=self._color_for_class,
            flagged_bouts=self._state.flagged_bouts,
            deleted_bouts=self._relabel_ctrl.deleted_bout_ids,
        )
        rel_mins = [float(b.relative_time_sec[0]) for b in buffers if len(b.relative_time_sec) > 0]
        rel_maxs = [
            float(b.relative_time_sec[-1]) for b in buffers if len(b.relative_time_sec) > 0
        ]
        min_sec = min(rel_mins) if rel_mins else -self._state.window_cfg.pre_seconds
        max_sec = max(rel_maxs) if rel_maxs else self._state.window_cfg.post_seconds
        self._grid_panel.set_time_bounds(min_sec, max_sec)
        first = min(self._buffers_by_slot.keys()) if self._buffers_by_slot else -1
        target_slot = first
        pending_id = self._state.pending_focus_bout_id
        self._state.pending_focus_bout_id = None
        if pending_id is not None:
            matched_slot = self._grid_panel.find_slot_for_bout_id(pending_id)
            if matched_slot is not None:
                target_slot = matched_slot
        self._state.selected_slot = target_slot
        self._state.selected_slots = {target_slot} if target_slot >= 0 else set()
        self._state.selection_anchor_slot = target_slot
        self._state.suppress_external_bout_signal = True
        try:
            self._sync_selection_visuals()
        finally:
            self._state.suppress_external_bout_signal = False
        self._sync_undo_redo_ui()
        self._playback_ctrl.bind_active_buffers(
            has_buffers=bool(self._buffers_by_slot),
            min_rel_sec=min_sec,
            max_rel_sec=max_sec,
        )
        self._update_selected_and_status()

    def _apply_empty_selection(self, message: str) -> None:
        """Clear tiles cleanly when no bouts match the active filter."""
        self._playback_ctrl.pause()
        self._controls_bar.set_busy(False)
        self._grid_panel.set_all_loading(False)
        self._buffers_by_slot = {}
        self._state.selected_slot = -1
        self._state.selected_slots.clear()
        self._grid_panel.clear_all()
        self._playback_bar.set_relabel_selection(
            selected_count=0,
            manual_count=0,
            current_manual_class=None,
            blind_mode=self._state.blind_mode,
        )
        self._playback_bar.set_selected_text(message)
        self._controls_bar.set_status_text(message)

    def _on_worker_error(self, message: str) -> None:
        """Report background worker failure cleanly."""
        self._controls_bar.set_busy(False)
        self._grid_panel.set_all_loading(False)
        self._controls_bar.set_status_text("Load failed")
        MessageDialog.warning(
            self,
            title="Bout-Visualizer (BV) Error",
            message=f"Could not load Bout-Visualizer (BV) clips: {message}",
        )

    def _on_worker_cancelled(self) -> None:
        """Clear busy spinners when background work is cancelled."""
        self._controls_bar.set_busy(False)
        self._grid_panel.set_all_loading(False)

    def _sync_undo_redo_ui(self) -> None:
        """Propagate Undo/Redo state to playback bar and all tile context menus."""
        targets = self._relabel_ctrl.available_relabel_targets()
        can_u = self._relabel_ctrl.can_undo
        can_r = self._relabel_ctrl.can_redo
        self._playback_bar.set_undo_redo_enabled(can_u, can_r)
        self._playback_bar.set_relabel_targets(targets, color_for_class=self._color_for_class)
        self._grid_panel.set_relabel_options(targets, can_undo=can_u, can_redo=can_r)

    def _on_playback_offset_changed(self, offset_sec: float) -> None:
        """Broadcast current physical time offset to all tiles and scrub bar."""
        self._grid_panel.set_time_offset(offset_sec, self._state.selected_slots)
        self._playback_bar.set_offset(
            offset_sec, self._playback_ctrl.min_rel_sec, self._playback_ctrl.max_rel_sec
        )

    def _update_selected_and_status(self) -> None:
        """Update selected bout readout and top status summary."""
        buf = self._buffers_by_slot.get(self._state.selected_slot)
        hint = (
            format_bout_diagnostic_hint(self._cohort, buf.sample.bout_index)
            if buf is not None
            else ""
        )
        self._playback_bar.set_selected_text(
            format_selected_info(
                buf,
                blind_mode=self._state.blind_mode,
                deleted_bouts=self._relabel_ctrl.deleted_bout_ids,
                selected_count=len(self._state.selected_slots),
                diagnostic_hint=hint,
            )
        )
        if self._cohort is None:
            return
        n_rows, _ = self._controls_bar.grid_shape()
        status_txt, footnote_txt = format_status_summary(
            self._cohort,
            scope=self._state.scope,
            view_mode=self._state.view_mode,
            paired_order=self._state.paired_order,
            n_rows=n_rows,
            n_tiles=len(self._buffers_by_slot),
            selected_count=len(self._state.selected_slots),
            blind_mode=self._state.blind_mode,
            last_review_meta=self._last_review_meta,
            min_rel_sec=self._playback_ctrl.min_rel_sec,
            max_rel_sec=self._playback_ctrl.max_rel_sec,
            zoom=self._state.zoom,
            cache_bytes=self._clip_cache.size_bytes,
        )
        self._controls_bar.set_status_text(status_txt)
        self._controls_bar.set_view_footnote(footnote_txt)

    def _step_frames(self, delta_frames: int) -> None:
        """Pause playback and step all tiles together by ``delta_frames``."""
        buf = self._buffers_by_slot.get(self._state.selected_slot)
        if buf is not None:
            ref_fps: float | None = buf.actual_fps
        elif self._buffers_by_slot:
            ref_fps = next(iter(self._buffers_by_slot.values())).actual_fps
        else:
            ref_fps = None
        self._playback_ctrl.step_frames(delta_frames, ref_fps=ref_fps)

    def _on_behavior_scope_changed(self, *, reset_page: bool = False) -> None:
        """Update behavior-scoped Filter counts and refresh visible clips."""
        if reset_page:
            self._state.review_page = 0
        self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _on_view_mode_changed(self, mode: str) -> None:
        """Handle top-level mode switch among Review, Continuum, and Behavior Grid."""
        if mode not in ("review", "continuum", "rows", "paired"):
            return
        self._state.view_mode = cast(ContinuumViewMode, mode)
        self._state.pre_neighbors_mode = self._state.view_mode
        self._state.order_method = self._controls_bar.selected_order
        self._state.review_page = 0
        self._rebuild_active_representation()
        self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _apply_state_refresh(self, **updates: object) -> None:
        """Apply validated ``_state`` updates and refresh clips for active view."""
        focus_changed = "focus_band" in updates and updates["focus_band"] is not None
        for attr, val in updates.items():
            if val is not None and hasattr(self._state, attr):
                setattr(self._state, attr, val)
        if focus_changed:
            self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _on_scope_changed(self, scope: str) -> None:
        """Reload or switch cohort when Labels / Predictions / Both / Bookmarks changes."""
        if scope in ("labeled_only", "preds_only", "labeled_and_preds", "bookmarks"):
            self._state.scope = cast(CohortScope, scope)
            if scope == "bookmarks":
                self._state.view_mode = "review"
                self._controls_bar.set_view_mode("review", emit_signal=False)
            self._load_cohort_async()

    def _on_filter_changed(self, filter_key: str) -> None:
        """Apply BALE triage or hashtag filter strictly within active behavior scope."""
        self._state.filter_key = str(filter_key or "all")
        self._state.review_page = 0
        self._refresh_selection_and_clips()

    def _on_metric_changed(
        self,
        *,
        lens_key: str | None = None,
        order_method: str | None = None,
    ) -> None:
        """Switch shared BALE lens or ordering metric using cached bundle."""
        if lens_key:
            self._state.lens_key = cast(BvLensKey, lens_key)
        if order_method:
            self._state.order_method = cast(EmbeddingOrderMethod, order_method)
        self._state.review_page = 0
        self._rebuild_active_representation()
        self._refresh_selection_and_clips()

    def _step_review_page(self, delta: int) -> None:
        """Step forward or backward by one page in Single-Behavior Review Mode."""
        if self._state.view_mode != "review" or self._last_review_meta is None:
            return
        target = min(
            max(0, self._state.review_page + int(delta)),
            max(0, self._last_review_meta.page_count - 1),
        )
        if target != self._state.review_page:
            self._state.review_page = target
            self._refresh_selection_and_clips()

    def _set_zoom(self, zoom: float) -> None:
        """Apply instant zero-redecode global zoom across all tiles."""
        self._state.zoom = float(zoom)
        self._controls_bar.set_zoom(self._state.zoom)
        self._grid_panel.set_zoom(self._state.zoom)
        self._update_selected_and_status()

    def _set_blind_mode(self, enabled: bool) -> None:
        """Show or hide class colors and labels across all tiles and axis banners."""
        self._state.blind_mode = bool(enabled)
        self._controls_bar.set_blind(self._state.blind_mode)
        self._grid_panel.set_blind(self._state.blind_mode)
        if self._last_selection is not None:
            self._grid_panel.set_axis_banner(
                format_axis_banner(
                    self._last_selection,
                    self._state.paired_order,
                    lens_key=self._state.lens_key,
                    filter_label=self._controls_bar.filter_label(),
                    blind_mode=self._state.blind_mode,
                )
            )
        self._sync_selection_visuals()
        self._update_selected_and_status()

    def _set_arena_peek(self, active: bool) -> None:
        """Toggle wider grayscale arena context across all tiles."""
        self._state.arena_peek = bool(active)
        self._controls_bar.set_arena_peek(self._state.arena_peek)
        self._grid_panel.set_arena_peek(self._state.arena_peek)

    def _on_tile_clicked(self, slot_index: int, modifiers_int: int = 0) -> None:
        """Select one tile or update multi-selection via Cmd/Ctrl+Click or Shift+Click."""
        clear_spinbox_focus(self)
        if slot_index not in self._buffers_by_slot:
            return
        mods = QtCore.Qt.KeyboardModifiers(modifiers_int)
        ctrl_or_cmd = bool(
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        )
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        avail = sorted(self._buffers_by_slot.keys())
        nxt, new_anchor = compute_next_selection(
            self._state.selected_slots,
            self._state.selection_anchor_slot,
            slot_index,
            avail,
            ctrl_or_cmd=ctrl_or_cmd,
            shift=shift,
        )
        self._state.selected_slots = nxt
        self._state.selection_anchor_slot = new_anchor
        if slot_index in nxt:
            self._state.selected_slot = slot_index
        elif nxt:
            self._state.selected_slot = min(nxt)
        else:
            self._state.selected_slot = -1
        self._sync_selection_visuals()
        self._on_playback_offset_changed(self._playback_ctrl.offset_sec)
        self._update_selected_and_status()
        if (
            not self._state.suppress_external_bout_signal
            and self._state.selected_slot in self._buffers_by_slot
        ):
            rec = self._buffers_by_slot[self._state.selected_slot].sample.record
            self.bout_focus_changed.emit(
                rec.video, int(rec.identity), int(rec.start_frame), int(rec.end_frame)
            )

    def focus_bout_by_location(
        self,
        video: str,
        identity: int,
        start_frame: int,
        end_frame: int,
    ) -> bool:
        """Focus a bout selected in BALE cleanly without feedback-loop echoes.

        Args:
            video: Video filename or path.
            identity: Zero-based mouse identity index.
            start_frame: Bout start frame.
            end_frame: Bout end frame.

        Returns:
            ``True`` if the bout was selected on screen or paged into view, else ``False``.
        """
        if self._is_closing or self._cohort is None:
            return False
        vis_slot = find_matching_slot(
            self._buffers_by_slot, video, identity, start_frame, end_frame
        )
        if vis_slot is not None:
            self._state.suppress_external_bout_signal = True
            try:
                self._on_tile_clicked(vis_slot, 0)
            finally:
                self._state.suppress_external_bout_signal = False
            self._controls_bar.set_status_text(
                f"Linked from BALE: {short_video_name(video)} | "
                f"Animal {identity} | f{start_frame}-{end_frame}"
            )
            return True

        rec = find_matching_cohort_bout(
            self._cohort,
            video,
            identity,
            start_frame,
            end_frame,
            excluded_bout_ids=self._relabel_ctrl.deleted_bout_ids,
        )
        if rec is None:
            return False
        if self._state.view_mode != "review":
            self._controls_bar.set_status_text(
                f"BALE selected {short_video_name(video)} a{identity} "
                f"f{start_frame}-{end_frame} (switch to Review to auto-jump)"
            )
            return False

        n_rows, n_cols = self._controls_bar.grid_shape()
        next_filter, next_beh, next_page = plan_review_jump(
            self._cohort,
            rec,
            filter_key=self._state.filter_key,
            flagged_bouts=self._state.flagged_bouts,
            deleted_bout_ids=self._relabel_ctrl.deleted_bout_ids,
            review_behavior=self._controls_bar.review_behavior,
            order_method=self._state.order_method,
            descending=self._controls_bar.is_order_reversed,
            page_size=n_rows * n_cols,
        )
        if next_beh != self._controls_bar.review_behavior:
            self._controls_bar.set_review_behavior(next_beh, emit_signal=False)
            self._state.review_behavior = next_beh
        self._state.filter_key = next_filter
        self._refresh_filter_options()
        self._state.review_page = next_page
        self._state.pending_focus_bout_id = rec.bout_id
        self._refresh_selection_and_clips()
        return True

    def open_bookmarks_view(self, filter_key: str = "all") -> None:
        """Switch BV to Review mode over project timeline bookmarks.

        Args:
            filter_key: Initial filter key to select once bookmarks load (e.g. ``"tag:name"``).
        """
        self._state.scope = "bookmarks"
        self._controls_bar.set_scope("bookmarks", emit_signal=False)
        self._state.view_mode = "review"
        self._controls_bar.set_view_mode("review", emit_signal=False)
        self._pending_filter_key = str(filter_key or "all")
        self._load_cohort_async()

    def _select_all_visible(self) -> None:
        """Select every loaded tile on the current page/grid (Cmd+A)."""
        if not self._buffers_by_slot:
            return
        avail = sorted(self._buffers_by_slot.keys())
        self._state.selected_slots = set(avail)
        self._state.selected_slot = avail[0]
        self._state.selection_anchor_slot = avail[0]
        self._sync_selection_visuals()
        self._update_selected_and_status()

    def _clear_multi_selection(self) -> None:
        """Collapse multi-selection back to one active tile (or exit Neighbors mode)."""
        if len(self._state.selected_slots) > 1:
            keep = (
                self._state.selected_slot
                if self._state.selected_slot in self._buffers_by_slot
                else min(self._buffers_by_slot.keys())
            )
            self._state.selected_slots = {keep}
            self._state.selection_anchor_slot = keep
            self._sync_selection_visuals()
            self._update_selected_and_status()
        elif self._state.view_mode == "neighbors":
            self._exit_neighbors_mode()

    def _on_tile_double_clicked(self, slot_index: int) -> None:
        """Jump the main JABS player directly to the selected bout."""
        buf = self._buffers_by_slot.get(slot_index)
        if buf is None or self._central_widget is None:
            return
        rec = buf.sample.record
        self._central_widget.seek_to_bout(
            rec.video, rec.identity, rec.start_frame, rec.end_frame, rec.behavior, select_span=True
        )
        host = self._central_widget.window()
        if host is not None:
            host.show()
            host.raise_()
            host.activateWindow()

    def _on_tile_neighbors_requested(self, slot_index: int) -> None:
        """Switch to Neighbors view centered on the selected bout."""
        buf = self._buffers_by_slot.get(slot_index)
        if buf is None:
            return
        if self._state.view_mode != "neighbors":
            self._state.pre_neighbors_mode = self._state.view_mode
        self._state.neighbor_anchor_idx = buf.sample.bout_index
        self._state.view_mode = "neighbors"
        self._controls_bar.set_view_mode("neighbors", emit_signal=False)
        self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _exit_neighbors_mode(self) -> None:
        """Return cleanly from Neighbors view to the prior top-level mode."""
        target = self._state.pre_neighbors_mode
        self._state.view_mode = target
        self._controls_bar.set_view_mode(target, emit_signal=False)
        self._refresh_filter_options()
        self._refresh_selection_and_clips()

    def _on_tile_flag_toggled(self, slot_index: int) -> None:
        """Toggle personal ambiguity flag on the chosen tile."""
        buf = self._buffers_by_slot.get(slot_index)
        if buf is None or not (0 <= slot_index < len(self._grid_panel.tiles)):
            return
        bout_idx = buf.sample.bout_index
        if bout_idx in self._state.flagged_bouts:
            self._state.flagged_bouts.remove(bout_idx)
            self._grid_panel.tiles[slot_index].set_flagged(False)
        else:
            self._state.flagged_bouts.add(bout_idx)
            self._grid_panel.tiles[slot_index].set_flagged(True)
        self._sync_selection_visuals()
        self._refresh_filter_options()

    def _on_batch_flag(self, flag_on: bool) -> None:
        """Apply or clear personal border-case flags across all selected tiles."""
        for slot in self._state.selected_slots:
            buf = self._buffers_by_slot.get(slot)
            if buf is None or not (0 <= slot < len(self._grid_panel.tiles)):
                continue
            if flag_on:
                self._state.flagged_bouts.add(buf.sample.bout_index)
            else:
                self._state.flagged_bouts.discard(buf.sample.bout_index)
            self._grid_panel.tiles[slot].set_flagged(flag_on)
        self._sync_selection_visuals()
        self._refresh_filter_options()

    def _copy_clip_info(self, slots: Sequence[int], *, video_only: bool) -> None:
        """Copy BALE-compatible single/multi-bout TSV or video name(s) to clipboard."""
        active_recs = [
            self._buffers_by_slot[s].sample.record for s in slots if s in self._buffers_by_slot
        ]
        if not active_recs:
            return
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is None:
            return
        text, status = build_clipboard_payload(
            active_recs,
            self._project,
            self._ext_id_cache,
            video_only=video_only,
            central_widget=self._central_widget,
        )
        clipboard.setText(text)
        self._controls_bar.set_status_text(status)

    def _refresh_edited_tiles(self, slots_and_recs: Sequence[tuple[int, BoutRecord]]) -> None:
        """Update affected tiles' class visuals, class counts, filter counts, and Undo state."""
        for slot_index, rec in slots_and_recs:
            if 0 <= slot_index < len(self._grid_panel.tiles):
                deleted = rec.bout_id in self._relabel_ctrl.deleted_bout_ids
                self._grid_panel.tiles[slot_index].update_class_visual(
                    self._color_for_class(rec.class_name), deleted=deleted
                )
        self._sync_selection_visuals()
        self._sync_undo_redo_ui()
        self._refresh_class_counts()
        self._refresh_filter_options()
        self._update_selected_and_status()

    def _on_tile_edit(self, slots: Sequence[int], target_class: str | None) -> None:
        """Apply single or batch relabel (``target_class != None``) or manual clear."""
        targets = [(s, self._buffers_by_slot[s]) for s in slots if s in self._buffers_by_slot]
        if not targets:
            return
        if len(targets) == 1:
            slot, buf = targets[0]
            ok = (
                self._relabel_ctrl.apply_delete(buf.sample.bout_index, buf.sample.record, self)
                if target_class is None
                else self._relabel_ctrl.apply_relabel(
                    buf.sample.bout_index, buf.sample.record, target_class, self
                )
            )
            if ok:
                self._coordinator.invalidate_cohort_cache()
                self._controls_bar.set_refresh_visible(True)
                self._refresh_edited_tiles([(slot, buf.sample.record)])
            return

        bouts = [(buf.sample.bout_index, buf.sample.record) for _s, buf in targets]
        edited = (
            self._relabel_ctrl.apply_batch_delete(bouts, self)
            if target_class is None
            else self._relabel_ctrl.apply_batch_relabel(bouts, target_class, self)
        )
        if not edited:
            return
        edited_ids = {r.bout_id for r in edited}
        self._coordinator.invalidate_cohort_cache()
        self._controls_bar.set_refresh_visible(True)
        self._refresh_edited_tiles(
            [(s, b.sample.record) for s, b in targets if b.sample.record.bout_id in edited_ids]
        )

    def _on_history_step(self, *, redo: bool) -> None:
        """Step single or batch Undo/Redo and update affected tiles and counts in place."""
        entries = self._relabel_ctrl.redo(self) if redo else self._relabel_ctrl.undo(self)
        self._sync_undo_redo_ui()
        if not entries:
            return
        self._coordinator.invalidate_cohort_cache()
        self._controls_bar.set_refresh_visible(True)
        pairs: list[tuple[int, BoutRecord]] = []
        for entry in entries:
            if entry.bout_index < 0:
                continue
            slot = self._grid_panel.find_slot_for_bout_id(entry.record.bout_id)
            if slot is not None:
                pairs.append((slot, entry.record))
        if pairs:
            self._refresh_edited_tiles(pairs)
        else:
            self._refresh_class_counts()
            self._refresh_filter_options()
            self._update_selected_and_status()
            if any(entry.bout_index < 0 for entry in entries):
                verb = "Redid" if redo else "Undid"
                self._controls_bar.set_status_text(
                    f"{verb} edit (not in current view) — click Refresh to reload"
                )

    def _on_external_labels_modified(self) -> None:
        """Invalidate cache and show Refresh banner when annotations change externally."""
        if not self._is_closing and not self._state.ignoring_self_label_signal:
            self._relabel_ctrl.invalidate_cv_counts_cache()
            self._coordinator.invalidate_cohort_cache()
            self._controls_bar.set_refresh_visible(True)

    def _on_external_labels_synced(self, _video_name: str) -> None:
        """Invalidate cache when a companion window saves labels via sync_external_video_labels."""
        self._on_external_labels_modified()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Delegate playback, zoom, paging, undo/redo, blind calibration, and peek keys."""
        if not handle_continuum_key_press(self.focusWidget(), self._key_handlers, event):
            super().keyPressEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Release spinbox focus when clicking non-input areas of the dialog."""
        clear_spinbox_focus(self)
        super().mousePressEvent(event)

    def keyReleaseEvent(self, event: QtGui.QKeyEvent) -> None:
        """Release Hold-A arena context peek when A is released."""
        if event.key() == Qt.Key.Key_A and not event.isAutoRepeat():
            self._set_arena_peek(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event: QtGui.QFocusEvent) -> None:
        """Clear Hold-A arena peek on focus loss so tiles never stick in arena mode.

        Args:
            event: Qt focus-out event.
        """
        self._set_arena_peek(False)
        super().focusOutEvent(event)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        """Clear Hold-A arena peek on window deactivation.

        Args:
            event: Qt widget state-change event.
        """
        if event.type() == QtCore.QEvent.Type.WindowDeactivate:
            self._set_arena_peek(False)
        super().changeEvent(event)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Stop timers, cancel background workers, clear caches, and disconnect signals."""
        self._is_closing = True
        self._playback_ctrl.shutdown()
        self._controls_bar.stop_timers()
        drained = self._coordinator.shutdown()

        if self._labels_signal_connected and self._central_widget is not None:
            try:
                self._central_widget.labels_modified.disconnect(self._on_external_labels_modified)
            except RuntimeError:
                logger.debug("labels_modified already disconnected during close")
            self._labels_signal_connected = False

        if self._external_sync_signal_connected and self._central_widget is not None:
            try:
                self._central_widget.external_labels_synced.disconnect(
                    self._on_external_labels_synced
                )
            except RuntimeError:
                logger.debug("external_labels_synced already disconnected during close")
            self._external_sync_signal_connected = False

        self._buffers_by_slot.clear()
        self._ext_id_cache.clear()
        self._grid_panel.clear_all()
        if drained:
            self._clip_cache.clear()
        super().closeEvent(event)
