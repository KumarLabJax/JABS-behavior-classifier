"""O(1) relabeling, deletion, CV-impact guarding, and Undo/Redo controller for Bout Continuum."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6 import QtWidgets

from jabs.bale.bout_ops import build_batch_edit_items, is_manual_label, relabel_record
from jabs.bale.models import BoutRecord, BoutSource
from jabs.bale.relabel_guard import (
    BaleUndoStack,
    BatchBoutEditItem,
    BatchEditAction,
    BatchEditSnapshot,
    EditAction,
    MultiClassCounts,
    UndoConflictError,
    apply_batch_bout_edits,
    apply_bout_edit,
    collect_multiclass_counts_by_behavior,
    count_dual_class_cv_groups,
    evaluate_batch_cv_group_impact,
    evaluate_cv_group_impact,
    refresh_multiclass_video_counts,
)
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.ui.dialogs.message_dialog import MessageDialog

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike
    from jabs.core.video_labels import VideoLabels
    from jabs.project import Project
    from jabs.ui.main_window.central_widget import CentralWidget

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ContinuumUndoEntry:
    """In-memory BoutRecord snapshot paired 1-to-1 with a BaleUndoStack entry."""

    bout_index: int
    record: BoutRecord
    old_source: BoutSource
    old_behavior: str
    old_class_name: str
    old_is_positive: bool
    was_deleted: bool
    new_source: BoutSource
    new_behavior: str
    new_class_name: str
    new_is_positive: bool
    now_deleted: bool


class RelabelController:
    """Applies guarded JABS annotation edits and syncs CentralWidget + open BALE windows."""

    def __init__(
        self,
        project: Project,
        *,
        central_widget: CentralWidget | None = None,
        target_behavior: str | None = None,
        suppress_self_signal: Callable[[bool], None] | None = None,
    ) -> None:
        """Initialize the relabeling and undo/redo controller.

        Args:
            project: Loaded JABS ``Project`` instance.
            central_widget: Optional ``CentralWidget`` for live label and timeline sync.
            target_behavior: Optional active target behavior for multi-behavior Binary projects.
            suppress_self_signal: Callback toggled around ``labels_modified.emit()`` so
                the originating ``BoutContinuumDialog`` ignores its own echo.
        """
        self._project = project
        self._central_widget = central_widget
        self._target_behavior = (
            target_behavior.strip()
            if isinstance(target_behavior, str) and target_behavior.strip()
            else None
        )
        self._suppress_self_signal = suppress_self_signal
        self._undo_stack = BaleUndoStack(max_depth=200, verify_expected_spans=True)
        self._undo_entries: list[list[ContinuumUndoEntry]] = []
        self._redo_entries: list[list[ContinuumUndoEntry]] = []
        self._deleted_bout_ids: set[int] = set()
        self._mc_counts_cache: MultiClassCounts | None = None
        self._binary_counts_cache: dict[str, dict[tuple[str, int], tuple[int, int]]] = {}
        self._cv_cache_signature: (
            tuple[tuple[str, ...], frozenset[str], frozenset[str], str, str] | None
        ) = None

    @property
    def can_undo(self) -> bool:
        """Return True when an edit can be undone."""
        return bool(self._undo_entries) and self._undo_stack.can_undo

    @property
    def can_redo(self) -> bool:
        """Return True when an undone edit can be re-applied."""
        return bool(self._redo_entries) and self._undo_stack.can_redo

    @property
    def deleted_bout_ids(self) -> frozenset[int]:
        """Set of manual bout IDs deleted from disk in this session."""
        return frozenset(self._deleted_bout_ids)

    def invalidate_cv_counts_cache(self) -> None:
        """Clear cached per-video CV group label counts."""
        self._mc_counts_cache = None
        self._binary_counts_cache.clear()
        self._cv_cache_signature = None

    def _project_cache_signature(
        self,
    ) -> tuple[tuple[str, ...], frozenset[str], frozenset[str], str, str]:
        """Return a lightweight signature of project state that affects CV group counts."""
        sm = getattr(self._project, "settings_manager", None)
        vm = getattr(self._project, "video_manager", None)
        videos_raw = getattr(vm, "videos", None) if vm is not None else None
        videos = frozenset(str(v) for v in videos_raw) if videos_raw is not None else frozenset()
        behaviors_raw = getattr(sm, "behavior_names", None) if sm is not None else None
        behaviors = tuple(str(b) for b in behaviors_raw) if behaviors_raw is not None else ()
        is_excluded_fn = getattr(sm, "is_video_excluded", None) if sm is not None else None
        excluded = (
            frozenset(v for v in videos if is_excluded_fn(v))
            if callable(is_excluded_fn)
            else frozenset()
        )
        strategy = str(getattr(sm, "cv_grouping_strategy", "") or "") if sm is not None else ""
        regex = str(getattr(sm, "cv_grouping_regex", "") or "") if sm is not None else ""
        return (behaviors, videos, excluded, strategy, regex)

    def _ensure_cv_cache_fresh(self) -> None:
        """Invalidate cached CV counts if behaviors, videos, exclusions, or CV grouping changed."""
        sig = self._project_cache_signature()
        if self._cv_cache_signature != sig:
            self.invalidate_cv_counts_cache()
            self._cv_cache_signature = sig

    def _get_mc_counts_cache(self) -> MultiClassCounts | None:
        """Lazily load and cache multi-class per-video counts once per session."""
        self._ensure_cv_cache_fresh()
        if self._mc_counts_cache is not None:
            return self._mc_counts_cache
        if not callable(getattr(self._project, "counts", None)):
            return None
        try:
            self._mc_counts_cache = collect_multiclass_counts_by_behavior(self._project)
        except (OSError, ValueError, KeyError, RuntimeError):
            logger.debug("Skipping multi-class CV count cache population", exc_info=True)
            return None
        return self._mc_counts_cache

    def _get_binary_counts_cache(
        self, behavior: str
    ) -> dict[tuple[str, int], tuple[int, int]] | None:
        """Lazily load and cache binary per-track counts for ``behavior``."""
        self._ensure_cv_cache_fresh()
        if behavior in self._binary_counts_cache:
            return self._binary_counts_cache[behavior]
        if not callable(getattr(self._project, "counts", None)):
            return None
        try:
            _, _, _, track_counts = count_dual_class_cv_groups(self._project, behavior)
        except (OSError, ValueError, KeyError, RuntimeError):
            logger.debug("Skipping binary CV count cache population", exc_info=True)
            return None
        self._binary_counts_cache[behavior] = track_counts
        return track_counts

    def _refresh_cached_video_counts(self, video_name: str) -> None:
        """Refresh cached CV counts for only ``video_name`` after a saved edit."""
        vid = Path(str(video_name)).name
        if not vid:
            return
        if self._mc_counts_cache is not None and not refresh_multiclass_video_counts(
            self._project, self._mc_counts_cache, [vid]
        ):
            self._mc_counts_cache = None
        if not self._binary_counts_cache:
            return
        load_counts_fn = getattr(self._project, "load_counts", None)
        if not callable(load_counts_fn):
            self._binary_counts_cache.clear()
            return
        sm = self._project.settings_manager
        excluded = sm.is_video_excluded(vid)
        for beh in list(self._binary_counts_cache):
            track_counts = self._binary_counts_cache[beh]
            if excluded:
                for key in [k for k in track_counts if k[0] == vid]:
                    track_counts.pop(key, None)
                continue
            try:
                vid_counts = load_counts_fn(vid, beh, self._project.training_label_filter)
                if not isinstance(vid_counts, dict):
                    self._binary_counts_cache.pop(beh, None)
                    continue
                new_entries: dict[tuple[str, int], tuple[int, int]] = {}
                for ident, cdict in vid_counts.items():
                    if not isinstance(cdict, dict):
                        continue
                    pos_f, neg_f = cdict.get("fragmented_frame_counts", (0, 0))
                    if pos_f > 0 or neg_f > 0:
                        new_entries[(vid, int(ident))] = (int(pos_f), int(neg_f))
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                logger.warning(
                    "Failed to reload binary counts for video=%s behavior=%s; invalidating cache",
                    vid,
                    beh,
                    exc_info=True,
                )
                self._binary_counts_cache.pop(beh, None)
                continue
            for key in [k for k in track_counts if k[0] == vid]:
                track_counts.pop(key, None)
            track_counts.update(new_entries)

    def clear_history(self) -> None:
        """Clear session-scoped bout ID and undo/redo state cleanly."""
        self._deleted_bout_ids.clear()
        self._undo_entries.clear()
        self._redo_entries.clear()
        self._undo_stack = BaleUndoStack(max_depth=200, verify_expected_spans=True)
        self.invalidate_cv_counts_cache()

    def reset_for_reloaded_cohort(self) -> None:
        """Clear session-scoped bout ID and undo state when the cohort is invalidated."""
        self.clear_history()

    def rebind_for_cohort(self, records: Sequence[BoutRecord]) -> None:
        """Preserve disk Undo/Redo across cohort reloads and remap in-memory records."""
        self._deleted_bout_ids.clear()
        self.invalidate_cv_counts_cache()
        if not self._undo_entries and not self._redo_entries:
            return
        by_span: dict[tuple[str, int, int, int], list[tuple[int, BoutRecord]]] = {}
        for idx, rec in enumerate(records):
            span_key = (rec.video, int(rec.identity), int(rec.start_frame), int(rec.end_frame))
            by_span.setdefault(span_key, []).append((idx, rec))

        def _remap_group(group: list[ContinuumUndoEntry]) -> list[ContinuumUndoEntry]:
            remapped: list[ContinuumUndoEntry] = []
            for entry in group:
                span_key = (
                    entry.record.video,
                    int(entry.record.identity),
                    int(entry.record.start_frame),
                    int(entry.record.end_frame),
                )
                candidates = by_span.get(span_key)
                if not candidates:
                    remapped.append(replace(entry, bout_index=-1))
                    continue
                matched = next(
                    ((idx, rec) for idx, rec in candidates if rec.source == entry.record.source),
                    candidates[0],
                )
                remapped.append(replace(entry, bout_index=matched[0], record=matched[1]))
            return remapped

        self._undo_entries = [_remap_group(grp) for grp in self._undo_entries]
        self._redo_entries = [_remap_group(grp) for grp in self._redo_entries]

    def available_relabel_targets(self) -> list[str]:
        """Return ordered class labels available in the right-click Relabel menu.

        Returns:
            List of behavior class names followed by ``"None"`` (multiclass) or
            ``"Not-<behavior>"`` (binary).
        """
        sm = self._project.settings_manager
        names = [b for b in sm.behavior_names if b != MULTICLASS_NONE_BEHAVIOR]
        if sm.classifier_mode == ClassifierMode.MULTICLASS:
            return [*names, MULTICLASS_NONE_BEHAVIOR]
        beh = self._default_behavior()
        if beh:
            return [beh, f"Not-{beh}"]
        return []

    def _default_behavior(self) -> str:
        """Return the active target behavior (preferring configured binary target)."""
        names = list(self._project.settings_manager.behavior_names)
        if (
            self._target_behavior
            and self._target_behavior != MULTICLASS_NONE_BEHAVIOR
            and self._target_behavior in names
        ):
            return self._target_behavior
        for name in names:
            if name != MULTICLASS_NONE_BEHAVIOR:
                return name
        return ""

    def _live_pose_for(self, video_name: str) -> PoseLike | None:
        """Return open CentralWidget PoseLike when ``video_name`` is currently loaded."""
        cw = self._central_widget
        if cw is None or cw.loaded_video is None or cw.pose_est is None:
            return None
        if Path(cw.loaded_video).name == Path(video_name).name:
            return cw.pose_est
        return None

    def _execute_bout_edit(
        self,
        parent: QtWidgets.QWidget,
        *,
        behavior: str,
        rec: BoutRecord,
        action: EditAction,
        target_is_positive: bool | None,
        target_behavior: str | None,
        source_is_predicted: bool,
        failure_title: str,
        failure_action_text: str,
    ) -> bool:
        """Check CV impact, write bout edit with undo entry, and report failures cleanly."""
        if not self._confirm_cv_impact(
            parent,
            behavior=behavior,
            rec=rec,
            action=action,
            target_is_positive=target_is_positive,
            target_behavior=target_behavior,
            source_is_predicted=source_is_predicted,
        ):
            return False
        try:
            apply_bout_edit(
                self._project,
                behavior,
                video=rec.video,
                identity=rec.identity,
                action=action,
                start_frame=rec.start_frame,
                end_frame=rec.end_frame,
                current_is_positive=rec.is_positive,
                target_is_positive=target_is_positive,
                target_behavior=target_behavior,
                source_is_predicted=source_is_predicted,
                pose_est=self._live_pose_for(rec.video),
                undo_stack=self._undo_stack,
                on_video_labels_saved=self._emit_sync,
            )
        except Exception as exc:
            logger.exception("Bout Continuum %s failed for %s", failure_action_text, rec.video)
            MessageDialog.warning(
                parent,
                title=failure_title,
                message=f"Could not {failure_action_text} for {rec.video}: {exc}",
            )
            return False
        return True

    def _broadcast_labels_modified(self) -> None:
        """Emit ``labels_modified`` once while suppressing our own reload echo."""
        cw = self._central_widget
        if cw is None:
            return
        if self._suppress_self_signal is not None:
            self._suppress_self_signal(True)
        try:
            cw.labels_modified.emit()
        finally:
            if self._suppress_self_signal is not None:
                self._suppress_self_signal(False)

    def _sync_central_video_labels(self, video_name: str, updated_labels: VideoLabels) -> None:
        """Sync saved video labels into CentralWidget while suppressing our own signal echo."""
        cw = self._central_widget
        if cw is None:
            return
        if self._suppress_self_signal is not None:
            self._suppress_self_signal(True)
        try:
            cw.sync_external_video_labels(video_name, updated_labels)
        finally:
            if self._suppress_self_signal is not None:
                self._suppress_self_signal(False)

    def _emit_sync(self, video_name: str, updated_labels: VideoLabels) -> None:
        """Update cached CV counts, CentralWidget timeline, and companion windows."""
        self._refresh_cached_video_counts(video_name)
        cw = self._central_widget
        if cw is None:
            return
        if self._suppress_self_signal is not None:
            self._suppress_self_signal(True)
        try:
            cw.sync_external_video_labels(video_name, updated_labels)
            cw.labels_modified.emit()
        finally:
            if self._suppress_self_signal is not None:
                self._suppress_self_signal(False)

    def _confirm_cv_impact(
        self,
        parent: QtWidgets.QWidget,
        *,
        behavior: str,
        rec: BoutRecord,
        action: EditAction,
        target_is_positive: bool | None,
        target_behavior: str | None,
        source_is_predicted: bool,
    ) -> bool:
        """Check Dual-Class CV impact and ask user confirmation only if invariants drop."""
        is_mc = self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        impact = evaluate_cv_group_impact(
            self._project,
            behavior,
            video=rec.video,
            identity=rec.identity,
            action=action,
            start_frame=rec.start_frame,
            end_frame=rec.end_frame,
            current_is_positive=rec.is_positive,
            target_is_positive=target_is_positive,
            target_behavior=target_behavior,
            source_is_predicted=source_is_predicted,
            precomputed_mc_counts_by_behavior=(self._get_mc_counts_cache() if is_mc else None),
            precomputed_track_counts=(None if is_mc else self._get_binary_counts_cache(behavior)),
            find_pairing_candidate=False,
        )
        if impact.safe_to_apply or not impact.warning_message:
            return True
        return MessageDialog.confirm(
            parent,
            title="Confirm Label Edit",
            message=impact.warning_message,
        )

    def apply_relabel(
        self,
        bout_index: int,
        rec: BoutRecord,
        target_class: str,
        parent: QtWidgets.QWidget,
    ) -> bool:
        """Relabel or promote ``rec`` to ``target_class`` with CV checking and undo support.

        Args:
            bout_index: Index of ``rec`` inside the active ``ContinuumCohort``.
            rec: Mutable ``BoutRecord`` for the clicked tile.
            target_class: Chosen destination label (class name, ``"None"``, or ``"Not-<beh>"``).
            parent: Parent widget for CV confirmation or error dialogs.

        Returns:
            ``True`` if the label changed and was written to disk, else ``False``.
        """
        was_deleted = rec.bout_id in self._deleted_bout_ids
        is_manual = is_manual_label(rec, self._deleted_bout_ids)
        if is_manual and rec.class_name == target_class:
            return False

        sm = self._project.settings_manager
        is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
        default_beh = self._default_behavior()
        if is_multiclass:
            old_beh = (
                rec.behavior
                if rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR
                else default_beh
            )
            target_is_pos = target_class != MULTICLASS_NONE_BEHAVIOR
            target_beh = target_class if target_is_pos else old_beh
        else:
            old_beh = default_beh
            target_is_pos = not target_class.startswith("Not-")
            target_beh = default_beh
        if not old_beh:
            return False

        action: EditAction = "promote_prediction" if not is_manual else "flip"
        old_source = rec.source
        old_behavior = rec.behavior
        old_class = rec.class_name
        old_pos = rec.is_positive

        if not self._execute_bout_edit(
            parent,
            behavior=old_beh,
            rec=rec,
            action=action,
            target_is_positive=target_is_pos,
            target_behavior=target_beh,
            source_is_predicted=not is_manual,
            failure_title="Relabel Failed",
            failure_action_text="save label edit",
        ):
            return False

        relabel_record(
            rec,
            target_behavior=target_beh,
            is_positive=target_is_pos,
            is_multiclass=is_multiclass,
            default_behavior=default_beh,
        )
        self._deleted_bout_ids.discard(rec.bout_id)
        self._undo_entries.append(
            [
                ContinuumUndoEntry(
                    bout_index=bout_index,
                    record=rec,
                    old_source=old_source,
                    old_behavior=old_behavior,
                    old_class_name=old_class,
                    old_is_positive=old_pos,
                    was_deleted=was_deleted,
                    new_source=rec.source,
                    new_behavior=rec.behavior,
                    new_class_name=rec.class_name,
                    new_is_positive=rec.is_positive,
                    now_deleted=False,
                )
            ]
        )
        self._redo_entries.clear()
        return True

    def apply_delete(
        self,
        bout_index: int,
        rec: BoutRecord,
        parent: QtWidgets.QWidget,
    ) -> bool:
        """Delete a manual label on ``rec``, restoring prediction state or marking cleared.

        Args:
            bout_index: Index of ``rec`` inside the active ``ContinuumCohort``.
            rec: Mutable ``BoutRecord`` for the clicked tile.
            parent: Parent widget for CV confirmation or error dialogs.

        Returns:
            ``True`` if the label was deleted from disk, else ``False``.
        """
        if not is_manual_label(rec, self._deleted_bout_ids):
            return False

        default_beh = self._default_behavior()
        old_beh = (
            rec.behavior
            if rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR
            else default_beh
        )
        if not old_beh:
            return False

        old_source = rec.source
        old_behavior = rec.behavior
        old_class = rec.class_name
        old_pos = rec.is_positive

        if not self._execute_bout_edit(
            parent,
            behavior=old_beh,
            rec=rec,
            action="delete",
            target_is_positive=None,
            target_behavior=None,
            source_is_predicted=False,
            failure_title="Delete Label Failed",
            failure_action_text="delete label",
        ):
            return False

        if rec.origin_source == "predicted":
            rec.source = "predicted"
            rec.behavior = rec.origin_behavior
            rec.class_name = rec.origin_class_name
            rec.is_positive = bool(rec.origin_is_positive)
            now_deleted = False
        else:
            self._deleted_bout_ids.add(rec.bout_id)
            now_deleted = True

        self._undo_entries.append(
            [
                ContinuumUndoEntry(
                    bout_index=bout_index,
                    record=rec,
                    old_source=old_source,
                    old_behavior=old_behavior,
                    old_class_name=old_class,
                    old_is_positive=old_pos,
                    was_deleted=False,
                    new_source=rec.source,
                    new_behavior=rec.behavior,
                    new_class_name=rec.class_name,
                    new_is_positive=rec.is_positive,
                    now_deleted=now_deleted,
                )
            ]
        )
        self._redo_entries.clear()
        return True

    def _build_batch_items(
        self,
        actionable: list[tuple[int, BoutRecord]],
        default_beh: str,
    ) -> tuple[list[BatchBoutEditItem], dict[str, PoseLike]]:
        """Build batch edit descriptors and collect live open pose objects."""
        recs = [rec for _idx, rec in actionable]
        items = build_batch_edit_items(
            recs,
            list(range(len(recs))),
            target_behavior=default_beh,
            unlabeled_bout_ids=self._deleted_bout_ids,
        )
        live_poses: dict[str, PoseLike] = {}
        for rec in recs:
            live_pose = self._live_pose_for(rec.video)
            if live_pose is not None:
                live_poses[rec.video] = live_pose
        return items, live_poses

    def _confirm_batch_cv_impact(
        self,
        parent: QtWidgets.QWidget,
        default_beh: str,
        items: list[BatchBoutEditItem],
        *,
        batch_action: BatchEditAction,
        target_behavior: str | None,
    ) -> bool:
        """Validate Dual-Class CV impact across a batch and confirm with user if needed."""
        is_mc = self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        impact = evaluate_batch_cv_group_impact(
            self._project,
            default_beh,
            items,
            batch_action=batch_action,
            target_behavior=target_behavior,
            precomputed_mc_counts_by_behavior=(self._get_mc_counts_cache() if is_mc else None),
            precomputed_track_counts=(
                None if is_mc else self._get_binary_counts_cache(default_beh)
            ),
        )
        if impact.safe_to_apply or not impact.warning_message:
            return True
        return MessageDialog.confirm(
            parent,
            title="Confirm Batch Label Edit",
            message=impact.warning_message,
        )

    def _commit_in_memory_batch(
        self,
        actionable: list[tuple[int, BoutRecord]],
        *,
        written_videos: set[str] | None,
        batch_action: BatchEditAction,
        target_behavior: str | None,
        is_positive: bool | None,
        default_beh: str,
    ) -> list[BoutRecord]:
        """Update committed in-memory records and append matching Undo entries."""
        sm = self._project.settings_manager
        is_mc = sm.classifier_mode == ClassifierMode.MULTICLASS
        group_entries: list[ContinuumUndoEntry] = []
        edited: list[BoutRecord] = []
        for idx, rec in actionable:
            if written_videos is not None and rec.video not in written_videos:
                continue
            was_del = rec.bout_id in self._deleted_bout_ids
            old_src, old_beh_v, old_cls, old_pos_v = (
                rec.source,
                rec.behavior,
                rec.class_name,
                rec.is_positive,
            )
            if batch_action == "clear_label":
                if rec.origin_source == "predicted":
                    rec.source = "predicted"
                    rec.behavior = rec.origin_behavior
                    rec.class_name = rec.origin_class_name
                    rec.is_positive = bool(rec.origin_is_positive)
                    now_del = False
                else:
                    self._deleted_bout_ids.add(rec.bout_id)
                    now_del = True
            else:
                eff_tgt_beh = target_behavior or default_beh
                relabel_record(
                    rec,
                    target_behavior=eff_tgt_beh,
                    is_positive=bool(is_positive),
                    is_multiclass=is_mc,
                    default_behavior=default_beh,
                )
                self._deleted_bout_ids.discard(rec.bout_id)
                now_del = False
            group_entries.append(
                ContinuumUndoEntry(
                    bout_index=idx,
                    record=rec,
                    old_source=old_src,
                    old_behavior=old_beh_v,
                    old_class_name=old_cls,
                    old_is_positive=old_pos_v,
                    was_deleted=was_del,
                    new_source=rec.source,
                    new_behavior=rec.behavior,
                    new_class_name=rec.class_name,
                    new_is_positive=rec.is_positive,
                    now_deleted=now_del,
                )
            )
            edited.append(rec)
        if group_entries:
            self._undo_entries.append(group_entries)
            self._redo_entries.clear()
        return edited

    def _run_batch_edit(
        self,
        actionable: list[tuple[int, BoutRecord]],
        *,
        batch_action: BatchEditAction,
        target_behavior: str | None,
        is_positive: bool | None,
        parent: QtWidgets.QWidget,
        failure_title: str,
    ) -> list[BoutRecord]:
        """Validate batch CV impact, apply disk writes once per video, and record one undo step."""
        if not actionable:
            return []
        default_beh = self._default_behavior()
        if not default_beh:
            return []

        items, live_poses = self._build_batch_items(actionable, default_beh)
        if not self._confirm_batch_cv_impact(
            parent,
            default_beh,
            items,
            batch_action=batch_action,
            target_behavior=target_behavior,
        ):
            return []

        written_videos: set[str] = set()

        def _on_saved(video_name: str, updated_labels: VideoLabels) -> None:
            """Refresh cached CV counts and sync CentralWidget before marking video written."""
            self._refresh_cached_video_counts(video_name)
            self._sync_central_video_labels(video_name, updated_labels)
            written_videos.add(video_name)

        try:
            batch_snap = apply_batch_bout_edits(
                self._project,
                default_beh,
                items,
                batch_action=batch_action,
                target_behavior=target_behavior,
                live_poses_by_video=live_poses or None,
                undo_stack=self._undo_stack,
                on_video_labels_saved=_on_saved,
            )
        except Exception as exc:
            logger.exception("Bout Continuum batch %s failed", batch_action)
            partial_edited: list[BoutRecord] = []
            if written_videos:
                partial_edited = self._commit_in_memory_batch(
                    actionable,
                    written_videos=written_videos,
                    batch_action=batch_action,
                    target_behavior=target_behavior,
                    is_positive=is_positive,
                    default_beh=default_beh,
                )
                self._broadcast_labels_modified()
                msg = (
                    f"Saved changes for {len(written_videos)} video(s) before an error "
                    f"stopped remaining writes: {exc}"
                )
            else:
                msg = f"Could not apply batch edit across selected clips: {exc}"
            MessageDialog.warning(parent, title=failure_title, message=msg)
            return partial_edited

        committed_videos: set[str] | None = None
        if isinstance(batch_snap, BatchEditSnapshot):
            if not batch_snap.videos_written:
                return []
            committed_videos = set(batch_snap.videos_written)
        edited = self._commit_in_memory_batch(
            actionable,
            written_videos=committed_videos,
            batch_action=batch_action,
            target_behavior=target_behavior,
            is_positive=is_positive,
            default_beh=default_beh,
        )
        self._broadcast_labels_modified()
        return edited

    def apply_batch_relabel(
        self,
        bouts: Sequence[tuple[int, BoutRecord]],
        target_class: str,
        parent: QtWidgets.QWidget,
    ) -> list[BoutRecord]:
        """Relabel or promote multiple selected bouts together in one guarded Undo step.

        Args:
            bouts: Ordered pairs ``(bout_index, record)`` for selected tiles.
            target_class: Destination behavior, ``"None"``, or ``"Not-<behavior>"``.
            parent: Parent widget for CV confirmation or failure dialogs.

        Returns:
            List of updated ``BoutRecord`` objects (empty when no-op or cancelled).
        """
        seen_ids: set[int] = set()
        actionable: list[tuple[int, BoutRecord]] = []
        for idx, rec in bouts:
            if rec.bout_id in seen_ids:
                continue
            seen_ids.add(rec.bout_id)
            if is_manual_label(rec, self._deleted_bout_ids) and rec.class_name == target_class:
                continue
            actionable.append((idx, rec))
        if not actionable:
            return []

        sm = self._project.settings_manager
        is_mc = sm.classifier_mode == ClassifierMode.MULTICLASS
        default_beh = self._default_behavior()
        if is_mc:
            target_is_pos = target_class != MULTICLASS_NONE_BEHAVIOR
            batch_act: BatchEditAction = "set_behavior" if target_is_pos else "set_not_behavior"
            tgt_beh: str | None = target_class if target_is_pos else None
        else:
            target_is_pos = not target_class.startswith("Not-")
            batch_act = "set_behavior" if target_is_pos else "set_not_behavior"
            tgt_beh = default_beh
        return self._run_batch_edit(
            actionable,
            batch_action=batch_act,
            target_behavior=tgt_beh,
            is_positive=target_is_pos,
            parent=parent,
            failure_title="Batch Relabel Failed",
        )

    def apply_batch_delete(
        self,
        bouts: Sequence[tuple[int, BoutRecord]],
        parent: QtWidgets.QWidget,
    ) -> list[BoutRecord]:
        """Clear manual labels across all selected manual bouts in one Undo step.

        Args:
            bouts: Ordered pairs ``(bout_index, record)`` for selected tiles.
            parent: Parent widget for CV confirmation or failure dialogs.

        Returns:
            List of updated ``BoutRecord`` objects (empty when none had manual labels).
        """
        seen_ids: set[int] = set()
        actionable: list[tuple[int, BoutRecord]] = []
        for idx, rec in bouts:
            if rec.bout_id in seen_ids:
                continue
            seen_ids.add(rec.bout_id)
            if is_manual_label(rec, self._deleted_bout_ids):
                actionable.append((idx, rec))
        return self._run_batch_edit(
            actionable,
            batch_action="clear_label",
            target_behavior=None,
            is_positive=None,
            parent=parent,
            failure_title="Batch Delete Failed",
        )

    def _apply_entry_direction(
        self,
        entries: list[ContinuumUndoEntry],
        *,
        forward: bool,
        video_filter: set[str] | None,
    ) -> list[ContinuumUndoEntry]:
        """Restore or re-apply in-memory bout snapshots for ``video_filter`` (or all)."""
        applied: list[ContinuumUndoEntry] = []
        for entry in entries:
            if video_filter is not None and entry.record.video not in video_filter:
                continue
            if entry.bout_index < 0:
                applied.append(entry)
                continue
            if forward:
                entry.record.source = entry.new_source
                entry.record.behavior = entry.new_behavior
                entry.record.class_name = entry.new_class_name
                entry.record.is_positive = entry.new_is_positive
                deleted_after = entry.now_deleted
            else:
                entry.record.source = entry.old_source
                entry.record.behavior = entry.old_behavior
                entry.record.class_name = entry.old_class_name
                entry.record.is_positive = entry.old_is_positive
                deleted_after = entry.was_deleted
            if deleted_after:
                self._deleted_bout_ids.add(entry.record.bout_id)
            else:
                self._deleted_bout_ids.discard(entry.record.bout_id)
            applied.append(entry)
        return applied

    def _run_entry_transition(
        self,
        parent: QtWidgets.QWidget,
        source_entries: list[list[ContinuumUndoEntry]],
        dest_entries: list[list[ContinuumUndoEntry]],
        *,
        forward: bool,
    ) -> list[ContinuumUndoEntry]:
        """Execute undo or redo while keeping entry and BALE stacks split-safe on errors."""
        if not source_entries:
            return []
        entries = source_entries[-1]
        saved_videos: set[str] = set()

        def _on_saved(video_name: str, updated_labels: VideoLabels) -> None:
            """Track persisted video and sync labels to CentralWidget."""
            saved_videos.add(video_name)
            self._emit_sync(video_name, updated_labels)

        try:
            if forward:
                self._undo_stack.redo(self._project, on_video_labels_saved=_on_saved)
            else:
                self._undo_stack.undo(self._project, on_video_labels_saved=_on_saved)
        except Exception as exc:
            action = "redo" if forward else "undo"
            if isinstance(exc, UndoConflictError) and not saved_videos:
                logger.warning("Bout Continuum %s blocked by external label edit: %s", action, exc)
                self.clear_history()
                MessageDialog.warning(
                    parent,
                    title=f"{action.title()} Blocked",
                    message=(
                        f"{exc} BV's undo/redo history was cleared so newer edits are not "
                        "overwritten. Click Refresh to reload labels."
                    ),
                )
                return []
            first_vid = entries[0].record.video if entries else ""
            logger.exception("Bout Continuum %s failed for %s", action, first_vid)
            updated_entries: list[ContinuumUndoEntry] = []
            if saved_videos:
                done_entries = [e for e in entries if e.record.video in saved_videos]
                pending_entries = [e for e in entries if e.record.video not in saved_videos]
                if pending_entries:
                    source_entries[-1] = pending_entries
                else:
                    source_entries.pop()
                if done_entries:
                    updated_entries = self._apply_entry_direction(
                        done_entries, forward=forward, video_filter=None
                    )
                    dest_entries.append(updated_entries)
            MessageDialog.warning(
                parent,
                title=f"{action.title()} Failed",
                message=f"Could not {action} edit on disk ({exc}). Click Refresh to resync.",
            )
            return updated_entries

        source_entries.pop()
        updated_entries = self._apply_entry_direction(entries, forward=forward, video_filter=None)
        dest_entries.append(updated_entries)
        return updated_entries

    def undo(self, parent: QtWidgets.QWidget) -> list[ContinuumUndoEntry]:
        """Undo the most recent single or batch edit while keeping stacks synchronized.

        Args:
            parent: Parent widget for failure warnings.

        Returns:
            List of restored ``ContinuumUndoEntry`` snapshots (empty if failed or no-op).
        """
        if not self.can_undo:
            return []
        return self._run_entry_transition(
            parent,
            self._undo_entries,
            self._redo_entries,
            forward=False,
        )

    def redo(self, parent: QtWidgets.QWidget) -> list[ContinuumUndoEntry]:
        """Re-apply the most recently undone single or batch edit cleanly.

        Args:
            parent: Parent widget for failure warnings.

        Returns:
            List of re-applied ``ContinuumUndoEntry`` snapshots (empty if failed or no-op).
        """
        if not self.can_redo:
            return []
        return self._run_entry_transition(
            parent,
            self._redo_entries,
            self._undo_entries,
            forward=True,
        )
