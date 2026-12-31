"""Cross-validation group guard (`Dual-Class CV rule` & `ADR-0003`), 1-click relabeling, and undo stack."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

from jabs.bale.bout_extractor import (
    resolve_behavior_settings,
    strip_known_video_suffix,
)
from jabs.bale.models import BoutRecord, CVGroupImpact
from jabs.bale.trajectory_and_export import load_annotation_pose_proxy
from jabs.classifier import Classifier, MultiClassClassifier
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    DEFAULT_CV_GROUPING_STRATEGY,
    ClassifierMode,
    CrossValidationGroupingStrategy,
)
from jabs.core.utils import contiguous_true_runs, merge_runs
from jabs.feature_extraction import DEFAULT_WINDOW_SIZE
from jabs.io.labels import LabelDocument, LabelPatch
from jabs.project import Project, TrackLabels, VideoLabels
from jabs.project.project import SavedLabels

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike
    from jabs.project.settings_manager import SettingsManager

logger = logging.getLogger(__name__)

EditAction = Literal["flip", "trim", "split", "delete", "promote_prediction"]
BatchEditAction = Literal["set_behavior", "set_not_behavior", "clear_label"]

# {behavior: {video: {identity: {count_key: (positive, negative)}}}}
MultiClassCounts: TypeAlias = dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]]

MIN_DUAL_CLASS_FRAMES_PER_TRACK = Classifier.LABEL_THRESHOLD
MIN_DUAL_CLASS_CV_TRACKS = 15


class UndoConflictError(RuntimeError):
    """Raised when on-disk labels on a snapshot's touched spans changed externally."""


@dataclass(frozen=True)
class _DeferredSessionDiff:
    """Deferred session-tracker diff computed before saving a batch undo/redo video."""

    video: str
    identity: int
    tracked_behaviors: list[str]
    touched_spans: list[tuple[int, int]]
    slices_before: dict[str, list[np.ndarray]]
    slices_after: dict[str, list[np.ndarray]]


@dataclass(frozen=True)
class BatchBoutEditItem:
    """Single bout target passed into `apply_batch_bout_edits` or impact evaluation."""

    video: str
    identity: int
    behavior: str
    start_frame: int
    end_frame: int
    current_is_positive: bool = True
    source_is_predicted: bool = False


@dataclass
class BatchEditSnapshot:
    """Atomic multi-bout undo/redo bundle grouping per-bout snapshots across one or more videos."""

    description: str
    snapshots: list[BoutEditSnapshot]
    videos_written: list[str] = field(default_factory=list)


@dataclass
class BoutEditSnapshot:
    """Scoped undo/redo snapshot for a single bout edit (and optional paired bout).

    Restores ONLY `touched_spans` on undo/redo so manual edits made on other frames of the
    same `(video, identity)` track in the main JABS timeline are never clobbered.

    `patch_before` and `patch_after` hold the labels on those spans with who made each one,
    so that undo and redo put back other people's and agents' labels as theirs. The slices
    hold only the values, for verification and the session log.
    """

    description: str
    video: str
    identity: int
    blocks_by_behavior_before: dict[str, list[dict[str, Any]]]
    blocks_by_behavior_after: dict[str, list[dict[str, Any]]]
    touched_spans: list[tuple[int, int]] = field(default_factory=list)
    span_slices_before: dict[str, list[np.ndarray]] = field(default_factory=dict)
    span_slices_after: dict[str, list[np.ndarray]] = field(default_factory=dict)
    paired_bout: BoutRecord | None = None
    patch_before: LabelPatch | None = None
    patch_after: LabelPatch | None = None


@dataclass
class _StagedVideoEdit:
    """One video's batch edits, applied in memory and waiting to be saved.

    Attributes:
        video: Video filename.
        video_labels: Labels with every batch edit for this video already applied.
        pose: Pose used to load and save the labels (may be the lightweight
            annotation pose proxy).
        snapshots: Undo snapshot for each edited bout, in the order applied.
    """

    video: str
    video_labels: VideoLabels
    pose: PoseLike
    snapshots: list[BoutEditSnapshot]


@dataclass(frozen=True)
class _MultiClassBaseline:
    """Multi-class label counts and CV threshold status before an edit.

    Attributes:
        behaviors: The `None` behavior followed by every project behavior.
        strategy: Project CV grouping strategy.
        regex: Project CV grouping regex, if any.
        counts_by_behavior: Label counts for non-excluded videos.
        groups: Number of valid CV groups.
        jabs_met: Whether JABS's minimum labeling threshold is met.
        adr_met: Whether the dual-class CV track minimum is met.
    """

    behaviors: list[str]
    strategy: CrossValidationGroupingStrategy
    regex: str | None
    counts_by_behavior: MultiClassCounts
    groups: int
    jabs_met: bool
    adr_met: bool


@dataclass(frozen=True)
class _BinaryBaseline:
    """Binary per-track label counts and CV threshold status before an edit.

    Attributes:
        strategy: Project CV grouping strategy.
        regex: Project CV grouping regex, if any.
        track_counts: `{(video, identity): (positive_frames, negative_frames)}`.
        groups: Number of valid CV groups.
        jabs_met: Whether JABS's minimum labeling threshold is met.
        adr_met: Whether the dual-class CV track minimum is met.
    """

    strategy: CrossValidationGroupingStrategy
    regex: str | None
    track_counts: dict[tuple[str, int], tuple[int, int]]
    groups: int
    jabs_met: bool
    adr_met: bool


class BaleUndoStack:
    """In-memory undo/redo stack for single and batch label mutations performed inside BALE."""

    def __init__(self, max_depth: int = 100, *, verify_expected_spans: bool = False) -> None:
        self._undo_stack: list[BoutEditSnapshot | BatchEditSnapshot] = []
        self._redo_stack: list[BoutEditSnapshot | BatchEditSnapshot] = []
        self._max_depth = int(max_depth)
        self._verify_expected_spans = bool(verify_expected_spans)

    def push(self, snapshot: BoutEditSnapshot | BatchEditSnapshot) -> None:
        """Record a completed edit and clear the redo stack."""
        self._undo_stack.append(snapshot)
        if len(self._undo_stack) > self._max_depth:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    @property
    def can_undo(self) -> bool:
        """Return True if an edit is available on the undo stack."""
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        """Return True if an undone edit is available on the redo stack."""
        return len(self._redo_stack) > 0

    def _run_stack_transition(
        self,
        source_stack: list[BoutEditSnapshot | BatchEditSnapshot],
        dest_stack: list[BoutEditSnapshot | BatchEditSnapshot],
        *,
        project: Project,
        use_before: bool,
        on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
    ) -> BoutEditSnapshot | BatchEditSnapshot | None:
        """Execute one undo or redo transition, peeking first and splitting partial batches."""
        if not source_stack:
            return None
        snap = source_stack[-1]
        saved_videos: set[str] = set()

        def _track_saved(video_name: str, video_labels: VideoLabels) -> None:
            saved_videos.add(video_name)
            if on_video_labels_saved is not None:
                on_video_labels_saved(video_name, video_labels)

        try:
            _restore_batch_snapshot_state(
                project,
                snap.snapshots if isinstance(snap, BatchEditSnapshot) else [snap],
                use_before=use_before,
                verify_expected=self._verify_expected_spans,
                on_video_labels_saved=_track_saved,
            )
        except Exception:
            if isinstance(snap, BatchEditSnapshot) and saved_videos:
                done_snaps = [s for s in snap.snapshots if s.video in saved_videos]
                pending_snaps = [s for s in snap.snapshots if s.video not in saved_videos]
                if pending_snaps:
                    source_stack[-1] = BatchEditSnapshot(
                        description=snap.description,
                        snapshots=pending_snaps,
                        videos_written=sorted({s.video for s in pending_snaps}),
                    )
                else:
                    source_stack.pop()
                if done_snaps:
                    dest_stack.append(
                        BatchEditSnapshot(
                            description=snap.description,
                            snapshots=done_snaps,
                            videos_written=sorted(saved_videos),
                        )
                    )
            raise

        source_stack.pop()
        dest_stack.append(snap)
        return snap

    def undo(
        self,
        project: Project,
        on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
    ) -> BoutEditSnapshot | BatchEditSnapshot | None:
        """Revert the most recent single or batch edit on its exact touched spans and persist."""
        return self._run_stack_transition(
            self._undo_stack,
            self._redo_stack,
            project=project,
            use_before=True,
            on_video_labels_saved=on_video_labels_saved,
        )

    def redo(
        self,
        project: Project,
        on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
    ) -> BoutEditSnapshot | BatchEditSnapshot | None:
        """Re-apply the most recently undone single or batch edit on its touched spans."""
        return self._run_stack_transition(
            self._redo_stack,
            self._undo_stack,
            project=project,
            use_before=False,
            on_video_labels_saved=on_video_labels_saved,
        )


def _apply_label_array_slice(
    tl: TrackLabels, span_s: int, span_e: int, values: np.ndarray
) -> None:
    """Restore exact per-frame `TrackLabels` values over `[span_s, span_e]` without touching outside frames."""
    tl.clear_labels(span_s, span_e)
    n = len(values)
    if n == 0:
        return
    pos_val = int(TrackLabels.Label.BEHAVIOR.value)
    neg_val = int(TrackLabels.Label.NOT_BEHAVIOR.value)
    i = 0
    while i < n:
        v = int(values[i])
        j = i
        while j + 1 < n and int(values[j + 1]) == v:
            j += 1
        if v == pos_val:
            tl.label_behavior(span_s + i, span_s + j)
        elif v == neg_val:
            tl.label_not_behavior(span_s + i, span_s + j)
        i = j + 1


def _record_session_label_diff(
    project: Project,
    video: str,
    identity: int,
    tracked_behaviors: list[str],
    touched_spans: list[tuple[int, int]],
    span_slices_before: dict[str, list[np.ndarray]],
    span_slices_after: dict[str, list[np.ndarray]],
) -> None:
    """Log contiguous created/deleted label spans to `project.session_tracker`."""
    tracker = getattr(project, "session_tracker", None)
    if tracker is None:
        return
    label_created_fn = getattr(tracker, "label_created", None)
    label_deleted_fn = getattr(tracker, "label_deleted", None)
    if not callable(label_created_fn) or not callable(label_deleted_fn):
        return

    video_path = Path(video)
    ident_int = int(identity)
    none_val = int(TrackLabels.Label.NONE.value)
    pos_val = int(TrackLabels.Label.BEHAVIOR.value)
    neg_val = int(TrackLabels.Label.NOT_BEHAVIOR.value)

    for beh_name in tracked_behaviors:
        before_list = span_slices_before.get(beh_name, [])
        after_list = span_slices_after.get(beh_name, [])
        for (sp_s, _sp_e), before_arr, after_arr in zip(
            touched_spans, before_list, after_list, strict=False
        ):
            n = min(len(before_arr), len(after_arr))
            i = 0
            while i < n:
                b_val = int(before_arr[i])
                a_val = int(after_arr[i])
                if a_val == b_val:
                    i += 1
                    continue
                j = i
                while (
                    j + 1 < n
                    and int(after_arr[j + 1]) == a_val
                    and int(before_arr[j + 1]) != a_val
                ):
                    j += 1
                if a_val == none_val:
                    label_deleted_fn(video_path, ident_int, beh_name, int(sp_s + i), int(sp_s + j))
                elif a_val == pos_val:
                    label_created_fn(
                        video_path, ident_int, beh_name, True, int(sp_s + i), int(sp_s + j)
                    )
                elif a_val == neg_val:
                    label_created_fn(
                        video_path, ident_int, beh_name, False, int(sp_s + i), int(sp_s + j)
                    )
                i = j + 1


def _verify_expected_span_slices(
    video: str,
    identity: int,
    touched_spans: list[tuple[int, int]],
    current_slices: dict[str, list[np.ndarray]],
    expected_slices: dict[str, list[np.ndarray]] | None,
) -> None:
    """Ensure current on-disk label slices still match ``expected_slices`` before undo/redo."""
    if not touched_spans or not expected_slices:
        return
    for beh_name, exp_list in expected_slices.items():
        cur_list = current_slices.get(beh_name, [])
        if len(cur_list) != len(exp_list):
            raise UndoConflictError(
                f"Labels for {video} identity {identity} ({beh_name}) changed in another window."
            )
        for cur_arr, exp_arr in zip(cur_list, exp_list, strict=True):
            if not np.array_equal(cur_arr, exp_arr):
                raise UndoConflictError(
                    f"Labels for {video} identity {identity} ({beh_name}) changed in another window."
                )


def _verify_expected_patch(
    project: Project, document: LabelDocument, video: str, expected: LabelPatch
) -> None:
    """Ensure the labels undo or redo would replace are still those the edit left behind.

    A label someone else has confirmed since counts as a change, and so does one on another
    behavior if the edit could have removed it, as in a multi-class project. Only format 2 files store who made
    each label, so in format 1 only the values are compared.
    """
    current = document.capture(expected.identity, expected.spans, behaviors=expected.scope)
    for behavior in sorted(current.behaviors | expected.behaviors):
        for i in range(len(expected.spans)):
            values, editors = current.state(behavior, i)
            expected_values, expected_editors = expected.state(behavior, i)
            if not np.array_equal(values, expected_values) or (
                project.label_format == 2 and editors != expected_editors
            ):
                raise UndoConflictError(
                    f"Labels for {video} identity {expected.identity} ({behavior}) changed in "
                    "another window."
                )


def _apply_snapshot_on_video_labels(
    project: Project,
    video_labels: VideoLabels,
    video: str,
    identity: int,
    *,
    touched_spans: list[tuple[int, int]],
    span_slices: dict[str, list[np.ndarray]],
    fallback_blocks: dict[str, list[dict[str, Any]]],
    expected_span_slices: dict[str, list[np.ndarray]] | None = None,
    expected_fallback_blocks: dict[str, list[dict[str, Any]]] | None = None,
    patch: LabelPatch | None = None,
    expected_patch: LabelPatch | None = None,
) -> _DeferredSessionDiff:
    """Restore one `(video, identity)` snapshot in memory onto an already-loaded `VideoLabels`.

    With a `patch` the labels get back their original editors. Without one, only their values
    are restored, as labels of the current user.
    """
    ident_str = str(identity)
    use_spans = bool(touched_spans and span_slices)
    eff_beh_names = list(span_slices.keys()) if use_spans else list(fallback_blocks.keys())
    eff_spans = touched_spans if use_spans else [(0, max(0, video_labels.num_frames - 1))]
    current_slices_before: dict[str, list[np.ndarray]] = {
        beh_name: [
            np.asarray(
                video_labels.get_track_labels(ident_str, beh_name).get_labels()[sp_s : sp_e + 1]
            ).copy()
            for sp_s, sp_e in eff_spans
        ]
        for beh_name in eff_beh_names
    }
    if use_spans:
        _verify_expected_span_slices(
            video,
            identity,
            touched_spans,
            current_slices_before,
            expected_span_slices,
        )
    elif expected_fallback_blocks is not None:
        current_blocks = _capture_track_blocks(
            video_labels, ident_str, list(expected_fallback_blocks.keys())
        )
        if current_blocks != expected_fallback_blocks:
            raise UndoConflictError(
                f"Labels for {video} identity {identity} changed in another window."
            )

    if expected_patch is not None:
        _verify_expected_patch(project, video_labels.document, video, expected_patch)

    if patch is not None:
        video_labels.document.restore(patch)
    elif touched_spans and span_slices:
        for beh_name, slices in span_slices.items():
            tl = video_labels.get_track_labels(ident_str, beh_name)
            for (sp_s, sp_e), arr_slice in zip(touched_spans, slices, strict=False):
                _apply_label_array_slice(tl, int(sp_s), int(sp_e), arr_slice)
    else:
        for beh_name, blocks in fallback_blocks.items():
            tl = video_labels.get_track_labels(ident_str, beh_name)
            tl.clear_labels(0, max(0, video_labels.num_frames - 1))
            for b in blocks:
                s = int(b["start"])
                e = int(b["end"])
                if b.get("present", True):
                    tl.label_behavior(s, e)
                else:
                    tl.label_not_behavior(s, e)

    restored_slices_after: dict[str, list[np.ndarray]] = {
        beh_name: [
            np.asarray(
                video_labels.get_track_labels(ident_str, beh_name).get_labels()[sp_s : sp_e + 1]
            ).copy()
            for sp_s, sp_e in eff_spans
        ]
        for beh_name in eff_beh_names
    }
    return _DeferredSessionDiff(
        video=video,
        identity=identity,
        tracked_behaviors=eff_beh_names,
        touched_spans=eff_spans,
        slices_before=current_slices_before,
        slices_after=restored_slices_after,
    )


def _restore_video_snapshots(
    project: Project,
    video_labels: VideoLabels,
    snapshots: Sequence[BoutEditSnapshot],
    *,
    use_before: bool,
    verify_expected: bool,
) -> list[_DeferredSessionDiff]:
    """Undo or redo one video's edits on its loaded labels, without saving them.

    Args:
        project: The project.
        video_labels: The video's labels, which are changed.
        snapshots: The video's edits, in the order they were made.
        use_before: True to undo, False to redo.
        verify_expected: Refuse if the labels are not what the edit left behind.

    Returns:
        What changed, for the session log.

    Raises:
        UndoConflictError: If someone has changed the labels since.
    """
    diffs: list[_DeferredSessionDiff] = []
    for snap in reversed(snapshots) if use_before else snapshots:
        expected_patch = snap.patch_after if use_before else snap.patch_before
        expected_slices: dict[str, list[np.ndarray]] | None = None
        expected_blocks: dict[str, list[dict[str, Any]]] | None = None
        if verify_expected and expected_patch is None:
            cand_slices = snap.span_slices_after if use_before else snap.span_slices_before
            if snap.touched_spans and cand_slices:
                expected_slices = cand_slices
            else:
                expected_blocks = (
                    snap.blocks_by_behavior_after if use_before else snap.blocks_by_behavior_before
                )
        diffs.append(
            _apply_snapshot_on_video_labels(
                project,
                video_labels,
                snap.video,
                snap.identity,
                touched_spans=snap.touched_spans,
                span_slices=snap.span_slices_before if use_before else snap.span_slices_after,
                fallback_blocks=(
                    snap.blocks_by_behavior_before if use_before else snap.blocks_by_behavior_after
                ),
                expected_span_slices=expected_slices,
                expected_fallback_blocks=expected_blocks,
                patch=snap.patch_before if use_before else snap.patch_after,
                expected_patch=expected_patch if verify_expected else None,
            )
        )
    return diffs


def _restore_batch_snapshot_state(
    project: Project,
    snapshots: Sequence[BoutEditSnapshot],
    *,
    use_before: bool,
    verify_expected: bool = False,
    on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
) -> None:
    """Undo or redo edits, writing each video's labels once.

    Every video is checked before any is saved. In a format 2 project each is then undone
    again on the labels as stored at that moment, and refused if someone has changed them:
    merging, as other saves do, would resolve a clash between two people to this session's
    labels, which an undo must never do.

    Raises:
        UndoConflictError: If someone has changed the labels since the edit.
        LabelStoreBusy: If another program is saving a video's labels.
    """
    vm = project.video_manager
    by_video: dict[str, list[BoutEditSnapshot]] = {}
    for snap in snapshots:
        by_video.setdefault(snap.video, []).append(snap)

    staged: list[tuple[str, VideoLabels, PoseLike, list[_DeferredSessionDiff]]] = []
    for video, vid_snaps in by_video.items():
        pose = load_annotation_pose_proxy(project, video)
        video_labels = vm.load_video_labels(video, pose)
        if video_labels is None:
            video_labels = VideoLabels(video, pose.num_frames, editor=project.editor)
        diffs = _restore_video_snapshots(
            project,
            video_labels,
            vid_snaps,
            use_before=use_before,
            verify_expected=verify_expected,
        )
        staged.append((video, video_labels, pose, diffs))

    for video, video_labels, pose, diffs in staged:
        if project.label_format == 2:
            loaded_pose_hash = video_labels.document.pose

            def restore(
                document: LabelDocument,
                video: str = video,
                pose: PoseLike = pose,
                loaded_pose_hash: str | None = loaded_pose_hash,
            ) -> tuple[VideoLabels, list[_DeferredSessionDiff]]:
                """Undo or redo the video's edits on its labels as stored now."""
                if document.pose != loaded_pose_hash:
                    raise UndoConflictError(f"Labels for {video} were moved to another pose file.")
                labels = VideoLabels.from_document(document, pose, editor=project.editor)
                return labels, _restore_video_snapshots(
                    project,
                    labels,
                    by_video[video],
                    use_before=use_before,
                    verify_expected=verify_expected,
                )

            video_labels, diffs = project.edit_label_document(
                video, restore, num_frames=pose.num_frames, busy_timeout=0
            )
        else:
            project.save_annotations(video_labels, pose)
        for diff in diffs:
            _record_session_label_diff(
                project,
                diff.video,
                diff.identity,
                diff.tracked_behaviors,
                diff.touched_spans,
                diff.slices_before,
                diff.slices_after,
            )
        if on_video_labels_saved is not None:
            on_video_labels_saved(video, video_labels)


def _project_cv_grouping(
    project: Project,
) -> tuple[CrossValidationGroupingStrategy, str | None]:
    """Return `(cv_grouping_strategy, cv_grouping_regex)` from `project.settings_manager`."""
    sm = getattr(project, "settings_manager", None)
    raw_strategy = getattr(sm, "cv_grouping_strategy", DEFAULT_CV_GROUPING_STRATEGY)
    if isinstance(raw_strategy, CrossValidationGroupingStrategy):
        strategy = raw_strategy
    elif isinstance(raw_strategy, str):
        try:
            strategy = CrossValidationGroupingStrategy(raw_strategy)
        except ValueError:
            strategy = DEFAULT_CV_GROUPING_STRATEGY
    else:
        strategy = DEFAULT_CV_GROUPING_STRATEGY
    raw_regex = getattr(sm, "cv_grouping_regex", None)
    regex = raw_regex if isinstance(raw_regex, str) else None
    return strategy, regex


def _track_counts_to_jabs_counts(
    track_counts: dict[tuple[str, int], tuple[int, int]],
) -> dict[str, dict[int, dict[str, tuple[int, int]]]]:
    """Adapt BALE's `(video, identity) -> (pos_f, neg_f)` dict to `Classifier`'s count shape."""
    all_counts: dict[str, dict[int, dict[str, tuple[int, int]]]] = {}
    for (video, ident), (pos_f, neg_f) in track_counts.items():
        all_counts.setdefault(video, {})[int(ident)] = {
            "fragmented_frame_counts": (int(pos_f), int(neg_f)),
        }
    return all_counts


def summarize_cv_track_counts(
    track_counts: dict[tuple[str, int], tuple[int, int]],
    *,
    cv_grouping_strategy: CrossValidationGroupingStrategy = DEFAULT_CV_GROUPING_STRATEGY,
    cv_grouping_regex: str | None = None,
    min_groups: int = 1,
) -> tuple[int, bool, bool]:
    """Compute `(dual_groups, jabs_threshold_met, dual_class_cv_met)` matching JABS's CV rule."""
    all_counts = _track_counts_to_jabs_counts(track_counts)
    dual_groups = Classifier.count_label_threshold(
        all_counts,
        cv_grouping_strategy=cv_grouping_strategy,
        cv_grouping_regex=cv_grouping_regex,
    )
    jabs_met = Classifier.label_threshold_met(
        all_counts,
        min_groups=min_groups,
        cv_grouping_strategy=cv_grouping_strategy,
        cv_grouping_regex=cv_grouping_regex,
    )
    dual_class_cv_met = dual_groups >= MIN_DUAL_CLASS_CV_TRACKS
    return dual_groups, jabs_met, dual_class_cv_met


def collect_multiclass_counts_by_behavior(
    project: Project,
) -> dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]]:
    """Collect `{behavior: {video: {identity: counts}}}` across all non-excluded videos once."""
    sm = project.settings_manager
    all_behaviors = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)]
    return {
        b: {
            v: {
                int(ident): dict(cdict)
                for ident, cdict in id_map.items()
                if isinstance(cdict, dict)
            }
            for v, id_map in project.counts(b, project.training_label_filter).items()
            if not sm.is_video_excluded(v) and isinstance(id_map, dict)
        }
        for b in all_behaviors
    }


def refresh_multiclass_video_counts(
    project: Project,
    counts_by_behavior: dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]],
    touched_videos: set[str] | list[str],
) -> bool:
    """Reload per-behavior fragmented label counts for ONLY `touched_videos`."""
    sm = project.settings_manager
    load_counts_fn = getattr(project, "load_counts", None)
    if not callable(load_counts_fn):
        return False

    all_behaviors = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)]
    updated_any = False
    for vid in touched_videos:
        if sm.is_video_excluded(vid):
            for b in all_behaviors:
                counts_by_behavior.setdefault(b, {}).pop(vid, None)
            updated_any = True
            continue
        for b in all_behaviors:
            beh_map = counts_by_behavior.setdefault(b, {})
            try:
                vid_counts = load_counts_fn(vid, b, project.training_label_filter)
            except Exception:
                logger.warning(
                    "Failed to reload multi-class counts for video=%s behavior=%s",
                    vid,
                    b,
                    exc_info=True,
                )
                return False
            if not isinstance(vid_counts, dict):
                return False
            updated_any = True
            cleaned = {
                int(ident): dict(cdict)
                for ident, cdict in vid_counts.items()
                if isinstance(cdict, dict)
            }
            if cleaned:
                beh_map[vid] = cleaned
            else:
                beh_map.pop(vid, None)
    return updated_any


def summarize_multiclass_counts_by_behavior(
    project: Project,
    behavior: str,
    counts_by_behavior: dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]],
) -> tuple[int, bool, bool, dict[tuple[str, int], tuple[int, int]]]:
    """Summarize cached multi-class per-behavior counts in memory with zero disk I/O."""
    sm = project.settings_manager
    strategy, regex = _project_cv_grouping(project)
    all_behaviors = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)]
    filtered_counts = {
        b: {
            v: id_map
            for v, id_map in counts_by_behavior.get(b, {}).items()
            if not sm.is_video_excluded(v)
        }
        for b in all_behaviors
    }

    track_counts: dict[tuple[str, int], tuple[int, int]] = {}
    for video in project.video_manager.videos:
        if sm.is_video_excluded(video):
            continue
        identities: set[int] = set()
        for b in all_behaviors:
            identities.update(filtered_counts[b].get(video, {}).keys())
        for ident in sorted(identities):
            pos_f = (
                filtered_counts.get(behavior, {})
                .get(video, {})
                .get(ident, {})
                .get("fragmented_frame_counts", (0, 0))[0]
            )
            other_f = sum(
                filtered_counts[b]
                .get(video, {})
                .get(ident, {})
                .get("fragmented_frame_counts", (0, 0))[0]
                for b in all_behaviors
                if b != behavior
            )
            if pos_f > 0 or other_f > 0:
                track_counts[(video, int(ident))] = (int(pos_f), int(other_f))

    dual_groups = MultiClassClassifier.count_label_threshold(
        counts_by_behavior=filtered_counts,
        behavior_names=all_behaviors,
        cv_grouping_strategy=strategy,
        cv_grouping_regex=regex,
    )
    jabs_met = MultiClassClassifier.label_threshold_met(
        counts_by_behavior=filtered_counts,
        behavior_names=all_behaviors,
        min_groups=1,
        cv_grouping_strategy=strategy,
        cv_grouping_regex=regex,
    )
    dual_class_cv_met = dual_groups >= MIN_DUAL_CLASS_CV_TRACKS
    return dual_groups, jabs_met, dual_class_cv_met, track_counts


def count_dual_class_cv_groups(
    project: Project,
    behavior: str,
    *,
    precomputed_mc_counts_by_behavior: (
        dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]] | None
    ) = None,
) -> tuple[int, bool, bool, dict[tuple[str, int], tuple[int, int]]]:
    """Count CV groups for `behavior` using JABS's own `count_label_threshold` / `label_threshold_met`."""
    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
    strategy, regex = _project_cv_grouping(project)
    track_counts: dict[tuple[str, int], tuple[int, int]] = {}

    if not is_multiclass:
        raw_counts = project.counts(behavior, project.training_label_filter)
        for video, id_map in raw_counts.items():
            if sm.is_video_excluded(video):
                continue
            for ident, cdict in id_map.items():
                pos_f, neg_f = cdict.get("fragmented_frame_counts", (0, 0))
                if pos_f > 0 or neg_f > 0:
                    track_counts[(video, int(ident))] = (int(pos_f), int(neg_f))
        dual_groups, jabs_met, dual_class_cv_met = summarize_cv_track_counts(
            track_counts,
            cv_grouping_strategy=strategy,
            cv_grouping_regex=regex,
        )
        return dual_groups, jabs_met, dual_class_cv_met, track_counts

    mc_counts = (
        precomputed_mc_counts_by_behavior
        if precomputed_mc_counts_by_behavior is not None
        else collect_multiclass_counts_by_behavior(project)
    )
    return summarize_multiclass_counts_by_behavior(project, behavior, mc_counts)


def _get_window_size(project: Project, behavior: str | None) -> int:
    """Resolve classifier window size for binary or multi-class projects."""
    beh_cfg = resolve_behavior_settings(project, behavior)
    raw_ws = beh_cfg.get("window_size")
    if isinstance(raw_ws, int | float) and not isinstance(raw_ws, bool) and int(raw_ws) > 0:
        return int(raw_ws)
    sm = getattr(project, "settings_manager", None)
    ps = getattr(sm, "project_settings", None) if sm is not None else None
    defaults = ps.get("defaults") if isinstance(ps, dict) else getattr(sm, "defaults", None)
    if isinstance(defaults, dict):
        raw_def = defaults.get("window_size")
        if isinstance(raw_def, int | float) and not isinstance(raw_def, bool) and int(raw_def) > 0:
            return int(raw_def)
    return int(DEFAULT_WINDOW_SIZE)


def find_dual_class_pairing_candidate(
    project: Project,
    video: str,
    identity: int,
    behavior: str,
    needed_positive: bool,
    exclude_span: tuple[int, int] | None = None,
    min_duration: int = Classifier.LABEL_THRESHOLD,
    max_duration: int = 60,
) -> BoutRecord | None:
    """Find a high-confidence opposite-class span on the same `(video, identity)` track."""
    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
    window_size = _get_window_size(project, behavior)
    min_gap = window_size + 5

    pred_file = project.project_paths.prediction_dir / f"{strip_known_video_suffix(video)}.h5"
    if not pred_file.exists():
        return None

    pm = project.prediction_manager
    probs: np.ndarray | None = None
    invalid_pred_mask: np.ndarray | None = None
    try:
        if is_multiclass:
            _, mc_probs, _, class_names = pm.load_multiclass_predictions(video)
            if class_names and behavior in class_names:
                c_idx = class_names.index(behavior)
                arr = mc_probs.get(identity)
                if arr is None:
                    arr = mc_probs.get(str(identity))  # type: ignore[arg-type]
                if arr is not None and arr.ndim == 2 and c_idx < arr.shape[1]:
                    probs = np.asarray(arr[:, c_idx], dtype=np.float32)
        else:
            bin_preds, bin_probs, _ = pm.load_predictions(video, behavior)
            arr = bin_probs.get(identity)
            if arr is None:
                arr = bin_probs.get(str(identity))  # type: ignore[arg-type]
            pred_raw = bin_preds.get(identity) if isinstance(bin_preds, dict) else None
            if pred_raw is None and isinstance(bin_preds, dict):
                pred_raw = bin_preds.get(str(identity))  # type: ignore[arg-type]
            if arr is not None:
                raw_p = np.asarray(arr, dtype=np.float32)
                if pred_raw is not None:
                    pred_arr = np.asarray(pred_raw)
                    if pred_arr.shape == raw_p.shape:
                        invalid_pred_mask = pred_arr == TrackLabels.Label.NONE.value
                        neg_conf_mask = (pred_arr == TrackLabels.Label.NOT_BEHAVIOR.value) & (
                            raw_p >= 0.5
                        )
                        probs = np.where(neg_conf_mask, 1.0 - raw_p, raw_p).astype(np.float32)
                    else:
                        probs = raw_p
                else:
                    probs = raw_p
    except Exception:
        logger.warning(
            "Failed to load predictions while searching dual-class pairing candidate for video=%s id=%s behavior=%s",
            video,
            identity,
            behavior,
            exc_info=True,
        )
        return None

    if probs is None or len(probs) == 0:
        return None

    num_frames = len(probs)
    forbidden = np.zeros(num_frames, dtype=bool)
    if invalid_pred_mask is not None and len(invalid_pred_mask) == num_frames:
        forbidden |= invalid_pred_mask
    if exclude_span is not None:
        s0 = max(0, int(exclude_span[0]) - min_gap)
        e0 = min(num_frames, int(exclude_span[1]) + min_gap + 1)
        forbidden[s0:e0] = True

    pose = load_annotation_pose_proxy(project, video)
    video_labels = project.video_manager.load_video_labels(video, pose)
    if video_labels is not None:
        for _, tl in video_labels.iter_behavior_labels(str(identity)):
            arr = tl.get_labels()
            labeled_idx = np.flatnonzero(arr != TrackLabels.Label.NONE)
            if len(labeled_idx) > 0:
                for b in tl.get_blocks():
                    s0 = max(0, int(b["start"]) - min_gap)
                    e0 = min(num_frames, int(b["end"]) + min_gap + 1)
                    forbidden[s0:e0] = True

    cand_mask = ((probs >= 0.80) if needed_positive else (probs <= 0.20)) & (~forbidden)

    best_rec: BoutRecord | None = None
    best_conf = -1.0

    for s, e in contiguous_true_runs(cand_mask):
        dur = e - s + 1
        if dur < min_duration:
            continue
        if dur > max_duration:
            mid = (s + e) // 2
            s = max(s, mid - max_duration // 2)
            e = min(e, s + max_duration - 1)
            dur = e - s + 1
        mean_p = float(np.mean(probs[s : e + 1]))
        conf = mean_p if needed_positive else (1.0 - mean_p)
        if conf > best_conf:
            best_conf = conf
            class_name = (
                (behavior if needed_positive else MULTICLASS_NONE_BEHAVIOR)
                if is_multiclass
                else (behavior if needed_positive else f"Not-{behavior}")
            )
            best_rec = BoutRecord(
                bout_id=-1,
                source="predicted",
                video=video,
                identity=int(identity),
                behavior=behavior if not is_multiclass else class_name,
                class_name=class_name,
                is_positive=bool(needed_positive),
                start_frame=int(s),
                end_frame=int(e),
                duration_frames=int(dur),
                valid_pose_fraction=1.0,
                mean_pred_prob=mean_p,
                postproc_fragility=0.0,
            )

    return best_rec


def simulate_track_count_delta(
    pos_before: int,
    neg_before: int,
    *,
    action: EditAction,
    start_frame: int,
    end_frame: int,
    current_is_positive: bool = True,
    target_is_positive: bool | None = None,
    trim_bounds: tuple[int, int] | None = None,
    source_is_predicted: bool = False,
) -> tuple[int, int]:
    """Compute `(pos_after, neg_after)` for a single `(video, identity)` edit."""
    dur = max(0, int(end_frame) - int(start_frame) + 1)
    pos_after, neg_after = pos_before, neg_before
    if action == "delete":
        if current_is_positive:
            pos_after = max(0, pos_before - dur)
        else:
            neg_after = max(0, neg_before - dur)
    elif action == "flip":
        eff_new_pos = (
            (not current_is_positive) if target_is_positive is None else bool(target_is_positive)
        )
        if eff_new_pos != current_is_positive:
            if current_is_positive:
                pos_after = max(0, pos_before - dur)
                neg_after = neg_before + dur
            else:
                neg_after = max(0, neg_before - dur)
                pos_after = pos_before + dur
    elif action == "trim" and trim_bounds is not None:
        new_dur = max(0, int(trim_bounds[1]) - int(trim_bounds[0]) + 1)
        delta = max(0, dur - new_dur)
        if current_is_positive:
            pos_after = max(0, pos_before - delta)
        else:
            neg_after = max(0, neg_before - delta)
    elif action == "split":
        gap_frames = min(3, max(0, dur - 2))
        if source_is_predicted:
            to_pos = True if target_is_positive is None else bool(target_is_positive)
            kept = max(0, dur - gap_frames)
            if to_pos:
                pos_after = pos_before + kept
            else:
                neg_after = neg_before + kept
        else:
            if current_is_positive:
                pos_after = max(0, pos_before - gap_frames)
            else:
                neg_after = max(0, neg_before - gap_frames)
    elif action == "promote_prediction":
        to_pos = bool(target_is_positive) if target_is_positive is not None else True
        if to_pos:
            pos_after = pos_before + dur
        else:
            neg_after = neg_before + dur
    return pos_after, neg_after


def _mc_baseline(
    project: Project,
    precomputed_mc_counts_by_behavior: MultiClassCounts | None,
) -> _MultiClassBaseline:
    """Collect normalized baseline multi-class counts and CV threshold metrics."""
    sm = project.settings_manager
    strategy, regex = _project_cv_grouping(project)
    all_behaviors = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)]
    counts_by_behavior = (
        {
            b: {
                v: id_map
                for v, id_map in precomputed_mc_counts_by_behavior.get(b, {}).items()
                if not sm.is_video_excluded(v)
            }
            for b in all_behaviors
        }
        if precomputed_mc_counts_by_behavior is not None
        else collect_multiclass_counts_by_behavior(project)
    )
    groups, jabs_met, adr_met = _summarize_mc_counts(
        counts_by_behavior, all_behaviors, strategy, regex
    )
    return _MultiClassBaseline(
        behaviors=all_behaviors,
        strategy=strategy,
        regex=regex,
        counts_by_behavior=counts_by_behavior,
        groups=groups,
        jabs_met=jabs_met,
        adr_met=adr_met,
    )


def _summarize_mc_counts(
    counts_by_behavior: dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]],
    all_behaviors: list[str],
    strategy: CrossValidationGroupingStrategy,
    regex: str | None,
) -> tuple[int, bool, bool]:
    """Compute `(groups, jabs_met, adr_met)` for a multi-class count table."""
    groups = MultiClassClassifier.count_label_threshold(
        counts_by_behavior=counts_by_behavior,
        behavior_names=all_behaviors,
        cv_grouping_strategy=strategy,
        cv_grouping_regex=regex,
    )
    jabs_met = MultiClassClassifier.label_threshold_met(
        counts_by_behavior=counts_by_behavior,
        behavior_names=all_behaviors,
        min_groups=1,
        cv_grouping_strategy=strategy,
        cv_grouping_regex=regex,
    )
    return groups, jabs_met, groups >= MIN_DUAL_CLASS_CV_TRACKS


def _apply_mc_count_delta(
    sim_counts_by_beh: MultiClassCounts,
    sm: SettingsManager,
    video: str,
    ident_int: int,
    beh_name: str,
    delta: int,
) -> None:
    """Apply a signed frame delta to one `(behavior, video, identity)` count bucket."""
    if beh_name not in sim_counts_by_beh or sm.is_video_excluded(video) or delta == 0:
        return
    v_map = dict(sim_counts_by_beh[beh_name].get(video, {}))
    sim_counts_by_beh[beh_name][video] = v_map
    entry = dict(v_map.get(ident_int, {"fragmented_frame_counts": (0, 0)}))
    old_p, old_n = entry.get("fragmented_frame_counts", (0, 0))
    entry["fragmented_frame_counts"] = (max(0, int(old_p) + delta), int(old_n))
    v_map[ident_int] = entry


def _binary_baseline(
    project: Project,
    behavior: str,
    precomputed_track_counts: dict[tuple[str, int], tuple[int, int]] | None,
) -> _BinaryBaseline:
    """Return baseline binary CV counts and summary flags for a single/batch edit check."""
    strategy, regex = _project_cv_grouping(project)
    if precomputed_track_counts is not None:
        sm = project.settings_manager
        track_counts = {
            k: v for k, v in precomputed_track_counts.items() if not sm.is_video_excluded(k[0])
        }
        groups, jabs_met, adr_met = summarize_cv_track_counts(
            track_counts,
            cv_grouping_strategy=strategy,
            cv_grouping_regex=regex,
        )
    else:
        groups, jabs_met, adr_met, track_counts = count_dual_class_cv_groups(project, behavior)
    return _BinaryBaseline(
        strategy=strategy,
        regex=regex,
        track_counts=track_counts,
        groups=groups,
        jabs_met=jabs_met,
        adr_met=adr_met,
    )


def _build_cv_group_impact(
    *,
    scope_label: str,
    before_groups: int,
    after_groups: int,
    jabs_before: bool,
    jabs_after: bool,
    adr_before: bool,
    adr_after: bool,
    extra_warning: str | None = None,
    suggested_pair: BoutRecord | None = None,
) -> CVGroupImpact:
    """Assemble standardized `CVGroupImpact` threshold warnings and return payload."""
    warning_msg: str | None = None
    safe = True
    if jabs_before and not jabs_after:
        safe = False
        warning_msg = (
            f"{scope_label} drops valid CV groups ({before_groups} -> {after_groups}) or class "
            f"frames below JABS minimum ({Classifier.LABEL_THRESHOLD})."
        )
    elif adr_before and not adr_after:
        safe = False
        warning_msg = (
            f"{scope_label} reduces dual-class animal tracks from {before_groups} to "
            f"{after_groups} (below Dual-Class CV rule minimum of {MIN_DUAL_CLASS_CV_TRACKS})."
        )
    elif extra_warning is not None:
        warning_msg = extra_warning
    return CVGroupImpact(
        before_groups=before_groups,
        after_groups=after_groups,
        jabs_threshold_met_before=jabs_before,
        jabs_threshold_met_after=jabs_after,
        dual_class_cv_met_before=adr_before,
        dual_class_cv_met_after=adr_after,
        safe_to_apply=safe,
        warning_message=warning_msg,
        suggested_pairing_bout=suggested_pair,
    )


def evaluate_cv_group_impact(
    project: Project,
    behavior: str,
    *,
    video: str,
    identity: int,
    action: EditAction,
    start_frame: int,
    end_frame: int,
    current_is_positive: bool = True,
    target_is_positive: bool | None = None,
    target_behavior: str | None = None,
    trim_bounds: tuple[int, int] | None = None,
    source_is_predicted: bool = False,
    precomputed_track_counts: dict[tuple[str, int], tuple[int, int]] | None = None,
    precomputed_mc_counts_by_behavior: (
        dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]] | None
    ) = None,
    find_pairing_candidate: bool = True,
) -> CVGroupImpact:
    """Evaluate how a proposed bout edit affects JABS CV group invariants (`Dual-Class CV rule`)."""
    sm = project.settings_manager
    if sm.classifier_mode == ClassifierMode.MULTICLASS:
        mc_base = _mc_baseline(project, precomputed_mc_counts_by_behavior)
        before_groups, jabs_before, adr_before = (
            mc_base.groups,
            mc_base.jabs_met,
            mc_base.adr_met,
        )
        sim_counts_by_beh: MultiClassCounts = {
            b: dict(mc_base.counts_by_behavior.get(b, {})) for b in mc_base.behaviors
        }
        ident_int = int(identity)
        dur = max(0, int(end_frame) - int(start_frame) + 1)
        src_beh = behavior if current_is_positive else MULTICLASS_NONE_BEHAVIOR

        if action == "delete":
            _apply_mc_count_delta(sim_counts_by_beh, sm, video, ident_int, src_beh, -dur)
        elif action == "flip":
            eff_new_pos = (
                (not current_is_positive)
                if target_is_positive is None
                else bool(target_is_positive)
            )
            dest_beh = (target_behavior or behavior) if eff_new_pos else MULTICLASS_NONE_BEHAVIOR
            if dest_beh != src_beh:
                _apply_mc_count_delta(sim_counts_by_beh, sm, video, ident_int, src_beh, -dur)
                _apply_mc_count_delta(sim_counts_by_beh, sm, video, ident_int, dest_beh, dur)
        elif action == "trim" and trim_bounds is not None:
            new_dur = max(0, int(trim_bounds[1]) - int(trim_bounds[0]) + 1)
            _apply_mc_count_delta(
                sim_counts_by_beh, sm, video, ident_int, src_beh, -max(0, dur - new_dur)
            )
        elif action == "split":
            gap_frames = min(3, max(0, dur - 2))
            if source_is_predicted:
                eff_new_pos = True if target_is_positive is None else bool(target_is_positive)
                dest_beh = (
                    (target_behavior or behavior) if eff_new_pos else MULTICLASS_NONE_BEHAVIOR
                )
                _apply_mc_count_delta(
                    sim_counts_by_beh, sm, video, ident_int, dest_beh, max(0, dur - gap_frames)
                )
            else:
                _apply_mc_count_delta(
                    sim_counts_by_beh, sm, video, ident_int, src_beh, -gap_frames
                )
        elif action == "promote_prediction":
            eff_new_pos = bool(target_is_positive) if target_is_positive is not None else True
            dest_beh = (target_behavior or behavior) if eff_new_pos else MULTICLASS_NONE_BEHAVIOR
            _apply_mc_count_delta(sim_counts_by_beh, sm, video, ident_int, dest_beh, dur)

        after_groups, jabs_after, adr_after = _summarize_mc_counts(
            sim_counts_by_beh, mc_base.behaviors, mc_base.strategy, mc_base.regex
        )
        pos_after = (
            sim_counts_by_beh.get(behavior, {})
            .get(video, {})
            .get(ident_int, {})
            .get("fragmented_frame_counts", (0, 0))[0]
        )
        neg_after = sum(
            sim_counts_by_beh[b]
            .get(video, {})
            .get(ident_int, {})
            .get("fragmented_frame_counts", (0, 0))[0]
            for b in mc_base.behaviors
            if b != behavior
        )
    else:
        bin_base = _binary_baseline(project, behavior, precomputed_track_counts)
        before_groups, jabs_before, adr_before = (
            bin_base.groups,
            bin_base.jabs_met,
            bin_base.adr_met,
        )
        key = (video, int(identity))
        pos_before, neg_before = bin_base.track_counts.get(key, (0, 0))
        pos_after, neg_after = simulate_track_count_delta(
            pos_before,
            neg_before,
            action=action,
            start_frame=start_frame,
            end_frame=end_frame,
            current_is_positive=current_is_positive,
            target_is_positive=target_is_positive,
            trim_bounds=trim_bounds,
            source_is_predicted=source_is_predicted,
        )
        sim_counts = dict(bin_base.track_counts)
        sim_counts[key] = (pos_after, neg_after)
        after_groups, jabs_after, adr_after = summarize_cv_track_counts(
            sim_counts,
            cv_grouping_strategy=bin_base.strategy,
            cv_grouping_regex=bin_base.regex,
        )

    extra_warning: str | None = None
    suggested_pair: BoutRecord | None = None
    if action == "promote_prediction":
        if (
            pos_after >= MIN_DUAL_CLASS_FRAMES_PER_TRACK
            and neg_after < MIN_DUAL_CLASS_FRAMES_PER_TRACK
        ):
            if find_pairing_candidate:
                suggested_pair = find_dual_class_pairing_candidate(
                    project,
                    video,
                    identity,
                    behavior,
                    needed_positive=False,
                    exclude_span=(start_frame, end_frame),
                )
            extra_warning = (
                f"Track ({video}, id={identity}) has 0 Not-{behavior} frames; "
                "pair with a negative bout on this track so it forms a valid CV group "
                "(Dual-Class CV)."
            )
        elif (
            neg_after >= MIN_DUAL_CLASS_FRAMES_PER_TRACK
            and pos_after < MIN_DUAL_CLASS_FRAMES_PER_TRACK
        ):
            if find_pairing_candidate:
                suggested_pair = find_dual_class_pairing_candidate(
                    project,
                    video,
                    identity,
                    behavior,
                    needed_positive=True,
                    exclude_span=(start_frame, end_frame),
                )
            extra_warning = (
                f"Track ({video}, id={identity}) has 0 {behavior} frames; "
                "pair with a positive bout on this track so it forms a valid CV group "
                "(Dual-Class CV)."
            )

    return _build_cv_group_impact(
        scope_label="Edit",
        before_groups=before_groups,
        after_groups=after_groups,
        jabs_before=jabs_before,
        jabs_after=jabs_after,
        adr_before=adr_before,
        adr_after=adr_after,
        extra_warning=extra_warning,
        suggested_pair=suggested_pair,
    )


def _map_batch_item_to_edit_action(
    item: BatchBoutEditItem,
    batch_action: BatchEditAction,
    target_behavior: str | None,
    default_behavior: str,
) -> tuple[EditAction | None, bool | None, str]:
    """Map one `BatchBoutEditItem` and `BatchEditAction` to single-edit simulation arguments."""
    eff_target_beh = target_behavior or (
        item.behavior
        if item.behavior and item.behavior != MULTICLASS_NONE_BEHAVIOR
        else default_behavior
    )
    if batch_action == "clear_label":
        if item.source_is_predicted:
            return None, None, eff_target_beh
        return "delete", None, eff_target_beh
    edit_action: EditAction = "promote_prediction" if item.source_is_predicted else "flip"
    target_pos = batch_action == "set_behavior"
    return edit_action, target_pos, eff_target_beh


def evaluate_batch_cv_group_impact(
    project: Project,
    default_behavior: str,
    items: Sequence[BatchBoutEditItem],
    *,
    batch_action: BatchEditAction,
    target_behavior: str | None = None,
    precomputed_track_counts: dict[tuple[str, int], tuple[int, int]] | None = None,
    precomputed_mc_counts_by_behavior: (
        dict[str, dict[str, dict[int, dict[str, tuple[int, int]]]]] | None
    ) = None,
) -> CVGroupImpact:
    """Cumulatively simulate how a batch edit affects JABS CV group invariants.

    Args:
        project: Active JABS project instance providing settings and label counts.
        default_behavior: Active fallback behavior when an item has ``None`` or empty
            ``behavior``.
        items: Candidate batch bout items included in the edit.
        batch_action: Batch operation kind (``"set_behavior"``, ``"set_not_behavior"``,
            or ``"clear_label"``).
        target_behavior: Destination behavior name for multi-class labeling operations.
        precomputed_track_counts: Optional cached binary ``{(video, identity): (pos, neg)}``
            counts to avoid extra disk scans.
        precomputed_mc_counts_by_behavior: Optional cached multi-class count table to avoid
            re-reading annotations.

    Returns:
        :class:`CVGroupImpact` with before/after CV group counts and safety warning details.
    """
    sm = project.settings_manager
    if sm.classifier_mode == ClassifierMode.MULTICLASS:
        mc_base = _mc_baseline(project, precomputed_mc_counts_by_behavior)
        before_groups, jabs_before, adr_before = (
            mc_base.groups,
            mc_base.jabs_met,
            mc_base.adr_met,
        )
        sim_counts_by_beh: MultiClassCounts = {
            b: dict(mc_base.counts_by_behavior.get(b, {})) for b in mc_base.behaviors
        }

        grouped_mc: dict[tuple[str, int, EditAction, str, str], list[tuple[int, int]]] = {}
        for item in items:
            edit_act, target_pos, eff_target_beh = _map_batch_item_to_edit_action(
                item, batch_action, target_behavior, default_behavior
            )
            if edit_act is None:
                continue
            src_beh = item.behavior if item.current_is_positive else MULTICLASS_NONE_BEHAVIOR
            dest_beh = (
                ""
                if edit_act == "delete"
                else (eff_target_beh if bool(target_pos) else MULTICLASS_NONE_BEHAVIOR)
            )
            g_key = (item.video, int(item.identity), edit_act, src_beh, dest_beh)
            grouped_mc.setdefault(g_key, []).append((int(item.start_frame), int(item.end_frame)))

        for (vid, ident_int, edit_act, src_beh, dest_beh), spans in grouped_mc.items():
            for sp_s, sp_e in merge_runs(spans):
                dur = max(0, sp_e - sp_s + 1)
                if edit_act == "delete":
                    _apply_mc_count_delta(sim_counts_by_beh, sm, vid, ident_int, src_beh, -dur)
                elif edit_act == "flip":
                    if dest_beh != src_beh:
                        _apply_mc_count_delta(sim_counts_by_beh, sm, vid, ident_int, src_beh, -dur)
                        _apply_mc_count_delta(sim_counts_by_beh, sm, vid, ident_int, dest_beh, dur)
                elif edit_act == "promote_prediction":
                    _apply_mc_count_delta(sim_counts_by_beh, sm, vid, ident_int, dest_beh, dur)

        after_groups, jabs_after, adr_after = _summarize_mc_counts(
            sim_counts_by_beh, mc_base.behaviors, mc_base.strategy, mc_base.regex
        )
    else:
        bin_base = _binary_baseline(project, default_behavior, precomputed_track_counts)
        before_groups, jabs_before, adr_before = (
            bin_base.groups,
            bin_base.jabs_met,
            bin_base.adr_met,
        )
        sim_counts = dict(bin_base.track_counts)
        grouped_bin: dict[
            tuple[str, int, EditAction, bool, bool, bool | None], list[tuple[int, int]]
        ] = {}
        for item in items:
            edit_act, target_pos, _eff_beh = _map_batch_item_to_edit_action(
                item, batch_action, target_behavior, default_behavior
            )
            if edit_act is None:
                continue
            g_key = (
                item.video,
                int(item.identity),
                edit_act,
                bool(item.source_is_predicted),
                bool(item.current_is_positive),
                target_pos,
            )
            grouped_bin.setdefault(g_key, []).append((int(item.start_frame), int(item.end_frame)))

        for (
            vid,
            ident_int,
            edit_act,
            src_pred,
            cur_pos,
            target_pos,
        ), spans in grouped_bin.items():
            key = (vid, ident_int)
            for sp_s, sp_e in merge_runs(spans):
                pos_before, neg_before = sim_counts.get(key, (0, 0))
                sim_counts[key] = simulate_track_count_delta(
                    pos_before,
                    neg_before,
                    action=edit_act,
                    start_frame=sp_s,
                    end_frame=sp_e,
                    current_is_positive=cur_pos,
                    target_is_positive=target_pos,
                    source_is_predicted=src_pred,
                )
        after_groups, jabs_after, adr_after = summarize_cv_track_counts(
            sim_counts,
            cv_grouping_strategy=bin_base.strategy,
            cv_grouping_regex=bin_base.regex,
        )

    return _build_cv_group_impact(
        scope_label="Batch",
        before_groups=before_groups,
        after_groups=after_groups,
        jabs_before=jabs_before,
        jabs_after=jabs_after,
        adr_before=adr_before,
        adr_after=adr_after,
    )


def _tracked_behaviors_for_edit(
    sm: SettingsManager,
    is_multiclass: bool,
    *behaviors: str | None,
) -> list[str]:
    """Build ordered behavior track list touched by a single or batch edit.

    A multi-class edit can remove any other behavior's label. A binary one changes only the
    behaviors it names, so labels on others neither block its undo nor are changed by it.
    """
    tracked = [MULTICLASS_NONE_BEHAVIOR, *list(sm.behavior_names)] if is_multiclass else []
    for beh in behaviors:
        if beh and beh not in tracked:
            tracked.append(beh)
    return tracked


def split_gap_frames(start_frame: int, end_frame: int, split_frame: int) -> tuple[int, int]:
    """Return the frames a split clears between a bout's two parts.

    The gap is the split frame and one frame either side, but never the bout's first
    or last frame, so each part keeps at least one frame. The first part is
    ``start_frame`` to ``gap_start - 1`` and the second is ``gap_end + 1`` to
    ``end_frame``; when ``gap_start > gap_end`` nothing is cleared.

    Args:
        start_frame: The bout's first frame.
        end_frame: The bout's last frame.
        split_frame: The frame to split at.

    Returns:
        ``(gap_start, gap_end)``.
    """
    return max(start_frame + 1, split_frame - 1), min(end_frame - 1, split_frame + 1)


def _write_track_span(
    video_labels: VideoLabels,
    ident_str: str,
    *,
    is_multiclass: bool,
    tracked_behaviors: list[str],
    behavior: str,
    span_s: int,
    span_e: int,
    is_pos: bool,
) -> None:
    """Assign positive/negative behavior labels onto `[span_s, span_e]` for one animal track."""
    if is_multiclass:
        dest_track = behavior if is_pos else MULTICLASS_NONE_BEHAVIOR
        for other_b in tracked_behaviors:
            tl_other = video_labels.get_track_labels(ident_str, other_b)
            if other_b == dest_track:
                tl_other.label_behavior(span_s, span_e)
            else:
                tl_other.clear_labels(span_s, span_e)
    else:
        tl = video_labels.get_track_labels(ident_str, behavior)
        if is_pos:
            tl.label_behavior(span_s, span_e)
        else:
            tl.label_not_behavior(span_s, span_e)


def _clear_track_span(
    video_labels: VideoLabels,
    ident_str: str,
    *,
    is_multiclass: bool,
    tracked_behaviors: list[str],
    behavior: str,
    span_s: int,
    span_e: int,
) -> None:
    """Clear labels across `[span_s, span_e]` for one animal track."""
    if is_multiclass:
        for other_b in tracked_behaviors:
            video_labels.get_track_labels(ident_str, other_b).clear_labels(span_s, span_e)
    else:
        video_labels.get_track_labels(ident_str, behavior).clear_labels(span_s, span_e)


def _capture_track_blocks(
    video_labels: VideoLabels,
    ident_str: str,
    tracked_behaviors: list[str],
) -> dict[str, list[dict[str, Any]]]:
    """Snapshot per-behavior label block lists for one animal identity."""
    return {
        b: [dict(blk) for blk in video_labels.get_track_labels(ident_str, b).get_blocks()]
        for b in tracked_behaviors
    }


def _capture_span_slices(
    video_labels: VideoLabels,
    ident_str: str,
    tracked_behaviors: list[str],
    touched_spans: list[tuple[int, int]],
) -> dict[str, list[np.ndarray]]:
    """Copy per-frame label array slices across ``touched_spans`` for diffing/undo."""
    return {
        b: [
            np.asarray(
                video_labels.get_track_labels(ident_str, b).get_labels()[sp_s : sp_e + 1]
            ).copy()
            for sp_s, sp_e in touched_spans
        ]
        for b in tracked_behaviors
    }


def _build_bout_snapshot(
    *,
    description: str,
    video: str,
    identity: int,
    video_labels: VideoLabels,
    ident_str: str,
    tracked_behaviors: list[str],
    touched_spans: list[tuple[int, int]],
    before_blocks: dict[str, list[dict[str, Any]]],
    span_slices_before: dict[str, list[np.ndarray]],
    patch_before: LabelPatch,
    paired_bout: BoutRecord | None = None,
) -> BoutEditSnapshot:
    """Capture post-mutation track state and construct an undoable ``BoutEditSnapshot``."""
    span_slices_after = _capture_span_slices(
        video_labels, ident_str, tracked_behaviors, touched_spans
    )
    after_blocks = _capture_track_blocks(video_labels, ident_str, tracked_behaviors)
    return BoutEditSnapshot(
        description=description,
        video=video,
        identity=identity,
        blocks_by_behavior_before=before_blocks,
        blocks_by_behavior_after=after_blocks,
        touched_spans=touched_spans,
        span_slices_before=span_slices_before,
        span_slices_after=span_slices_after,
        paired_bout=paired_bout,
        patch_before=patch_before,
        patch_after=video_labels.document.capture(
            identity, touched_spans, behaviors=patch_before.scope
        ),
    )


def _rebuild_after_merge(snapshots: Sequence[BoutEditSnapshot], saved: object) -> None:
    """Make the undo patches of edits fit the labels their save was merged with.

    When someone else saved the video meanwhile, the stored labels are neither what the edit
    was made on nor what it left behind. Undo then has to expect the merged labels, and put
    back what the other person saved instead of the labels from before their work.

    Args:
        snapshots: The edits of one video, in the order they were made.
        saved: What the save returned.
    """
    if not isinstance(saved, SavedLabels) or saved.merged_with is None:
        return
    assert saved.document is not None
    state = saved.merged_with.copy()
    for snap in snapshots:
        if snap.patch_before is None:
            continue
        where = (snap.identity, snap.touched_spans)
        scope = snap.patch_before.scope
        snap.patch_before = state.capture(*where, behaviors=scope)
        snap.patch_after = saved.document.capture(*where, behaviors=scope)
        # the next edit of the same frames is undone first, back to what this one left
        state.restore(snap.patch_after)


def apply_bout_edit(
    project: Project,
    behavior: str,
    *,
    video: str,
    identity: int,
    action: EditAction,
    start_frame: int,
    end_frame: int,
    current_is_positive: bool = True,
    target_is_positive: bool | None = None,
    target_behavior: str | None = None,
    trim_bounds: tuple[int, int] | None = None,
    split_frame: int | None = None,
    source_is_predicted: bool = False,
    pair_with_opposite: bool = False,
    precomputed_track_counts: dict[tuple[str, int], tuple[int, int]] | None = None,
    precomputed_impact: CVGroupImpact | None = None,
    pose_est: PoseLike | None = None,
    undo_stack: BaleUndoStack | None = None,
    on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
) -> BoutEditSnapshot:
    """Apply a bout relabel/trim/split/delete/promote operation to JABS annotations."""
    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
    vm = project.video_manager
    pose = pose_est if pose_est is not None else load_annotation_pose_proxy(project, video)
    video_labels = vm.load_video_labels(video, pose)
    if video_labels is None:
        video_labels = VideoLabels(video, pose.num_frames, editor=project.editor)

    ident_str = str(identity)
    tracked_behaviors = _tracked_behaviors_for_edit(sm, is_multiclass, behavior, target_behavior)
    before_blocks = _capture_track_blocks(video_labels, ident_str, tracked_behaviors)

    s = max(0, int(start_frame))
    e = min(video_labels.num_frames - 1, int(end_frame))
    eff_target_beh = target_behavior or behavior

    # Determine optional paired bout upfront so we capture its exact pre-edit slice too
    paired_bout: BoutRecord | None = None
    if action == "promote_prediction" and pair_with_opposite:
        if precomputed_impact is not None:
            paired_bout = precomputed_impact.suggested_pairing_bout
        else:
            new_pos_preview = True if target_is_positive is None else bool(target_is_positive)
            impact = evaluate_cv_group_impact(
                project,
                eff_target_beh,
                video=video,
                identity=identity,
                action="promote_prediction",
                start_frame=s,
                end_frame=e,
                target_is_positive=new_pos_preview,
                precomputed_track_counts=precomputed_track_counts,
            )
            if impact.suggested_pairing_bout is not None:
                paired_bout = impact.suggested_pairing_bout

    touched_spans: list[tuple[int, int]] = [(s, e)]
    if paired_bout is not None:
        ps = max(0, int(paired_bout.start_frame))
        pe = min(video_labels.num_frames - 1, int(paired_bout.end_frame))
        touched_spans.append((ps, pe))

    span_slices_before = _capture_span_slices(
        video_labels, ident_str, tracked_behaviors, touched_spans
    )
    # None in a multi-class project, for labels on a behavior the project no longer has too
    patch_scope = None if is_multiclass else tracked_behaviors
    patch_before = video_labels.document.capture(identity, touched_spans, behaviors=patch_scope)

    if action == "delete":
        _clear_track_span(
            video_labels,
            ident_str,
            is_multiclass=is_multiclass,
            tracked_behaviors=tracked_behaviors,
            behavior=behavior,
            span_s=s,
            span_e=e,
        )
    elif action == "flip":
        new_pos = (
            (not current_is_positive) if target_is_positive is None else bool(target_is_positive)
        )
        _write_track_span(
            video_labels,
            ident_str,
            is_multiclass=is_multiclass,
            tracked_behaviors=tracked_behaviors,
            behavior=eff_target_beh,
            span_s=s,
            span_e=e,
            is_pos=new_pos,
        )
    elif action == "trim":
        if trim_bounds is None:
            raise ValueError("trim_bounds=(new_start, new_end) is required for action='trim'")
        ns = max(s, int(trim_bounds[0]))
        ne = min(e, int(trim_bounds[1]))
        cleared = [(s, e)]
        if ns <= ne and (is_multiclass or eff_target_beh == behavior):
            # the frames that stay are written over, not cleared first, so that an AI
            # proposal among them is recorded as confirmed
            cleared = [(s, ns - 1), (ne + 1, e)]
        for clear_s, clear_e in cleared:
            if clear_s <= clear_e:
                _clear_track_span(
                    video_labels,
                    ident_str,
                    is_multiclass=is_multiclass,
                    tracked_behaviors=tracked_behaviors,
                    behavior=behavior,
                    span_s=clear_s,
                    span_e=clear_e,
                )
        if ns <= ne:
            _write_track_span(
                video_labels,
                ident_str,
                is_multiclass=is_multiclass,
                tracked_behaviors=tracked_behaviors,
                behavior=eff_target_beh,
                span_s=ns,
                span_e=ne,
                is_pos=current_is_positive,
            )
    elif action == "split":
        sf = int(split_frame) if split_frame is not None else (s + e) // 2
        gap_s, gap_e = split_gap_frames(s, e, sf)
        if source_is_predicted:
            new_pos = True if target_is_positive is None else bool(target_is_positive)
            if s <= gap_s - 1:
                _write_track_span(
                    video_labels,
                    ident_str,
                    is_multiclass=is_multiclass,
                    tracked_behaviors=tracked_behaviors,
                    behavior=eff_target_beh,
                    span_s=s,
                    span_e=gap_s - 1,
                    is_pos=new_pos,
                )
            if gap_e + 1 <= e:
                _write_track_span(
                    video_labels,
                    ident_str,
                    is_multiclass=is_multiclass,
                    tracked_behaviors=tracked_behaviors,
                    behavior=eff_target_beh,
                    span_s=gap_e + 1,
                    span_e=e,
                    is_pos=new_pos,
                )
        if gap_s <= gap_e:
            _clear_track_span(
                video_labels,
                ident_str,
                is_multiclass=is_multiclass,
                tracked_behaviors=tracked_behaviors,
                behavior=eff_target_beh if source_is_predicted else behavior,
                span_s=gap_s,
                span_e=gap_e,
            )
    elif action == "promote_prediction":
        new_pos = True if target_is_positive is None else bool(target_is_positive)
        _write_track_span(
            video_labels,
            ident_str,
            is_multiclass=is_multiclass,
            tracked_behaviors=tracked_behaviors,
            behavior=eff_target_beh,
            span_s=s,
            span_e=e,
            is_pos=new_pos,
        )
        if paired_bout is not None:
            ps = max(0, int(paired_bout.start_frame))
            pe = min(video_labels.num_frames - 1, int(paired_bout.end_frame))
            _write_track_span(
                video_labels,
                ident_str,
                is_multiclass=is_multiclass,
                tracked_behaviors=tracked_behaviors,
                behavior=eff_target_beh,
                span_s=ps,
                span_e=pe,
                is_pos=paired_bout.is_positive,
            )
    else:
        raise ValueError(f"Unsupported bout edit action: {action!r}")

    saved = project.save_annotations(video_labels, pose)
    if on_video_labels_saved is not None:
        on_video_labels_saved(video, video_labels)

    snapshot = _build_bout_snapshot(
        description=f"{action} on {video} id={identity} [{s}-{e}]",
        video=video,
        identity=identity,
        video_labels=video_labels,
        ident_str=ident_str,
        tracked_behaviors=tracked_behaviors,
        touched_spans=touched_spans,
        before_blocks=before_blocks,
        span_slices_before=span_slices_before,
        patch_before=patch_before,
        paired_bout=paired_bout,
    )
    _rebuild_after_merge([snapshot], saved)
    _record_session_label_diff(
        project,
        video,
        identity,
        tracked_behaviors,
        touched_spans,
        span_slices_before,
        snapshot.span_slices_after,
    )
    if undo_stack is not None:
        undo_stack.push(snapshot)
    return snapshot


def apply_batch_bout_edits(
    project: Project,
    default_behavior: str,
    items: Sequence[BatchBoutEditItem],
    *,
    batch_action: BatchEditAction,
    target_behavior: str | None = None,
    live_poses_by_video: dict[str, PoseLike] | None = None,
    undo_stack: BaleUndoStack | None = None,
    on_video_labels_saved: Callable[[str, VideoLabels], None] | None = None,
) -> BatchEditSnapshot:
    """Apply batch bout label updates, writing once per video with atomic undo recovery.

    Pass 1 validates inputs and mutates all touched videos in memory without touching
    disk. Pass 2 persists each modified video once; if saving a later video fails, a
    :class:`BatchEditSnapshot` covering the videos already saved is pushed to
    ``undo_stack`` before re-raising.

    Args:
        project: Active JABS project instance.
        default_behavior: Active fallback behavior when an item omits a behavior name.
        items: Sequence of candidate batch bout items to update.
        batch_action: Batch operation (``"set_behavior"``, ``"set_not_behavior"``, or
            ``"clear_label"``).
        target_behavior: Destination behavior name for multi-class labeling operations.
        live_poses_by_video: Optional mapping of ``video -> PoseLike`` to reuse loaded
            pose objects for open GUI videos.
        undo_stack: Optional :class:`BaleUndoStack` receiving the combined undo entry.
        on_video_labels_saved: Optional callback ``(video, video_labels)`` invoked after
            each mutated video is written to disk.

    Returns:
        :class:`BatchEditSnapshot` describing every applied bout snapshot and written video.

    Raises:
        ValueError: If ``batch_action`` is not one of the supported batch edit actions.
    """
    if batch_action not in ("set_behavior", "set_not_behavior", "clear_label"):
        raise ValueError(f"Unsupported batch edit action: {batch_action!r}")

    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
    vm = project.video_manager
    by_video: dict[str, list[BatchBoutEditItem]] = {}
    for item in items:
        by_video.setdefault(item.video, []).append(item)

    # Pass 1: Load and mutate all affected videos in memory before touching disk.
    staged: list[_StagedVideoEdit] = []
    for video, vid_items in by_video.items():
        pose = (
            live_poses_by_video[video]
            if live_poses_by_video is not None and video in live_poses_by_video
            else load_annotation_pose_proxy(project, video)
        )
        video_labels = vm.load_video_labels(video, pose)
        if video_labels is None:
            video_labels = VideoLabels(video, pose.num_frames, editor=project.editor)
        max_f = max(0, video_labels.num_frames - 1)
        vid_snapshots: list[BoutEditSnapshot] = []

        for item in vid_items:
            if batch_action == "clear_label" and item.source_is_predicted:
                continue
            s = max(0, int(item.start_frame))
            e = min(max_f, int(item.end_frame))
            if s > e:
                continue
            ident_str = str(item.identity)
            eff_item_beh = (
                item.behavior
                if item.behavior and item.behavior != MULTICLASS_NONE_BEHAVIOR
                else default_behavior
            )
            eff_target_beh = target_behavior or eff_item_beh
            tracked_behaviors = _tracked_behaviors_for_edit(
                sm, is_multiclass, eff_item_beh, eff_target_beh
            )
            before_blocks = _capture_track_blocks(video_labels, ident_str, tracked_behaviors)
            touched_spans = [(s, e)]
            span_slices_before = _capture_span_slices(
                video_labels, ident_str, tracked_behaviors, touched_spans
            )
            patch_before = video_labels.document.capture(
                item.identity,
                touched_spans,
                behaviors=None if is_multiclass else tracked_behaviors,
            )

            if batch_action == "clear_label":
                _clear_track_span(
                    video_labels,
                    ident_str,
                    is_multiclass=is_multiclass,
                    tracked_behaviors=tracked_behaviors,
                    behavior=eff_item_beh,
                    span_s=s,
                    span_e=e,
                )
            else:
                _write_track_span(
                    video_labels,
                    ident_str,
                    is_multiclass=is_multiclass,
                    tracked_behaviors=tracked_behaviors,
                    behavior=eff_target_beh,
                    span_s=s,
                    span_e=e,
                    is_pos=(batch_action == "set_behavior"),
                )

            snap = _build_bout_snapshot(
                description=f"{batch_action} on {video} id={item.identity} [{s}-{e}]",
                video=video,
                identity=item.identity,
                video_labels=video_labels,
                ident_str=ident_str,
                tracked_behaviors=tracked_behaviors,
                touched_spans=touched_spans,
                before_blocks=before_blocks,
                span_slices_before=span_slices_before,
                patch_before=patch_before,
            )
            vid_snapshots.append(snap)

        if vid_snapshots:
            staged.append(
                _StagedVideoEdit(
                    video=video, video_labels=video_labels, pose=pose, snapshots=vid_snapshots
                )
            )

    # Pass 2: Persist mutated videos, preserving undo recovery if a later video fails.
    written_snapshots: list[BoutEditSnapshot] = []
    videos_written: list[str] = []
    try:
        for edit in staged:
            saved = project.save_annotations(edit.video_labels, edit.pose)
            _rebuild_after_merge(edit.snapshots, saved)
            for snap in edit.snapshots:
                _record_session_label_diff(
                    project,
                    edit.video,
                    snap.identity,
                    list(snap.span_slices_before),
                    snap.touched_spans,
                    snap.span_slices_before,
                    snap.span_slices_after,
                )
            if on_video_labels_saved is not None:
                on_video_labels_saved(edit.video, edit.video_labels)
            written_snapshots.extend(edit.snapshots)
            videos_written.append(edit.video)
    except Exception:
        if undo_stack is not None and written_snapshots:
            partial_snap = BatchEditSnapshot(
                description=(
                    f"batch {batch_action} (partial: {len(written_snapshots)} bouts "
                    f"across {len(videos_written)} videos)"
                ),
                snapshots=written_snapshots,
                videos_written=videos_written,
            )
            undo_stack.push(partial_snap)
        raise

    batch_snap = BatchEditSnapshot(
        description=(
            f"batch {batch_action} ({len(written_snapshots)} bouts across "
            f"{len(videos_written)} videos)"
        ),
        snapshots=written_snapshots,
        videos_written=videos_written,
    )
    if undo_stack is not None and written_snapshots:
        undo_stack.push(batch_snap)
    return batch_snap
