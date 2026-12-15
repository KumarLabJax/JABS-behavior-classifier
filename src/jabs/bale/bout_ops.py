"""Pure Qt-free bout targeting, relabeling, and video frame-rate helpers for BALE."""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.pose_protocol import PoseLike
from jabs.io.internal.pose_file import ComponentReader, NotAPoseFileError, PoseFileError
from jabs.pose_estimation.discovery import is_unified_pose_file
from jabs.pose_estimation.errors import PoseOpenError
from jabs.video_reader.utilities import get_fps_and_nframes

from .models import BoutRecord
from .relabel_guard import BatchBoutEditItem, BatchEditAction

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)

DEFAULT_VIDEO_FPS: float = 30.0


@dataclass(frozen=True)
class BatchTargetSelection:
    """Partitioned valid, non-deleted batch bout indices grouped by label provenance."""

    all_indices: list[int]
    manual_indices: list[int]
    prediction_indices: list[int]


def is_manual_label(
    rec: BoutRecord,
    unlabeled_bout_ids: AbstractSet[int] = frozenset(),
) -> bool:
    """Return True when a bout currently holds an active manual human label.

    Args:
        rec: Bout metadata record to inspect.
        unlabeled_bout_ids: Bout IDs whose manual labels were cleared in the session.

    Returns:
        ``True`` if ``rec`` represents a human label not marked cleared, else ``False``.
    """
    return rec.source == "labeled" and rec.bout_id not in unlabeled_bout_ids


def select_batch_targets(
    records: Sequence[BoutRecord],
    candidate_indices: Sequence[int],
    *,
    deleted_bout_ids: AbstractSet[int] = frozenset(),
    unlabeled_bout_ids: AbstractSet[int] = frozenset(),
) -> BatchTargetSelection:
    """Deduplicate, bounds-check, and partition candidate batch bout indices.

    Args:
        records: Full list of ``BoutRecord`` items from the active BALE report.
        candidate_indices: Candidate indices into ``records`` supplied by table, map, or queue.
        deleted_bout_ids: Bout IDs already deleted from disk in the current session.
        unlabeled_bout_ids: Bout IDs whose manual labels were cleared in the current session.

    Returns:
        ``BatchTargetSelection`` containing deduplicated ``all_indices``,
        ``manual_indices``, and ``prediction_indices``.
    """
    seen: set[int] = set()
    all_indices: list[int] = []
    manual_indices: list[int] = []
    prediction_indices: list[int] = []
    n_records = len(records)
    for idx in candidate_indices:
        gi = int(idx)
        if gi in seen or not (0 <= gi < n_records):
            continue
        rec = records[gi]
        if rec.bout_id in deleted_bout_ids:
            continue
        seen.add(gi)
        all_indices.append(gi)
        if is_manual_label(rec, unlabeled_bout_ids):
            manual_indices.append(gi)
        else:
            prediction_indices.append(gi)
    return BatchTargetSelection(
        all_indices=all_indices,
        manual_indices=manual_indices,
        prediction_indices=prediction_indices,
    )


def filter_batch_action_indices(
    selection: BatchTargetSelection,
    action: BatchEditAction,
    *,
    include_manual: bool,
) -> list[int]:
    """Return exact bout indices mutated for ``action`` given manual-overwrite confirmation.

    Args:
        selection: Pre-partitioned candidate selection from :func:`select_batch_targets`.
        action: Requested batch edit action (``"set_behavior"``, ``"set_not_behavior"``, or
            ``"clear_label"``).
        include_manual: Whether the user confirmed modifying existing manual labels.

    Returns:
        List of bout indices eligible to mutate on disk.
    """
    if action == "clear_label":
        if selection.manual_indices and include_manual:
            return list(selection.manual_indices)
        return []
    if include_manual:
        return list(selection.all_indices)
    return list(selection.prediction_indices)


def build_batch_edit_items(
    records: Sequence[BoutRecord],
    indices: Sequence[int],
    *,
    target_behavior: str,
    unlabeled_bout_ids: AbstractSet[int] = frozenset(),
) -> list[BatchBoutEditItem]:
    """Convert selected ``BoutRecord`` indices into ``BatchBoutEditItem`` descriptors.

    Args:
        records: Full list of ``BoutRecord`` items from the active BALE report.
        indices: Ordered valid indices into ``records`` to include in the batch.
        target_behavior: Active target behavior fallback when a bout carries ``"None"`` or empty.
        unlabeled_bout_ids: Bout IDs whose manual labels were cleared in the current session.

    Returns:
        List of ``BatchBoutEditItem`` instances ready for CV impact evaluation or disk save.
    """
    n_records = len(records)
    items: list[BatchBoutEditItem] = []
    for raw_idx in indices:
        gi = int(raw_idx)
        if not (0 <= gi < n_records):
            continue
        rec = records[gi]
        beh = (
            rec.behavior
            if rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR
            else target_behavior
        )
        items.append(
            BatchBoutEditItem(
                video=rec.video,
                identity=int(rec.identity),
                behavior=beh,
                start_frame=int(rec.start_frame),
                end_frame=int(rec.end_frame),
                current_is_positive=bool(rec.is_positive),
                source_is_predicted=not is_manual_label(rec, unlabeled_bout_ids),
            )
        )
    return items


def relabel_record(
    rec: BoutRecord,
    *,
    target_behavior: str,
    is_positive: bool,
    is_multiclass: bool,
    default_behavior: str = "",
) -> str:
    """Update an in-memory ``BoutRecord`` after a manual label or promotion write.

    Args:
        rec: ``BoutRecord`` instance to mutate in place.
        target_behavior: Behavior selected for positive assignment or binary fallback.
        is_positive: ``True`` for positive behavior label, ``False`` for Not-Behavior / ``"None"``.
        is_multiclass: ``True`` when the project uses multi-class classification mode.
        default_behavior: Fallback report behavior when ``target_behavior`` and ``rec.behavior``
            are empty or ``"None"``.

    Returns:
        The updated display ``class_name`` assigned to ``rec``.
    """
    item_beh = (
        rec.behavior
        if rec.behavior and rec.behavior != MULTICLASS_NONE_BEHAVIOR
        else default_behavior
    )
    eff_target = target_behavior or item_beh or default_behavior
    new_cls = (
        eff_target
        if is_positive
        else (MULTICLASS_NONE_BEHAVIOR if is_multiclass else f"Not-{eff_target}")
    )
    rec.source = "labeled"
    rec.is_positive = bool(is_positive)
    rec.behavior = eff_target if (is_positive or not is_multiclass) else MULTICLASS_NONE_BEHAVIOR
    rec.class_name = new_cls
    return new_cls


def _positive_finite_fps(raw_fps: object) -> float | None:
    """Return float fps if positive and finite, otherwise ``None``."""
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, numbers.Real | str):
        return None
    try:
        val = float(raw_fps)
    except (TypeError, ValueError):
        return None
    if math.isfinite(val) and val > 0.0:
        return val
    return None


def _probe_video_stream_fps(vm: object, v_name: str) -> float | None:
    """Read video header frame rate via ``vm.video_path(v_name)`` without decoding."""
    video_path_fn = getattr(vm, "video_path", None)
    if not callable(video_path_fn):
        return None
    try:
        raw_vid = video_path_fn(v_name)
        if raw_vid is not None:
            vid_path = Path(str(raw_vid))
            if vid_path.is_file():
                raw_fps, _ = get_fps_and_nframes(str(vid_path))
                return _positive_finite_fps(raw_fps)
    except (OSError, KeyError, ValueError, RuntimeError, AttributeError):
        logger.debug("Could not read video stream fps for %s", v_name, exc_info=True)
    return None


def probe_video_fps(project: Project, video: str) -> float | None:
    """Probe actual recording frame rate from unified pose manifest or video header.

    Unlike :func:`resolve_video_fps`, returns ``None`` instead of ``DEFAULT_VIDEO_FPS``
    when neither the pose manifest nor the video stream header provides a valid FPS.

    Args:
        project: Active JABS ``Project`` owning the recording.
        video: Video filename or path string.

    Returns:
        Positive finite frame rate in frames per second, or ``None`` if unavailable.
    """
    v_name = Path(str(video)).name if str(video) else str(video)
    vm = getattr(project, "video_manager", None) if project is not None else None
    if vm is None:
        return None

    fps: float | None = None
    get_pose_path = getattr(vm, "get_cached_pose_path", None)
    if callable(get_pose_path):
        try:
            raw_pose = get_pose_path(v_name)
            if raw_pose is not None:
                pose_path = Path(str(raw_pose))
                if pose_path.is_file() and is_unified_pose_file(pose_path):
                    with ComponentReader(pose_path) as reader:
                        video_meta = reader.manifest.get("video") or {}
                        fps = _positive_finite_fps(video_meta.get("fps"))
        except (
            PoseOpenError,
            PoseFileError,
            OSError,
            KeyError,
            ValueError,
            RuntimeError,
            AttributeError,
        ):
            logger.debug("Could not read pose manifest fps for %s", v_name, exc_info=True)

    if fps is None:
        fps = _probe_video_stream_fps(vm, v_name)
    return fps


def resolve_video_fps(
    project: Project,
    video: str,
    *,
    live_pose: PoseLike | None = None,
    cache: dict[str, float] | None = None,
) -> float:
    """Resolve actual recording frame rate for ``video``, falling back to ``DEFAULT_VIDEO_FPS``.

    Checks ``cache`` first, then live in-memory pose metadata, unified pose manifest
    metadata via ``ComponentReader`` (only when ``live_pose`` is not provided, without
    loading keypoint arrays), and finally video stream headers via
    ``video_manager.video_path`` and ``get_fps_and_nframes``.

    Args:
        project: Active JABS ``Project`` owning the recording.
        video: Video filename or path string.
        live_pose: Optional already-loaded ``PoseLike`` object for ``video``.
        cache: Optional per-video fps cache dict updated on resolution.

    Returns:
        Positive finite frame rate in frames per second (defaults to ``30.0`` if unavailable).
    """
    v_name = Path(str(video)).name if str(video) else str(video)
    if cache is not None and v_name in cache:
        cached = _positive_finite_fps(cache[v_name])
        if cached is not None:
            return cached

    fps = _positive_finite_fps(getattr(live_pose, "fps", None))
    if fps is None and live_pose is None:
        fps = probe_video_fps(project, v_name)
    elif fps is None:
        vm = getattr(project, "video_manager", None) if project is not None else None
        if vm is not None:
            fps = _probe_video_stream_fps(vm, v_name)

    resolved = fps if fps is not None else DEFAULT_VIDEO_FPS
    if cache is not None and v_name:
        cache[v_name] = resolved
    return resolved


def frames_to_seconds(frames: int | float, fps: float) -> float:
    """Convert a frame count to seconds using ``fps`` with safe default fallback.

    Args:
        frames: Frame count or frame index to convert.
        fps: Recording frame rate in frames per second.

    Returns:
        Duration in seconds.
    """
    eff_fps = _positive_finite_fps(fps) or DEFAULT_VIDEO_FPS
    return float(frames) / eff_fps


def _decode_identity_array(raw_ids: object) -> list[str]:
    """Decode raw HDF5 or unified identity arrays into normalized strings."""
    arr = np.asarray(raw_ids)
    if np.issubdtype(arr.dtype, np.integer):
        return [str(x) for x in arr.tolist()]
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.tolist()]


def _read_video_external_identities(
    project: Project | None,
    video: str,
    ext_id_cache: MutableMapping[str, list[str] | None] | None,
) -> list[str] | None:
    """Read unified ``jabs.identity.external_ids`` or legacy HDF5 identity mapping."""
    if ext_id_cache is not None and video in ext_id_cache:
        return ext_id_cache[video]
    ext_ids: list[str] | None = None
    vm = getattr(project, "video_manager", None) if project is not None else None
    pose_path: object = None
    if vm is not None:
        try:
            if hasattr(vm, "get_cached_pose_path"):
                pose_path = vm.get_cached_pose_path(video)
            elif hasattr(vm, "pose_path"):
                pose_path = vm.pose_path(video)
        except (OSError, ValueError, KeyError, AttributeError):
            logger.debug("Could not resolve pose path for %s", video, exc_info=True)
            pose_path = None
    if isinstance(pose_path, str | Path) and Path(pose_path).is_file():
        pose_file = Path(pose_path)
        try:
            read_legacy = not is_unified_pose_file(pose_file)
            if not read_legacy:
                try:
                    with ComponentReader(pose_file) as reader:
                        ext_ids = _decode_identity_array(reader.read("jabs.identity.external_ids"))
                except NotAPoseFileError:
                    read_legacy = True
            if read_legacy:
                with h5py.File(pose_file, "r") as pose_h5:
                    if "poseest/external_identity_mapping" in pose_h5:
                        ext_ids = _decode_identity_array(
                            pose_h5["poseest/external_identity_mapping"][:]
                        )
        except (
            PoseOpenError,
            PoseFileError,
            OSError,
            KeyError,
            ValueError,
            RuntimeError,
            AttributeError,
            UnicodeDecodeError,
        ):
            logger.debug("Could not read external identity mapping for %s", video, exc_info=True)
            ext_ids = None
    if ext_id_cache is not None:
        ext_id_cache[video] = ext_ids
    return ext_ids


def resolve_video_animal_id(
    project: Project | None,
    video: str,
    identity: int,
    *,
    ext_id_cache: MutableMapping[str, list[str] | None] | None = None,
    pose_live: PoseLike | None = None,
    loaded_video_name: str | None = None,
) -> str:
    """Resolve canonical animal ID string matching JABS and BALE clipboard exports.

    Checks live in-memory pose metadata first when ``loaded_video_name`` matches
    ``video``, then reads either unified ``jabs.identity.external_ids`` or legacy
    ``poseest/external_identity_mapping`` from the pose file with optional caching.

    Args:
        project: Active JABS ``Project`` owning pose file metadata.
        video: Video filename or path string associated with the track.
        identity: Zero-based animal identity index.
        ext_id_cache: Optional per-dialog cache mapping video names to decoded ID lists.
        pose_live: Optional live loaded ``PoseLike`` object in the main window.
        loaded_video_name: Filename of the video currently open in ``pose_live``.

    Returns:
        Canonical animal ID string without any leading ``"Animal "`` prefix.
    """
    idx = int(identity)
    if (
        loaded_video_name is not None
        and pose_live is not None
        and Path(loaded_video_name).name == Path(video).name
    ):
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
