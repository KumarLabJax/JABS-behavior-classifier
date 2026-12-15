"""Two-stage (serialized pose + parallel OpenCV) clip extraction for Bout Continuum."""

from __future__ import annotations

import logging
import math
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from jabs.bale.bout_ops import probe_video_fps
from jabs.pose_estimation.errors import PoseOpenError
from jabs.pose_estimation.pose import Pose
from jabs.video_reader.video_reader import VideoReader

from .clip_cache import ClipBufferCache
from .egocentric import (
    CROP_BODY_LENGTH_MULT,
    DEFAULT_FPS,
    compute_egocentric_transforms,
    compute_peak_motion_frame,
    positive_finite,
    resolve_body_length_px,
    resolve_pose_and_video_fps,
    warp_frame_arena_gray,
    warp_frame_egocentric,
)
from .models import (
    AlignmentMode,
    BufferWindowConfig,
    ClipCacheKey,
    ContinuumSample,
    DecodedClipFrames,
    EgocentricTransform,
    TemporalSyncMode,
    TileFrameBuffer,
)

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike
    from jabs.project import Project

logger = logging.getLogger(__name__)
DEFAULT_TILE_SIZE_PX: int = 224
DEFAULT_ARENA_SIZE_PX: int = 128
MAX_BUFFER_BYTES: int = 160 * 1024 * 1024
_MIN_CROP_SIZE_PX: float = 48.0
_MAX_DECODE_WORKERS: int = 4


@dataclass(frozen=True)
class _SampleWindowPlan:
    """Resolved frame window and transform plan for one uncached bout tile."""

    sample_pos: int
    sample: ContinuumSample
    cache_key: ClipCacheKey
    vid_path: Path
    fps_from_pose: float | None
    actual_fps: float
    anchor_frame: int
    bout_start_frame: int
    bout_end_frame: int
    frame_indices: npt.NDArray[np.int32]
    transforms: list[EgocentricTransform]
    decimated: bool = False


def resolve_adaptive_tile_sizes(n_tiles: int) -> tuple[int, int]:
    """Choose ``(tile_size_px, arena_size_px)`` scaled to active grid size.

    Args:
        n_tiles: Number of displayed stimulus tiles.

    Returns:
        ``(tile_size_px, arena_size_px)`` balancing zoom sharpness and RAM usage.
    """
    if n_tiles <= 12:
        return 224, 128
    if n_tiles <= 20:
        return 192, 112
    if n_tiles <= 32:
        return 160, 96
    return 128, 80


def _effective_window_config(
    window_config: BufferWindowConfig | None,
    context_seconds: float | None,
) -> BufferWindowConfig:
    """Resolve pre/post buffer configuration with backwards compatibility."""
    if window_config is not None:
        pre = min(max(0.0, float(window_config.pre_seconds)), 3.0)
        post = min(max(0.0, float(window_config.post_seconds)), 3.0)
        cap = min(8.0, max(4.0, pre + post + 2.0))
        return BufferWindowConfig(pre_seconds=pre, post_seconds=post, max_clip_seconds=cap)
    ctx = 0.2 if context_seconds is None else min(max(0.1, float(context_seconds)), 3.0)
    cap = min(8.0, max(4.0, 2.0 * ctx + 2.0))
    return BufferWindowConfig(pre_seconds=ctx, post_seconds=ctx, max_clip_seconds=cap)


def _build_pre_post_indices(
    bout_start_frame: int,
    bout_end_frame: int,
    anchor_frame: int,
    *,
    fps: float,
    total_frames: int,
    cfg: BufferWindowConfig,
    sync_mode: TemporalSyncMode,
) -> npt.NDArray[np.int32]:
    """Compute clamped frame indices spanning ``[start - pre, end + post]`` around anchor."""
    if total_frames <= 0:
        return np.zeros(0, dtype=np.int32)
    pre_f = round(cfg.pre_seconds * fps)
    post_f = round(cfg.post_seconds * fps)
    raw_lo = max(0, int(bout_start_frame) - pre_f)
    raw_hi = min(total_frames - 1, int(bout_end_frame) + post_f)
    if raw_hi < raw_lo:
        clamped = min(max(0, int(anchor_frame)), total_frames - 1)
        return np.array([clamped], dtype=np.int32)

    max_span = max(2, round(cfg.max_clip_seconds * fps))
    lo, hi = raw_lo, raw_hi
    if hi - lo > max_span:
        if sync_mode == "onset":
            lo = max(raw_lo, int(anchor_frame) - pre_f)
            hi = min(raw_hi, lo + max_span)
            lo = max(raw_lo, hi - max_span)
        else:
            lo = max(raw_lo, int(anchor_frame) - (max_span // 2))
            hi = min(raw_hi, lo + max_span)
            lo = max(raw_lo, hi - max_span)
    return np.arange(lo, hi + 1, 1, dtype=np.int32)


def _ceil_step(val: float, step: float = 0.1) -> float:
    """Quantize a non-negative duration upward to a multiple of ``step`` seconds."""
    return math.ceil(max(0.0, val) / step - 1e-9) * step


def _resolve_equalized_window(
    samples: Sequence[ContinuumSample],
    cfg: BufferWindowConfig,
    sync_mode: TemporalSyncMode,
) -> BufferWindowConfig:
    """Choose one uniform anchor-relative duration preserving 0.1 s Pre/Post steps."""
    max_bout_dur = (
        max(
            max(0, s.record.duration_frames - 1) / max(positive_finite(s.fps) or DEFAULT_FPS, 1.0)
            for s in samples
        )
        if samples
        else 0.0
    )
    if sync_mode == "onset":
        target_pre = round(cfg.pre_seconds, 2)
        bout_post_pad = _ceil_step(min(max_bout_dur, 1.5), 0.1)
        target_post = round(cfg.post_seconds + bout_post_pad, 2)
    else:
        bout_pad = _ceil_step(min(0.55 * max_bout_dur, 0.9), 0.1)
        target_pre = round(cfg.pre_seconds + bout_pad, 2)
        target_post = round(cfg.post_seconds + bout_pad, 2)

    total_span = target_pre + target_post
    if cfg.max_clip_seconds > 0.0 and total_span > cfg.max_clip_seconds:
        scale = cfg.max_clip_seconds / total_span
        target_pre *= scale
        target_post *= scale
    return BufferWindowConfig(
        pre_seconds=target_pre,
        post_seconds=target_post,
        max_clip_seconds=cfg.max_clip_seconds,
    )


def _build_uniform_anchor_indices(
    anchor_frame: int,
    *,
    fps: float,
    total_frames: int,
    cfg: BufferWindowConfig,
) -> npt.NDArray[np.int32]:
    """Compute clamped frame indices spanning ``[anchor - pre, anchor + post]``."""
    if total_frames <= 0:
        return np.zeros(0, dtype=np.int32)
    pre_f = round(cfg.pre_seconds * fps)
    post_f = round(cfg.post_seconds * fps)
    lo = max(0, int(anchor_frame) - pre_f)
    hi = min(total_frames - 1, int(anchor_frame) + post_f)
    if hi < lo:
        clamped = min(max(0, int(anchor_frame)), total_frames - 1)
        return np.array([clamped], dtype=np.int32)
    return np.arange(lo, hi + 1, 1, dtype=np.int32)


def _enforce_buffer_budget(
    plans: list[_SampleWindowPlan],
    tile_size_px: int,
    arena_size_px: int,
    max_buffer_bytes: int,
) -> list[_SampleWindowPlan]:
    """Downsample uncached frame indices symmetrically if active bytes exceed budget."""
    bytes_per_frame = tile_size_px * tile_size_px * 3 + arena_size_px * arena_size_px
    total_bytes = sum(len(p.frame_indices) * bytes_per_frame for p in plans)
    if total_bytes <= max_buffer_bytes or bytes_per_frame <= 0 or not plans:
        return plans

    max_total_frames = max(len(plans), max_buffer_bytes // bytes_per_frame)
    cur_total_frames = sum(len(p.frame_indices) for p in plans)
    step = max(2, math.ceil(cur_total_frames / float(max_total_frames)))
    while (
        sum(max(1, math.ceil(len(p.frame_indices) / float(step))) for p in plans) * bytes_per_frame
        > max_buffer_bytes
    ):
        if all(math.ceil(len(p.frame_indices) / float(step)) <= 1 for p in plans):
            break
        step += 1

    adjusted: list[_SampleWindowPlan] = []
    for plan in plans:
        if len(plan.frame_indices) == 0:
            adjusted.append(plan)
            continue
        matches = np.flatnonzero(plan.frame_indices == plan.anchor_frame)
        anchor_pos = (
            int(matches[0])
            if len(matches) > 0
            else int(np.argmin(np.abs(plan.frame_indices - plan.anchor_frame)))
        )
        phase = anchor_pos % step
        idx_sub = plan.frame_indices[phase::step]
        tx_sub = plan.transforms[phase::step]
        if len(idx_sub) == 0:
            idx_sub = plan.frame_indices[anchor_pos : anchor_pos + 1]
            tx_sub = plan.transforms[anchor_pos : anchor_pos + 1]
        adjusted.append(replace(plan, frame_indices=idx_sub, transforms=tx_sub, decimated=True))
    return adjusted


def _make_cache_key(
    sample: ContinuumSample,
    alignment_mode: AlignmentMode,
    sync_mode: TemporalSyncMode,
    cfg: BufferWindowConfig,
    tile_size_px: int,
    arena_size_px: int,
) -> ClipCacheKey:
    """Build immutable ClipCacheKey for a bout and framing configuration."""
    rec = sample.record
    return ClipCacheKey(
        video=rec.video,
        identity=int(rec.identity),
        start_frame=int(rec.start_frame),
        end_frame=int(rec.end_frame),
        alignment_mode=alignment_mode,
        sync_mode=sync_mode,
        pre_ms=round(cfg.pre_seconds * 1000.0),
        post_ms=round(cfg.post_seconds * 1000.0),
        tile_size_px=int(tile_size_px),
        arena_size_px=int(arena_size_px),
    )


def _buffer_from_decoded(
    sample: ContinuumSample,
    frames: DecodedClipFrames,
) -> TileFrameBuffer:
    """Wrap immutable cached frames with the current sample rank and label metadata."""
    updated_sample = replace(
        sample,
        anchor_frame=frames.anchor_frame,
        fps=frames.actual_fps,
        context_start_frame=frames.context_start_frame,
        context_end_frame=frames.context_end_frame,
    )
    return TileFrameBuffer(
        sample=updated_sample,
        egocentric_rgb=frames.egocentric_rgb,
        arena_gray=frames.arena_gray,
        relative_time_sec=frames.relative_time_sec,
        bout_start_sec=frames.bout_start_sec,
        bout_end_sec=frames.bout_end_sec,
        actual_fps=frames.actual_fps,
        alignment_mode=frames.alignment_mode,
        unrotated_fallback=frames.unrotated_fallback,
    )


def _probe_clip_fps(
    project: Project,
    video_name: str,
    *,
    pose: PoseLike | None = None,
    fps_cache: dict[str, float | None] | None = None,
) -> float | None:
    """Resolve true FPS from manifest/video headers, ignoring real ``Pose`` 30-fps defaults."""
    if fps_cache is not None and video_name in fps_cache:
        return fps_cache[video_name]

    probed = probe_video_fps(project, video_name)
    if probed is None and pose is not None and not isinstance(pose, Pose):
        # Test stubs supply synthetic fps on pose objects without backing manifests/videos.
        probed = positive_finite(getattr(pose, "fps", None))
    if fps_cache is not None:
        fps_cache[video_name] = probed
    return probed


def _plan_uncached_windows(
    project: Project,
    uncached_items: Sequence[tuple[int, ContinuumSample, ClipCacheKey]],
    *,
    alignment_mode: AlignmentMode,
    sync_mode: TemporalSyncMode,
    cfg: BufferWindowConfig,
    equalize_window: bool,
    cancel_check: Callable[[], bool] | None,
    fps_cache: dict[str, float | None] | None = None,
) -> list[_SampleWindowPlan]:
    """Stage 1: Sequentially read HDF5 pose files (no concurrent h5py, no VideoReader open)."""
    by_video: dict[str, list[tuple[int, ContinuumSample, ClipCacheKey]]] = defaultdict(list)
    for item in uncached_items:
        by_video[item[1].record.video].append(item)

    plans: list[_SampleWindowPlan] = []
    for video_name, items in by_video.items():
        if cancel_check is not None and cancel_check():
            return []
        try:
            vid_path: Path = project.video_manager.video_path(video_name)
            vid_plans: list[_SampleWindowPlan] = []
            with project.load_pose_est(vid_path) as pose:
                pose_fps = _probe_clip_fps(
                    project,
                    video_name,
                    pose=pose,
                    fps_cache=fps_cache,
                )
                eff_fps = pose_fps if pose_fps is not None else DEFAULT_FPS
                total_frames = max(0, int(getattr(pose, "num_frames", 0)))
                if total_frames == 0:
                    pts_0, _ = pose.get_identity_poses(items[0][1].record.identity)
                    total_frames = len(pts_0)

                for pos, sample, cache_key in items:
                    rec = sample.record
                    anchor_f = compute_peak_motion_frame(
                        pose,
                        rec.identity,
                        rec.start_frame,
                        rec.end_frame,
                        sync_mode=sync_mode,
                        fps=eff_fps,
                    )
                    if equalize_window:
                        frame_indices = _build_uniform_anchor_indices(
                            anchor_f,
                            fps=eff_fps,
                            total_frames=total_frames,
                            cfg=cfg,
                        )
                    else:
                        frame_indices = _build_pre_post_indices(
                            rec.start_frame,
                            rec.end_frame,
                            anchor_f,
                            fps=eff_fps,
                            total_frames=total_frames,
                            cfg=cfg,
                            sync_mode=sync_mode,
                        )
                    body_len_px = resolve_body_length_px(pose, rec.identity, frame_indices)
                    crop_px = max(_MIN_CROP_SIZE_PX, CROP_BODY_LENGTH_MULT * body_len_px)
                    transforms = compute_egocentric_transforms(
                        pose,
                        rec.identity,
                        frame_indices,
                        bout_start_frame=rec.start_frame,
                        bout_end_frame=rec.end_frame,
                        alignment_mode=alignment_mode,
                        crop_size_px=crop_px,
                        anchor_frame=anchor_f,
                    )
                    vid_plans.append(
                        _SampleWindowPlan(
                            sample_pos=pos,
                            sample=sample,
                            cache_key=cache_key,
                            vid_path=vid_path,
                            fps_from_pose=pose_fps,
                            actual_fps=eff_fps,
                            anchor_frame=anchor_f,
                            bout_start_frame=rec.start_frame,
                            bout_end_frame=rec.end_frame,
                            frame_indices=frame_indices,
                            transforms=transforms,
                        )
                    )
        except (PoseOpenError, OSError, ValueError, RuntimeError, KeyError):
            logger.warning(
                "Skipping %d BV clip(s) for %s: failed to open or read pose data",
                len(items),
                video_name,
                exc_info=True,
            )
            continue
        plans.extend(vid_plans)
    return plans


def _decode_video_clips(
    vid_path: Path,
    vid_plans: list[_SampleWindowPlan],
    tile_size_px: int,
    arena_size_px: int,
    alignment_mode: AlignmentMode,
    cancel_check: Callable[[], bool] | None,
) -> list[tuple[_SampleWindowPlan, DecodedClipFrames]]:
    """Stage 2 worker: Decode and warp all planned clips for one video via private VideoReader."""
    if cancel_check is not None and cancel_check():
        return []

    ego_arrays: dict[int, npt.NDArray[np.uint8]] = {}
    arena_arrays: dict[int, npt.NDArray[np.uint8]] = {}
    needed_frames: dict[int, list[tuple[int, int, EgocentricTransform]]] = defaultdict(list)

    try:
        with VideoReader(vid_path) as reader:
            reader_fps = resolve_pose_and_video_fps(None, reader)
            reader_nframes = max(0, int(reader.num_frames))

            valid_plans: list[tuple[_SampleWindowPlan, float, npt.NDArray[np.int32]]] = []
            for plan in vid_plans:
                actual_fps = plan.fps_from_pose if plan.fps_from_pose is not None else reader_fps
                if reader_nframes > 0:
                    keep_mask = plan.frame_indices < reader_nframes
                    f_idx = plan.frame_indices[keep_mask]
                    tx_list = [
                        tx for tx, keep in zip(plan.transforms, keep_mask, strict=True) if keep
                    ]
                else:
                    f_idx = plan.frame_indices
                    tx_list = plan.transforms

                n_t = len(f_idx)
                ego_arrays[plan.sample_pos] = np.full(
                    (n_t, tile_size_px, tile_size_px, 3), np.uint8(43), dtype=np.uint8
                )
                arena_arrays[plan.sample_pos] = np.full(
                    (n_t, arena_size_px, arena_size_px), np.uint8(43), dtype=np.uint8
                )
                for t_idx, frame_num in enumerate(f_idx):
                    needed_frames[int(frame_num)].append((plan.sample_pos, t_idx, tx_list[t_idx]))
                valid_plans.append((plan, actual_fps, f_idx))

            cur_frame = -1
            for target_f in sorted(needed_frames):
                if cancel_check is not None and cancel_check():
                    return []
                if cur_frame < 0 or target_f > cur_frame + 16 or target_f < cur_frame:
                    if not reader.seek(target_f):
                        continue
                    cur_frame = target_f
                while cur_frame < target_f:
                    skip = reader.load_next_frame()
                    if skip["data"] is None:
                        cur_frame = reader.num_frames
                        break
                    cur_frame = int(skip["index"]) + 1
                frame_dict = reader.load_next_frame()
                if frame_dict["data"] is None:
                    continue
                cur_frame = int(frame_dict["index"]) + 1
                frame_bgr = np.asarray(frame_dict["data"], dtype=np.uint8)
                for sample_pos, t_idx, tx in needed_frames[target_f]:
                    ego_arrays[sample_pos][t_idx] = warp_frame_egocentric(
                        frame_bgr, tx, tile_size_px
                    )
                    arena_arrays[sample_pos][t_idx] = warp_frame_arena_gray(
                        frame_bgr, tx, arena_size_px
                    )
    except (OSError, ValueError, RuntimeError):
        logger.warning(
            "Skipping %d BV clip(s) for %s: failed to decode video",
            len(vid_plans),
            vid_path.name,
            exc_info=True,
        )
        return []

    results: list[tuple[_SampleWindowPlan, DecodedClipFrames]] = []
    for plan, actual_fps, f_idx in valid_plans:
        rel_sec = (f_idx.astype(np.float64) - float(plan.anchor_frame)) / actual_fps
        unrot = any(t.unrotated_fallback for t in plan.transforms) if plan.transforms else True
        decoded = DecodedClipFrames(
            egocentric_rgb=ego_arrays[plan.sample_pos],
            arena_gray=arena_arrays[plan.sample_pos],
            relative_time_sec=rel_sec,
            bout_start_sec=(plan.bout_start_frame - plan.anchor_frame) / actual_fps,
            bout_end_sec=(plan.bout_end_frame - plan.anchor_frame) / actual_fps,
            actual_fps=actual_fps,
            anchor_frame=plan.anchor_frame,
            context_start_frame=int(f_idx[0]) if len(f_idx) else plan.anchor_frame,
            context_end_frame=int(f_idx[-1]) if len(f_idx) else plan.anchor_frame,
            alignment_mode=alignment_mode,
            unrotated_fallback=unrot,
        )
        results.append((plan, decoded))
    return results


def _run_decode_batches(
    vid_tasks: list[tuple[Path, list[_SampleWindowPlan]]],
    *,
    n_workers: int,
    eff_tile: int,
    eff_arena: int,
    alignment_mode: AlignmentMode,
    total_count: int,
    clip_cache: ClipBufferCache | None,
    buffers_by_pos: dict[int, TileFrameBuffer],
    on_batch_ready: Callable[[int, int, list[TileFrameBuffer]], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> bool:
    """Decode planned video batches and emit streaming progress per completed video."""

    def _consume(group: list[tuple[_SampleWindowPlan, DecodedClipFrames]]) -> bool:
        """Cache decoded clips, store buffers, and emit incremental batch updates."""
        if cancel_check is not None and cancel_check():
            return False
        batch_bufs: list[TileFrameBuffer] = []
        for plan, decoded in group:
            if clip_cache is not None and not plan.decimated:
                clip_cache.put(plan.cache_key, decoded)
            buf = _buffer_from_decoded(plan.sample, decoded)
            buffers_by_pos[plan.sample_pos] = buf
            batch_bufs.append(buf)
        if on_batch_ready is not None and batch_bufs:
            on_batch_ready(len(buffers_by_pos), total_count, batch_bufs)
        return True

    if n_workers <= 1:
        for vpath, vp in vid_tasks:
            grp = _decode_video_clips(vpath, vp, eff_tile, eff_arena, alignment_mode, cancel_check)
            if not _consume(grp):
                return False
        return True

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [
            pool.submit(
                _decode_video_clips,
                vpath,
                vp,
                eff_tile,
                eff_arena,
                alignment_mode,
                cancel_check,
            )
            for vpath, vp in vid_tasks
        ]
        for fut in as_completed(futures):
            if not _consume(fut.result()):
                return False
    return True


def _resolve_samples_with_true_fps(
    project: Project,
    samples: Sequence[ContinuumSample],
    clip_cache: ClipBufferCache | None,
    cancel_check: Callable[[], bool] | None,
    *,
    fps_cache: dict[str, float | None] | None = None,
) -> list[ContinuumSample]:
    """Read actual per-video FPS from cache, pose manifest, or video header before equalizing."""
    fps_by_video: dict[str, float] = {}
    for sample in samples:
        vid = sample.record.video
        if vid in fps_by_video:
            continue
        if clip_cache is not None:
            cached_fps = clip_cache.get_cached_video_fps(vid)
            if cached_fps is not None:
                fps_by_video[vid] = cached_fps
                continue
        if cancel_check is not None and cancel_check():
            return list(samples)
        probed = _probe_clip_fps(project, vid, fps_cache=fps_cache)
        if probed is None:
            try:
                vid_path = project.video_manager.video_path(vid)
                with project.load_pose_est(vid_path) as pose:
                    if not isinstance(pose, Pose):
                        probed = positive_finite(getattr(pose, "fps", None))
            except (PoseOpenError, OSError, ValueError, RuntimeError, KeyError):
                logger.debug("Could not read fallback pose fps for %s", vid, exc_info=True)
        if probed is not None:
            if fps_cache is not None:
                fps_cache[vid] = probed
            fps_by_video[vid] = probed
        else:
            fps_by_video[vid] = positive_finite(sample.fps) or DEFAULT_FPS
    return [replace(s, fps=fps_by_video.get(s.record.video, s.fps)) for s in samples]


def _collect_cached_hits(
    samples: Sequence[ContinuumSample],
    *,
    alignment_mode: AlignmentMode,
    sync_mode: TemporalSyncMode,
    eff_cfg: BufferWindowConfig,
    eff_tile: int,
    eff_arena: int,
    equalize_window: bool,
    clip_cache: ClipBufferCache | None,
) -> tuple[dict[int, TileFrameBuffer], list[tuple[int, ContinuumSample, ClipCacheKey]], int]:
    """Lookup already-decoded frames in ``clip_cache`` and gather uncached items."""
    buffers_by_pos: dict[int, TileFrameBuffer] = {}
    uncached_items: list[tuple[int, ContinuumSample, ClipCacheKey]] = []
    cached_bytes = 0
    for pos, sample in enumerate(samples):
        key = _make_cache_key(sample, alignment_mode, sync_mode, eff_cfg, eff_tile, eff_arena)
        hit: DecodedClipFrames | None = None
        if clip_cache is not None:
            if equalize_window:
                hit = clip_cache.get_covering(
                    key,
                    target_pre_sec=eff_cfg.pre_seconds,
                    target_post_sec=eff_cfg.post_seconds,
                )
            else:
                hit = clip_cache.get(key)
        if hit is not None:
            buffers_by_pos[pos] = _buffer_from_decoded(sample, hit)
            cached_bytes += hit.nbytes
        else:
            uncached_items.append((pos, sample, key))
    return buffers_by_pos, uncached_items, cached_bytes


def extract_tile_buffers(
    project: Project,
    samples: Sequence[ContinuumSample],
    *,
    alignment_mode: AlignmentMode = "onset_12h",
    sync_mode: TemporalSyncMode = "onset",
    window_config: BufferWindowConfig | None = None,
    context_seconds: float | None = None,
    tile_size_px: int | None = None,
    arena_size_px: int | None = None,
    max_buffer_bytes: int = MAX_BUFFER_BYTES,
    clip_cache: ClipBufferCache | None = None,
    equalize_window: bool = False,
    on_batch_ready: Callable[[int, int, list[TileFrameBuffer]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[TileFrameBuffer]:
    """Extract aligned egocentric RGB and grayscale arena buffers with optional LRU caching.

    Uses a thread-safe 2-stage pipeline: serialized HDF5 pose planning first, followed
    by bounded OpenCV-only parallel video decoding across distinct video files.

    Args:
        project: Active JABS ``Project`` instance.
        samples: Selected ``ContinuumSample`` list.
        alignment_mode: ``"onset_12h"`` (locked onset orientation) or ``"spine_locked"``.
        sync_mode: Temporal alignment anchor (``"peak_motion"`` or ``"onset"``).
        window_config: Optional pre/post buffer duration configuration in seconds.
        context_seconds: Legacy symmetric pre/post fallback used if ``window_config`` is None.
        tile_size_px: Output square egocentric tile resolution (adaptive when ``None``).
        arena_size_px: Output square grayscale arena-peek resolution (adaptive when ``None``).
        max_buffer_bytes: Maximum combined RGB + grayscale RAM allocation across active tiles.
        clip_cache: Optional ``ClipBufferCache`` reused across layout or class changes.
        equalize_window: When True, extract uniform anchor-centered spans across all tiles
            using actual per-video pose FPS so short clips never freeze at loop boundaries.
        on_batch_ready: Optional streaming callback receiving ``(done_count, total_count, batch)``
            whenever cached items or a decoded video group completes.
        cancel_check: Optional zero-argument callable returning ``True`` to abort early.

    Returns:
        List of ``TileFrameBuffer`` items ordered identically to ``samples``. Returns an
        empty list if ``samples`` is empty or ``cancel_check`` triggers.
    """
    if not samples:
        return []

    cfg = _effective_window_config(window_config, context_seconds)
    fps_cache: dict[str, float | None] = {}
    eff_samples: Sequence[ContinuumSample] = samples
    if equalize_window:
        eff_samples = _resolve_samples_with_true_fps(
            project, samples, clip_cache, cancel_check, fps_cache=fps_cache
        )
        eff_cfg = _resolve_equalized_window(eff_samples, cfg, sync_mode)
    else:
        eff_cfg = cfg

    default_tile, default_arena = resolve_adaptive_tile_sizes(len(eff_samples))
    eff_tile = int(tile_size_px) if tile_size_px is not None else default_tile
    eff_arena = int(arena_size_px) if arena_size_px is not None else default_arena

    buffers_by_pos, uncached_items, cached_bytes = _collect_cached_hits(
        eff_samples,
        alignment_mode=alignment_mode,
        sync_mode=sync_mode,
        eff_cfg=eff_cfg,
        eff_tile=eff_tile,
        eff_arena=eff_arena,
        equalize_window=equalize_window,
        clip_cache=clip_cache,
    )
    if on_batch_ready is not None and buffers_by_pos:
        on_batch_ready(len(buffers_by_pos), len(eff_samples), list(buffers_by_pos.values()))

    if not uncached_items:
        return [buffers_by_pos[pos] for pos in range(len(eff_samples)) if pos in buffers_by_pos]

    plans = _plan_uncached_windows(
        project,
        uncached_items,
        alignment_mode=alignment_mode,
        sync_mode=sync_mode,
        cfg=eff_cfg,
        equalize_window=equalize_window,
        cancel_check=cancel_check,
        fps_cache=fps_cache,
    )
    if cancel_check is not None and cancel_check():
        return []
    if not plans:
        return [buffers_by_pos[pos] for pos in range(len(eff_samples)) if pos in buffers_by_pos]

    remaining_budget = max(
        len(plans) * (eff_tile * eff_tile * 3 + eff_arena * eff_arena),
        max_buffer_bytes - cached_bytes,
    )
    plans = _enforce_buffer_budget(plans, eff_tile, eff_arena, remaining_budget)

    plans_by_video: dict[str, list[_SampleWindowPlan]] = defaultdict(list)
    for plan in plans:
        plans_by_video[plan.sample.record.video].append(plan)

    n_workers = min(_MAX_DECODE_WORKERS, len(plans_by_video), max(1, (os.cpu_count() or 4) // 2))
    vid_tasks = [(vid_plans[0].vid_path, vid_plans) for vid_plans in plans_by_video.values()]
    ok = _run_decode_batches(
        vid_tasks,
        n_workers=n_workers,
        eff_tile=eff_tile,
        eff_arena=eff_arena,
        alignment_mode=alignment_mode,
        total_count=len(eff_samples),
        clip_cache=clip_cache,
        buffers_by_pos=buffers_by_pos,
        on_batch_ready=on_batch_ready,
        cancel_check=cancel_check,
    )
    if not ok:
        return []

    logger.debug(
        "Extracted %d tile buffers (%d cached, %d decoded)",
        len(buffers_by_pos),
        len(eff_samples) - len(uncached_items),
        len(uncached_items),
    )
    return [buffers_by_pos[pos] for pos in range(len(eff_samples)) if pos in buffers_by_pos]
