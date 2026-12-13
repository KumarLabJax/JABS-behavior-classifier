"""Instance-owned LRU cache for decoded Bout Continuum clip frames."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import numpy as np

from .models import ClipCacheKey, DecodedClipFrames

logger = logging.getLogger(__name__)
DEFAULT_CLIP_CACHE_MAX_BYTES: int = 256 * 1024 * 1024


class ClipBufferCache:
    """Thread-safe, byte-bounded LRU cache storing immutable decoded bout pixels."""

    def __init__(self, max_bytes: int = DEFAULT_CLIP_CACHE_MAX_BYTES) -> None:
        """Initialize an empty clip buffer cache.

        Args:
            max_bytes: Maximum total byte footprint retained before LRU eviction.
        """
        self._max_bytes = max(1, int(max_bytes))
        self._size_bytes = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[ClipCacheKey, DecodedClipFrames] = OrderedDict()
        self._video_fps: dict[str, float] = {}

    @property
    def max_bytes(self) -> int:
        """Configured maximum cache byte capacity."""
        return self._max_bytes

    @property
    def size_bytes(self) -> int:
        """Current cached payload footprint in bytes."""
        with self._lock:
            return self._size_bytes

    @property
    def entry_count(self) -> int:
        """Current number of cached bout clips."""
        with self._lock:
            return len(self._entries)

    def get(self, key: ClipCacheKey) -> DecodedClipFrames | None:
        """Fetch cached decoded frames for ``key``, refreshing LRU recency.

        Args:
            key: Immutable ``ClipCacheKey`` identifying clip geometry and framing.

        Returns:
            ``DecodedClipFrames`` if present, else ``None``.
        """
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
            return hit

    def get_covering(
        self,
        key: ClipCacheKey,
        *,
        target_pre_sec: float,
        target_post_sec: float,
    ) -> DecodedClipFrames | None:
        """Return exact cache hit or slice a narrower window from a wider cached superset.

        Args:
            key: Requested ``ClipCacheKey``.
            target_pre_sec: Required pre-anchor seconds.
            target_post_sec: Required post-anchor seconds.

        Returns:
            Matching or sliced ``DecodedClipFrames``, or ``None`` if no cached superset
            covers ``[-target_pre_sec, +target_post_sec]``.
        """
        with self._lock:
            exact = self._entries.get(key)
            if exact is not None:
                self._entries.move_to_end(key)
                return exact

            for cand_key, cand in reversed(self._entries.items()):
                if (
                    cand_key.video != key.video
                    or cand_key.identity != key.identity
                    or cand_key.start_frame != key.start_frame
                    or cand_key.end_frame != key.end_frame
                    or cand_key.alignment_mode != key.alignment_mode
                    or cand_key.sync_mode != key.sync_mode
                    or cand_key.tile_size_px != key.tile_size_px
                    or cand_key.arena_size_px != key.arena_size_px
                ):
                    continue
                rel = cand.relative_time_sec
                if len(rel) == 0:
                    continue
                half_frame = 0.6 / max(cand.actual_fps, 1.0)
                if (
                    float(rel[0]) <= -float(target_pre_sec) + half_frame
                    and float(rel[-1]) >= float(target_post_sec) - half_frame
                ):
                    self._entries.move_to_end(cand_key)
                    lo_idx = int(
                        np.searchsorted(rel, -float(target_pre_sec) - half_frame, side="left")
                    )
                    hi_idx = (
                        int(
                            np.searchsorted(rel, float(target_post_sec) + half_frame, side="right")
                        )
                        - 1
                    )
                    lo_idx = max(0, min(lo_idx, len(rel) - 1))
                    hi_idx = max(lo_idx, min(hi_idx, len(rel) - 1))
                    sub_rel = np.ascontiguousarray(rel[lo_idx : hi_idx + 1])
                    ctx_lo = round(cand.anchor_frame + float(sub_rel[0]) * cand.actual_fps)
                    ctx_hi = round(cand.anchor_frame + float(sub_rel[-1]) * cand.actual_fps)
                    return DecodedClipFrames(
                        egocentric_rgb=np.ascontiguousarray(
                            cand.egocentric_rgb[lo_idx : hi_idx + 1]
                        ),
                        arena_gray=np.ascontiguousarray(cand.arena_gray[lo_idx : hi_idx + 1]),
                        relative_time_sec=sub_rel,
                        bout_start_sec=cand.bout_start_sec,
                        bout_end_sec=cand.bout_end_sec,
                        actual_fps=cand.actual_fps,
                        anchor_frame=cand.anchor_frame,
                        context_start_frame=ctx_lo,
                        context_end_frame=ctx_hi,
                        alignment_mode=cand.alignment_mode,
                        unrotated_fallback=cand.unrotated_fallback,
                    )
            return None

    def get_cached_video_fps(self, video: str) -> float | None:
        """Return known true FPS for ``video`` from prior cache insertions, if any.

        Args:
            video: Video filename key matching ``ClipCacheKey.video``.

        Returns:
            Positive float FPS if previously cached, otherwise ``None``.
        """
        with self._lock:
            return self._video_fps.get(video)

    def put(self, key: ClipCacheKey, frames: DecodedClipFrames) -> None:
        """Insert or replace decoded frames for ``key``, evicting oldest entries if needed.

        Entries whose individual byte size exceeds ``max_bytes`` are skipped cleanly.

        Args:
            key: Immutable ``ClipCacheKey`` identifying clip geometry and framing.
            frames: Immutable ``DecodedClipFrames`` pixel and timing payload.
        """
        item_bytes = int(frames.nbytes)
        with self._lock:
            if frames.actual_fps > 0.0:
                self._video_fps[key.video] = float(frames.actual_fps)
            if item_bytes > self._max_bytes:
                return

            existing = self._entries.pop(key, None)
            if existing is not None:
                self._size_bytes -= existing.nbytes

            while self._entries and (self._size_bytes + item_bytes > self._max_bytes):
                _, evicted = self._entries.popitem(last=False)
                self._size_bytes -= evicted.nbytes

            self._entries[key] = frames
            self._size_bytes += item_bytes

    def clear(self) -> None:
        """Drop all cached frame buffers and reset byte accounting."""
        with self._lock:
            self._entries.clear()
            self._video_fps.clear()
            self._size_bytes = 0
