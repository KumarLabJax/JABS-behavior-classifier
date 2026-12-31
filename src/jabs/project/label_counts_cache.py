"""A cache of label counts for projects in label format 2, so opening a project is fast.

A format 2 label file stores each label once, unmasked. The counts that enable training
leave out frames where the identity is missing, which needs the pose file's identity mask.
Opening every pose file whenever the project opens would be slow, so the counts are cached
in ``jabs/cache/label_counts.json``, keyed by the label file's version token, the pose
file's ``stat`` token (with the converter's revision for a legacy pose file) and the label
filter. A video's pose files are opened again only when one of those changes.

The cache is an optimization only: a missing, unreadable or mismatched cache is rebuilt,
and a failed write is logged and ignored.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from jabs.io._atomic import write_json
from jabs.io.labels import LabelFilter, TrackLabelCounts

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2

CountsByBehavior = dict[str, dict[int, TrackLabelCounts]]
"""Counts keyed by behavior, then identity."""


def filter_key(label_filter: LabelFilter | None) -> str:
    """Return a stable string for a label filter, for use in a cache key."""
    data = {} if label_filter is None else label_filter.to_dict()
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


class LabelCountsCache:
    """Cached label counts per video.

    Safe to use from several threads: BALE counts labels in its background workers while the
    main window counts them after an edit.

    Args:
        path: The cache file, or None to keep the cache in memory only.
        read_only: Never write the cache file.
    """

    def __init__(self, path: Path | None, *, read_only: bool = False) -> None:
        self._path = path
        self._read_only = read_only
        self._entries: dict[str, dict[str, Any]] | None = None
        self._dirty = False
        self._batch_depth = 0
        # reentrant, since storing counts also writes the file
        self._lock = threading.RLock()

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the lock: update-pose sends whole projects to worker processes."""
        with self._lock:
            state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Give the copy a lock of its own."""
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def _load(self) -> dict[str, dict[str, Any]]:
        """Read the cache file once. The caller holds the lock."""
        if self._entries is not None:
            return self._entries
        self._entries = {}
        if self._path is None or not self._path.exists():
            return self._entries
        try:
            with self._path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            logger.warning("Could not read the label counts cache %s; rebuilding it", self._path)
            return self._entries
        if isinstance(data, dict) and data.get("schema") == SCHEMA_VERSION:
            videos = data.get("videos")
            if isinstance(videos, dict):
                self._entries = videos
        return self._entries

    def get(
        self, video: str, labels_version: str, pose_token: str, label_filter: LabelFilter | None
    ) -> CountsByBehavior | None:
        """Return a video's cached counts, or None if they are missing or out of date."""
        with self._lock:
            entry = self._load().get(video)
            if (
                not isinstance(entry, dict)
                or entry.get("labels") != labels_version
                or entry.get("pose") != pose_token
            ):
                return None
            by_filter = entry.get("filters")
            counts = (
                by_filter.get(filter_key(label_filter)) if isinstance(by_filter, dict) else None
            )
            if not isinstance(counts, dict):
                return None
            try:
                return {
                    behavior: {
                        int(identity): TrackLabelCounts.from_list(values)
                        for identity, values in by_identity.items()
                    }
                    for behavior, by_identity in counts.items()
                }
            except (TypeError, ValueError, AttributeError):
                return None

    def mismatch(self, video: str) -> str | None:
        """Return why the labels a video's counts are for don't fit its pose, or None.

        Only valid right after :meth:`get` returned the video's counts.
        """
        with self._lock:
            reason = self._load()[video].get("mismatch")
        return reason if isinstance(reason, str) else None

    def put(
        self,
        video: str,
        labels_version: str,
        pose_token: str,
        label_filter: LabelFilter | None,
        counts: CountsByBehavior,
        mismatch: str | None = None,
    ) -> None:
        """Store a video's counts, and write the file unless a batch is open.

        ``mismatch`` is why the labels don't fit the pose, or None if they do.
        """
        with self._lock:
            entries = self._load()
            entry = entries.get(video)
            if (
                not isinstance(entry, dict)
                or entry.get("labels") != labels_version
                or entry.get("pose") != pose_token
            ):
                entry = {
                    "labels": labels_version,
                    "pose": pose_token,
                    "mismatch": mismatch,
                    "filters": {},
                }
                entries[video] = entry
            entry["filters"][filter_key(label_filter)] = {
                behavior: {str(identity): c.to_list() for identity, c in by_identity.items()}
                for behavior, by_identity in counts.items()
            }
            self._dirty = True
            if self._batch_depth == 0:
                self.flush()

    def __enter__(self) -> LabelCountsCache:
        """Defer writing the file until the batch ends."""
        with self._lock:
            self._batch_depth += 1
        return self

    def __exit__(self, *exc: object) -> None:
        """End a batch, writing the file if anything changed."""
        with self._lock:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                self.flush()

    def flush(self) -> None:
        """Write the cache file if anything changed."""
        with self._lock:
            if not self._dirty or self._path is None or self._read_only:
                return
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                write_json(self._path, {"schema": SCHEMA_VERSION, "videos": self._load()})
                self._dirty = False
            except OSError:
                logger.warning(
                    "Could not write the label counts cache %s", self._path, exc_info=True
                )
