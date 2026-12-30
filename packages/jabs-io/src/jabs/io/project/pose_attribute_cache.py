"""Persistent cache of per-video pose attributes to skip the load-time pose scan.

The project-load scan reads a handful of small, intrinsic attributes from every
pose file's metadata (frame count, identity count, static objects, lixit
keypoint count, cm-per-pixel flag, capabilities). Those values change only
when the pose file itself changes, so they are cached in
``jabs/cache/pose_attribute_cache.json`` keyed by video filename and gated by a
cheap ``stat`` token of the pose file. A subsequent load then rescans only the
videos whose pose file is new or changed.

The cache is an optimization only: a missing, unreadable, or schema-mismatched
cache simply triggers a full rescan, and a failed write is logged and ignored.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jabs.core.enums import PoseCapability

logger = logging.getLogger(__name__)

# Bump when the cached entry schema changes, or when the meaning of an entry's
# contents changes, so stale caches are ignored wholesale.
# 2: an empty static_objects/lixit dataset is no longer reported as a usable
#    "lixit" static object, so entries written by version 1 can name a lixit the
#    pose readers drop.
# 3: entries carry the file's capabilities, and are written for unified pose
#    files too, from a metadata-only scan.
# 4: entries for legacy pose files may carry ``source_hash``, the file's hash
#    when it had the entry's token, so opening a project does not re-hash an
#    unchanged legacy file whose conversion exists.
# 5: SOCIAL follows the pose format (a pose_est_v3+ file, or a unified file
#    with room for more than one animal), not the identity count, so entries
#    written by version 4 can lack SOCIAL for a one-mouse v3+ file.
SCHEMA_VERSION = 5


def pose_token(pose_path: Path) -> str:
    """Return a cheap change-detection token for a pose file.

    Uses a single ``stat`` (size and modification time) rather than opening or
    hashing the file, so computing the token stays far cheaper than the scan it
    guards.

    Args:
        pose_path: Path to the pose HDF5 file.

    Returns:
        A ``"<size>:<mtime_ns>"`` token string.
    """
    st = pose_path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def load(cache_path: Path | None) -> dict[str, dict]:
    """Load the per-video attribute map from the cache file.

    Args:
        cache_path: Path to the cache JSON file, or ``None`` when caching is
            disabled (``use_cache=False``).

    Returns:
        Mapping of video filename to its cached entry. Returns an empty mapping
        when caching is disabled, or the file is missing, unreadable, or written
        by a different schema version.
    """
    if cache_path is None or not cache_path.exists():
        return {}
    try:
        with cache_path.open("r") as f:
            data = json.load(f)
    except (OSError, ValueError):
        logger.warning("Could not read pose attribute cache %s; rescanning", cache_path)
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        return {}
    videos = data.get("videos")
    return videos if isinstance(videos, dict) else {}


def save(cache_path: Path | None, videos: dict[str, dict]) -> None:
    """Atomically write the per-video attribute map to the cache file.

    A write failure is logged and swallowed: the cache is an optimization, so
    failing to persist it must never break project loading.

    Args:
        cache_path: Path to the cache JSON file, or ``None`` when caching is
            disabled (in which case this is a no-op).
        videos: Mapping of video filename to its cached entry.
    """
    if cache_path is None:
        return
    payload = {"schema_version": SCHEMA_VERSION, "videos": videos}
    tmp = cache_path.with_suffix(".json.tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        tmp.replace(cache_path)
    except OSError:
        logger.warning("Could not write pose attribute cache %s", cache_path, exc_info=True)


def _is_int(value: object) -> bool:
    """Return True for a genuine int (JSON bools are ints in Python; reject them)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_str_list(value: object) -> bool:
    """Return True for a list whose every element is a string."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


_CAPABILITY_VALUES = frozenset(c.value for c in PoseCapability)

# Pose-derived fields cached per video, mapped to a predicate validating the
# cached value's type. An entry is trusted only when it carries a matching token
# and pose filename plus every field present with the expected type; a
# parseable-but-malformed entry (e.g. a hand-edited or corrupted cache) is
# treated as a miss and rescanned.
_FIELD_VALIDATORS: dict[str, Callable[[object], bool]] = {
    "hdf5_frame_count": _is_int,
    "identity_count": _is_int,
    "static_objects": _is_str_list,
    "lixit_keypoints": _is_int,
    "has_cm_per_pixel": lambda value: isinstance(value, bool),
    "capabilities": lambda value: (
        _is_str_list(value) and all(item in _CAPABILITY_VALUES for item in value)
    ),
}


def entry_matches(entry: object, token: str, pose_file: str) -> bool:
    """Return True when a cache entry is usable for a video's current pose file.

    Validates field types as well as presence so a parseable-but-malformed entry
    is treated as a miss (triggering a rescan) rather than reconstructed into
    wrong metadata or a reconstruction-time error.

    Args:
        entry: The video's entry from :func:`load`, or None if it has none.
        token: The pose file's current :func:`pose_token`.
        pose_file: The pose file's name.

    Returns:
        True if the entry was written for this pose file as it is now and holds
        every field with the expected type.
    """
    return (
        isinstance(entry, dict)
        and entry.get("token") == token
        and entry.get("pose_file") == pose_file
        and all(
            field in entry and validator(entry[field])
            for field, validator in _FIELD_VALIDATORS.items()
        )
    )


@dataclass(frozen=True, kw_only=True)
class PoseAttributes:
    """The attributes of a pose file that the cache records.

    Attributes:
        frame_count: Number of frames in the pose file.
        identity_count: Number of identities in the pose file.
        static_objects: Names of the static objects the pose file locates.
        lixit_keypoints: Number of keypoints per lixit, or 0 without one.
        has_cm_per_pixel: Whether the pose file records a cm-per-pixel scale.
        capabilities: The features the pose file supports.
    """

    frame_count: int
    identity_count: int
    static_objects: tuple[str, ...]
    lixit_keypoints: int
    has_cm_per_pixel: bool
    capabilities: frozenset[PoseCapability]

    @classmethod
    def from_entry(cls, entry: Mapping[str, Any]) -> PoseAttributes:
        """Read the attributes from a cache entry that :func:`entry_matches` accepted.

        Args:
            entry: The cache entry.

        Returns:
            The attributes the entry records.
        """
        return cls(
            frame_count=entry["hdf5_frame_count"],
            identity_count=entry["identity_count"],
            static_objects=tuple(entry["static_objects"]),
            lixit_keypoints=entry["lixit_keypoints"],
            has_cm_per_pixel=entry["has_cm_per_pixel"],
            capabilities=frozenset(PoseCapability(c) for c in entry["capabilities"]),
        )


def current_attributes(
    cache_path: Path | None, pose_files: Mapping[str, Path]
) -> dict[str, PoseAttributes]:
    """Read the cached attributes of the pose files the cache still describes.

    Reads the cache file and takes one ``stat`` of each pose file. No pose file is
    opened and nothing is written.

    Args:
        cache_path: Path to the cache file, or None when the project has no cache.
        pose_files: Each video's pose file, keyed by video file name.

    Returns:
        The attributes of each video whose entry matches its pose file as it is now.
        A video with no entry, a stale or malformed entry, or a pose file that cannot
        be read is left out.
    """
    cached = load(cache_path)
    attributes: dict[str, PoseAttributes] = {}
    for video, pose_path in pose_files.items():
        try:
            token = pose_token(pose_path)
        except OSError:
            continue
        entry = cached.get(video)
        if entry_matches(entry, token, pose_path.name):
            attributes[video] = PoseAttributes.from_entry(entry)
    return attributes
