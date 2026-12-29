"""Read-only access to cached per-frame features.

``load_cached_per_frame`` is the one place that decides whether an identity's per-frame
cache can be used, and which of its columns a behavior's settings keep. It never computes
features and never changes the cache: ``IdentityFeatures`` recomputes when it reports a
miss, BALE reports the miss to the user.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jabs.core.enums import CacheFormat
from jabs.core.exceptions import (
    DistanceScaleException,
    FeatureVersionException,
    PoseHashException,
)
from jabs.core.types import PerFrameCacheData
from jabs.io.feature_cache import detect_cache_format, inspect_identity_cache, per_frame_files
from jabs.io.feature_cache.base import FeatureCacheReader
from jabs.io.feature_cache.hdf5 import HDF5FeatureCacheReader
from jabs.io.feature_cache.parquet import ParquetFeatureCacheReader

from .feature_settings import (
    POINT_MASK_MODULE,
    disabled_modules,
    has_social_columns,
    module_of,
)

logger = logging.getLogger(__name__)

_STALE_REASONS: dict[type[Exception], str] = {
    FeatureVersionException: "computed by another feature version",
    PoseHashException: "computed from another pose file or pose conversion",
    DistanceScaleException: "computed with another distance scale",
}


class CacheStatus(enum.Enum):
    """Whether a per-frame cache can be used, and if not, why."""

    OK = "ok"
    MISSING = "missing"
    STALE = "stale"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class PoseParams:
    """The pose a cache must have been computed from.

    Attributes:
        pose_hash: Hash of the pose file.
        distance_scale_factor: Centimeters per pixel, or None for features in pixels.
        converter_revision: Converter revision of a converted legacy pose file, or None
            for a unified one.
    """

    pose_hash: str
    distance_scale_factor: float | None = None
    converter_revision: int | None = None


@dataclass(frozen=True)
class CacheExpectation:
    """What a cache must match to be used.

    Attributes:
        feature_version: The current ``FEATURE_VERSION``.
        pose: The pose the features are wanted for, or None when it is unknown, which
            accepts a cache computed from any pose.
        require_social: Whether the cache must hold social features. They are left out of
            a one-mouse video's cache when the settings it was computed with turn them
            off, which makes that cache stale for a behavior that uses them.
    """

    feature_version: int
    pose: PoseParams | None
    require_social: bool = False


@dataclass(frozen=True)
class PerFrameCacheResult:
    """Outcome of ``load_cached_per_frame``.

    Attributes:
        status: Whether the cache could be used.
        data: The features the settings keep, without the auxiliary arrays, or None unless
            ``status`` is ``OK``.
        reason: Why the cache could not be used, for log messages.
        error: The exception behind ``reason``, if there was one.
    """

    status: CacheStatus
    data: PerFrameCacheData | None = None
    reason: str = ""
    error: Exception | None = None


def make_cache_reader(
    cache_format: CacheFormat, feature_version: int, pose: PoseParams
) -> FeatureCacheReader:
    """Return a reader for ``cache_format`` that validates against the given values.

    Args:
        cache_format: Storage format of the cache.
        feature_version: The current ``FEATURE_VERSION``.
        pose: The pose the cache must have been computed from.

    Raises:
        NotImplementedError: If there is no reader for ``cache_format``.
    """
    reader_class: type[FeatureCacheReader]
    match cache_format:
        case CacheFormat.PARQUET:
            reader_class = ParquetFeatureCacheReader
        case CacheFormat.HDF5:
            reader_class = HDF5FeatureCacheReader
        case _:
            raise NotImplementedError(f"Unsupported cache format: {cache_format}")
    return reader_class(
        feature_version, pose.pose_hash, pose.distance_scale_factor, pose.converter_revision
    )


def load_cached_per_frame(
    identity_dir: Path,
    expected: CacheExpectation,
    settings: Mapping[str, Any] | None = None,
    *,
    include_point_mask: bool = True,
) -> PerFrameCacheResult:
    """Load one identity's cached per-frame features, or report why they can't be used.

    Args:
        identity_dir: The identity's cache directory.
        expected: What the cache must match.
        settings: Behavior settings that choose which features to read; None reads them
            all. Columns left out are not read from disk.
        include_point_mask: Whether to read the keypoint-validity columns, which are
            features to a classifier but not measurements.

    Returns:
        The features, or the reason there are none.
    """
    cache_format = detect_cache_format(identity_dir)
    if cache_format is None:
        # a Parquet write that was interrupted before its metadata.json leaves files behind
        if any(
            path.exists() for fmt in CacheFormat for path in per_frame_files(identity_dir, fmt)
        ):
            return PerFrameCacheResult(CacheStatus.UNREADABLE, reason="incomplete cache files")
        return PerFrameCacheResult(CacheStatus.MISSING, reason="no cache")
    if not all(path.exists() for path in per_frame_files(identity_dir, cache_format)):
        return PerFrameCacheResult(CacheStatus.MISSING, reason="no per-frame features")

    pose = expected.pose if expected.pose is not None else _recorded_pose(identity_dir)
    if pose is None:
        return PerFrameCacheResult(CacheStatus.UNREADABLE, reason="unreadable metadata")

    excluded = disabled_modules(settings)
    if not include_point_mask:
        excluded |= {POINT_MASK_MODULE}
    cached_columns: list[str] = []

    def select(columns: list[str]) -> list[str]:
        """Keep the columns the settings use, noting every column the cache holds."""
        cached_columns.extend(columns)
        if expected.require_social and not has_social_columns(columns):
            return []  # the cache is stale, so don't spend time reading its features
        return [column for column in columns if module_of(column) not in excluded]

    reader = make_cache_reader(cache_format, expected.feature_version, pose)
    try:
        data = reader.read_per_frame(identity_dir, select, include_auxiliary=False)
    except tuple(_STALE_REASONS) as exc:
        return PerFrameCacheResult(CacheStatus.STALE, reason=_STALE_REASONS[type(exc)], error=exc)
    except OSError as exc:  # the only error a reader raises for a damaged cache
        return PerFrameCacheResult(CacheStatus.UNREADABLE, reason="unreadable cache", error=exc)

    if not cached_columns:
        return PerFrameCacheResult(CacheStatus.UNREADABLE, reason="no features in the cache")
    if expected.require_social and not has_social_columns(cached_columns):
        return PerFrameCacheResult(CacheStatus.STALE, reason="computed without social features")
    return PerFrameCacheResult(CacheStatus.OK, data=data)


def per_frame_cache_stamp(identity_dir: Path) -> tuple[tuple[str, int, int], ...] | None:
    """Return values that identify the current contents of the files a load would read.

    A caller that keeps loaded features in memory can use this to tell whether the cache
    on disk has changed since it loaded them. The size catches a rewrite within the
    resolution of the file system's modification times if it changes the file's length; a
    rewrite that keeps both the modification time and the size is not noticed. The inode is
    left out: JABS's cache writers rewrite files in place, so it would catch none of their
    rewrites, and a file system that reports a new inode on every stat would make every
    stamp look changed.

    Args:
        identity_dir: The identity's cache directory.

    Returns:
        ``(file name, mtime in ns, size)`` for each file, or None if there is no complete
        cache.
    """
    cache_format = detect_cache_format(identity_dir)
    if cache_format is None:
        return None
    try:
        stats = [(path.name, path.stat()) for path in per_frame_files(identity_dir, cache_format)]
    except OSError:
        return None
    return tuple((name, stat.st_mtime_ns, stat.st_size) for name, stat in stats)


def _recorded_pose(identity_dir: Path) -> PoseParams | None:
    """Return the pose a cache says it was computed from, or None if it can't be read."""
    info = inspect_identity_cache(identity_dir)
    if info is None:
        return None
    return PoseParams(info.pose_hash, info.distance_scale_factor, info.converter_revision)
