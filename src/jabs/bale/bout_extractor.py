"""Fast track-grouped bout feature extractor for `jabs.bale`.

Reads `per_frame.parquet` (or legacy HDF5 features) once per `(video, identity)` track,
filters base features according to the active behavior's feature settings (`social`,
`segmentation`, `static_objects`), and computes 7 duration-invariant bout statistics
(`median`, `iqr`, `q10`, `q90`, `mean`, `mad`, `half_delta`) plus `log2_duration`
and `valid_pose_fraction` using vectorized C-level `np.sort` order statistics.
"""

from __future__ import annotations

import copy
import functools
import logging
import math
import re
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, TypeAlias

import h5py
import numpy as np
import numpy.typing as npt

from jabs.classifier import MultiClassClassifier
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.core.enums.cv_grouping import compile_grouping_regex, filename_group_key
from jabs.core.types import PerFrameCacheData
from jabs.core.utils.pose_files import (
    is_legacy_pose_file,
    is_unified_pose_file,
    pose_file_stem,
)
from jabs.core.utils.utilities import hash_file
from jabs.core.utils.video_files import VIDEO_FILE_EXTENSIONS
from jabs.feature_extraction import FEATURE_VERSION
from jabs.feature_extraction.feature_settings import disabled_modules, social_enabled
from jabs.feature_extraction.per_frame_cache import (
    CacheExpectation,
    CacheStatus,
    PoseParams,
    load_cached_per_frame,
    per_frame_cache_stamp,
)
from jabs.io.internal.pose_file import ComponentReader, PoseFileError
from jabs.io.internal.pose_file import convert as _pose_convert
from jabs.io.internal.pose_file.convert.provenance import legacy_scale
from jabs.io.labels import Bout, LabelDocument, LabelFilter, LabelValue
from jabs.project.project import (
    LEGACY_CLASSIFIER_SUFFIX,
    MULTICLASS_CLASSIFIER_FILENAME,
    Project,
)

from .models import BoutFeatureMatrix, BoutRecord

logger = logging.getLogger(__name__)

STAT_SUFFIXES: tuple[str, ...] = (
    "median",
    "iqr",
    "q10",
    "q90",
    "mean",
    "mad",
    "half_delta",
)

_DEFAULT_CAGE_RE = re.compile(r"(cage[_-]?\d+)", re.IGNORECASE)

# In-memory LRU cache of loaded per-track feature matrices with strict byte budget:
# key -> (identity_dir, identity, per-frame cache stamp, disabled modules, cache expectation)
_TRACK_ARRAY_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[np.ndarray, np.ndarray, list[str]],
] = OrderedDict()
_TRACK_CACHE_LOCK = threading.Lock()
_MAX_CACHED_TRACKS = 512
_MAX_TRACK_CACHE_BYTES = 256 * 1024 * 1024  # 256 MB hard budget
_TRACK_CACHE_BYTES = 0

# O(1) per-Project video-name resolver cache (eliminates O(V^2) resolution scans)
_VIDEO_NAME_INDEX_CACHE: dict[int, tuple[tuple[int, str, str], set[str], dict[str, str]]] = {}

# Bounded stat-validated LRU caches for lightweight pose validation metadata
_PoseStatKey: TypeAlias = tuple[str, int, int, int, int]
_VideoCacheParams: TypeAlias = tuple[str | None, float | None, int | None, bool]
_TrackArray: TypeAlias = tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], list[str]]
_LoadStatus: TypeAlias = Literal["ok", "missing", "stale"]
_TrackLoadResult: TypeAlias = tuple[_TrackArray | None, _LoadStatus]
# bout statistics, valid pose fraction, frame features, and the track's column names
_BoutExtractTuple: TypeAlias = tuple[
    npt.NDArray[np.float32], float, npt.NDArray[np.float32] | None, list[str]
]
_TrackItem: TypeAlias = tuple[tuple[str, int], list[int]]
_POSE_PARAMS_LOCK = threading.Lock()
_MAX_CACHED_POSE_PARAMS = 8192
_POSE_HASH_CACHE: OrderedDict[_PoseStatKey, str] = OrderedDict()
_POSE_SCALE_CACHE: OrderedDict[_PoseStatKey, float | None] = OrderedDict()
_PROGRESS_EMIT_STEP = 40


# The video extensions the project scan recognizes, so a name is only treated as a
# video file when the project could contain it.
_KNOWN_VIDEO_EXTS: frozenset[str] = VIDEO_FILE_EXTENSIONS
_KNOWN_SIDE_EXTS: frozenset[str] = _KNOWN_VIDEO_EXTS | {
    ".json",
    ".jsonl",
    ".h5",
    ".hdf5",
    ".parquet",
}


def strip_known_video_suffix(name: str) -> str:
    """Strip at most one trailing video/sidecar extension from `name`.

    Preserves multi-dot video stems such as `...21.19.top` or `...21.08` so
    `Path(...).stem` never truncates `.top` or timestamp suffixes.
    """
    base = Path(name).name
    suf = Path(base).suffix
    if suf.lower() in _KNOWN_SIDE_EXTS:
        return base[: -len(suf)]
    return base


def extract_video_group_id(
    video_name: str,
    cv_grouping_regex: str | re.Pattern[str] | None = None,
    *,
    fallback_to_stem: bool = False,
) -> str:
    """Extract normalized cage/group identifier for `video_name` using `filename_group_key`."""
    pattern: re.Pattern[str] | None = None
    if isinstance(cv_grouping_regex, re.Pattern):
        pattern = cv_grouping_regex
    elif isinstance(cv_grouping_regex, str) and cv_grouping_regex.strip():
        try:
            pattern = compile_grouping_regex(cv_grouping_regex)
        except ValueError:
            logger.warning(
                "Invalid cv_grouping_regex %r; falling back to default cage regex",
                cv_grouping_regex,
            )
            pattern = None

    if pattern is not None:
        return filename_group_key(video_name, pattern)

    m = _DEFAULT_CAGE_RE.search(video_name)
    if m:
        return m.group(1).lower().replace("-", "_")

    if fallback_to_stem:
        stem = Path(video_name).stem
        parts = [p for p in stem.split(".") if p]
        if len(parts) >= 2:
            return ".".join(parts[:2])
        return stem or "unknown"
    return ""


def _entry_nbytes(entry: tuple[np.ndarray, np.ndarray, list[str]]) -> int:
    return int(entry[0].nbytes + entry[1].nbytes)


def _resolve_cache_stem(video_name: str) -> str:
    """Resolve the feature cache subdirectory stem using JABS's `pose_file_stem` convention."""
    base = Path(video_name).name
    if Path(base).suffix.lower() in _KNOWN_SIDE_EXTS:
        return pose_file_stem(base)
    return strip_known_video_suffix(base)


def clear_bout_extractor_cache() -> None:
    """Clear the in-memory track feature cache, pose metadata, video index and classifier settings."""
    global _TRACK_CACHE_BYTES
    with _TRACK_CACHE_LOCK:
        _TRACK_ARRAY_CACHE.clear()
        _TRACK_CACHE_BYTES = 0
        _VIDEO_NAME_INDEX_CACHE.clear()
    with _POSE_PARAMS_LOCK:
        _POSE_HASH_CACHE.clear()
        _POSE_SCALE_CACHE.clear()
    _load_classifier_settings.cache_clear()


def invalidate_track_cache(
    project: Project | None = None,
    video: str | None = None,
    identity: int | None = None,
) -> None:
    """Invalidate cached track arrays for `(video, identity)` (or all if omitted)."""
    global _TRACK_CACHE_BYTES
    with _TRACK_CACHE_LOCK:
        if video is None and identity is None:
            _TRACK_ARRAY_CACHE.clear()
            _TRACK_CACHE_BYTES = 0
            return
        stem = _resolve_cache_stem(video) if video else None
        to_remove = [
            k
            for k in list(_TRACK_ARRAY_CACHE.keys())
            if (
                stem is None
                or Path(k[0]).parent.name == stem
                or f"/{stem}/" in k[0].replace("\\", "/")
            )
            and (identity is None or k[1] == int(identity))
        ]
        for k in to_remove:
            removed = _TRACK_ARRAY_CACHE.pop(k, None)
            if removed is not None:
                _TRACK_CACHE_BYTES = max(0, _TRACK_CACHE_BYTES - _entry_nbytes(removed))


def _get_video_name_lookup(project: Project) -> tuple[set[str], dict[str, str]]:
    """Build or reuse an O(1) `(exact_names, stem_to_name)` index for `project.video_manager`."""
    try:
        vm = project.video_manager
        raw_videos = getattr(vm, "videos", []) or []
        n_vids = len(raw_videos)
        first_v = str(raw_videos[0]) if n_vids > 0 else ""
        last_v = str(raw_videos[-1]) if n_vids > 0 else ""
    except Exception:
        return set(), {}

    sig = (n_vids, first_v, last_v)
    vm_key = id(vm)
    cached = _VIDEO_NAME_INDEX_CACHE.get(vm_key)
    if cached is not None and cached[0] == sig:
        return cached[1], cached[2]

    exact_set: set[str] = set()
    stem_map: dict[str, str] = {}
    for v in raw_videos:
        v_name = Path(str(v)).name
        exact_set.add(v_name)
        v_stem = strip_known_video_suffix(v_name)
        stem_map.setdefault(v_stem, v_name)

    if len(_VIDEO_NAME_INDEX_CACHE) >= 32:
        _VIDEO_NAME_INDEX_CACHE.clear()
    _VIDEO_NAME_INDEX_CACHE[vm_key] = (sig, exact_set, stem_map)
    return exact_set, stem_map


def resolve_project_video_name(
    project: Project,
    stem_or_name: str,
    doc: LabelDocument | None = None,
    *,
    anno_doc: LabelDocument | None = None,
) -> str:
    """Resolve the exact video filename (`.mp4` or `.avi`) for `stem_or_name`.

    Args:
        project: The project whose videos the name is matched against.
        stem_or_name: A video filename, a stem, or a label or prediction filename.
        doc: The video's label document, if loaded: the video it names is preferred.
        anno_doc: Another name for ``doc``.

    Returns:
        The project's video filename, or a best guess when no project video matches.
    """
    eff_doc = doc if doc is not None else anno_doc
    exact_names, stem_map = _get_video_name_lookup(project)

    if eff_doc is not None:
        doc_clean = eff_doc.video.strip()
        if doc_clean:
            doc_base = Path(doc_clean).name
            if doc_clean in exact_names:
                return doc_clean
            if doc_base in exact_names:
                return doc_base
            if Path(doc_base).suffix.lower() in _KNOWN_VIDEO_EXTS:
                return doc_base
            doc_stem = strip_known_video_suffix(doc_base)
            matched = stem_map.get(doc_stem)
            if matched is not None:
                return matched

    name = Path(stem_or_name).name
    target_stem = strip_known_video_suffix(name)

    if stem_or_name in exact_names:
        return stem_or_name
    if name in exact_names:
        return name
    matched = stem_map.get(target_stem)
    if matched is not None:
        return matched

    if Path(name).suffix.lower() in _KNOWN_VIDEO_EXTS:
        return name
    return f"{target_stem}.mp4"


def _saved_multiclass_settings(project: Project) -> dict[str, Any] | None:
    """Return the settings of the project's saved multi-class classifier, if it has any."""
    classifier_dir = getattr(getattr(project, "project_paths", None), "classifier_dir", None)
    if not isinstance(classifier_dir, str | Path):
        return None
    path = Path(classifier_dir) / MULTICLASS_CLASSIFIER_FILENAME
    legacy_path = path.with_suffix(LEGACY_CLASSIFIER_SUFFIX)
    settings = _load_classifier_settings(path, (_file_version(path), _file_version(legacy_path)))
    # a copy, so that callers can't change the cached settings
    return copy.deepcopy(settings) if settings else None


def _file_version(path: Path) -> tuple[int, int] | None:
    """Return a file's modification time and size, or None if there is no such file."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


@functools.lru_cache(maxsize=4)
def _load_classifier_settings(
    path: Path, versions: tuple[tuple[int, int] | None, ...]
) -> dict[str, Any] | None:
    """Load a saved multi-class classifier's settings, cached per version of its files.

    The project picks the file, so this is the classifier the app uses, also when an
    earlier release left a pickle of it.

    Args:
        path: The path classifiers are saved to.
        versions: The modification time and size of the file there and of an earlier
            release's pickle, so that a rewritten file is loaded again.

    Returns:
        The settings, or None if there is no classifier or it can't be loaded (the app
        doesn't use it then either).
    """
    try:
        loaded = Project._load_saved_classifier(path, MultiClassClassifier.from_file)
    except Exception as e:
        logger.warning("Using the project defaults; unable to load %s: %s", path, e)
        return None
    return loaded[1].project_settings if loaded is not None else None


def resolve_behavior_settings(project: Project, behavior: str | None) -> dict[str, Any]:
    """Return the settings a behavior's features are computed with.

    Multi-class mode computes every behavior's features with the saved multi-class
    classifier's settings, or with the project defaults if there is no usable classifier
    (as ``CentralWidget._feature_op_settings`` does), so there a behavior's own settings
    don't count: following them, BALE could expect units or columns the caches were never
    written with, or drop ones the classifier uses.

    Args:
        project: Project the behavior belongs to.
        behavior: Behavior name. In binary mode, None or a behavior without settings uses
            another behavior's settings, or the saved defaults if there are none.

    Returns:
        The settings.
    """
    sm = project.settings_manager
    if getattr(sm, "classifier_mode", None) == ClassifierMode.MULTICLASS:
        return _saved_multiclass_settings(project) or dict(project.get_project_defaults())
    behavior_names = list(getattr(sm, "behavior_names", []) or [])
    raw_proj_settings = getattr(sm, "project_settings", None)
    defaults: dict[str, Any] = {}
    if isinstance(raw_proj_settings, dict):
        raw_defaults = raw_proj_settings.get("defaults", {})
        if isinstance(raw_defaults, dict):
            defaults = dict(raw_defaults)

    candidates: list[str] = []
    if behavior and (
        behavior in behavior_names or behavior not in (MULTICLASS_NONE_BEHAVIOR, "__ALL_MC__")
    ):
        candidates.append(behavior)
    for b_name in behavior_names:
        if b_name not in candidates:
            candidates.append(b_name)

    for cand in candidates:
        try:
            cfg = sm.get_behavior(cand)
        except Exception:
            cfg = None
        if isinstance(cfg, dict) and cfg:
            return {**defaults, **cfg}
    return defaults


def requires_social_columns(project: Project, settings: Mapping[str, Any] | None) -> bool:
    """Return whether every track's cache must hold social columns for these settings.

    When the project's pose files all support social features and the behavior uses
    them, a cache without social columns was written with social features turned off
    (``IdentityFeatures`` skips them for one-mouse videos then) and is stale for this
    behavior: aligning it with caches that have them would zero-fill the columns.

    Args:
        project: Project whose caches are read.
        settings: The behavior's resolved settings.

    Returns:
        True if a cache without social columns is stale.
    """
    feature_manager = getattr(project, "feature_manager", None)
    # compared with ``is True`` so duck-typed stand-ins (e.g. mocks) never require it
    return (
        social_enabled(settings)
        and getattr(feature_manager, "can_use_social_features", False) is True
    )


def _cache_get_track_array(
    cache_key: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    with _TRACK_CACHE_LOCK:
        cached = _TRACK_ARRAY_CACHE.get(cache_key)
        if cached is not None:
            _TRACK_ARRAY_CACHE.move_to_end(cache_key)
        return cached


def _cache_put_track_array(
    cache_key: tuple[Any, ...],
    result: tuple[np.ndarray, np.ndarray, list[str]],
) -> None:
    global _TRACK_CACHE_BYTES
    entry_bytes = _entry_nbytes(result)
    with _TRACK_CACHE_LOCK:
        old_existing = _TRACK_ARRAY_CACHE.pop(cache_key, None)
        if old_existing is not None:
            _TRACK_CACHE_BYTES = max(0, _TRACK_CACHE_BYTES - _entry_nbytes(old_existing))
        while _TRACK_ARRAY_CACHE and (
            len(_TRACK_ARRAY_CACHE) >= _MAX_CACHED_TRACKS
            or (_TRACK_CACHE_BYTES + entry_bytes) > _MAX_TRACK_CACHE_BYTES
        ):
            _, evicted = _TRACK_ARRAY_CACHE.popitem(last=False)
            _TRACK_CACHE_BYTES = max(0, _TRACK_CACHE_BYTES - _entry_nbytes(evicted))
        if entry_bytes <= _MAX_TRACK_CACHE_BYTES:
            _TRACK_ARRAY_CACHE[cache_key] = result
            _TRACK_CACHE_BYTES += entry_bytes


def _pose_stat_key(pose_path: Path) -> _PoseStatKey | None:
    """Return `(resolved_path, st_ino, st_mtime_ns, st_ctime_ns, st_size)` for `pose_path`."""
    try:
        resolved = pose_path.resolve()
        st = resolved.stat()
    except OSError:
        return None
    return (
        str(resolved),
        int(st.st_ino),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
        int(st.st_size),
    )


def _resolve_pose_file_on_disk(project: Project, video_name: str) -> Path | None:
    """Return existing legacy or unified pose path on disk, or None to fall back to Pose API."""
    try:
        raw_path = project.video_manager.get_cached_pose_path(video_name)
    except (OSError, KeyError, ValueError, AttributeError, RuntimeError):
        logger.debug(
            "Could not resolve cached pose path for %s; falling back to Pose API",
            video_name,
            exc_info=True,
        )
        return None
    if not isinstance(raw_path, str | Path):
        return None
    path = Path(raw_path)
    try:
        if not path.is_file():
            return None
    except OSError:
        return None
    if is_legacy_pose_file(path) or is_unified_pose_file(path):
        return path
    return None


def _hash_pose_path_cached(pose_path: Path) -> tuple[str | None, _PoseStatKey | None]:
    """Return `(blake2b_hex, stat_key)` using a bounded stat-validated LRU cache."""
    stat_key = _pose_stat_key(pose_path)
    if stat_key is None:
        return None, None
    with _POSE_PARAMS_LOCK:
        cached = _POSE_HASH_CACHE.get(stat_key)
        if cached is not None:
            _POSE_HASH_CACHE.move_to_end(stat_key)
            return cached, stat_key
    try:
        digest = hash_file(pose_path)
    except OSError:
        logger.debug("Could not hash pose file %s", pose_path, exc_info=True)
        return None, None
    if not isinstance(digest, str) or not digest:
        return None, None
    with _POSE_PARAMS_LOCK:
        _POSE_HASH_CACHE[stat_key] = digest
        _POSE_HASH_CACHE.move_to_end(stat_key)
        while len(_POSE_HASH_CACHE) > _MAX_CACHED_POSE_PARAMS:
            _POSE_HASH_CACHE.popitem(last=False)
    return digest, stat_key


def _read_pose_cm_per_pixel_cached(
    pose_path: Path,
    stat_key: _PoseStatKey,
    *,
    is_legacy: bool,
) -> tuple[float | None, bool]:
    """Read `cm_per_pixel` without loading keypoint arrays.

    Safe to call from several threads: h5py serializes every HDF5 call behind its
    global lock, and the result cache is guarded by ``_POSE_PARAMS_LOCK``. Concurrent
    calls for the same uncached file may each read it, and store the same value.
    """
    with _POSE_PARAMS_LOCK:
        if stat_key in _POSE_SCALE_CACHE:
            _POSE_SCALE_CACHE.move_to_end(stat_key)
            return _POSE_SCALE_CACHE[stat_key], True
    try:
        if is_legacy:
            with h5py.File(pose_path, "r") as h5:
                raw_scale, _, _ = legacy_scale(h5["poseest"].attrs)
        else:
            with ComponentReader(pose_path) as reader:
                raw_scale = reader.manifest["video"].get("cm_per_pixel")
    except (OSError, KeyError, ValueError, PoseFileError, LookupError):
        logger.debug("Could not read cm_per_pixel metadata for %s", pose_path, exc_info=True)
        return None, False
    scale_val: float | None = None
    if isinstance(raw_scale, int | float) and not isinstance(raw_scale, bool):
        cand = float(raw_scale)
        if math.isfinite(cand) and cand > 0.0:
            scale_val = cand
    with _POSE_PARAMS_LOCK:
        _POSE_SCALE_CACHE[stat_key] = scale_val
        _POSE_SCALE_CACHE.move_to_end(stat_key)
        while len(_POSE_SCALE_CACHE) > _MAX_CACHED_POSE_PARAMS:
            _POSE_SCALE_CACHE.popitem(last=False)
    return scale_val, True


def _build_disk_cache_params(
    pose_path: Path,
    pose_hash: str | None,
    stat_key: _PoseStatKey | None,
    *,
    legacy: bool,
    cm_units: bool,
) -> _VideoCacheParams:
    """Build `(pose_hash, distance_scale_factor, converter_revision, has_pose)` for disk poses.

    Unreadable pose files fall back to cached metadata (`validate_pose_params=False`)
    identically whether ``cm_units`` is enabled or disabled.
    """
    exp_rev = int(_pose_convert.CONVERTER_REVISION) if legacy else None
    if pose_hash is None or stat_key is None:
        return None, None, None, False
    # Always probe pose header metadata (LRU-cached by stat key) so corrupt HDF5
    # payloads fall back identically whether cm_units is enabled or disabled.
    raw_scale, ok = _read_pose_cm_per_pixel_cached(pose_path, stat_key, is_legacy=legacy)
    if not ok:
        return None, None, None, False
    exp_scale = raw_scale if cm_units else None
    return pose_hash, exp_scale, exp_rev, True


def expected_cache_params_for_video(
    project: Project,
    video_name: str,
    beh_settings: dict[str, Any] | None = None,
) -> _VideoCacheParams:
    """Resolve `(pose_hash, distance_scale_factor, converter_revision, has_pose)` for `video_name`."""
    cm_units = bool((beh_settings or {}).get("cm_units", False))
    pose_path = _resolve_pose_file_on_disk(project, video_name)
    if pose_path is not None:
        pose_hash, stat_key = _hash_pose_path_cached(pose_path)
        return _build_disk_cache_params(
            pose_path,
            pose_hash,
            stat_key,
            legacy=is_legacy_pose_file(pose_path),
            cm_units=cm_units,
        )

    try:
        from jabs.bale.trajectory_and_export import load_pose_cached

        pose = load_pose_cached(project, video_name)
    except Exception:
        logger.debug(
            "Pose file unavailable while resolving expected cache metadata for %s",
            video_name,
            exc_info=True,
        )
        return None, None, None, False

    raw_hash = getattr(pose, "hash", None)
    if not isinstance(raw_hash, str) or not raw_hash:
        return None, None, None, False

    raw_cm = getattr(pose, "cm_per_pixel", None) if cm_units else None
    exp_scale: float | None = None
    if isinstance(raw_cm, int | float) and not isinstance(raw_cm, bool):
        cand = float(raw_cm)
        if math.isfinite(cand) and cand > 0.0:
            exp_scale = cand
    raw_rev = getattr(pose, "converter_revision", None)
    exp_rev = int(raw_rev) if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else None
    return raw_hash, exp_scale, exp_rev, True


def _resolve_video_cache_params_batch(
    project: Project,
    video_names: list[str],
    beh_settings: dict[str, Any] | None,
    *,
    cancel_check: Callable[[], bool] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, _VideoCacheParams]:
    """Resolve expected feature-cache validation params sequentially with LRU caching."""
    cm_units = bool((beh_settings or {}).get("cm_units", False))
    params_by_video: dict[str, _VideoCacheParams] = {}
    total_videos = len(video_names)

    for done, video_name in enumerate(video_names, start=1):
        if cancel_check is not None and cancel_check():
            return params_by_video
        pose_path = _resolve_pose_file_on_disk(project, video_name)
        if pose_path is None:
            params_by_video[video_name] = expected_cache_params_for_video(
                project, video_name, beh_settings
            )
        else:
            legacy = is_legacy_pose_file(pose_path)
            pose_hash, stat_key = _hash_pose_path_cached(pose_path)
            params_by_video[video_name] = _build_disk_cache_params(
                pose_path, pose_hash, stat_key, legacy=legacy, cm_units=cm_units
            )
        if on_progress is not None and (done % _PROGRESS_EMIT_STEP == 0 or done == total_videos):
            on_progress("poses", done, total_videos)
    return params_by_video


def _to_track_array(data: PerFrameCacheData) -> _TrackArray:
    """Stack cached per-frame features into a float32 matrix, with 0 for missing values.

    A value beyond float32's range is 0 too. Unlike for classifiers, it is not clipped to the
    largest float32: BALE's bout statistics overflow on it, and the split thresholds of its
    ExtraTrees models are drawn across a column's whole range.
    """
    columns = list(data.features)
    X_track = np.empty((len(data.frame_valid), len(columns)), dtype=np.float32)
    for j, values in enumerate(data.features.values()):
        with np.errstate(over="ignore"):
            X_track[:, j] = values
    np.nan_to_num(X_track, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X_track, np.asarray(data.frame_valid) > 0, columns


def union_track_columns(column_lists: Iterable[list[str]]) -> list[str]:
    """Return every column any of the tracks has, in the order first seen.

    Tracks can have different columns, e.g. when only some videos have corners. Using all
    of them keeps a feature that the first track happens not to have.

    Args:
        column_lists: Each track's column names.

    Returns:
        The column names, without duplicates.
    """
    return list(dict.fromkeys(c for columns in column_lists for c in columns))


def align_track_columns(
    X_track: npt.NDArray[np.float32], columns: list[str], target_columns: list[str]
) -> npt.NDArray[np.float32]:
    """Arrange a track's feature columns to match the given ones.

    Tracks can have different columns, e.g. when only some videos have corners.

    Args:
        X_track: Feature matrix of shape ``(n_frames, len(columns))``.
        columns: Names of its columns.
        target_columns: Names of the columns to return, in order.

    Returns:
        A matrix of shape ``(n_frames, len(target_columns))``, with 0 for a column the
        track does not have. It is ``X_track`` itself if the columns already match.
    """
    if columns == target_columns:
        return X_track
    col_to_idx = {c: i for i, c in enumerate(columns)}
    aligned = np.zeros((X_track.shape[0], len(target_columns)), dtype=np.float32)
    for j, c_name in enumerate(target_columns):
        if c_name in col_to_idx:
            aligned[:, j] = X_track[:, col_to_idx[c_name]]
    return aligned


def _load_track_per_frame_array_with_status(
    project_dir: Path,
    video_name: str,
    identity: int,
    *,
    settings: Mapping[str, Any] | None = None,
    feature_dir: Path | None = None,
    expected_pose_hash: str | None = None,
    expected_distance_scale_factor: float | None = None,
    expected_converter_revision: int | None = None,
    validate_pose_params: bool = False,
    require_social: bool = False,
) -> _TrackLoadResult:
    """Load `(X_track, valid_mask, feature_names)` and status (`'ok'`, `'missing'`, or `'stale'`).

    `load_cached_per_frame` decides whether the cache can be used and which columns the
    behavior `settings` keep. The `expected_*` pose parameters apply only with
    ``validate_pose_params``; without it a cache computed from any pose is accepted. With
    ``require_social`` a cache that has no social columns is reported as stale (see
    `requires_social_columns`).
    """
    eff_feature_dir = (
        Path(feature_dir) if feature_dir is not None else (project_dir / "jabs" / "features")
    )
    identity_dir = eff_feature_dir / _resolve_cache_stem(video_name) / str(identity)
    pose = (
        PoseParams(
            str(expected_pose_hash or ""),
            expected_distance_scale_factor,
            expected_converter_revision,
        )
        if validate_pose_params
        else None
    )
    expected = CacheExpectation(FEATURE_VERSION, pose, require_social=require_social)

    # A track in memory was validated against the same expectation when it was loaded, so
    # it stays good for as long as the files it came from are unchanged.
    stamp = per_frame_cache_stamp(identity_dir)
    cache_key = (str(identity_dir), int(identity), stamp, disabled_modules(settings), expected)
    if stamp is not None:
        cached = _cache_get_track_array(cache_key)
        if cached is not None:
            return cached, "ok"

    result = load_cached_per_frame(identity_dir, expected, settings, include_point_mask=False)
    if result.data is None:
        if result.status is CacheStatus.MISSING:
            return None, "missing"
        logger.warning(
            "Feature cache in %s can't be used (%s); treating it as stale",
            identity_dir,
            result.reason,
            exc_info=result.error,
        )
        return None, "stale"
    if not result.data.features:
        return None, "missing"

    try:
        track = _to_track_array(result.data)
    except (TypeError, ValueError):
        logger.warning(
            "Feature cache in %s has a column that is not numeric; treating it as stale",
            identity_dir,
            exc_info=True,
        )
        return None, "stale"
    # not if the files changed while they were read: the track may be from either version
    if stamp is not None and per_frame_cache_stamp(identity_dir) == stamp:
        _cache_put_track_array(cache_key, track)
    return track, "ok"


def load_track_per_frame_array(
    project_dir: Path,
    video_name: str,
    identity: int,
    *,
    settings: Mapping[str, Any] | None = None,
    feature_dir: Path | None = None,
    expected_pose_hash: str | None = None,
    expected_distance_scale_factor: float | None = None,
    expected_converter_revision: int | None = None,
    validate_pose_params: bool = False,
    require_social: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Load `(X_track, valid_mask, feature_names)` for one `(video, identity)` track.

    A stale or unreadable cache is treated as missing (`None`), as is a cache without
    social columns when ``require_social`` is set. See
    `_load_track_per_frame_array_with_status`.
    """
    loaded, _ = _load_track_per_frame_array_with_status(
        project_dir,
        video_name,
        identity,
        settings=settings,
        feature_dir=feature_dir,
        expected_pose_hash=expected_pose_hash,
        expected_distance_scale_factor=expected_distance_scale_factor,
        expected_converter_revision=expected_converter_revision,
        validate_pose_params=validate_pose_params,
        require_social=require_social,
    )
    return loaded


def compute_fast_bout_quantiles(
    X_slice: np.ndarray,
    valid_slice: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute the 7 duration-invariant bout statistics + `log2_duration` + `valid_pose_fraction`.

    Uses a single C-level `np.sort(..., axis=0)` call on the valid frames of the bout slice
    for linear-interpolated order statistics (`q10, q25, q50, q75, q90`), achieving a >20x
    speedup over `np.nanpercentile`.

    Returns:
        `(bout_vec, valid_pose_fraction)` where `bout_vec` has length `7 * F + 2`.
    """
    n_total, n_feats = X_slice.shape
    if n_total == 0:
        return np.zeros(7 * n_feats + 2, dtype=np.float32), 0.0

    n_valid = int(np.count_nonzero(valid_slice))
    valid_fraction = float(n_valid) / float(n_total)

    sub = X_slice[valid_slice] if n_valid >= 2 else X_slice
    m = sub.shape[0]

    if m == 1:
        row = sub[0]
        zeros = np.zeros_like(row)
        stats_7 = np.concatenate([row, zeros, row, row, row, zeros, zeros])
    else:
        s_sorted = np.sort(sub, axis=0)

        def _interp_q(p: float) -> np.ndarray:
            pos = p * (m - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, m - 1)
            frac = np.float32(pos - lo)
            return s_sorted[lo] * (np.float32(1.0) - frac) + s_sorted[hi] * frac

        q10 = _interp_q(0.10)
        q25 = _interp_q(0.25)
        q50 = _interp_q(0.50)
        q75 = _interp_q(0.75)
        q90 = _interp_q(0.90)
        iqr = q75 - q25
        mean = np.mean(sub, axis=0, dtype=np.float32)

        abs_dev_sorted = np.sort(np.abs(sub - q50), axis=0)
        pos50 = 0.50 * (m - 1)
        lo50 = int(np.floor(pos50))
        hi50 = min(lo50 + 1, m - 1)
        frac50 = np.float32(pos50 - lo50)
        mad = abs_dev_sorted[lo50] * (np.float32(1.0) - frac50) + abs_dev_sorted[hi50] * frac50

        mid = max(1, m // 2)
        half_delta = np.mean(sub[mid:], axis=0, dtype=np.float32) - np.mean(
            sub[:mid], axis=0, dtype=np.float32
        )

        # Layout: [median(F), iqr(F), q10(F), q90(F), mean(F), mad(F), half_delta(F)]
        stats_7 = np.concatenate([q50, iqr, q10, q90, mean, mad, half_delta])

    meta = np.array(
        [np.log2(float(n_total) + 1.0), valid_fraction],
        dtype=np.float32,
    )
    return np.concatenate([stats_7.astype(np.float32, copy=False), meta]), valid_fraction


def _mostly_accepted(document: LabelDocument, bout: Bout, label_filter: LabelFilter) -> bool:
    """Return whether a filter accepts at least half of a bout's frames.

    A bout joins neighboring frames with one label, whoever set them, so a few frames an
    agent added to a person's bout must not keep the models from learning from it.
    """
    if all(map(label_filter.accepts, bout.editors)):
        return True
    accepted = sum(
        min(run.end, bout.end) - max(run.start, bout.start) + 1
        for run in document.runs(bout.behavior, bout.identity, label_filter=label_filter)
        if run.value is bout.value and run.start <= bout.end and run.end >= bout.start
    )
    return 2 * accepted >= bout.end - bout.start + 1


def collect_labeled_bout_records(
    project: Project,
    behavior: str | None = None,
    *,
    include_positive: bool = True,
    include_negative: bool = True,
    include_all_multiclass: bool = False,
    min_bout_frames: int = 2,
    label_filter: LabelFilter | None = None,
) -> list[BoutRecord]:
    """Return a `BoutRecord` for every labeled bout in the project's label documents.

    Every label document the project's label store holds is read, in either label
    format, except those of excluded videos and those made for another pose file than the one
    in the project, which training leaves out too. A bout is a span of frames with one label
    value, whoever labeled them. With a ``label_filter``, only labels whose editor it
    accepts are read. Without one, a bout most of whose frames training leaves out is marked
    as not to be learned from.
    """
    training_filter = project.training_label_filter
    store = project.annotation_store
    is_multiclass = project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
    behavior_names = list(project.settings_manager.behavior_names)

    if behavior is None and behavior_names:
        behavior = behavior_names[0]

    records: list[BoutRecord] = []
    bout_id = 0

    for doc_name in store.document_filenames():
        document = store.load_labels(doc_name)
        if document is None:
            continue
        video_name = resolve_project_video_name(project, doc_name, document)
        if project.settings_manager.is_video_excluded(video_name):
            continue
        if project.label_mismatch(video_name) is not None:
            # made for another pose file: its features would be those of other animals
            continue

        for identity in document.identities():
            if is_multiclass:
                target_behaviors = (
                    [*behavior_names, MULTICLASS_NONE_BEHAVIOR]
                    if include_all_multiclass or behavior is None
                    else [behavior, MULTICLASS_NONE_BEHAVIOR]
                )
                for beh_key in target_behaviors:
                    for bout in document.bouts(beh_key, identity, label_filter=label_filter):
                        if bout.value is not LabelValue.BEHAVIOR:
                            continue
                        s, e = bout.start, bout.end
                        dur = e - s + 1
                        if dur < min_bout_frames:
                            continue
                        is_pos = beh_key != MULTICLASS_NONE_BEHAVIOR
                        if is_pos and not include_positive:
                            continue
                        if not is_pos and not include_negative:
                            continue
                        records.append(
                            BoutRecord(
                                bout_id=bout_id,
                                source="labeled",
                                video=video_name,
                                identity=identity,
                                behavior=beh_key
                                if is_pos
                                else (behavior or MULTICLASS_NONE_BEHAVIOR),
                                class_name=beh_key,
                                is_positive=is_pos,
                                start_frame=s,
                                end_frame=e,
                                duration_frames=dur,
                                trains_models=_mostly_accepted(document, bout, training_filter),
                            )
                        )
                        bout_id += 1
            else:
                if not behavior:
                    continue
                for bout in document.bouts(behavior, identity, label_filter=label_filter):
                    is_pos = bout.value is LabelValue.BEHAVIOR
                    if is_pos and not include_positive:
                        continue
                    if not is_pos and not include_negative:
                        continue
                    s, e = bout.start, bout.end
                    dur = e - s + 1
                    if dur < min_bout_frames:
                        continue
                    records.append(
                        BoutRecord(
                            bout_id=bout_id,
                            source="labeled",
                            video=video_name,
                            identity=identity,
                            behavior=behavior,
                            class_name=behavior if is_pos else f"Not-{behavior}",
                            is_positive=is_pos,
                            start_frame=s,
                            end_frame=e,
                            duration_frames=dur,
                            trains_models=_mostly_accepted(document, bout, training_filter),
                        )
                    )
                    bout_id += 1

    return records


def _empty_bout_feature_matrix() -> BoutFeatureMatrix:
    """Return an empty `BoutFeatureMatrix` (used on early cancellation)."""
    return BoutFeatureMatrix(
        records=[],
        X_bout=np.zeros((0, 0), dtype=np.float32),
        stat_names=[],
        base_feature_names=[],
        stat_to_base_idx=np.zeros(0, dtype=np.int32),
        frame_features_by_bout={},
        skipped_stale_cache_tracks=0,
        skipped_missing_cache_tracks=0,
    )


def _consume_loaded_track(
    loaded: _TrackArray,
    records: list[BoutRecord],
    rec_indices: list[int],
    base_feature_names: list[str] | None,
    *,
    retain_frame_features: bool,
    extracted_by_idx: dict[int, _BoutExtractTuple],
) -> list[str]:
    """Extract one loaded track's bout quantiles, and add its columns to `base_feature_names`.

    The quantiles keep the track's own columns; `_assemble_bout_feature_matrix` aligns them
    to every track's columns once all tracks are loaded.
    """
    X_track, valid_mask, feat_cols = loaded

    n_frames_track = X_track.shape[0]
    for r_idx in rec_indices:
        rec = records[r_idx]
        s = max(0, min(rec.start_frame, n_frames_track - 1))
        e = max(s, min(rec.end_frame, n_frames_track - 1))
        X_slice = X_track[s : e + 1]
        v_slice = valid_mask[s : e + 1]
        vec, valid_frac = compute_fast_bout_quantiles(X_slice, v_slice)
        extracted_by_idx[r_idx] = (
            vec,
            valid_frac,
            X_slice if retain_frame_features else None,
            feat_cols,
        )
    return union_track_columns([base_feature_names or [], feat_cols])


def _assemble_bout_feature_matrix(
    records: list[BoutRecord],
    extracted_by_idx: dict[int, _BoutExtractTuple],
    base_feature_names: list[str],
    *,
    skipped_stale: int,
    skipped_missing: int,
) -> BoutFeatureMatrix:
    """Build the final `BoutFeatureMatrix` from extracted per-bout quantile tuples."""
    stat_names: list[str] = []
    stat_to_base_idx_list: list[int] = []
    for suffix in STAT_SUFFIXES:
        for b_idx, b_name in enumerate(base_feature_names):
            stat_names.append(f"{b_name}_{suffix}")
            stat_to_base_idx_list.append(b_idx)
    stat_names.extend(["bout_log2_duration", "bout_valid_pose_fraction"])
    stat_to_base_idx_list.extend([-1, -1])

    valid_records: list[BoutRecord] = []
    bout_vectors: list[npt.NDArray[np.float32]] = []
    frame_features_by_bout: dict[int, npt.NDArray[np.float32]] = {}
    new_bout_id = 0
    for r_idx, rec in enumerate(records):
        if r_idx not in extracted_by_idx:
            continue
        vec, valid_frac, f_slice, columns = extracted_by_idx[r_idx]
        if columns != base_feature_names:
            # bout statistics are one block of columns per stat, then log2 duration and
            # valid pose fraction
            stats = vec[:-2].reshape(len(STAT_SUFFIXES), len(columns))
            stats = align_track_columns(stats, columns, base_feature_names)
            vec = np.concatenate([stats.ravel(), vec[-2:]])
            if f_slice is not None:
                f_slice = align_track_columns(f_slice, columns, base_feature_names)
        rec.bout_id = new_bout_id
        rec.valid_pose_fraction = valid_frac
        valid_records.append(rec)
        bout_vectors.append(vec)
        if f_slice is not None:
            frame_features_by_bout[new_bout_id] = f_slice
        new_bout_id += 1

    if bout_vectors:
        X_bout = np.vstack(bout_vectors).astype(np.float32, copy=False)
    else:
        X_bout = np.zeros((0, len(stat_names)), dtype=np.float32)

    return BoutFeatureMatrix(
        records=valid_records,
        X_bout=X_bout,
        stat_names=stat_names,
        base_feature_names=base_feature_names,
        stat_to_base_idx=np.asarray(stat_to_base_idx_list, dtype=np.int32),
        frame_features_by_bout=frame_features_by_bout,
        skipped_stale_cache_tracks=skipped_stale,
        skipped_missing_cache_tracks=skipped_missing,
    )


def extract_bout_feature_matrix(
    project: Project,
    records: list[BoutRecord],
    behavior: str | None = None,
    *,
    retain_frame_features: bool = True,
    cancel_check: Callable[[], bool] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> BoutFeatureMatrix:
    """Extract the bout-level summary feature matrix `(N_bouts, D_stats)` for `records`.

    Groups `records` by `(video, identity)` so each `per_frame.parquet` is opened at most once.
    Uses PyArrow's internal C++ `use_threads=True` decoding without spawning Python threads
    that could collide with PySide6 Shiboken's lazy import hook.

    Args:
        project: Active JABS `Project`.
        records: Bout records to extract features for.
        behavior: Optional behavior name used to resolve feature flags and `cm_units`.
        retain_frame_features: When `True`, keep per-bout frame slices in memory.
        cancel_check: Optional zero-argument callable returning `True` to abort early.
        on_progress: Optional callback receiving `(stage, done, total)` updates.

    Returns:
        Populated `BoutFeatureMatrix` (or an empty matrix if cancelled early).
    """
    if cancel_check is not None and cancel_check():
        return _empty_bout_feature_matrix()
    pp = getattr(project, "project_paths", None)
    project_dir = Path(pp.project_dir) if pp is not None else Path(project.dir)
    raw_feat_dir = getattr(pp, "feature_dir", None) if pp is not None else None
    feature_dir = (
        Path(raw_feat_dir)
        if isinstance(raw_feat_dir, str | Path)
        else (project_dir / "jabs" / "features")
    )
    beh_settings = resolve_behavior_settings(project, behavior)
    require_social = requires_social_columns(project, beh_settings)

    by_track: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_track[(rec.video, rec.identity)].append(idx)

    unique_videos = list(dict.fromkeys(v for v, _ in by_track))
    video_cache_params = _resolve_video_cache_params_batch(
        project,
        unique_videos,
        beh_settings,
        cancel_check=cancel_check,
        on_progress=on_progress,
    )
    if cancel_check is not None and cancel_check():
        return _empty_bout_feature_matrix()

    base_feature_names: list[str] | None = None
    extracted_by_idx: dict[int, _BoutExtractTuple] = {}
    skipped_stale = 0
    skipped_missing = 0
    track_items: list[_TrackItem] = list(by_track.items())
    total_tracks = len(track_items)
    done_tracks = 0

    def _load_one(video_name: str, identity: int) -> _TrackLoadResult:
        """Load one track's validated per-frame feature array."""
        exp_pose_hash, exp_scale, exp_conv_rev, has_pose = video_cache_params[video_name]
        return _load_track_per_frame_array_with_status(
            project_dir,
            video_name,
            identity,
            settings=beh_settings,
            feature_dir=feature_dir,
            expected_pose_hash=exp_pose_hash,
            expected_distance_scale_factor=exp_scale,
            expected_converter_revision=exp_conv_rev,
            validate_pose_params=has_pose,
            require_social=require_social,
        )

    def _record_result(result: _TrackLoadResult, rec_indices: list[int]) -> None:
        """Update skip counts, align columns, and extract bout statistics for one track."""
        nonlocal base_feature_names, skipped_stale, skipped_missing, done_tracks
        loaded, load_status = result
        done_tracks += 1
        if loaded is None:
            if load_status == "stale":
                skipped_stale += 1
            else:
                skipped_missing += 1
        else:
            base_feature_names = _consume_loaded_track(
                loaded,
                records,
                rec_indices,
                base_feature_names,
                retain_frame_features=retain_frame_features,
                extracted_by_idx=extracted_by_idx,
            )

    # PyArrow's `use_threads=True` already parallelizes column decoding in C++
    # without spawning Python threads that collide with PySide6 Shiboken's lazy import hook.
    for (video_name, identity), rec_indices in track_items:
        if cancel_check is not None and cancel_check():
            return _empty_bout_feature_matrix()
        _record_result(_load_one(video_name, identity), rec_indices)
        if on_progress is not None and (
            done_tracks % _PROGRESS_EMIT_STEP == 0 or done_tracks == total_tracks
        ):
            on_progress("features", done_tracks, total_tracks)

    return _assemble_bout_feature_matrix(
        records,
        extracted_by_idx,
        base_feature_names or [],
        skipped_stale=skipped_stale,
        skipped_missing=skipped_missing,
    )
