import logging
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

import jabs.project.track_labels
from jabs.core.enums import CacheFormat, PoseCapability
from jabs.core.exceptions import DistanceScaleException, FeatureVersionException
from jabs.core.pose_protocol import PoseLike
from jabs.core.pose_skeleton import KeypointIndex
from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
from jabs.core.utils import pose_file_stem
from jabs.io.feature_cache import clear_cache, detect_cache_format
from jabs.io.feature_cache.base import FeatureCacheReader, FeatureCacheWriter
from jabs.io.feature_cache.hdf5 import HDF5FeatureCacheReader, HDF5FeatureCacheWriter
from jabs.io.feature_cache.parquet import ParquetFeatureCacheReader, ParquetFeatureCacheWriter
from jabs.pose_estimation import PoseHashException

from .base_features import BaseFeatureGroup

# import feature modules
from .feature_base_class import Feature
from .feature_timing import FeatureTimings
from .landmark_features import LandmarkFeatureGroup
from .segmentation_features import SegmentationFeatureGroup
from .social_features import SocialFeatureGroup

logger = logging.getLogger(__name__)

# Type aliases for the nested feature dict structures used throughout this module.
# PerFrameFeatureMap / FlatFeatureMap use np.generic because per-frame features
# contain mixed dtypes: most columns are float32, but some are float64 and auxiliary
# columns such as point_mask are uint16. Window features are returned and cached as
# float32 (see _float64_to_float32).
FlatFeatureMap: TypeAlias = dict[str, npt.NDArray[np.generic]]
PerFrameFeatureMap: TypeAlias = dict[str, dict[str, npt.NDArray[np.generic]]]
WindowFeatureMap: TypeAlias = dict[str, dict[str, dict[str, npt.NDArray[np.generic]]]]

FEATURE_VERSION = 21

_FEATURE_MODULES = [BaseFeatureGroup, SocialFeatureGroup, SegmentationFeatureGroup]

_EXTENDED_FEATURE_MODULES = [LandmarkFeatureGroup]

_BASE_FILTERS: dict[str, dict[str, list[str]]] = {
    "social": {"_all": SocialFeatureGroup.module_names()},
    "segmentation": {"_all": SegmentationFeatureGroup.module_names()},
    "static_objects": LandmarkFeatureGroup.feature_map,
}


def _migrate_legacy_cache_dir(directory: Path, source_file: str | Path) -> None:
    """One-shot rename of a legacy ``<name>_pose_est_vN`` cache dir to ``<name>``.

    Earlier versions of jabs-classify and jabs-cli compute-features wrote feature
    caches to a subdirectory whose name kept the ``_pose_est_vN`` suffix from the
    pose filename, while jabs-init / the GUI used the bare video stem. We now
    normalize on the bare stem; this helper renames an existing legacy directory
    so previously-computed caches are still found.

    The rename is skipped (and the legacy directory left alone) if any of:
      * ``source_file`` does not carry a ``_pose_est_vN`` suffix.
      * The legacy directory does not exist.
      * The normalized destination already exists (avoids collisions when two
        pose files in the same dir would normalize to the same stem).
    """
    raw_stem = Path(source_file).stem
    normalized_stem = pose_file_stem(source_file)
    if raw_stem == normalized_stem:
        return
    legacy = directory / raw_stem
    normalized = directory / normalized_stem
    if not legacy.is_dir() or normalized.exists():
        return
    logger.info("renaming legacy feature cache subdirectory %s -> %s", legacy, normalized)
    try:
        legacy.rename(normalized)
    except OSError:
        # Best-effort migration: a permissions or filesystem error here would
        # only cost a cache recompute, so log and continue rather than aborting
        # feature extraction.
        logger.warning(
            "failed to rename legacy feature cache subdirectory %s -> %s; "
            "features will be recomputed",
            legacy,
            normalized,
            exc_info=True,
        )


def _float64_to_float32(arrays: dict[str, npt.NDArray[np.generic]]) -> None:
    """Replace the float64 arrays in ``arrays`` with float32 copies, in place.

    Window operations run in float64 where float32 would lose precision, but their
    results are kept as float32: the classifiers train and predict on float32
    features anyway (see ``classifier_utils.clean_features``), so this shrinks the
    cache and the memory window features take without changing what a classifier
    sees. Replacing one array at a time frees each float64 array as soon as its
    copy is made, so converting never holds both versions of every array at once.

    A finite value beyond float32's range is clipped to the largest float32, as
    ``clean_features`` does, rather than overflowing to an infinity that would later
    be treated as a missing value.

    Args:
        arrays: Feature name to values; modified in place.
    """
    for name, values in arrays.items():
        if values.dtype == np.float64:
            with np.errstate(over="ignore"):
                converted = values.astype(np.float32)
            overflowed = np.isinf(converted) & np.isfinite(values)
            converted[overflowed] = np.copysign(np.finfo(np.float32).max, values[overflowed])
            arrays[name] = converted


def _normalize_op_settings(settings: dict) -> dict:
    """Normalize op_settings so all _BASE_FILTERS keys map to ``dict[str, bool]``.

    project.json stores simple feature-group toggles (social, segmentation) as plain
    booleans and compound settings (static_objects) as nested dicts.  Converting the
    plain booleans to ``{"_all": value}`` at read time means downstream filter code
    can always iterate uniformly without branching on the value type.
    """
    result = dict(settings)
    for key in _BASE_FILTERS:
        if key in result and not isinstance(result[key], dict):
            result[key] = {"_all": result[key]}
    return result


_SOCIAL_MODULES = frozenset(SocialFeatureGroup.module_names())


class _MissingSocialFeatures(Exception):
    """A cached feature set lacks the social features this instance needs."""


def _social_enabled(op_settings: dict | None) -> bool:
    """Return whether ``op_settings`` ask for social features.

    No settings, or settings without a ``social`` entry, mean every feature is
    wanted, as before social features could be skipped.
    """
    if op_settings is None:
        return True
    value = op_settings.get("social", True)
    if isinstance(value, dict):
        return bool(value.get("_all", True))
    return bool(value)


def _has_social_columns(flat: Mapping[str, object]) -> bool:
    """Return whether flat ``"module ..."`` feature keys include a social module."""
    return any(key.split(" ", 1)[0] in _SOCIAL_MODULES for key in flat)


_WINDOW_FILTERS = {
    "window": list(Feature._window_operations.keys()),
    # note that fft_band features will contain a suffix for the band
    "fft": list(Feature._signal_operations.keys()),
}


class IdentityFeatures:
    """per frame and window features for a single identity

    Args:
        source_file:
          name of the source video or pose file, used for generating
          filenames for saving extracted features into the project
          directory. You can use None for this argument if directory
          is also set to None
        identity:
          identity to extract features for
        directory:
          path of the project directory. A value of None can be given
          to prevent saving to and loading from a project dir.
        pose_est:
          pose object corresponding to this video. Its capabilities decide
          which feature groups are computed, and its ``fps`` is the frame
          rate time-derived features (speeds, angular velocities) use
        force:
          force regeneration of per frame features even if they are
          already cached for this video/identity
        op_settings:
          dict of optional settings to enable/disable when returning
          features. This will modify the contents returned by
          get_window_features, get_per_frame, and get_features
        cache_window:
          bool to indicate saving the window features in the cache
          directory
        timings:
          optional collector that receives the compute time of each
          feature module. Features loaded from the cache are not timed.
    """

    _version = FEATURE_VERSION

    def __init__(
        self,
        source_file: str | Path,
        identity: int,
        directory: str | Path | None,
        pose_est: PoseLike,
        force: bool = False,
        op_settings: dict | None = None,
        cache_window: bool = True,
        cache_format: CacheFormat = CacheFormat.HDF5,
        include_pose_hash: bool = False,
        timings: FeatureTimings | None = None,
    ) -> None:
        self._num_frames = pose_est.num_frames
        self._pose_hash = pose_est.hash
        # features of a converted legacy file also depend on the converter
        self._converter_revision = pose_est.converter_revision
        self._identity = identity
        self._identity_mask = pose_est.identity_mask(identity)
        self._op_settings = _normalize_op_settings(op_settings) if op_settings else None
        self._distance_scale_factor = (
            pose_est.cm_per_pixel if (op_settings or {}).get("cm_units", False) else None
        )

        if directory is None:
            self._identity_feature_dir = None
        else:
            # Normalize the cache subdirectory so paths derived from a pose file
            # (e.g. "video_pose_est_v6.h5") match those derived from a video file
            # (e.g. "video.mp4"). Without this, jabs-classify / jabs-cli
            # compute-features wrote to "<dir>/video_pose_est_v6/" while the GUI
            # / jabs-init wrote to "<dir>/video/".
            _migrate_legacy_cache_dir(Path(directory), source_file)
            base = Path(directory) / pose_file_stem(source_file)
            if include_pose_hash:
                base = base / self._pose_hash
            self._identity_feature_dir = base / str(self._identity)
        self._cache_window = cache_window
        capabilities = pose_est.capabilities
        # With one mouse, social features are constant (no other animal to measure),
        # so they are not computed when the caller's settings leave them out. A
        # cache written without them is recomputed if they are needed later.
        self._compute_social_features = PoseCapability.SOCIAL in capabilities and (
            _social_enabled(op_settings) or pose_est.num_identities > 1
        )
        self._compute_segmentation_features = PoseCapability.SEGMENTATION in capabilities

        distance_scale = (
            self._distance_scale_factor if self._distance_scale_factor is not None else 1.0
        )

        self._feature_modules = {}
        for m in _FEATURE_MODULES:
            # don't include the social features if it is not supported by the pose file
            if not self._compute_social_features and m is SocialFeatureGroup:
                continue
            # don't include segmentation features if it is not supported by the pose file
            if not self._compute_segmentation_features and m is SegmentationFeatureGroup:
                continue
            self._feature_modules[m.name()] = m(pose_est, distance_scale)

        # load extended feature modules
        for m in _EXTENDED_FEATURE_MODULES:
            self._feature_modules[m.name()] = m(pose_est, distance_scale)

        # attach the timing collector before any features are computed
        for group in self._feature_modules.values():
            group.timings = timings

        # will hold an array that indicates if each frame is valid for this identity
        self._frame_valid = None

        # per-frame features: one of these will be set after __init__ completes.
        # _per_frame_flat is set on cache-hit paths (avoids unflatten/re-flatten).
        # _per_frame is set on cache-miss/compute paths and lazily from _per_frame_flat.
        self._per_frame: PerFrameFeatureMap | None = None
        self._per_frame_flat: FlatFeatureMap | None = None

        # per frame features
        point_mask = pose_est.get_identity_point_mask(identity)
        self._keypoint_mask = {
            "point_mask": {
                f"point_mask {keypoint.name}": point_mask[:, keypoint.value]
                for keypoint in KeypointIndex
            }
        }

        # Detect the on-disk format so that reader and writer always agree.
        # When an existing cache is found and force=False, use its format for
        # writing too — mixing formats within one identity directory causes
        # write_window() to fail (e.g. Parquet writer requires metadata.json,
        # HDF5 writer requires features.h5).  When force=True or no cache
        # exists yet, use the caller-supplied cache_format.
        detected: CacheFormat | None = None
        if self._identity_feature_dir is not None:
            detected = detect_cache_format(self._identity_feature_dir)

        # When force=True and the on-disk format differs from the requested
        # cache_format, remove the old sentinel and data files before writing.
        # Without this, the old sentinel (e.g. metadata.json from a Parquet
        # cache) would remain after writing features.h5, causing subsequent
        # force=False runs to read the stale cache instead of the new one.
        if (
            force
            and detected is not None
            and detected != cache_format
            and self._identity_feature_dir is not None
        ):
            logger.info(
                "Clearing stale %s cache for identity %d (switching to %s)",
                detected.value,
                self._identity,
                cache_format.value,
            )
            clear_cache(self._identity_feature_dir)
            detected = None

        write_format = detected if (not force and detected is not None) else cache_format

        self._writer: FeatureCacheWriter
        if write_format == CacheFormat.PARQUET:
            self._writer = ParquetFeatureCacheWriter()
        else:
            self._writer = HDF5FeatureCacheWriter()

        self._reader: FeatureCacheReader | None = None
        if not force and detected is not None:
            self._reader = self.__make_reader(detected)

        # load or compute remaining per frame features
        if force or self._identity_feature_dir is None or self._reader is None:
            self.__initialize_from_pose_estimation(pose_est)
        else:
            try:
                # try to load from cache if it exists
                self.__load_from_file()
                if self._compute_social_features and not _has_social_columns(self._per_frame_flat):
                    raise _MissingSocialFeatures
                logger.debug(
                    "Loaded per-frame features from cache for identity %d", self._identity
                )
            except (
                OSError,
                FeatureVersionException,
                DistanceScaleException,
                PoseHashException,
                _MissingSocialFeatures,
            ) as e:
                # otherwise compute the per frame features and save
                logger.info(
                    "Cache miss for identity %d per-frame features (%s); recomputing",
                    self._identity,
                    type(e).__name__,
                    exc_info=True,
                )
                # a cache that loaded but lacks social features left its features here
                self._per_frame_flat = None
                self.__initialize_from_pose_estimation(pose_est)

        # If _reader is still None after the load/compute step, per-frame features
        # were just written to disk for the first time.  Initialize the reader now
        # so that subsequent get_window_features() calls within this instance can
        # load from cache instead of always falling through to recompute.
        if self._reader is None and self._identity_feature_dir is not None:
            self._reader = self.__make_reader(write_format)

    def __make_reader(self, fmt: CacheFormat) -> FeatureCacheReader:
        """Instantiate a cache reader for the given format using this instance's validation params.

        Args:
            fmt: The cache format to read.

        Returns:
            A configured ``FeatureCacheReader`` for ``fmt``.
        """
        match fmt:
            case CacheFormat.PARQUET:
                return ParquetFeatureCacheReader(
                    FEATURE_VERSION,
                    self._pose_hash,
                    self._distance_scale_factor,
                    self._converter_revision,
                )
            case CacheFormat.HDF5:
                return HDF5FeatureCacheReader(
                    FEATURE_VERSION,
                    self._pose_hash,
                    self._distance_scale_factor,
                    self._converter_revision,
                )
            case _:
                raise NotImplementedError(f"Unsupported cache format: {fmt}")

    def __initialize_from_pose_estimation(self, pose_est: PoseLike):
        """Compute per-frame features from a PoseLike object and cache them

        The features are written to the feature cache only when this instance was
        given a project directory; with ``directory=None`` they are kept in memory.

        Args:
            pose_est: pose object used to initialize self

        Returns:
            None
        """
        # indicate this identity exists in this frame
        self._frame_valid = pose_est.identity_mask(self._identity)

        self._per_frame = self._keypoint_mask
        for key in self._feature_modules:
            self._per_frame.update(self._feature_modules[key].per_frame(self._identity))

        if self._identity_feature_dir is not None:
            self.__save_per_frame()

    def __load_from_file(self) -> None:
        """Initialize from state previously saved in a cache file on disk.

        Raises:
            OSError: If unable to open the cache file.
            FeatureVersionException: If the cached feature version differs from
                the current ``FEATURE_VERSION``.
            PoseHashException: If the pose file contents changed since the
                cache was written.
            DistanceScaleException: If the distance scale factor differs from
                the cached value.
        """
        cache_data = self._reader.read_per_frame(self._identity_feature_dir)
        self._frame_valid = cache_data.frame_valid
        assert len(self._frame_valid) == self._num_frames
        # Store the flat dict directly; skip unflatten here.
        # _per_frame is built lazily by get_per_frame() if the nested format is needed.
        self._per_frame_flat = cache_data.features

    def __save_per_frame(self) -> None:
        """Save per-frame features to the cache."""
        closest_identities = None
        closest_fov_identities = None
        if self._compute_social_features:
            closest_data = self._feature_modules[SocialFeatureGroup.name()].closest_identities
            closest_identities = closest_data.closest_identities
            closest_fov_identities = closest_data.closest_fov_identities

        closest_corners = None
        wall_distances: dict[str, npt.NDArray[np.float64]] = {}
        avg_wall_length = None
        closest_lixit = None
        if LandmarkFeatureGroup.name() in self._feature_modules:
            corner_info = self._feature_modules[LandmarkFeatureGroup.name()].get_corner_info(
                self._identity
            )
            closest_corners = corner_info.get_closest_corner(self._identity)
            if closest_corners is not None:
                wall_distances = corner_info.get_wall_distances(self._identity)
                avg_wall_length = float(corner_info.get_avg_wall_length(self._identity))
            lixit_info = self._feature_modules[LandmarkFeatureGroup.name()].get_lixit_info(
                self._identity
            )
            closest_lixit = lixit_info.get_closest_lixit(self._identity)

        metadata = FeatureCacheMetadata(
            feature_version=self._version,
            identity=self._identity,
            num_frames=self._num_frames,
            pose_hash=self._pose_hash,
            converter_revision=self._converter_revision,
            distance_scale_factor=self._distance_scale_factor,
            avg_wall_length=avg_wall_length,
        )
        cache_data = PerFrameCacheData(
            frame_valid=self._frame_valid,
            features=self.merge_per_frame_features(self._per_frame),
            closest_identities=closest_identities,
            closest_fov_identities=closest_fov_identities,
            closest_corners=closest_corners,
            closest_lixit=closest_lixit,
            wall_distances=wall_distances,
        )
        self._writer.write_per_frame(self._identity_feature_dir, metadata, cache_data)

    def __save_window_features(self, features: WindowFeatureMap, window_size: int) -> None:
        """Save window features to the cache.

        Args:
            features: Window features as returned by ``__compute_window_features()``.
            window_size: Window size used to compute the features.
        """
        metadata = FeatureCacheMetadata(
            feature_version=self._version,
            identity=self._identity,
            num_frames=self._num_frames,
            pose_hash=self._pose_hash,
            converter_revision=self._converter_revision,
            distance_scale_factor=self._distance_scale_factor,
        )
        self._writer.write_window(
            self._identity_feature_dir,
            metadata,
            window_size,
            self.merge_window_features(features),
        )

    def __load_window_features(self, window_size: int) -> WindowFeatureMap:
        """Load window features from the cache.

        Args:
            window_size: Window size to load.

        Raises:
            OSError: If unable to open the cache file.
            AttributeError: If the cache does not contain features for
                ``window_size``.
            FeatureVersionException: If the cached feature version differs.
            PoseHashException: If the pose file contents changed.
            DistanceScaleException: If the distance scale factor differs.
            _MissingSocialFeatures: If social features are needed but the cache
                was written without them.

        Returns:
            Window feature dict in the nested format produced by
            ``__compute_window_features()``.
        """
        flat = self._reader.read_window(self._identity_feature_dir, window_size)
        if self._compute_social_features and not _has_social_columns(flat):
            raise _MissingSocialFeatures

        # validate cache returned expected number of frames
        if flat:
            first = next(iter(flat.values()))
            assert len(first) == self._num_frames
        # caches written before window features were float32 hold float64
        _float64_to_float32(flat)
        return self._unflatten_window(flat)

    def _labeled_frame_mask(self, labels: npt.NDArray[np.integer]) -> npt.NDArray[np.bool_]:
        """Return the mask selecting the frames a feature request should keep.

        A frame counts only when the user labeled it *and* this identity exists in
        it. Every ``get_*`` method on this class that takes ``labels`` narrows its
        arrays with this one mask, so the rows they return line up with each other
        and with the labels the caller passed in, provided those labels are already
        identity-masked (NONE wherever the identity is missing, as
        ``TrackLabels.labels_masked_to_identity()`` returns). A caller that drops only
        NONE labels from raw labels would keep frames this mask drops, misaligning
        every later row. Defining it once is what keeps them from drifting apart: a
        classifier trained on per-frame rows is scored on window rows selected the
        same way, and a mismatch there would silently pair each row with the wrong
        frame's label rather than fail.

        Args:
            labels: Per-frame label array of
                :class:`~jabs.project.track_labels.TrackLabels.Label` values, one
                element per frame of the video.

        Returns:
            Boolean array of length ``num_frames``, True on the frames to keep.
        """
        return (labels != jabs.project.track_labels.TrackLabels.Label.NONE) & (
            self._identity_mask != 0
        )

    def get_window_features(
        self, window_size: int, labels: np.ndarray | None = None, force: bool = False
    ) -> WindowFeatureMap:
        """get window features for a given window size, computing them if they are not already cached

        Args:
            window_size: number of frames on each side of the current
                frame to include in the window
            labels: optional frame labels, if present then only features
                for labeled frames will be returned
            force: recompute the window features even if they are already
                cached for this window size

        Note:
            if labels is None, this will also include values for frames where
            the identity does not exist. These get filtered out when filtering out
            unlabeled frames, since those frames are always unlabeled.

        Returns:
            window features for given window size. the format is
            documented in the docstring for __compute_window_features

            features are filtered by self.op_settings
        """
        if force or self._identity_feature_dir is None:
            features = self.__compute_window_features(window_size)
            if self._identity_feature_dir is not None and self._cache_window:
                self.__save_window_features(features, window_size)

        else:
            try:
                # cached window features exist for this window size, load them
                features = self.__load_window_features(window_size)
                logger.debug(
                    "Loaded window-%d features from cache for identity %d",
                    window_size,
                    self._identity,
                )
            except (
                OSError,
                AttributeError,
                FeatureVersionException,
                DistanceScaleException,
                PoseHashException,
                _MissingSocialFeatures,
            ) as e:
                # no cached window features for this window size, the cached
                # feature version is not compatible, or the pose file changed.
                # compute the features and return after saving
                logger.info(
                    "Cache miss for identity %d window-%d features (%s); recomputing",
                    self._identity,
                    window_size,
                    type(e).__name__,
                    exc_info=True,
                )
                features = self.__compute_window_features(window_size)

                if self._identity_feature_dir is not None and self._cache_window:
                    self.__save_window_features(features, window_size)

        if labels is None:
            final_features = features

        else:
            # return only features for labeled frames where the identity exists
            labeled = self._labeled_frame_mask(labels)
            final_features = {
                feature_module_name: {
                    window_module_name: {
                        feature_name: feature_vector[labeled]
                        for feature_name, feature_vector in window_module.items()
                    }
                    for window_module_name, window_module in feature_module.items()
                }
                for feature_module_name, feature_module in features.items()
            }

        # filter features based on op_settings
        if self._op_settings is not None:
            final_features = self._filter_base_features_by_op(final_features)
            # window ops (e.g. 'window' or 'fft') are handled differently
            final_features = self._filter_window_features_by_op(final_features)

        return final_features

    def _compute_base_filter_names(self) -> list[str]:
        """Return the list of top-level module names to remove based on op_settings."""
        names: list[str] = []
        for setting_name, sub_settings in self._op_settings.items():
            if setting_name not in _BASE_FILTERS:
                continue
            for sub_key, enabled in sub_settings.items():
                if not enabled:
                    names += _BASE_FILTERS[setting_name].get(sub_key, [])
        return names

    def get_per_frame(self, labels: np.ndarray | None = None) -> PerFrameFeatureMap:
        """get per frame features

        Args:
            labels: if present, only return features for labeled frames

        NOTE: if labels is None, this will include also values for frames where
            the identity does not exist. These get filtered out when filtering out
            unlabeled frames, since those frames are always unlabeled.

        Returns:
            returns per frame features in dictionary with this form

            {
                'pairwise_distances': {
                    'distance1': 1d numpy array,
                    'distance2': 1d numpy array,
                    ...
                },
                'angles': {...},
                'point_speeds': {...},
                ...
            }

            features are filtered by self.op_settings
        """
        if self._per_frame is None:
            self._per_frame = self._unflatten_per_frame(self._per_frame_flat)

        if labels is None:
            features = self._per_frame

        else:
            # return only features for labeled frames where the identity exists
            labeled = self._labeled_frame_mask(labels)
            features = {
                feature_module_name: {
                    feature_name: feature_vector[labeled]
                    for feature_name, feature_vector in feature_module.items()
                }
                for feature_module_name, feature_module in self._per_frame.items()
            }

        if self._op_settings is not None:
            features = self._filter_base_features_by_op(features)

        return features

    def get_per_frame_flat(self, labels: np.ndarray | None = None) -> FlatFeatureMap:
        """Return per-frame features as a flat ``{module feature: array}`` dict.

        When features were loaded from a cache file the flat representation stored
        directly at load time is returned, skipping the unflatten→flatten round-trip
        that ``get_per_frame()`` + ``merge_per_frame_features()`` would otherwise incur.

        Args:
            labels: If provided, only return features for frames where the label is
                not NONE and the identity exists.

        Returns:
            Flat dict mapping ``"module_name feature_name"`` keys to 1-D arrays.
        """
        if self._per_frame_flat is not None:
            if labels is not None:
                labeled = self._labeled_frame_mask(labels)
                flat: FlatFeatureMap = {k: v[labeled] for k, v in self._per_frame_flat.items()}
            else:
                flat = self._per_frame_flat

            if self._op_settings is not None:
                names_to_remove = self._compute_base_filter_names()
                if names_to_remove:
                    flat = {
                        k: v for k, v in flat.items() if k.split(" ", 1)[0] not in names_to_remove
                    }
            return flat

        return self.merge_per_frame_features(self.get_per_frame(labels))

    def get_features(self, window_size: int) -> dict:
        """get features and corresponding frame indexes for classification

        The feature arrays are not filtered: they carry one row per frame of the
        video, including the frames where this identity does not exist, so row
        ``i`` is always frame ``i``. ``frame_indexes`` is the separate list of
        frames the identity *is* valid in, which is what makes it useful here -
        :meth:`~jabs.classifier.Classifier.predict_proba` and its ``predict``
        sibling index their result rows with it to keep the frames where the
        identity has no pose and zero the rest.

        So ``len(frame_indexes)`` equals the feature array length only when the
        identity is present in every frame; do not use it as the row count.

        Args:
            window_size: window size to use

        Returns:
            dictionary with the following keys:

            'per_frame': flat dict with ``"module feature"`` keys, numpy arrays
               of length ``num_frames``
            'window': flat dict with ``"module op feature"`` keys, numpy arrays
               of length ``num_frames``
            'frame_indexes': 1D np array of the global frame indexes where this
               identity is valid, ascending but not necessarily consecutive

            features are filtered by self.op_settings
        """
        per_frame_features = self.get_per_frame_flat()
        window_features = self.merge_window_features(self.get_window_features(window_size))

        indexes = np.arange(self._num_frames)[self._frame_valid == 1]

        return {
            "per_frame": per_frame_features,
            "window": window_features,
            "frame_indexes": indexes,
        }

    def _filter_base_features_by_op(self, features: PerFrameFeatureMap) -> PerFrameFeatureMap:
        """Filter per-frame or window features by op_settings.

        Args:
            features: dict of feature data

        Returns:
            filtered features
        """
        names_to_remove = self._compute_base_filter_names()
        return {k: v for k, v in features.items() if k not in names_to_remove}

    def _filter_window_features_by_op(self, features: WindowFeatureMap) -> WindowFeatureMap:
        """filter window features by the self._op_settings

        Args:
            features: dict of window feature data (must be dict of dict of dict)

        Returns:
            filtered features
        """
        names_to_remove = []
        for setting_name, setting_val in self._op_settings.items():
            if setting_name not in _WINDOW_FILTERS or setting_val is True:
                continue
            names_to_remove = names_to_remove + _WINDOW_FILTERS[setting_name]

        # Since these names are in the second level, we need to filter them there
        filtered_features = {}
        for module_name, module_data in features.items():
            filtered_module_data = {}
            for k, v in module_data.items():
                # Handle the special case where fft_band is a prefix
                if k.startswith("fft_band") and "fft_band" in names_to_remove:
                    continue
                if k not in names_to_remove:
                    filtered_module_data[k] = v
            filtered_features[module_name] = filtered_module_data

        return filtered_features

    def __compute_window_features(self, window_size: int) -> WindowFeatureMap:
        """compute all window features using a given window size

        Args:
            window_size: number of frames on each side of the current frame to include in the window
                (so, for example, if window_size = 5, then the total number of frames
                in the window is 11)

        Returns:
            dictionary of the form:
        {
            'angles' {
                'mean': {
                    'angle1': 1d numpy float32 array,
                    'angle2': 1d numpy float32 array,
                    'angle3': 1d numpy float32 array,
                }
                'std_dev': {
                    'angle1': 1d numpy float32 array,
                    'angle2': 1d numpy float32 array,
                    'angle3': 1d numpy float32 array,
                }
            },
            'pairwise_distances' {
                'mean': {...},
                'median': {...},
                'std_dev': {...},
                'max': {...},
                'min': {...}),
            },
            'point_speeds': {...},
            ...
        }
        """
        # When per-frame features are loaded from cache, they may only exist in
        # flattened form (_per_frame_flat) until explicitly requested. Window
        # feature modules expect the nested _per_frame mapping.
        if self._per_frame is None and self._per_frame_flat is not None:
            self._per_frame = self._unflatten_per_frame(self._per_frame_flat)
        if self._per_frame is None:
            raise RuntimeError(
                "Per-frame features are unavailable for window feature computation."
            )

        window_features = {}

        for key in self._feature_modules:
            window_features.update(
                self._feature_modules[key].window(self._identity, window_size, self._per_frame)
            )

        for module_features in window_features.values():
            for op_features in module_features.values():
                _float64_to_float32(op_features)

        return window_features

    @classmethod
    def merge_per_frame_features(cls, features: PerFrameFeatureMap) -> FlatFeatureMap:
        """merge a dict of per-frame features

        Each element in the dict is a set of per-frame features computed for an individual animal.

        Args:
            features: list of per-frame feature instances

        Returns:
            dict of the form
        {
            'feature_1_name': feature_1_vector,
            'feature_2_name': feature_2_vector,
            'feature_3_name': feature_3_vector,
        }
        """
        merged_features = {}

        for feature_module_name, feature_module in features.items():
            if feature_module is None:
                logger.warning("Feature module '%s' contains no features", feature_module_name)
                continue
            for feature_name, feature_vector in feature_module.items():
                merged_features[f"{feature_module_name} {feature_name}"] = feature_vector

        return merged_features

    @classmethod
    def merge_window_features(cls, features: WindowFeatureMap) -> FlatFeatureMap:
        """merge a dict of window features where each element in the dict is the set of window features computed for an individual animal

        Args:
            features: dict of window feature dicts

        Returns:
            dictionary of the form:
        {
            'mod1 feature_1_name': mod1_feature_1_vector,
            'mod2 feature_2_name': mod2_feature_2_vector,
            'mod1 feature_2_name': mod1_feature_2_vector,
            'mod2 feature_2_name': mod2_feature_2_vector,
            ...
        }
        """
        merged_features = {}

        for feature_module_name, feature_module in features.items():
            for window_name, window_group in feature_module.items():
                for feature_name, feature_vector in window_group.items():
                    merged_features[f"{feature_module_name} {window_name} {feature_name}"] = (
                        feature_vector
                    )

        return merged_features

    @staticmethod
    def _unflatten_per_frame(flat: FlatFeatureMap) -> PerFrameFeatureMap:
        """Reconstruct a nested per-frame feature dict from a flat merged dict.

        Inverse of `merge_per_frame_features`. Splits
        ``"module_name feature_name"`` keys on the first space to recover the
        two-level nested structure expected by the rest of ``IdentityFeatures``.

        Args:
            flat: Flat dict as returned by the cache reader.

        Returns:
            Nested dict ``{module_name: {feature_name: array}}``.
        """
        nested: PerFrameFeatureMap = {}
        for key, values in flat.items():
            module_name, feature_name = key.split(" ", 1)
            nested.setdefault(module_name, {})[feature_name] = values
        return nested

    @staticmethod
    def _unflatten_window(flat: FlatFeatureMap) -> WindowFeatureMap:
        """Reconstruct a nested window feature dict from a flat merged dict.

        Inverse of `merge_window_features`. Splits
        ``"module_name window_op feature_name"`` keys on the first two spaces
        to recover the three-level nested structure expected by the rest of
        ``IdentityFeatures``.

        Args:
            flat: Flat dict as returned by the cache reader.

        Returns:
            Nested dict ``{module_name: {window_op: {feature_name: array}}}``.
        """
        nested: WindowFeatureMap = {}
        for key, values in flat.items():
            module_name, window_op, feature_name = key.split(" ", 2)
            nested.setdefault(module_name, {}).setdefault(window_op, {})[feature_name] = values
        return nested

    @classmethod
    def get_available_extended_features(
        cls,
        capabilities: AbstractSet[PoseCapability],
        static_objects: AbstractSet[str],
        **kwargs,
    ) -> dict[str, list[str]]:
        """get all the extended features that can be used given pose capabilities and available static objects

        Args:
            capabilities: pose capabilities available (for a project, those every
                pose file provides)
            static_objects: static object names
            **kwargs: additional keyword arguments that might be used to
                determine if a feature is supported for a given pose
                file

        Returns:
            dictionary of supported extended features, where the keys
            are "feature group" name(s) and values are feature names that can
            be used from that group

        Todo:
         - social features probably should get moved into the 'extended'
          features, but they are still handled as a special case
        """
        return {
            feature_group.name(): feature_group.get_supported_feature_modules(
                capabilities, static_objects, **kwargs
            )
            for feature_group in _EXTENDED_FEATURE_MODULES
        }
