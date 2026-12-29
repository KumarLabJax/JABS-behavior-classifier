"""Parquet feature cache reader and writer."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

from jabs.core.exceptions import FeatureVersionException
from jabs.core.types import FeatureCacheMetadata, PerFrameCacheData
from jabs.io.feature_cache.base import (
    ColumnSelector,
    FeatureCacheReader,
    FeatureCacheWriter,
)

logger = logging.getLogger(__name__)

# Increment when the Parquet cache layout changes in a backward-incompatible way.
PARQUET_FORMAT_VERSION: int = 1

# Column name constants for auxiliary (non-feature) columns in per_frame.parquet.
_AUXILIARY_PREFIX = "_jabs_"
_COL_FRAME_VALID = "_jabs_frame_valid"
_COL_CLOSEST_IDENTITIES = "_jabs_closest_identities"
_COL_CLOSEST_FOV_IDENTITIES = "_jabs_closest_fov_identities"
_COL_CLOSEST_CORNERS = "_jabs_closest_corners"
_COL_CLOSEST_LIXIT = "_jabs_closest_lixit"
_COL_WALL_PREFIX = "_jabs_wall_"

_METADATA_FILENAME = "metadata.json"
_PER_FRAME_FILENAME = "per_frame.parquet"
_WINDOW_FILENAME_TEMPLATE = "window_{size}.parquet"


def _metadata_to_dict(metadata: FeatureCacheMetadata) -> dict[str, object]:
    """Serialize ``FeatureCacheMetadata`` to a JSON-compatible dict.

    ``cached_window_sizes`` is converted to a sorted list for a stable,
    human-readable representation. ``format_version`` is always
    ``PARQUET_FORMAT_VERSION``.

    Args:
        metadata: Metadata to serialize.

    Returns:
        Dict suitable for writing to ``metadata.json``.
    """
    return {
        "feature_version": metadata.feature_version,
        "format_version": PARQUET_FORMAT_VERSION,
        "identity": metadata.identity,
        "num_frames": metadata.num_frames,
        "pose_hash": metadata.pose_hash,
        "distance_scale_factor": float(metadata.distance_scale_factor)
        if metadata.distance_scale_factor is not None
        else None,
        "avg_wall_length": float(metadata.avg_wall_length)
        if metadata.avg_wall_length is not None
        else None,
        "cached_window_sizes": sorted(metadata.cached_window_sizes),
        "converter_revision": metadata.converter_revision,
    }


def _write_metadata_json(identity_dir: Path, metadata: FeatureCacheMetadata) -> None:
    """Write ``metadata.json`` into ``identity_dir``.

    Args:
        identity_dir: Directory for this identity's cache.
        metadata: Metadata to serialize and write.
    """
    path = identity_dir / _METADATA_FILENAME
    with path.open("w", encoding="utf-8") as f:
        json.dump(_metadata_to_dict(metadata), f, indent=2)


def _require_pyarrow() -> None:
    """Raise ``ImportError`` with an actionable message if pyarrow is not installed."""
    if pa is None or pq is None:
        raise ImportError(
            "pyarrow is required to use the Parquet feature cache. "
            "Install jabs-io with the 'parquet' extra: "
            "pip install 'jabs-io[parquet]'"
        )


class ParquetFeatureCacheWriter(FeatureCacheWriter):
    """Writes per-frame and window features to Parquet files with LZ4 compression.

    Per-frame features and auxiliary arrays are written to ``per_frame.parquet``.
    Window features for each window size are written to
    ``window_{size}.parquet``. Cache metadata (versions, hashes, window size
    bookkeeping) is stored in ``metadata.json``.

    Write ordering guarantees:
    - ``write_per_frame``: Parquet file first, then ``metadata.json``. An
      incomplete write therefore leaves no sentinel file and the partial cache
      is ignored by ``detect_cache_format()``.
    - ``write_window``: Parquet file first, then ``metadata.json`` is updated
      with the new window size. A crash between the two steps leaves an
      unregistered window file that is simply ignored on the next read.
    """

    def __init__(self) -> None:
        """Initialize the writer, raising ``ImportError`` if pyarrow is absent."""
        _require_pyarrow()

    def write_per_frame(
        self,
        identity_dir: Path,
        metadata: FeatureCacheMetadata,
        data: PerFrameCacheData,
    ) -> None:
        """Write per-frame features and auxiliary arrays to ``per_frame.parquet``.

        Creates ``identity_dir`` and any missing parents. Writes
        ``per_frame.parquet`` first, then ``metadata.json`` with an empty
        ``cached_window_sizes`` list so that an incomplete write leaves no
        sentinel file. Window files of the cache this replaces are deleted.

        Column ordering: ``_jabs_frame_valid`` first, then other ``_jabs_*``
        auxiliary columns, then feature columns sorted alphabetically.

        Args:
            identity_dir: Directory for this identity's cache.
            metadata: Versioning and validation metadata to persist in
                ``metadata.json``.
            data: Per-frame feature arrays and auxiliary arrays to write.

        Raises:
            ValueError: If exactly one of ``closest_identities`` /
                ``closest_fov_identities`` is provided, or if
                ``closest_corners`` is present but ``metadata.avg_wall_length``
                is ``None``.
        """
        if (data.closest_identities is None) != (data.closest_fov_identities is None):
            raise ValueError(
                "closest_identities and closest_fov_identities must both be provided "
                "or both be None; got one without the other"
            )
        if data.closest_corners is not None and metadata.avg_wall_length is None:
            raise ValueError(
                "metadata.avg_wall_length must be set when data.closest_corners is present"
            )

        identity_dir.mkdir(mode=0o775, exist_ok=True, parents=True)
        parquet_path = identity_dir / _PER_FRAME_FILENAME
        logger.info("Writing Parquet per-frame feature cache to %s", parquet_path)

        # Build columns in the specified order first _jabs_frame_valid followed by other _jabs_*,
        columns: dict[str, npt.NDArray[np.generic]] = {}
        columns[_COL_FRAME_VALID] = data.frame_valid
        if data.closest_identities is not None:
            columns[_COL_CLOSEST_IDENTITIES] = data.closest_identities
            columns[_COL_CLOSEST_FOV_IDENTITIES] = data.closest_fov_identities
        if data.closest_corners is not None:
            columns[_COL_CLOSEST_CORNERS] = data.closest_corners
        if data.closest_lixit is not None:
            columns[_COL_CLOSEST_LIXIT] = data.closest_lixit
        for direction, values in sorted(data.wall_distances.items()):
            columns[f"{_COL_WALL_PREFIX}{direction}"] = values

        # then add  feature columns sorted alphabetically.
        for feature_key in sorted(data.features):
            columns[feature_key] = data.features[feature_key]

        table = pa.table({k: pa.array(v) for k, v in columns.items()})
        # Dictionary encoding is off: pyarrow tries it on every column by default, but
        # most feature columns are continuous floats, so it costs more than it saves
        # overall. A few low-cardinality columns grow, but the cache shrinks and writes
        # faster. It doesn't change the values read back.
        pq.write_table(table, parquet_path, compression="lz4", use_dictionary=False)
        logger.debug("Wrote %d per-frame feature columns to %s", len(data.features), parquet_path)

        # metadata.json is written last; its presence is the sentinel for a valid cache.
        initial_metadata = replace(metadata, cached_window_sizes=frozenset())
        _write_metadata_json(identity_dir, initial_metadata)
        logger.debug("Wrote metadata.json for identity %d", metadata.identity)

        # The new metadata lists no window sizes, so nothing would read these again.
        for window_path in identity_dir.glob(_WINDOW_FILENAME_TEMPLATE.format(size="*")):
            try:
                window_path.unlink(missing_ok=True)
            except OSError as e:
                # Only leaves an unread file behind, so the cache is still good. Windows
                # refuses while another process has the file open.
                logger.warning("Unable to delete the replaced %s: %s", window_path, e)

    def write_window(
        self,
        identity_dir: Path,
        metadata: FeatureCacheMetadata,
        window_size: int,
        data: dict[str, npt.NDArray[np.generic]],
    ) -> None:
        """Write window features for one window size to ``window_{size}.parquet``.

        Writes the Parquet file first, then reads ``metadata.json``, appends
        ``window_size`` to ``cached_window_sizes``, and writes ``metadata.json``
        back. Columns are sorted alphabetically for a stable output layout.

        Args:
            identity_dir: Directory for this identity's cache.
            metadata: Current cache metadata. The ``cached_window_sizes`` field
                is ignored; ``metadata.json`` is read from disk to obtain the
                accumulated set of previously written window sizes, because
                callers construct metadata fresh for each call without carrying
                that set forward.
            window_size: Window size these features were computed for.
            data: Flat dict mapping ``"module_name window_op feature_name"``
                to shape-``(n_frames,)`` arrays.
        """
        parquet_path = identity_dir / _WINDOW_FILENAME_TEMPLATE.format(size=window_size)
        logger.info("Writing Parquet window-%d feature cache to %s", window_size, parquet_path)

        table = pa.table({k: pa.array(data[k]) for k in sorted(data)})
        pq.write_table(table, parquet_path, compression="lz4", use_dictionary=False)
        logger.debug(
            "Wrote %d window-%d feature columns to %s",
            len(data),
            window_size,
            parquet_path,
        )

        # Read cached_window_sizes from disk rather than from the caller-supplied
        # metadata, because callers construct metadata fresh for each call and do
        # not carry forward the accumulated set of previously written window sizes.
        metadata_path = identity_dir / _METADATA_FILENAME
        with metadata_path.open() as f:
            raw: dict[str, object] = json.load(f)
        existing_sizes: frozenset[int] = frozenset(int(s) for s in raw["cached_window_sizes"])  # type: ignore[arg-type]
        updated_metadata = replace(metadata, cached_window_sizes=existing_sizes | {window_size})
        _write_metadata_json(identity_dir, updated_metadata)
        logger.debug(
            "Updated metadata.json cached_window_sizes for identity %d: %s",
            metadata.identity,
            sorted(updated_metadata.cached_window_sizes),
        )


class ParquetFeatureCacheReader(FeatureCacheReader):
    """Reads per-frame and window features from Parquet feature cache files.

    The cache consists of ``per_frame.parquet``, zero or more
    ``window_{size}.parquet`` files, and ``metadata.json`` in the identity
    directory. ``metadata.json`` is the sentinel whose presence indicates a
    complete cache.

    Validation order on every read: ``format_version`` is checked first
    (raises ``FeatureVersionException`` if it does not match
    ``PARQUET_FORMAT_VERSION``), then the base-class checks for
    ``feature_version``, ``pose_hash``, and ``distance_scale_factor``.

    Error recovery:
    - ``per_frame.parquet`` unreadable → ``OSError`` is raised and the files
      are left alone, so a caller that only reads (BALE) never deletes a cache.
      ``IdentityFeatures`` clears the cache and recomputes.
    - ``window_{size}.parquet`` unreadable → ``window_size`` is removed from
      ``cached_window_sizes`` in ``metadata.json`` and ``AttributeError`` is
      raised so only that window size is recomputed.
    """

    def __init__(
        self,
        expected_feature_version: int,
        expected_pose_hash: str,
        expected_distance_scale_factor: float | None,
        expected_converter_revision: int | None = None,
    ) -> None:
        """Initialize the reader, raising ``ImportError`` if pyarrow is absent.

        Args:
            expected_feature_version: Value of ``FEATURE_VERSION`` from
                ``features.py``; used to detect stale caches.
            expected_pose_hash: Hash of the pose file at the time features were
                requested; used to detect caches built from a different pose file.
            expected_distance_scale_factor: Pixels-to-cm scale factor, or ``None``
                when not using cm units.
            expected_converter_revision: Converter revision of a converted
                legacy pose file, or ``None`` for a unified pose file.
        """
        _require_pyarrow()
        super().__init__(
            expected_feature_version,
            expected_pose_hash,
            expected_distance_scale_factor,
            expected_converter_revision,
        )

    @staticmethod
    def _read_raw_metadata(identity_dir: Path) -> dict[str, object]:
        """Read and parse ``metadata.json``.

        Args:
            identity_dir: Directory for this identity's cache.

        Returns:
            Parsed JSON content as a plain dict.

        Raises:
            OSError: If ``metadata.json`` cannot be opened or contains invalid JSON.
        """
        path = identity_dir / _METADATA_FILENAME
        try:
            with path.open(encoding="utf-8") as f:
                return json.load(f)  # type: ignore[return-value]
        except ValueError as exc:
            # json.JSONDecodeError is a subclass of ValueError; normalize to OSError
            # so callers treat malformed metadata the same as a missing file.
            raise OSError(f"Invalid JSON in cache metadata at {path}") from exc

    @staticmethod
    def _metadata_from_dict(raw: dict[str, object]) -> FeatureCacheMetadata:
        """Construct ``FeatureCacheMetadata`` from a parsed ``metadata.json`` dict.

        Args:
            raw: Dict as returned by ``_read_raw_metadata``.

        Returns:
            Populated ``FeatureCacheMetadata`` instance.

        Raises:
            FeatureVersionException: A required key is missing or has an
                incompatible type, indicating a schema change or corrupt file.
        """
        try:
            scale = raw["distance_scale_factor"]
            wall = raw["avg_wall_length"]
            # absent from caches written before converted files recorded it
            revision = raw.get("converter_revision")
            return FeatureCacheMetadata(
                feature_version=int(raw["feature_version"]),  # type: ignore[arg-type]
                identity=int(raw["identity"]),  # type: ignore[arg-type]
                num_frames=int(raw["num_frames"]),  # type: ignore[arg-type]
                pose_hash=str(raw["pose_hash"]),
                distance_scale_factor=float(scale) if scale is not None else None,  # type: ignore[arg-type]
                avg_wall_length=float(wall) if wall is not None else None,  # type: ignore[arg-type]
                cached_window_sizes=frozenset(
                    int(s)
                    for s in raw["cached_window_sizes"]  # type: ignore[union-attr]
                ),
                converter_revision=int(revision) if revision is not None else None,  # type: ignore[arg-type]
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Failed to parse cache metadata: %s", exc)
            raise FeatureVersionException from exc

    @staticmethod
    def _check_format_version(raw: dict[str, object]) -> None:
        """Raise ``FeatureVersionException`` if ``format_version`` is unexpected.

        Args:
            raw: Dict as returned by ``_read_raw_metadata``.

        Raises:
            FeatureVersionException: ``format_version`` is missing, has an
                incompatible type, or does not equal ``PARQUET_FORMAT_VERSION``.
        """
        try:
            stored = int(raw["format_version"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Missing or invalid format_version in cache metadata: %s", exc)
            raise FeatureVersionException from exc
        if stored != PARQUET_FORMAT_VERSION:
            logger.debug(
                "Parquet format version mismatch: expected %d, got %d",
                PARQUET_FORMAT_VERSION,
                stored,
            )
            raise FeatureVersionException

    def read_metadata(self, identity_dir: Path) -> FeatureCacheMetadata:
        """Read and return validated cache metadata from ``metadata.json``.

        Checks ``format_version`` before delegating to the base-class
        ``_validate`` for the remaining fields.

        Args:
            identity_dir: Directory for this identity's cache.

        Raises:
            FeatureVersionException: ``feature_version`` or ``format_version``
                mismatch.
            PoseHashException: ``pose_hash`` mismatch.
            DistanceScaleException: ``distance_scale_factor`` mismatch.
            OSError: If ``metadata.json`` cannot be read.
        """
        logger.debug("Reading Parquet cache metadata from %s", identity_dir)

        raw = self._read_raw_metadata(identity_dir)
        self._check_format_version(raw)

        metadata = self._metadata_from_dict(raw)
        self._validate(metadata)

        return metadata

    def read_per_frame_columns(
        self,
        identity_dir: Path,
        select_columns: Callable[[list[str]], list[str]],
        *,
        use_threads: bool = True,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_], list[str]]:
        """Read only some feature columns of ``per_frame.parquet``, plus the frame-valid mask.

        Reads the file's schema, asks ``select_columns`` which columns to load, and
        reads only those (and ``_jabs_frame_valid`` when present). Unlike
        :meth:`read_per_frame`, this does not validate the metadata: call
        :meth:`read_metadata` first.

        Args:
            identity_dir: Directory for this identity's cache.
            select_columns: Given every column name in the file, returns the
                feature columns to load, in order.
            use_threads: Whether PyArrow should decode columns using its internal
                thread pool. Callers that already read from several threads can
                pass ``False`` to avoid oversubscribing the CPU.

        Returns:
            ``(features, frame_valid, columns)``: a float32 array of shape
            ``(n_frames, len(columns))`` (NaN kept), a bool mask of valid frames
            (all True when the file has no frame-valid column), and the columns
            loaded.

        Raises:
            OSError: If ``per_frame.parquet`` is missing.
            pyarrow.ArrowException: If it cannot be parsed.
        """
        parquet_path = identity_dir / _PER_FRAME_FILENAME
        with pq.ParquetFile(parquet_path) as pf:
            all_cols = pf.schema_arrow.names
            feat_cols = select_columns(all_cols)
            has_valid_col = _COL_FRAME_VALID in all_cols
            read_cols = (
                list(dict.fromkeys([_COL_FRAME_VALID, *feat_cols]))
                if has_valid_col
                else list(dict.fromkeys(feat_cols))
            )

            if read_cols:
                table = pf.read(columns=read_cols, use_threads=use_threads)
                n_rows = table.num_rows
            else:
                table = None
                n_rows = pf.metadata.num_rows

        if has_valid_col and table is not None:
            valid_arr = table.column(_COL_FRAME_VALID).to_numpy(zero_copy_only=False)
            frame_valid = np.asarray(valid_arr, dtype=np.uint8) > 0
        else:
            frame_valid = np.ones(n_rows, dtype=bool)

        features = np.zeros((n_rows, len(feat_cols)), dtype=np.float32)
        if feat_cols and n_rows > 0 and table is not None:
            for j, c_name in enumerate(feat_cols):
                col_np = table.column(c_name).to_numpy(zero_copy_only=False)
                features[:, j] = np.asarray(col_np, dtype=np.float32)
        return features, frame_valid, feat_cols

    def read_per_frame(
        self,
        identity_dir: Path,
        select_columns: ColumnSelector | None = None,
        *,
        include_auxiliary: bool = True,
    ) -> PerFrameCacheData:
        """Read features from ``per_frame.parquet``, and auxiliary arrays if ``include_auxiliary``.

        Validates metadata first.

        ``_jabs_*`` columns are mapped to their corresponding ``PerFrameCacheData``
        fields; all remaining columns are treated as feature columns.

        Args:
            identity_dir: Directory for this identity's cache.
            select_columns: Chooses which feature columns to read; None reads
                them all.
            include_auxiliary: Whether to read the auxiliary arrays. ``frame_valid``
                is read either way.

        Raises:
            FeatureVersionException: ``feature_version`` or ``format_version``
                mismatch.
            PoseHashException: ``pose_hash`` mismatch.
            DistanceScaleException: ``distance_scale_factor`` mismatch.
            OSError: If ``per_frame.parquet`` is missing or unreadable, or its row
                count is not the metadata's ``num_frames``.
        """
        metadata = self.read_metadata(identity_dir)  # validate before touching data files
        parquet_path = identity_dir / _PER_FRAME_FILENAME
        logger.info("Loading Parquet per-frame feature cache from %s", parquet_path)

        try:
            parquet_file = pq.ParquetFile(parquet_path)
            names = parquet_file.schema_arrow.names
        except Exception as exc:
            raise OSError(f"Unreadable per-frame cache at {parquet_path}: {exc}") from exc
        with parquet_file:
            feature_names = [n for n in names if not n.startswith(_AUXILIARY_PREFIX)]
            if select_columns is not None:
                # not in a try block: a bug in the selector is not a damaged cache
                feature_names = select_columns(feature_names)
            auxiliary_names = [
                n
                for n in names
                if n == _COL_FRAME_VALID or (include_auxiliary and n.startswith(_AUXILIARY_PREFIX))
            ]
            try:
                table = parquet_file.read(columns=auxiliary_names + feature_names)
                if table.num_rows != metadata.num_frames:
                    raise ValueError(f"expected {metadata.num_frames} rows, got {table.num_rows}")
                data = self._per_frame_data(table, feature_names)
            except Exception as exc:
                raise OSError(f"Unreadable per-frame cache at {parquet_path}: {exc}") from exc

        logger.debug(
            "Loaded %d per-frame feature columns from %s", len(data.features), parquet_path
        )
        return data

    @staticmethod
    def _per_frame_data(table: pa.Table, feature_names: list[str]) -> PerFrameCacheData:
        """Convert the columns read from ``per_frame.parquet`` to arrays."""
        col_names: set[str] = set(table.schema.names)

        frame_valid: npt.NDArray[np.uint8] = (
            table.column(_COL_FRAME_VALID).to_numpy(zero_copy_only=False).astype(np.uint8)
        )

        closest_identities: npt.NDArray[np.int64] | None = None
        closest_fov_identities: npt.NDArray[np.int64] | None = None
        if _COL_CLOSEST_IDENTITIES in col_names:
            closest_identities = (
                table.column(_COL_CLOSEST_IDENTITIES)
                .to_numpy(zero_copy_only=False)
                .astype(np.int64)
            )
            closest_fov_identities = (
                table.column(_COL_CLOSEST_FOV_IDENTITIES)
                .to_numpy(zero_copy_only=False)
                .astype(np.int64)
            )

        closest_corners: npt.NDArray[np.float64] | None = None
        if _COL_CLOSEST_CORNERS in col_names:
            closest_corners = (
                table.column(_COL_CLOSEST_CORNERS)
                .to_numpy(zero_copy_only=False)
                .astype(np.float64)
            )

        closest_lixit: npt.NDArray[np.uint8] | None = None
        if _COL_CLOSEST_LIXIT in col_names:
            closest_lixit = (
                table.column(_COL_CLOSEST_LIXIT).to_numpy(zero_copy_only=False).astype(np.uint8)
            )

        wall_distances: dict[str, npt.NDArray[np.float64]] = {}
        for col_name in col_names:
            if col_name.startswith(_COL_WALL_PREFIX):
                direction = col_name[len(_COL_WALL_PREFIX) :]
                wall_distances[direction] = (
                    table.column(col_name).to_numpy(zero_copy_only=False).astype(np.float64)
                )

        features: dict[str, npt.NDArray[np.generic]] = {
            name: table.column(name).to_numpy(zero_copy_only=False) for name in feature_names
        }

        return PerFrameCacheData(
            frame_valid=frame_valid,
            features=features,
            closest_identities=closest_identities,
            closest_fov_identities=closest_fov_identities,
            closest_corners=closest_corners,
            closest_lixit=closest_lixit,
            wall_distances=wall_distances,
        )

    def read_window(
        self, identity_dir: Path, window_size: int
    ) -> dict[str, npt.NDArray[np.generic]]:
        """Read window features for a specific window size.

        If ``window_size`` is not recorded in ``cached_window_sizes``,
        ``AttributeError`` is raised immediately. If the Parquet file exists
        in the metadata but is unreadable, ``window_size`` is removed from
        ``cached_window_sizes`` in ``metadata.json`` and ``AttributeError`` is
        raised so only that window size is recomputed.

        Args:
            identity_dir: Directory for this identity's cache.
            window_size: Window size to load.

        Raises:
            AttributeError: If ``window_size`` is not cached, or if the
                corresponding Parquet file is unreadable (size is removed from
                ``metadata.json`` before raising).
            FeatureVersionException: ``feature_version`` or ``format_version``
                mismatch.
            PoseHashException: ``pose_hash`` mismatch.
            DistanceScaleException: ``distance_scale_factor`` mismatch.
            OSError: If ``metadata.json`` cannot be read.
        """
        metadata = self.read_metadata(identity_dir)

        if window_size not in metadata.cached_window_sizes:
            raise AttributeError(
                f"Window size {window_size} not found in Parquet cache at {identity_dir}"
            )

        parquet_path = identity_dir / _WINDOW_FILENAME_TEMPLATE.format(size=window_size)
        logger.info("Loading Parquet window-%d feature cache from %s", window_size, parquet_path)

        try:
            table = pq.read_table(parquet_path)
        except Exception as exc:
            logger.warning(
                "Failed to read window-%d Parquet cache %s; removing from cached_window_sizes: %s",
                window_size,
                parquet_path,
                exc,
                exc_info=True,
            )
            updated_metadata = replace(
                metadata,
                cached_window_sizes=metadata.cached_window_sizes - {window_size},
            )
            _write_metadata_json(identity_dir, updated_metadata)
            raise AttributeError(
                f"Unreadable window-{window_size} cache at {parquet_path}"
            ) from exc

        window_features: dict[str, npt.NDArray[np.generic]] = {}
        for col_name in table.schema.names:
            window_features[col_name] = table.column(col_name).to_numpy(zero_copy_only=False)

        logger.debug(
            "Loaded %d window-%d feature columns from %s",
            len(window_features),
            window_size,
            parquet_path,
        )
        return window_features
