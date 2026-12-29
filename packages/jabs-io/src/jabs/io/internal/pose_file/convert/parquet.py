"""Convert a parquet pose table to a ``jabs.pose-file``.

The table has one row per detected animal per frame, with these columns:

- ``frame``: the frame index, from 0
- ``eartag_code``: the animal's identity, a string. Empty, missing, ``"00"``
  and ``"01"`` mean the animal was not identified; those rows are dropped.
- ``kpt_1_x``, ``kpt_1_y`` .. ``kpt_5_x``, ``kpt_5_y``: the nose, left ear,
  right ear, base of tail and tip of tail, in pixels; ``NaN`` or null where
  the keypoint was not found
- ``bb_left``, ``bb_top``, ``bb_right``, ``bb_bottom``: the bounding box, in
  pixels

Other columns are ignored. Identities are the distinct ear tag codes, sorted;
slot *k* holds identity *k* and ``jabs.identity.external_ids`` records the
codes. The five keypoints go into the ``jabs.mouse12`` skeleton, with the rest
missing. The table records no confidence, so a keypoint with a coordinate gets
confidence 1 and every other keypoint 0.

A lixit summary table, when given, has one row whose ``keypoints`` column holds
``(x, y)`` pairs, three per lixit (tip, left side, right side). It becomes
``jabs.static_objects.lixit``.

Reading parquet needs the ``parquet`` extra (pyarrow).
"""

import importlib.metadata
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import KeypointIndex
from jabs.io.internal.pose_file.convert.convert import VideoOverrides
from jabs.io.internal.pose_file.convert.provenance import TOOL, legacy_hash
from jabs.io.internal.pose_file.convert.sources import CONFIDENCE_THRESHOLD
from jabs.io.internal.pose_file.skeletons import JABS_MOUSE12, jabs_mouse12
from jabs.io.internal.pose_file.types import (
    Component,
    HistoryEntry,
    PoseFile,
    Provenance,
    VideoInfo,
)
from jabs.io.internal.pose_file.writer import write_pose_file

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
except ImportError:
    pa = None  # type: ignore[assignment]
    pc = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# The history entry's source format.
SOURCE_FORMAT = "parquet_pose_table"

# Ear tag codes that mean the animal was not identified.
UNASSIGNED_CODES = frozenset({"", "00", "01"})

# Table keypoint number -> skeleton keypoint.
KEYPOINTS = {
    1: KeypointIndex.NOSE,
    2: KeypointIndex.LEFT_EAR,
    3: KeypointIndex.RIGHT_EAR,
    4: KeypointIndex.BASE_TAIL,
    5: KeypointIndex.TIP_TAIL,
}

_BBOX_COLUMNS = ("bb_left", "bb_top", "bb_right", "bb_bottom")
_COORD_COLUMNS = tuple(f"kpt_{k}_{axis}" for k in KEYPOINTS for axis in ("x", "y"))
REQUIRED_COLUMNS = ("frame", "eartag_code", *_COORD_COLUMNS, *_BBOX_COLUMNS)

_LIXIT_POINTS = 3
_OCCUPIED = "jabs.pose.slot_occupied"


class ParquetConversionError(ValueError):
    """A parquet pose table, or its lixit table, cannot be converted."""


@dataclass(frozen=True)
class ParquetConversion:
    """What a parquet conversion did.

    Attributes:
        source: The pose table.
        destination: The pose file written.
        frames: Frames in the pose file.
        identities: The identities' ear tag codes, in slot order.
        dropped_rows: Rows dropped because their animal was not identified.
        lixits: Lixits written; 0 without a lixit table.
    """

    source: Path
    destination: Path
    frames: int
    identities: tuple[str, ...]
    dropped_rows: int
    lixits: int


@dataclass(frozen=True, eq=False)
class _Table:
    """The assigned rows of a pose table, as arrays.

    Attributes:
        identities: The ear tag codes, sorted; slot k is identity k.
        frame: Each row's frame.
        slot: Each row's slot.
        columns: Each coordinate and bounding box column, as float64.
        dropped_rows: Rows dropped because their animal was not identified.
    """

    identities: tuple[str, ...]
    frame: npt.NDArray[np.int64]
    slot: npt.NDArray[np.int64]
    columns: dict[str, npt.NDArray[np.float64]]
    dropped_rows: int


def _require_pyarrow() -> None:
    """Raise if pyarrow, from the ``parquet`` extra, is not installed."""
    if pq is None:
        raise MissingOptionalDependencyError(
            "Converting a parquet pose table requires the 'parquet' extra "
            "(install with: pip install 'jabs-io[parquet]').",
            extra="parquet",
        )


def _read_parquet(path: Path) -> "pa.Table":
    """Read a parquet file, refusing one pyarrow cannot read."""
    try:
        return pq.read_table(path)
    except (pa.ArrowException, ValueError) as error:
        raise ParquetConversionError(f"{path}: not a readable parquet file: {error}") from error


def _float_column(table: "pa.Table", name: str) -> npt.NDArray[np.float64]:
    """Return a numeric column as float64, with null as NaN."""
    return table.column(name).cast(pa.float64()).to_numpy(zero_copy_only=False)


def _read_table(path: Path, frame_count: int) -> _Table:
    """Read a pose table's identified rows, refusing a table that cannot be converted."""
    table = _read_parquet(path)
    missing = [name for name in REQUIRED_COLUMNS if name not in table.column_names]
    if missing:
        raise ParquetConversionError(f"{path}: missing required column(s): {', '.join(missing)}")

    codes = pc.fill_null(
        pc.utf8_trim_whitespace(table.column("eartag_code").cast(pa.string())), ""
    )
    identities = tuple(sorted(set(pc.unique(codes).to_pylist()) - UNASSIGNED_CODES))
    index = pc.index_in(codes, value_set=pa.array(identities, type=pa.string()))
    assigned = pc.is_valid(index)
    kept = table.filter(assigned)
    dropped = table.num_rows - kept.num_rows

    frame_column = kept.column("frame")
    if frame_column.null_count:
        raise ParquetConversionError(f"{path}: {frame_column.null_count} row(s) have no frame")
    try:
        frame = frame_column.cast(pa.int64()).to_numpy(zero_copy_only=False)
    except pa.ArrowInvalid as error:
        raise ParquetConversionError(f"{path}: frame is not a whole number: {error}") from error
    outside = (frame < 0) | (frame >= frame_count)
    if outside.any():
        raise ParquetConversionError(
            f"{path}: frame {int(frame[outside][0])} is outside the video's {frame_count} "
            "frames; pass the video's frame count"
        )
    slot = index.filter(assigned).cast(pa.int64()).to_numpy(zero_copy_only=False)

    # An animal in two rows of one frame has no single position.
    pairs = frame * max(len(identities), 1) + slot
    unique, counts = np.unique(pairs, return_counts=True)
    if (counts > 1).any():
        repeated = int(unique[counts > 1][0])
        frame_number, slot_number = divmod(repeated, max(len(identities), 1))
        raise ParquetConversionError(
            f"{path}: eartag_code {identities[slot_number]!r} has more than one row "
            f"in frame {frame_number}"
        )

    columns = {name: _float_column(kept, name) for name in (*_COORD_COLUMNS, *_BBOX_COLUMNS)}
    return _Table(identities, frame, slot, columns, dropped)


def read_lixit(path: str | Path) -> npt.NDArray[np.float32]:
    """Read a lixit summary table.

    Args:
        path: The table: one row, whose ``keypoints`` column holds ``(x, y)``
            pairs, three per lixit (tip, left side, right side).

    Returns:
        The lixits, shape ``(lixits, 3, 2)``, in ``(x, y)`` order.

    Raises:
        MissingOptionalDependencyError: If pyarrow is not installed.
        ParquetConversionError: If the table is empty, unreadable, has no
            ``keypoints`` column, or its points are not ``(x, y)`` pairs, three
            per lixit.
    """
    _require_pyarrow()
    path = Path(path)
    table = _read_parquet(path)
    if table.num_rows == 0:
        raise ParquetConversionError(f"{path}: the lixit table is empty; expected one row")
    if "keypoints" not in table.column_names:
        raise ParquetConversionError(f"{path}: missing required column: keypoints")
    try:
        points = np.asarray(table.column("keypoints")[0].as_py(), dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ParquetConversionError(f"{path}: keypoints are not (x, y) pairs: {error}") from error
    if points.ndim != 2 or points.shape[1] != 2:
        raise ParquetConversionError(
            f"{path}: keypoints have shape {points.shape}; expected (x, y) pairs"
        )
    if len(points) % _LIXIT_POINTS:
        raise ParquetConversionError(
            f"{path}: {len(points)} keypoints is not a multiple of {_LIXIT_POINTS} "
            "(tip, left side, right side per lixit)"
        )
    return points.reshape(-1, _LIXIT_POINTS, 2)


def _pose_components(table: _Table, frame_count: int) -> list[Component]:
    """Return the table's rows as pose and identity components."""
    slots = len(table.identities)
    keypoints = len(KeypointIndex)
    frame, slot = table.frame, table.slot

    points = np.full((frame_count, slots, keypoints, 2), np.nan, dtype=np.float32)
    confidence = np.zeros((frame_count, slots, keypoints), dtype=np.float32)
    for number, keypoint in KEYPOINTS.items():
        x, y = table.columns[f"kpt_{number}_x"], table.columns[f"kpt_{number}_y"]
        found = ~(np.isnan(x) | np.isnan(y))
        points[frame[found], slot[found], keypoint.value] = np.stack([x, y], axis=1)[found]
        confidence[frame[found], slot[found], keypoint.value] = 1.0

    occupied = np.zeros((frame_count, slots), dtype=np.bool_)
    occupied[frame, slot] = True

    bbox = np.full((frame_count, slots, 2, 2), np.nan, dtype=np.float32)
    left, top, right, bottom = (table.columns[name] for name in _BBOX_COLUMNS)
    bbox[frame, slot, 0] = np.stack([left, top], axis=1)
    bbox[frame, slot, 1] = np.stack([right, bottom], axis=1)

    components = [
        Component(
            id="jabs.pose.points",
            axes=("frame", "slot", "keypoint", "coord"),
            data=points,
            missing={"policy": "nan"},
            units="pixel",
            coord_order="xy",
            skeleton=JABS_MOUSE12,
        ),
        Component(
            id="jabs.pose.confidence",
            axes=("frame", "slot", "keypoint"),
            data=confidence,
            missing={"policy": "none"},
            units="unitless",
            skeleton=JABS_MOUSE12,
        ),
        Component(
            id="jabs.pose.point_valid",
            axes=("frame", "slot", "keypoint"),
            data=confidence.astype(np.float64) >= CONFIDENCE_THRESHOLD,
            missing={"policy": "none"},
            skeleton=JABS_MOUSE12,
        ),
        Component(
            id=_OCCUPIED,
            axes=("frame", "slot"),
            data=occupied,
            missing={"policy": "none"},
        ),
        Component(
            id="jabs.pose.bbox",
            axes=("frame", "slot", "corner", "coord"),
            data=bbox,
            missing={"policy": "mask", "mask": _OCCUPIED},
            units="pixel",
            coord_order="xy",
        ),
    ]
    if table.identities:
        components.append(
            Component(
                id="jabs.identity.external_ids",
                axes=("identity",),
                data=np.array(table.identities, dtype=object),
                missing={"policy": "none"},
            )
        )
    return components


def _lixit_component(lixit: npt.NDArray[np.float32]) -> Component:
    """Return lixits, ``(lixits, 3, 2)`` in ``(x, y)`` order, as a static object."""
    return Component(
        id="jabs.static_objects.lixit",
        axes=("object", "point", "coord"),
        data=np.ascontiguousarray(lixit, dtype=np.float32),
        missing={"policy": "none"},
        units="pixel",
        coord_order="xy",
        description="Lixits: one point (the tip) or three (tip, left side, right side) each.",
    )


def _convert_entry(
    *,
    source: Path,
    lixit_path: Path | None,
    table: _Table,
    video: VideoOverrides,
    version: str,
    time: str,
) -> HistoryEntry:
    """Return the ``convert`` history entry for one pose table."""
    synthesized = [
        f"skeletons.{JABS_MOUSE12}",
        "jabs.pose.confidence",
        "jabs.pose.point_valid",
        "jabs.pose.slot_occupied",
        "dimensions.identity",
        "video.frame_count",
    ]
    synthesized += [
        f"video.{name}" for name in ("width", "height", "fps") if getattr(video, name) is not None
    ]
    extra: dict = {
        "unassigned_eartag_codes": sorted(UNASSIGNED_CODES),
        "dropped_rows": table.dropped_rows,
        "confidence": "1 for a keypoint with a coordinate, else 0; the table records none",
        "point_valid": {"confidence_threshold": CONFIDENCE_THRESHOLD},
    }
    if lixit_path is not None:
        extra["lixit_source"] = {
            "content_hash": legacy_hash(lixit_path),
            "filename": lixit_path.name,
        }
    return HistoryEntry(
        operation="convert",
        tool=TOOL,
        version=version,
        time=time,
        source={
            "format": SOURCE_FORMAT,
            "content_hash": legacy_hash(source),
            "filename": source.name,
        },
        synthesized=tuple(synthesized),
        extra=extra,
    )


def convert_parquet(
    source: str | Path,
    destination: str | Path,
    *,
    frame_count: int,
    lixit: str | Path | None = None,
    video: VideoOverrides | None = None,
    created: str | None = None,
) -> ParquetConversion:
    """Convert a parquet pose table to a ``jabs.pose-file``.

    The tables are only read. The destination is written atomically and
    deep-checked before it replaces any existing file, so a refusal leaves an
    existing destination as it was.

    Args:
        source: The pose table; see the module docstring for its columns.
        destination: Where to write the pose file.
        frame_count: Frames in the video. The table lists only frames with a
            detection, so it cannot say how long the video is.
        lixit: An optional lixit summary table (see :func:`read_lixit`).
        video: Video facts the table does not record.
        created: The timestamp for the manifest and the history, ISO 8601.
            Defaults to now.

    Returns:
        What the conversion did.

    Raises:
        MissingOptionalDependencyError: If pyarrow is not installed.
        ParquetConversionError: If the destination is the source, a table is
            unreadable or lacks a required column, a frame is outside
            ``frame_count``, an animal has two rows in one frame, or the
            lixit table is malformed.
        ValueError: If ``frame_count`` is not positive.
    """
    _require_pyarrow()
    if frame_count < 1:
        raise ValueError(f"frame_count must be positive, not {frame_count}")
    source, destination = Path(source), Path(destination)
    lixit_path = Path(lixit) if lixit is not None else None
    if destination.resolve() in {source.resolve(), lixit_path and lixit_path.resolve()}:
        raise ParquetConversionError(
            f"{destination}: the destination is an input; refusing to overwrite it"
        )
    logger.info("converting parquet pose table %s to %s", source, destination)
    video = video or VideoOverrides()
    stamp = created or datetime.now(UTC).isoformat()
    version = importlib.metadata.version("jabs-io")

    table = _read_table(source, frame_count)
    lixit_points = read_lixit(lixit_path) if lixit_path is not None else None
    components = _pose_components(table, frame_count)
    if lixit_points is not None and len(lixit_points):
        components.append(_lixit_component(lixit_points))

    slots = len(table.identities)
    pose_file = PoseFile(
        dimensions={"frame": frame_count, "slot": slots, "identity": slots},
        video=VideoInfo(
            frame_count=frame_count, width=video.width, height=video.height, fps=video.fps
        ),
        skeletons={JABS_MOUSE12: jabs_mouse12()},
        components=tuple(components),
        provenance=Provenance(
            history=(
                _convert_entry(
                    source=source,
                    lixit_path=lixit_path,
                    table=table,
                    video=video,
                    version=version,
                    time=stamp,
                ),
            )
        ),
    )
    write_pose_file(pose_file, destination, created=stamp, deep=True)

    result = ParquetConversion(
        source=source,
        destination=destination,
        frames=frame_count,
        identities=table.identities,
        dropped_rows=table.dropped_rows,
        lixits=0 if lixit_points is None else len(lixit_points),
    )
    logger.info(
        "converted %s: %d frames, %d identities, %d unidentified row(s) dropped",
        source,
        frame_count,
        slots,
        table.dropped_rows,
    )
    return result
