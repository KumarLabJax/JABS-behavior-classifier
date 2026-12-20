"""Read and write behavior table CSV files in the layout JABS-postprocess used.

A table file is two CSV tables, one after the other. The first is a one-row
header that records the behavior, how its predictions were postprocessed and
the unit of its distances; the second is the table itself::

    Behavior,Interpolate Size,Stitch Gap,Min Bout Length,Distance Unit
    grooming,5,300,90,cm
    exp_prefix,video_name,time,animal_idx,...
    ...

so ``pandas.read_csv(path, skiprows=2)`` reads the table and
``pandas.read_csv(path, nrows=1)`` the header, as code written for
JABS-postprocess's tables does.
"""

from __future__ import annotations

import enum
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_BEHAVIOR = "Behavior"
_INTERPOLATE = "Interpolate Size"
_STITCH = "Stitch Gap"
_MIN_BOUT = "Min Bout Length"
_DISTANCE_UNIT = "Distance Unit"
HEADER_COLUMNS: tuple[str, ...] = (_BEHAVIOR, _INTERPOLATE, _STITCH, _MIN_BOUT, _DISTANCE_UNIT)
# the header of a table written before the distance unit was recorded
_HEADER_COLUMNS_WITHOUT_UNIT: tuple[str, ...] = HEADER_COLUMNS[:-1]

# text columns, read verbatim: a value such as "NA", "None" or "" is not missing
_TEXT_COLUMNS: frozenset[str] = frozenset(
    {_BEHAVIOR, _DISTANCE_UNIT, "exp_prefix", "video_name", "time"}
)


def _read_csv(path: Path, skiprows: int = 0, nrows: int | None = None) -> pd.DataFrame:
    """Read a CSV table, keeping text columns verbatim and treating only empty cells as NA."""
    columns = pd.read_csv(path, skiprows=skiprows, nrows=0).columns
    text = [c for c in columns if c in _TEXT_COLUMNS]
    return pd.read_csv(
        path,
        skiprows=skiprows,
        nrows=nrows,
        keep_default_na=False,
        na_values={c: [""] for c in columns if c not in _TEXT_COLUMNS},
        dtype=dict.fromkeys(text, str),
    )


class TableKind(enum.Enum):
    """The kind of a behavior table; the value is its file name suffix."""

    BOUTS = "bouts"
    SUMMARIES = "summaries"


@dataclass(frozen=True)
class TableSettings:
    """The header of a behavior table file.

    Attributes:
        behavior: Behavior the table describes.
        interpolate_size: Largest gap without a prediction that was filled, in
            frames; 0 when none was; None when unknown.
        stitch_gap: Largest gap between behavior bouts that was stitched, in
            frames; 0 when none was; None when unknown.
        min_bout_length: Shortest behavior bout kept, in frames; 0 when none
            was removed; None when unknown.
        distance_unit: Unit of the table's distances, ``"cm"`` or
            ``"pixel"``; None when the table has no distances.
    """

    behavior: str
    interpolate_size: int | None
    stitch_gap: int | None
    min_bout_length: int | None
    distance_unit: str | None = None


def table_path(out_dir: Path, prefix: str, behavior: str, kind: TableKind) -> Path:
    """Return the path of a per-video table: ``<prefix>_<behavior>_<kind>.csv``.

    Args:
        out_dir: Directory the table goes in.
        prefix: File name prefix, usually the video name.
        behavior: Behavior the table describes.
        kind: Kind of table.

    Returns:
        The table's path.
    """
    return out_dir / f"{prefix}_{behavior}_{kind.value}.csv"


def table_kind(data: pd.DataFrame) -> TableKind:
    """Tell a bout table from a summary table by its columns.

    Args:
        data: The table.

    Returns:
        The kind of table.

    Raises:
        ValueError: If the columns are those of neither kind.
    """
    if "is_behavior" in data.columns:
        return TableKind.BOUTS
    if "bout_behavior" in data.columns:
        return TableKind.SUMMARIES
    raise ValueError("not a bout or summary table (no 'is_behavior' or 'bout_behavior' column)")


def write_table(
    path: Path, settings: TableSettings, data: pd.DataFrame, overwrite: bool = False
) -> None:
    """Write a behavior table file.

    Args:
        path: File to write.
        settings: The header.
        data: The table.
        overwrite: Replace ``path`` if it exists.

    Raises:
        FileExistsError: If ``path`` exists and ``overwrite`` is False.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite to replace it")
    header = pd.DataFrame(
        {
            _BEHAVIOR: [settings.behavior],
            _INTERPOLATE: [settings.interpolate_size],
            _STITCH: [settings.stitch_gap],
            _MIN_BOUT: [settings.min_bout_length],
            _DISTANCE_UNIT: [settings.distance_unit],
        }
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        header.to_csv(f, index=False)
        data.to_csv(f, index=False)
    logger.info("Wrote %d rows to %s", len(data), path)


def read_table(path: Path) -> tuple[TableSettings, pd.DataFrame]:
    """Read a behavior table file.

    Args:
        path: File to read.

    Returns:
        The header and the table.

    Raises:
        ValueError: If the file does not start with a behavior table header.
        OSError: If the file cannot be read.
    """
    try:
        header = _read_csv(path, nrows=1)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path} is empty") from exc
    columns = tuple(header.columns)
    if columns not in (HEADER_COLUMNS, _HEADER_COLUMNS_WITHOUT_UNIT) or len(header) != 1:
        raise ValueError(f"{path} does not start with a behavior table header")
    row = header.iloc[0]
    settings = TableSettings(
        behavior=str(row[_BEHAVIOR]),
        interpolate_size=_optional_int(row[_INTERPOLATE]),
        stitch_gap=_optional_int(row[_STITCH]),
        min_bout_length=_optional_int(row[_MIN_BOUT]),
        distance_unit=row.get(_DISTANCE_UNIT) or None,
    )
    return settings, _read_csv(path, skiprows=2)


def _optional_int(value: object) -> int | None:
    """Return a header cell as an int, or None when it is empty."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return int(value)
