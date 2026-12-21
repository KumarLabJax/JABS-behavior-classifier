"""Merge the behavior tables of many videos into one table per behavior.

Takes the tables jabs-cli behavior-tables wrote, groups them by behavior and
kind, and writes one table per group:

\b
  <prefix>_<behavior>_bouts_merged.csv
  <prefix>_<behavior>_summaries_merged.csv

A directory given as TABLES stands for the *_bouts.csv and *_summaries.csv
tables in it. The tables of a group must have the same header and columns, so
tables made with different postprocessing settings or distance units are never
mixed. Rows keep
the order of their tables, sorted by path.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import click
import pandas as pd

from .behavior_table_file import TableKind, TableSettings, read_table, table_kind, write_table

logger = logging.getLogger(__name__)


def expand_table_paths(paths: Iterable[Path]) -> list[Path]:
    """Replace each directory with the bout and summary tables in it.

    Args:
        paths: Table files and directories.

    Returns:
        The table files, sorted, without duplicates.
    """
    tables: set[Path] = set()
    for path in paths:
        if path.is_dir():
            for kind in TableKind:
                tables.update(path.glob(f"*_{kind.value}.csv"))
        else:
            tables.add(path)
    return sorted(tables)


def merge_tables(
    tables: Iterable[Path],
) -> dict[tuple[str, TableKind], tuple[TableSettings, pd.DataFrame]]:
    """Group tables by behavior and kind and concatenate each group.

    Args:
        tables: Table files, in the order their rows are concatenated.

    Returns:
        The header and merged table of each ``(behavior, kind)`` group.

    Raises:
        click.ClickException: If a table cannot be read, or two tables of a
            group differ in header or columns.
    """
    groups: dict[tuple[str, TableKind], tuple[TableSettings, list[pd.DataFrame], Path]] = {}
    for path in tables:
        try:
            settings, data = read_table(path)
            kind = table_kind(data)
        except (OSError, ValueError) as exc:
            raise click.ClickException(f"Cannot read behavior table {path}: {exc}") from exc

        key = (settings.behavior, kind)
        if key not in groups:
            groups[key] = (settings, [data], path)
            continue
        first_settings, frames, first_path = groups[key]
        if settings != first_settings:
            raise click.ClickException(
                f"{path} and {first_path} have different headers ({settings} vs "
                f"{first_settings}); tables of the same behavior must be made with the "
                "same postprocessing settings and distance unit."
            )
        if list(data.columns) != list(frames[0].columns):
            raise click.ClickException(
                f"{path} and {first_path} have different columns; tables of the same "
                "behavior must all be made with or all without --feature-dir."
            )
        frames.append(data)

    return {
        key: (settings, pd.concat(frames, ignore_index=True))
        for key, (settings, frames, _) in groups.items()
    }


@click.command(
    name="merge-behavior-tables",
    context_settings={"max_content_width": 120},
    help=__doc__,
)
@click.argument(
    "tables",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Directory to write the merged tables to.",
)
@click.option(
    "--out-prefix",
    default="merged",
    show_default=True,
    help="Merged table file name prefix.",
)
@click.option("--overwrite", is_flag=True, default=False, help="Replace existing tables.")
def merge_behavior_tables_command(
    tables: tuple[Path, ...],
    out_dir: Path,
    out_prefix: str,
    overwrite: bool,
) -> None:
    """Merge the behavior tables of many videos into one table per behavior."""
    paths = expand_table_paths(tables)
    if not paths:
        raise click.ClickException("No behavior tables found.")
    merged = merge_tables(paths)

    outputs = {
        (behavior, kind): out_dir / f"{out_prefix}_{behavior}_{kind.value}_merged.csv"
        for behavior, kind in merged
    }
    existing = [p for p in outputs.values() if p.exists()]
    if existing and not overwrite:
        raise click.ClickException(
            f"Table(s) exist: {', '.join(map(str, existing))}. Use --overwrite to replace them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, (settings, data) in merged.items():
        write_table(outputs[key], settings, data, overwrite=True)
        click.echo(f"Wrote {outputs[key]}")
