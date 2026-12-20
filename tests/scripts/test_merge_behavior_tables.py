"""Tests for the jabs-cli merge-behavior-tables command."""

from pathlib import Path

import click
import pandas as pd
import pytest
from click.testing import CliRunner

from jabs.scripts.cli.behavior_table_file import (
    TableKind,
    TableSettings,
    read_table,
    write_table,
)
from jabs.scripts.cli.cli import cli
from jabs.scripts.cli.merge_behavior_tables import expand_table_paths, merge_tables

_SETTINGS = TableSettings("grooming", 5, 300, 90)


def _bouts(video: str) -> pd.DataFrame:
    """A small bout table of one video."""
    return pd.DataFrame({"video_name": [video, video], "start": [0, 10], "is_behavior": [0, 1]})


def _summaries(video: str) -> pd.DataFrame:
    """A small summary table of one video."""
    return pd.DataFrame({"exp_prefix": [video], "bout_behavior": [1.5]})


@pytest.fixture
def table_dir(tmp_path: Path) -> Path:
    """Bout and summary tables of two videos and two behaviors."""
    directory = tmp_path / "tables"
    directory.mkdir()
    for video in ("a", "b"):
        for behavior in ("grooming", "rearing"):
            settings = TableSettings(behavior, 5, 300, 90)
            write_table(directory / f"{video}_{behavior}_bouts.csv", settings, _bouts(video))
            write_table(
                directory / f"{video}_{behavior}_summaries.csv", settings, _summaries(video)
            )
    (directory / "notes.csv").write_text("not a table\n")
    return directory


def test_expand_table_paths(table_dir: Path) -> None:
    """A directory stands for its bout and summary tables, sorted; files pass through."""
    extra = table_dir / "a_grooming_bouts.csv"

    paths = expand_table_paths([table_dir, extra])

    assert len(paths) == 8
    assert paths == sorted(paths)
    assert table_dir / "notes.csv" not in paths


def test_merge_tables_groups_by_behavior_and_kind(table_dir: Path) -> None:
    """Each behavior and kind is merged separately, rows in path order."""
    merged = merge_tables(expand_table_paths([table_dir]))

    assert set(merged) == {
        (behavior, kind) for behavior in ("grooming", "rearing") for kind in TableKind
    }
    settings, bouts = merged[("grooming", TableKind.BOUTS)]
    assert settings == _SETTINGS
    assert bouts["video_name"].tolist() == ["a", "a", "b", "b"]
    assert merged[("rearing", TableKind.SUMMARIES)][1]["exp_prefix"].tolist() == ["a", "b"]


def test_merge_refuses_different_settings(tmp_path: Path) -> None:
    """Tables made with different postprocessing settings are not mixed."""
    write_table(tmp_path / "a_grooming_bouts.csv", _SETTINGS, _bouts("a"))
    write_table(
        tmp_path / "b_grooming_bouts.csv", TableSettings("grooming", 5, 30, 90), _bouts("b")
    )

    with pytest.raises(click.ClickException, match="different headers"):
        merge_tables(expand_table_paths([tmp_path]))


def test_merge_refuses_different_distance_units(tmp_path: Path) -> None:
    """Tables with distances in cm and in pixels are not mixed."""
    distances = _bouts("a").assign(distance=[1.0, 2.0])
    write_table(
        tmp_path / "a_grooming_bouts.csv",
        TableSettings("grooming", 5, 300, 90, distance_unit="cm"),
        distances,
    )
    write_table(
        tmp_path / "b_grooming_bouts.csv",
        TableSettings("grooming", 5, 300, 90, distance_unit="pixel"),
        distances.assign(video_name="b"),
    )

    with pytest.raises(click.ClickException, match="distance unit"):
        merge_tables(expand_table_paths([tmp_path]))


def test_merge_refuses_different_columns(tmp_path: Path) -> None:
    """Tables with and without distance columns are not mixed."""
    write_table(tmp_path / "a_grooming_bouts.csv", _SETTINGS, _bouts("a"))
    write_table(
        tmp_path / "b_grooming_bouts.csv", _SETTINGS, _bouts("b").assign(distance=[1.0, 2.0])
    )

    with pytest.raises(click.ClickException, match="different columns"):
        merge_tables(expand_table_paths([tmp_path]))


def test_merge_accepts_different_start_times(tmp_path: Path) -> None:
    """Videos recorded at different times merge: the start time is not in the header."""
    write_table(
        tmp_path / "a_grooming_bouts.csv",
        _SETTINGS,
        _bouts("a").assign(time="2026-12-11 19:51:59"),
    )
    write_table(
        tmp_path / "b_grooming_bouts.csv",
        _SETTINGS,
        _bouts("b").assign(time="1970-01-01 00:00:00"),
    )

    merged = merge_tables(expand_table_paths([tmp_path]))

    assert merged[("grooming", TableKind.BOUTS)][1]["time"].tolist() == [
        "2026-12-11 19:51:59",
        "2026-12-11 19:51:59",
        "1970-01-01 00:00:00",
        "1970-01-01 00:00:00",
    ]


def test_merge_rejects_non_table(tmp_path: Path) -> None:
    """A file that is not a behavior table is an error."""
    path = tmp_path / "x_bouts.csv"
    path.write_text("a,b\n1,2\n")

    with pytest.raises(click.ClickException, match="Cannot read behavior table"):
        merge_tables([path])


def test_command(table_dir: Path, tmp_path: Path) -> None:
    """The command writes one merged table per behavior and kind, and refuses to overwrite."""
    out_dir = tmp_path / "merged"
    args = [
        "merge-behavior-tables",
        str(table_dir / "a_grooming_bouts.csv"),
        str(table_dir / "b_grooming_bouts.csv"),
        "--out-dir",
        str(out_dir),
    ]

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out_dir.iterdir()) == ["merged_grooming_bouts_merged.csv"]
    settings, data = read_table(out_dir / "merged_grooming_bouts_merged.csv")
    assert settings == _SETTINGS
    assert len(data) == 4

    again = CliRunner().invoke(cli, args)
    assert again.exit_code != 0
    assert "--overwrite" in again.output
    assert CliRunner().invoke(cli, [*args, "--overwrite"]).exit_code == 0
