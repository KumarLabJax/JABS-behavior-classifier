"""Tests for the behavior table CSV file layout."""

from pathlib import Path

import pandas as pd
import pytest

from jabs.scripts.cli.behavior_table_file import (
    TableKind,
    TableSettings,
    read_table,
    table_kind,
    table_path,
    write_table,
)

_SETTINGS = TableSettings("grooming", 5, 300, 90)


def test_round_trip(tmp_path: Path) -> None:
    """A written table reads back with its header."""
    path = tmp_path / "t.csv"
    data = pd.DataFrame({"animal_idx": [0, 1], "is_behavior": [1, 0]})

    write_table(path, _SETTINGS, data)
    settings, read = read_table(path)

    assert settings == _SETTINGS
    pd.testing.assert_frame_equal(read, data)


def test_layout_matches_jabs_postprocess(tmp_path: Path) -> None:
    """A one-row header table, then the table: what JABS-postprocess readers expect."""
    path = tmp_path / "t.csv"
    write_table(path, _SETTINGS, pd.DataFrame({"is_behavior": [1]}))

    assert path.read_text().splitlines() == [
        "Behavior,Interpolate Size,Stitch Gap,Min Bout Length,Distance Unit",
        "grooming,5,300,90,",
        "is_behavior",
        "1",
    ]
    assert pd.read_csv(path, nrows=1)["Behavior"][0] == "grooming"


def test_text_values_read_verbatim(tmp_path: Path) -> None:
    """Text such as "NA", "None" or "" is not read as missing; empty numbers still are."""
    path = tmp_path / "t.csv"
    settings = TableSettings("None", 5, 300, 90)
    data = pd.DataFrame(
        {
            "exp_prefix": ["NA", ""],
            "video_name": ["null", "nan"],
            "is_behavior": [1, 0],
            "avg_bout_duration": [float("nan"), 2.0],
        }
    )

    write_table(path, settings, data)
    read_settings, read = read_table(path)

    assert read_settings == settings
    assert read["exp_prefix"].tolist() == ["NA", ""]
    assert read["video_name"].tolist() == ["null", "nan"]
    assert read["avg_bout_duration"].isna().tolist() == [True, False]


def test_unknown_settings_are_empty(tmp_path: Path) -> None:
    """Unknown settings are written as empty cells and read back as None."""
    path = tmp_path / "t.csv"
    settings = TableSettings("grooming", None, None, None)

    write_table(path, settings, pd.DataFrame({"is_behavior": [1]}))

    assert path.read_text().splitlines()[1] == "grooming,,,,"
    assert read_table(path)[0] == settings


def test_write_refuses_existing(tmp_path: Path) -> None:
    """An existing file is only replaced with overwrite."""
    path = tmp_path / "t.csv"
    path.write_text("x")

    with pytest.raises(FileExistsError):
        write_table(path, _SETTINGS, pd.DataFrame())
    write_table(path, _SETTINGS, pd.DataFrame({"is_behavior": [1]}), overwrite=True)
    assert read_table(path)[0] == _SETTINGS


@pytest.mark.parametrize("text", ["", "a,b\n1,2\n"], ids=["empty", "not-a-table"])
def test_read_rejects_other_files(tmp_path: Path, text: str) -> None:
    """A file without the header is not a behavior table."""
    path = tmp_path / "t.csv"
    path.write_text(text)

    with pytest.raises(ValueError):
        read_table(path)


def test_table_kind() -> None:
    """Bout tables have is_behavior, summary tables bout_behavior."""
    assert table_kind(pd.DataFrame(columns=["is_behavior"])) is TableKind.BOUTS
    assert table_kind(pd.DataFrame(columns=["bout_behavior"])) is TableKind.SUMMARIES
    with pytest.raises(ValueError):
        table_kind(pd.DataFrame(columns=["x"]))


def test_table_path(tmp_path: Path) -> None:
    """Per-video tables are named <prefix>_<behavior>_<kind>.csv."""
    assert table_path(tmp_path, "vid", "grooming", TableKind.SUMMARIES) == (
        tmp_path / "vid_grooming_summaries.csv"
    )


def test_distance_unit_round_trip(tmp_path: Path) -> None:
    """The distance unit is written to the header and read back."""
    path = tmp_path / "t.csv"
    settings = TableSettings("grooming", 5, 300, 90, distance_unit="cm")

    write_table(path, settings, pd.DataFrame({"is_behavior": [1]}))

    assert path.read_text().splitlines()[1] == "grooming,5,300,90,cm"
    assert read_table(path)[0] == settings


def test_header_without_distance_unit(tmp_path: Path) -> None:
    """A table written before the unit was recorded reads with the unit unknown."""
    path = tmp_path / "t.csv"
    path.write_text(
        "Behavior,Interpolate Size,Stitch Gap,Min Bout Length\ngrooming,5,300,90\nis_behavior\n1\n"
    )

    settings, data = read_table(path)

    assert settings == TableSettings("grooming", 5, 300, 90, distance_unit=None)
    assert data["is_behavior"].tolist() == [1]
