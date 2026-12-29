"""Tests for the convert-parquet CLI subcommand."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from click.testing import CliRunner

from jabs.io.internal.pose_file.convert import ParquetConversionError, VideoOverrides
from jabs.io.pose_estimation import open_pose_file
from jabs.scripts.cli.cli import cli

_CONVERT = "jabs.scripts.cli.convert_parquet.convert_parquet"


def test_non_parquet_suffix_rejected(tmp_path: Path) -> None:
    """Input file without .parquet suffix produces a clear error."""
    bad_input = tmp_path / "poses.csv"
    bad_input.touch()
    runner = CliRunner()
    result = runner.invoke(cli, ["convert-parquet", str(bad_input)])
    assert result.exit_code != 0
    assert ".parquet" in result.output


def test_convert_called_with_expected_paths(tmp_path: Path) -> None:
    """The conversion writes <stem>_pose.h5 beside the input, for 1800 frames by default."""
    input_file = tmp_path / "session.parquet"
    input_file.touch()
    expected_output = tmp_path / "session_pose.h5"

    with patch(_CONVERT) as mock_convert:
        runner = CliRunner()
        result = runner.invoke(cli, ["convert-parquet", str(input_file)])

    assert result.exit_code == 0, result.output
    mock_convert.assert_called_once_with(
        input_file, expected_output, frame_count=1800, lixit=None, video=VideoOverrides()
    )


def test_out_dir_routes_output(tmp_path: Path) -> None:
    """--out-dir places the output file in the specified directory."""
    input_file = tmp_path / "session.parquet"
    input_file.touch()
    out_dir = tmp_path / "output"
    expected_output = out_dir / "session_pose.h5"

    with patch(_CONVERT) as mock_convert:
        runner = CliRunner()
        result = runner.invoke(
            cli, ["convert-parquet", str(input_file), "--out-dir", str(out_dir)]
        )

    assert result.exit_code == 0, result.output
    assert mock_convert.call_args.args == (input_file, expected_output)
    assert out_dir.exists()


def test_options_forwarded(tmp_path: Path) -> None:
    """--num-frames, --lixit-parquet and the video options are passed to the conversion."""
    input_file = tmp_path / "session.parquet"
    input_file.touch()
    lixit_file = tmp_path / "lixit.parquet"
    lixit_file.touch()

    with patch(_CONVERT) as mock_convert:
        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "convert-parquet",
                str(input_file),
                "--num-frames",
                "3600",
                "--lixit-parquet",
                str(lixit_file),
                "--width",
                "800",
                "--height",
                "600",
                "--fps",
                "30",
            ],
        )

    assert result.exit_code == 0, result.output
    assert mock_convert.call_args.kwargs == {
        "frame_count": 3600,
        "lixit": lixit_file,
        "video": VideoOverrides(width=800, height=600, fps=30.0),
    }


def test_convert_failure_shown_as_cli_error(tmp_path: Path) -> None:
    """A refused conversion is surfaced as a Click error."""
    input_file = tmp_path / "session.parquet"
    input_file.touch()

    with patch(_CONVERT, side_effect=ParquetConversionError("missing 'keypoints' column")):
        runner = CliRunner()
        result = runner.invoke(cli, ["convert-parquet", str(input_file)])

    assert result.exit_code != 0
    assert "keypoints" in result.output


def test_output_opens_as_a_unified_pose_file(tmp_path: Path) -> None:
    """JABS opens the converted file directly, with its identities and lixit."""
    rows: dict[str, list] = {"frame": [0, 0, 1], "eartag_code": ["B2", "A1", "01"]}
    for k in range(1, 6):
        rows[f"kpt_{k}_x"] = [10.5 + k, 20.0 + k, 1.0]
        rows[f"kpt_{k}_y"] = [100.0 + k, 200.0 + k, 1.0]
    rows.update(bb_left=[1.0] * 3, bb_top=[1.0] * 3, bb_right=[9.0] * 3, bb_bottom=[9.0] * 3)
    input_file = tmp_path / "session.parquet"
    pq.write_table(pa.table(rows), input_file)
    lixit_file = tmp_path / "lixit.parquet"
    pq.write_table(pa.table({"keypoints": [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]}), lixit_file)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "convert-parquet",
            str(input_file),
            "--num-frames",
            "3",
            "--lixit-parquet",
            str(lixit_file),
        ],
    )

    assert result.exit_code == 0, result.output
    with open_pose_file(tmp_path / "session_pose.h5") as pose:
        assert pose.source_format == "jabs.pose-file"
        assert pose.num_frames == 3
        assert pose.external_identities == ["A1", "B2"]
        points, _ = pose.get_identity_poses(1)
        np.testing.assert_array_equal(points[0, 0], [11.5, 101.0])
        assert pose.num_lixit_keypoints == 3
