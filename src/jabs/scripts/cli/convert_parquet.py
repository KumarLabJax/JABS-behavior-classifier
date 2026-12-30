"""Convert parquet pose tables to JABS pose files.

The conversion lives in jabs-io (``jabs-pose-file convert-parquet``); this is
the ``jabs-cli`` front end for it.
"""

import math
import textwrap
from pathlib import Path

import click

from jabs.core.utils.pose_files import UNIFIED_POSE_SUFFIX
from jabs.io.internal.pose_file.convert import (
    ParquetConversionError,
    VideoOverrides,
    convert_parquet,
)


def _finite(_ctx: click.Context, _param: click.Parameter, value: float | None) -> float | None:
    """Refuse an infinite or NaN option value, which ``click.FloatRange`` accepts."""
    if value is not None and not math.isfinite(value):
        raise click.BadParameter(f"{value} is not a finite number.")
    return value


@click.command(
    name="convert-parquet",
    help="\b\n"
    + textwrap.dedent("""\
        Convert a parquet pose table to a JABS pose file.

        The output is <name>_pose.h5, beside the input or in --out-dir.

        \b
        Expects one row per detected animal per frame, with these columns:
          - frame: frame number
          - eartag_code: identity; empty, "00" and "01" rows are dropped
          - kpt_1_x/y: keypoint 1 (nose)
          - kpt_2_x/y: keypoint 2 (left ear)
          - kpt_3_x/y: keypoint 3 (right ear)
          - kpt_4_x/y: keypoint 4 (base tail)
          - kpt_5_x/y: keypoint 5 (tip tail)
          - bb_left, bb_top, bb_right, bb_bottom: bounding box

        \b
        Lixit keypoints (--lixit-parquet):
          Summary parquet with a single row and a 'keypoints' column containing
          (x, y) pairs in groups of 3 (tip, left_side, right_side per lixit).
          6 keypoints = 2 lixits; all lixits are written to the output file.
    """),
)
@click.argument("parquet_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--lixit-parquet",
    "lixit_parquet",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to summary parquet file with lixit keypoints. "
    "Supports multiple lixits (6 keypoints = 2 lixits).",
)
@click.option(
    "--num-frames",
    "num_frames",
    type=click.IntRange(min=1),
    default=1800,
    show_default=True,
    help="Total number of frames in the video.",
)
@click.option("--width", type=click.IntRange(min=1), help="Video frame width, in pixels.")
@click.option("--height", type=click.IntRange(min=1), help="Video frame height, in pixels.")
@click.option(
    "--fps",
    type=click.FloatRange(min=0, min_open=True),
    callback=_finite,
    help="Video frame rate.",
)
@click.option(
    "--created",
    metavar="TIME",
    help="Creation time to record, ISO 8601. Defaults to now. Converting a table again with "
    "the same time and JABS version gives an identical file.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
@click.option(
    "--out-dir",
    "out_dir",
    type=click.Path(path_type=Path, file_okay=False),
    help="Output directory for the converted h5 file. Defaults to the same directory as the input.",
)
def convert_parquet_command(
    parquet_path: Path,
    lixit_parquet: Path | None,
    num_frames: int,
    width: int | None,
    height: int | None,
    fps: float | None,
    created: str | None,
    overwrite: bool,
    out_dir: Path | None,
) -> None:
    """Convert a parquet pose table to a JABS pose file."""
    if parquet_path.suffix != ".parquet":
        raise click.ClickException(f"Input file must have a .parquet suffix: {parquet_path}")

    if out_dir is not None:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise click.ClickException(f"Unable to create output directory {out_dir}: {e}") from e

    output_name = f"{parquet_path.stem}{UNIFIED_POSE_SUFFIX}"
    output_file = parquet_path.with_name(output_name) if out_dir is None else out_dir / output_name
    if output_file.exists() and not overwrite:
        raise click.ClickException(f"{output_file} exists; pass --overwrite to replace it")

    try:
        conversion = convert_parquet(
            parquet_path,
            output_file,
            frame_count=num_frames,
            lixit=lixit_parquet,
            video=VideoOverrides(width=width, height=height, fps=fps),
            created=created,
        )
    except (ParquetConversionError, OSError) as e:
        raise click.ClickException(f"Failed to convert {parquet_path.name}: {e}") from e

    click.echo(
        f"Wrote {output_file} ({len(conversion.identities)} identities, "
        f"{conversion.dropped_rows} unidentified row(s) dropped)"
    )
