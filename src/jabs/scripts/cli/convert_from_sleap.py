"""Convert SLEAP tracking to a JABS pose file."""

import logging
from pathlib import Path

import click
import cv2

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.utils import is_unified_pose_file
from jabs.io.external.sleap import (
    KEYPOINT_PRESETS,
    SleapConversionError,
    SleapConversionReport,
    convert_sleap,
    load_keypoint_mapping,
    load_track_map,
)
from jabs.video_reader import VideoReader

from .optional_extras import missing_extra_error

logger = logging.getLogger(__name__)


@click.command(name="convert-from-sleap")
@click.argument("input_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_path", type=click.Path(dir_okay=False, writable=True, path_type=Path))
@click.option(
    "--video",
    "video_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The tracked video, for its frame count, frame rate and frame size. Recommended.",
)
@click.option(
    "--num-animals",
    type=click.IntRange(min=1),
    help="Number of animals in the video. Needed when there is more than one track, "
    "unless --track-map is given.",
)
@click.option(
    "--keypoints",
    help=f"Keypoint mapping: {', '.join(KEYPOINT_PRESETS)}, or a JSON file mapping JABS "
    "keypoints to SLEAP nodes. Detected from the node names by default.",
)
@click.option(
    "--track-map",
    "track_map_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON file mapping each animal's name to a list of its SLEAP tracks.",
)
@click.option(
    "--fps",
    type=click.FloatRange(min=0, min_open=True),
    help="Frame rate. Defaults to the one of --video, or else of the SLEAP file.",
)
@click.option(
    "--num-frames",
    type=click.IntRange(min=1),
    help="Number of video frames. Defaults to the one of --video, or else of the SLEAP file.",
)
@click.option(
    "--cm-per-pixel",
    type=click.FloatRange(min=0, min_open=True),
    help="Scale of the video.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing output file.")
def convert_from_sleap_command(
    input_path: Path,
    output_path: Path,
    video_path: Path | None,
    num_animals: int | None,
    keypoints: str | None,
    track_map_path: Path | None,
    fps: float | None,
    num_frames: int | None,
    cm_per_pixel: float | None,
    overwrite: bool,
) -> None:
    """Convert SLEAP tracking to a JABS pose file.

    INPUT_PATH is a SLEAP .slp file. OUTPUT_PATH must be named after the video,
    <video>_pose.h5, for JABS to find it.

    \b
    Example:
        jabs-cli convert-from-sleap mice.slp mice_pose.h5 --video mice.mp4 --num-animals 2
    """
    if not is_unified_pose_file(output_path):
        raise click.UsageError("the output file name must end in _pose.h5")
    if output_path.exists() and not overwrite:
        raise click.ClickException(f"{output_path} exists; pass --overwrite to replace it")

    frame_size: tuple[int, int] | None = None
    if video_path is not None:
        try:
            with VideoReader(video_path) as video:
                num_frames = num_frames or video.num_frames
                # not video.fps, which is rounded to a whole number
                fps = fps or video.stream.get(cv2.CAP_PROP_FPS)
                frame_size = video.dimensions
        except (OSError, ValueError) as e:
            raise click.ClickException(f"cannot read {video_path}: {e}") from e

    try:
        report = convert_sleap(
            input_path,
            output_path,
            keypoints=None if keypoints is None else load_keypoint_mapping(keypoints),
            num_animals=num_animals,
            track_map=None if track_map_path is None else load_track_map(track_map_path),
            frame_count=num_frames,
            fps=fps,
            cm_per_pixel=cm_per_pixel,
            frame_size=frame_size,
        )
    except MissingOptionalDependencyError as e:
        raise missing_extra_error(e) from e
    except SleapConversionError as e:
        raise click.ClickException(str(e)) from e
    except OSError as e:
        raise click.ClickException(f"cannot write {output_path}: {e}") from e

    _echo_report(report, output_path)


def _echo_report(report: SleapConversionReport, output_path: Path) -> None:
    """Print what was written, and everything that was left out."""
    click.echo(
        f"Wrote {output_path}: {report.frame_count} frames, {len(report.identities)} identities"
    )
    for identity, tracks in enumerate(report.identities):
        click.echo(f"  identity {identity}: {', '.join(tracks)}")
    if report.missing_keypoints:
        click.echo(f"Keypoints with no SLEAP node: {', '.join(report.missing_keypoints)}")
    if report.unused_nodes:
        click.echo(f"SLEAP nodes not used: {', '.join(report.unused_nodes)}")
    if report.dropped_tracks:
        click.echo(f"SLEAP tracks dropped: {', '.join(report.dropped_tracks)}")
    for warning in report.warnings:
        click.echo(f"Warning: {warning}", err=True)
