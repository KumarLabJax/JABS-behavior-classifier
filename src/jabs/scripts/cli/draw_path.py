"""Draw where each identity went in a video over the video's first frame.

As the path it took, or as a heat map of where it spent its time.
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
import cv2
import numpy as np
import numpy.typing as npt

from jabs.path_image import (
    HULL_CENTROID,
    BGRColor,
    Positions,
    add_heat_legend,
    draw_heatmap,
    draw_paths,
    identity_colors,
    point_choices,
    tracked_positions,
)
from jabs.pose_estimation import PoseOpenError, open_pose_file
from jabs.pose_estimation.discovery import is_pose_file
from jabs.video_reader import VideoReader

logger = logging.getLogger(__name__)


def read_first_frame(video_path: Path) -> tuple[npt.NDArray[np.uint8], int]:
    """Read a video's first frame and its frame count.

    Args:
        video_path: Video to read.

    Returns:
        The first frame as a BGR image, and the number of frames in the video.

    Raises:
        click.ClickException: If the video cannot be opened or its first frame decoded.
    """
    try:
        with VideoReader(video_path) as reader:
            frame = reader.load_next_frame()["data"]
            num_frames = reader.num_frames
    except (OSError, ValueError) as e:
        raise click.ClickException(f"Could not read video {video_path}: {e}") from e
    if frame is None:
        raise click.ClickException(f"Could not read the first frame of video {video_path}")
    return frame, num_frames


def per_identity_path(output: Path, identity: int) -> Path:
    """Return where one identity's image goes: ``<output stem>_<identity>.png``.

    Args:
        output: The ``--output`` path.
        identity: Identity index.
    """
    return output.with_name(f"{output.stem}_{identity}{output.suffix}")


def _write_png(path: Path, image: npt.NDArray[np.uint8]) -> None:
    """Write ``image`` to ``path``, raising a ClickException on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise click.ClickException(f"Failed to write {path}")
    logger.info("Wrote %s", path)
    click.echo(f"Wrote {path}")


@click.command(name="draw-path")
@click.option(
    "--pose-file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Pose file to draw the paths from (*_pose.h5 or *_pose_est_v<N>.h5).",
)
@click.option(
    "--video",
    "video_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The pose file's video; its first frame is the background.",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help=(
        "PNG file to write. With --per-identity, each identity's image is written "
        "beside it as <stem>_<identity>.png instead."
    ),
)
@click.option(
    "--point",
    type=click.Choice(point_choices(), case_sensitive=False),
    default=HULL_CENTROID,
    show_default=True,
    help=(
        "Point to trace: the centroid of the keypoints' convex hull (where the GUI "
        "places an identity's label when the pose file has no segmentation), or a "
        "keypoint."
    ),
)
@click.option(
    "--style",
    type=click.Choice(["path", "heatmap"], case_sensitive=False),
    default="path",
    show_default=True,
    help=(
        "path: the line each identity took, a color per identity. heatmap: where the "
        "time was spent, dark to bright for the most on a log scale, and clear where "
        "none was; without --per-identity every identity's time is pooled into one map."
    ),
)
@click.option(
    "--per-identity",
    is_flag=True,
    help="Write one image per identity instead of one image covering every identity.",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Overwrite output files that already exist.",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Directory to keep conversions of legacy *_pose_est_v<N>.h5 pose files in, so "
        "later runs reuse them. By default a legacy file is converted into a temporary "
        "directory removed when the command finishes."
    ),
)
def draw_path_command(
    pose_file: Path,
    video_path: Path,
    output: Path,
    point: str,
    style: str,
    per_identity: bool,
    force: bool,
    cache_dir: Path | None,
) -> None:
    """Draw where each identity went in a video over its first frame.

    As a path (--style path), each identity gets its own color, and a frame where the
    traced point is missing breaks the path rather than joining across the gap. As a
    heat map (--style heatmap), the frame is colored by how long the traced point
    spent there, with a color legend added below it.
    """
    if output.suffix.lower() != ".png":
        raise click.ClickException(f"--output must be a .png file, got '{output.name}'.")
    if not is_pose_file(pose_file):
        raise click.ClickException(
            f"'{pose_file.name}' is not a pose file name; expected '*_pose.h5' or "
            "'*_pose_est_v<N>.h5'."
        )

    try:
        pose = open_pose_file(pose_file, cache_dir, temporary_conversion=cache_dir is None)
    except PoseOpenError as e:
        raise click.ClickException(str(e)) from e

    with pose:
        background, video_frames = read_first_frame(video_path)
        if video_frames != pose.num_frames:
            raise click.ClickException(
                f"Video {video_path.name} has {video_frames} frames but pose file "
                f"{pose_file.name} has {pose.num_frames}; they do not belong together."
            )

        identities = pose.identities
        if per_identity:
            outputs = [per_identity_path(output, identity) for identity in identities]
        else:
            outputs = [output]
        existing = [path for path in outputs if path.exists()]
        if existing and not force:
            raise click.ClickException(f"{existing[0]} already exists. Use --force to overwrite.")

        logger.info(
            "drawing %s %s for %d identities of %s", point, style, len(identities), pose_file
        )
        colors = identity_colors(len(identities))
        paths: list[tuple[Positions, BGRColor]] = []
        for identity, color in zip(identities, colors, strict=True):
            positions = tracked_positions(pose, identity, point)
            if not np.isfinite(positions).all(axis=1).any():
                logger.warning("identity %d has no valid %s on any frame", identity, point)
            paths.append((positions, color))

    def render(selected: list[tuple[Positions, BGRColor]]) -> npt.NDArray[np.uint8]:
        """Draw ``selected`` over the background in the requested style."""
        if style.lower() == "heatmap":
            return add_heat_legend(
                draw_heatmap(background, [positions for positions, _ in selected])
            )
        return draw_paths(background, selected)

    if per_identity:
        for path_out, path in zip(outputs, paths, strict=True):
            _write_png(path_out, render([path]))
    else:
        _write_png(output, render(paths))
