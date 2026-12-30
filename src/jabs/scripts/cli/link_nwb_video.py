"""The deprecated ``jabs-cli link-nwb-video``, which runs ``jabs-pose-file link-nwb-video``.

Linking NWB pose files to their videos lives in jabs-io
(:mod:`jabs.io.internal.pose.link_nwb_video`). This command keeps its arguments
and options so existing scripts keep working, logs that it is deprecated, and
forwards to the jabs-io command.
"""

import logging
from pathlib import Path

import click

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.io.internal.pose.link_nwb_video import require_link_support
from jabs.io.internal.pose_file.cli import main as pose_file_main

from .optional_extras import missing_extra_error

logger = logging.getLogger(__name__)


@click.command(name="link-nwb-video")
@click.argument(
    "nwb_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.argument(
    "video_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show which files would be linked without modifying any NWB file.",
)
@click.option(
    "--verify/--no-verify",
    default=True,
    show_default=True,
    help=(
        "Open each video and check that its frame count and frame rate match the pose "
        "data in the NWB file."
    ),
)
@click.pass_context
def link_nwb_video_command(
    ctx: click.Context,
    nwb_dir: Path,
    video_dir: Path,
    dry_run: bool,
    verify: bool,
) -> None:
    """DEPRECATED: use jabs-pose-file link-nwb-video.

    This command forwards its arguments to ``jabs-pose-file link-nwb-video``, from
    the jabs-io package, which takes the same arguments and options (and
    --verbose in place of jabs-cli's).

    Each NWB file in NWB_DIR is linked to the video with the same name and an .mp4
    extension in VIDEO_DIR. The exit status is 1 if any file could not be linked.

    Example:

    \b
    jabs-pose-file link-nwb-video /data/nwb /data/videos
    """
    logger.warning(
        "jabs-cli link-nwb-video is deprecated and will be removed; "
        "use jabs-pose-file link-nwb-video instead."
    )
    try:
        require_link_support(verify=verify)
    except MissingOptionalDependencyError as exc:
        raise missing_extra_error(exc) from exc
    except ImportError as exc:
        raise click.ClickException(str(exc)) from exc

    args = []
    if dry_run:
        args.append("--dry-run")
    if not verify:
        args.append("--no-verify")
    if ctx.obj["VERBOSE"]:
        args.append("--verbose")
    # the directories after "--", so one whose name starts with "-" is not read as an option
    ctx.exit(pose_file_main(["link-nwb-video", *args, "--", str(nwb_dir), str(video_dir)]))
