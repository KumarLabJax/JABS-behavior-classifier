"""Link JABS pose NWB files to their source videos so DANDI accepts the videos.

DANDI takes a video only when an NWB file points to it through an ``ImageSeries``.
This matches each ``<name>.nwb`` file in one directory with the ``<name>.mp4``
video in another, or a per-identity ``<name>_<identity>.nwb`` with its session's
``<name>.mp4``, and adds that ``ImageSeries`` to the NWB file. It is
``jabs-pose-file link-nwb-video``; checking a video's frame count and rate needs
OpenCV, from the ``nwb`` extra.
"""

from __future__ import annotations

import enum
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.io.internal.pose import (
    VIDEO_SERIES_NAME,
    NWBVideoLinkInfo,
    link_external_video,
    read_video_link_info,
    relative_video_path,
    require_video_link_support,
)

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

VIDEO_SUFFIX = ".mp4"

# Relative tolerance when comparing the frame rate of a video with that of the pose data.
# Allows for 29.97 fps video against pose data recorded as 30 fps.
_FPS_REL_TOL = 0.01


class LinkStatus(enum.Enum):
    """Outcome of linking one NWB file."""

    LINKED = "linked"
    WOULD_LINK = "would link"
    ALREADY_LINKED = "already linked"
    NO_VIDEO = "no video"
    MISMATCH = "mismatch"
    ERROR = "error"

    @property
    def is_problem(self) -> bool:
        """Whether this outcome means the file still has no usable link."""
        return self in {LinkStatus.NO_VIDEO, LinkStatus.MISMATCH, LinkStatus.ERROR}


@dataclass(frozen=True)
class LinkResult:
    """Result of trying to link one NWB file to its video.

    Attributes:
        nwb_path: The NWB file.
        status: What happened to it.
        message: Detail for the user, such as the stored path or the reason for a failure.
    """

    nwb_path: Path
    status: LinkStatus
    message: str = ""


class VideoProbe(NamedTuple):
    """Properties of a video file read from its header.

    Attributes:
        num_frames: Number of frames in the video.
        fps: Frame rate in frames per second.
        width: Frame width in pixels.
        height: Frame height in pixels.
    """

    num_frames: int
    fps: float
    width: int
    height: int


def require_link_support(*, verify: bool) -> None:
    """Raise if a package linking needs is missing, so a batch fails once, up front.

    Args:
        verify: Whether each video's frame count and rate will be checked, which
            needs OpenCV.

    Raises:
        MissingOptionalDependencyError: If pynwb, or with ``verify`` OpenCV, is not
            installed.
        ImportError: If pynwb is older than 4.0.
    """
    require_video_link_support()
    if verify and cv2 is None:
        raise MissingOptionalDependencyError(
            "Checking videos against the pose data requires OpenCV, from the 'nwb' extra "
            "(install with: pip install 'jabs-io[nwb]'), or pass --no-verify.",
            extra="nwb",
        )


def find_nwb_files(nwb_dir: Path) -> list[Path]:
    """List the NWB files directly inside a directory.

    Args:
        nwb_dir: Directory to look in. Subdirectories are not searched.

    Returns:
        Sorted paths of the ``.nwb`` files, leaving out hidden files such as the
        temporary copy written while a file is being modified.
    """
    return sorted(
        path for path in nwb_dir.glob("*.nwb") if path.is_file() and not path.name.startswith(".")
    )


def video_names(nwb_path: Path, identity_name: str | None = None) -> list[str]:
    """List the names an NWB file's video can have, the preferred one first.

    Args:
        nwb_path: The NWB file.
        identity_name: The identity it holds, for a per-identity file.

    Returns:
        The NWB file's name with an ``.mp4`` extension, then, for a file still named
        ``<session>_<identity>.nwb`` as the converter names it, ``<session>.mp4``.
    """
    stems = [nwb_path.stem]
    if identity_name is not None:
        session = nwb_path.stem.removesuffix(f"_{identity_name}")
        if session and session != nwb_path.stem:
            stems.append(session)
    return [f"{stem}{VIDEO_SUFFIX}" for stem in stems]


def find_video(nwb_path: Path, video_dir: Path, identity_name: str | None = None) -> Path | None:
    """Find the video that belongs to an NWB file, by name (see :func:`video_names`).

    Args:
        nwb_path: The NWB file.
        video_dir: Directory holding the videos. Subdirectories are not searched.
        identity_name: The identity it holds, for a per-identity file.

    Returns:
        Path of the video, or None if there is no such file.
    """
    for name in video_names(nwb_path, identity_name):
        if (video_dir / name).is_file():
            return video_dir / name
    return None


def probe_video(video_path: Path) -> VideoProbe:
    """Read the frame count, frame rate and frame size of a video.

    Args:
        video_path: Video file to inspect.

    Returns:
        The video's properties as reported by its header.

    Raises:
        OSError: If the video cannot be opened.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Unable to open video file: {video_path}")
        return VideoProbe(
            num_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()


def describe_mismatch(probe: VideoProbe, info: NWBVideoLinkInfo) -> str | None:
    """Compare a video with the pose data of an NWB file.

    Args:
        probe: Properties of the candidate video.
        info: Frame count and rate of the pose data.

    Returns:
        A description of how they disagree, or None if they are consistent.
    """
    problems: list[str] = []
    if probe.num_frames != info.num_frames:
        problems.append(f"video has {probe.num_frames} frames, pose has {info.num_frames}")
    if not math.isclose(probe.fps, info.rate, rel_tol=_FPS_REL_TOL):
        problems.append(f"video is {probe.fps:g} fps, pose is {info.rate:g} fps")
    return "; ".join(problems) or None


def link_one(nwb_path: Path, video_dir: Path, *, dry_run: bool, verify: bool) -> LinkResult:
    """Link one NWB file to its video.

    Args:
        nwb_path: NWB file to modify.
        video_dir: Directory holding the videos.
        dry_run: Report what would happen without changing the file.
        verify: Check the video's frame count and rate against the pose data first.

    Returns:
        The outcome. Failures are reported in the result rather than raised, so one bad
        file does not stop a batch.
    """
    try:
        info = read_video_link_info(nwb_path)
    except Exception as exc:
        # pynwb raises whatever its parsing hits: a TypeError for HDF5 that is not NWB.
        return LinkResult(nwb_path, LinkStatus.ERROR, f"not a readable JABS pose NWB file: {exc}")

    video_path = find_video(nwb_path, video_dir, info.identity_name)
    if video_path is None:
        names = " or ".join(video_names(nwb_path, info.identity_name))
        return LinkResult(nwb_path, LinkStatus.NO_VIDEO, f"{names} not found")

    try:
        relative = relative_video_path(nwb_path, video_path)
    except ValueError as exc:
        return LinkResult(nwb_path, LinkStatus.ERROR, str(exc))

    if info.external_files:
        if relative in info.external_files:
            return LinkResult(nwb_path, LinkStatus.ALREADY_LINKED, relative)
        return LinkResult(
            nwb_path,
            LinkStatus.ERROR,
            f"already linked to {', '.join(info.external_files)}; leaving it unchanged",
        )
    if info.name_taken:
        return LinkResult(
            nwb_path,
            LinkStatus.ERROR,
            f"already has an acquisition object named {VIDEO_SERIES_NAME!r}",
        )

    dimension: tuple[int, int] | None = None
    if verify:
        try:
            probe = probe_video(video_path)
        except OSError as exc:
            return LinkResult(nwb_path, LinkStatus.ERROR, str(exc))
        if (mismatch := describe_mismatch(probe, info)) is not None:
            return LinkResult(nwb_path, LinkStatus.MISMATCH, mismatch)
        dimension = (probe.width, probe.height)

    if dry_run:
        return LinkResult(nwb_path, LinkStatus.WOULD_LINK, relative)

    try:
        stored = link_external_video(
            nwb_path,
            video_path,
            num_frames=info.num_frames,
            rate=info.rate,
            dimension=dimension,
        )
    except (OSError, ValueError) as exc:
        return LinkResult(nwb_path, LinkStatus.ERROR, str(exc))
    except Exception as exc:
        # Not a refusal but a bug; the batch still carries on with the rest.
        logger.exception("Could not link %s to %s", nwb_path, video_path)
        return LinkResult(nwb_path, LinkStatus.ERROR, str(exc))
    return LinkResult(nwb_path, LinkStatus.LINKED, stored)


def link_videos(
    nwb_files: list[Path],
    video_dir: Path,
    *,
    dry_run: bool,
    verify: bool,
    on_result: Callable[[LinkResult], None] | None = None,
) -> list[LinkResult]:
    """Link every NWB file in a list to its video.

    Args:
        nwb_files: NWB files to process.
        video_dir: Directory holding the videos.
        dry_run: Report what would happen without changing any file.
        verify: Check each video's frame count and rate against the pose data first.
        on_result: Called with each file's result as soon as it is known, so a
            caller can report progress through a long batch.

    Returns:
        One result per NWB file, in the order given.
    """
    results: list[LinkResult] = []
    for nwb_path in nwb_files:
        result = link_one(nwb_path, video_dir, dry_run=dry_run, verify=verify)
        logger.info("%s: %s %s", nwb_path.name, result.status.value, result.message)
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


def format_result(result: LinkResult) -> str:
    """Render one file's result as a line: its status, its name and any detail.

    Args:
        result: The file's result.

    Returns:
        The line, without a newline.
    """
    detail = f": {result.message}" if result.message else ""
    return f"{result.status.value:>14}  {result.nwb_path.name}{detail}"


def summarize(results: list[LinkResult]) -> str:
    """Render the outcome counts of a batch as one line.

    Args:
        results: One result per NWB file.

    Returns:
        The number of files and how many had each outcome, such as
        ``3 NWB file(s): 2 linked, 1 no video``.
    """
    counts = {status: sum(r.status is status for r in results) for status in LinkStatus}
    parts = [f"{count} {status.value}" for status, count in counts.items() if count]
    return f"{len(results)} NWB file(s): " + ", ".join(parts)
