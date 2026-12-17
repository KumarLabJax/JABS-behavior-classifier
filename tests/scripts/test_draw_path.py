"""Tests for the draw-path CLI subcommand."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner, Result

from jabs.path_image import heat_legend
from jabs.scripts.cli.cli import cli

from .conftest import FRAMES, LEGACY_CORPUS, POSE_KINDS, PoseFileFactory

# a 120-frame single-mouse v2 file
SINGLE_MOUSE_SOURCE = LEGACY_CORPUS / "v2-single.h5"

# the fixtures' points fall inside an 800x800 frame
_SIZE = 800
_GRAY = 128


def _write_video(path: Path, frames: int = FRAMES) -> Path:
    """Write a uniform gray 800x800 MJPG video and return its path."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (_SIZE, _SIZE))
    try:
        for _ in range(frames):
            writer.write(np.full((_SIZE, _SIZE, 3), _GRAY, dtype=np.uint8))
    finally:
        writer.release()
    return path


def _single_mouse_pose(directory: Path) -> Path:
    """Copy the single-mouse fixture into ``directory`` under a pose file name."""
    directory.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copyfile(SINGLE_MOUSE_SOURCE, directory / "single_pose_est_v2.h5"))


def _run(*args: str | Path) -> Result:
    return CliRunner().invoke(cli, ["draw-path", *map(str, args)])


def _drawn_colors(image_path: Path) -> set[tuple[int, int, int]]:
    """Return the saturated colors in an image: the path lines, not the gray frame.

    Anti-aliased edges blend into the gray, so only pixels well away from it count.
    """
    image = cv2.imread(str(image_path))
    assert image is not None, f"{image_path} is not a readable image"
    assert image.shape == (_SIZE, _SIZE, 3)
    spread = image.max(axis=2).astype(int) - image.min(axis=2).astype(int)
    return {tuple(int(c) for c in px) for px in image[spread > 100]}


@pytest.mark.parametrize("point", ["hull-centroid", "nose"])
def test_single_mouse(tmp_path: Path, point: str) -> None:
    """A single-mouse pose draws one path, for a keypoint or the hull centroid."""
    pose = _single_mouse_pose(tmp_path)
    video = _write_video(tmp_path / "single.avi")
    output = tmp_path / "out" / "single_path.png"

    result = _run("--pose-file", pose, "--video", video, "-o", output, "--point", point)

    assert result.exit_code == 0, result.output
    assert output.exists()
    assert _drawn_colors(output)


@pytest.mark.parametrize("kind", POSE_KINDS)
@pytest.mark.parametrize("point", ["hull-centroid", "base_neck"])
def test_multi_mouse_overlay(
    tmp_path: Path, make_pose_file: PoseFileFactory, kind: str, point: str
) -> None:
    """Every identity's path goes into one image, each in its own color."""
    pose = make_pose_file(tmp_path, "multi", kind)
    video = _write_video(tmp_path / "multi.avi")
    output = tmp_path / "multi_path.png"

    result = _run("--pose-file", pose, "--video", video, "-o", output, "--point", point)

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["multi_path.png"]
    # three identities: at least three distinct line colors (crossings blend more)
    assert len(_drawn_colors(output)) >= 3


@pytest.mark.parametrize("point", ["hull-centroid", "nose"])
def test_multi_mouse_per_identity(
    tmp_path: Path, make_pose_file: PoseFileFactory, point: str
) -> None:
    """--per-identity writes <stem>_<identity>.png for each identity."""
    pose = make_pose_file(tmp_path, "multi", "unified")
    video = _write_video(tmp_path / "multi.avi")
    output = tmp_path / "multi_path.png"

    result = _run(
        "--pose-file", pose, "--video", video, "-o", output, "--point", point, "--per-identity"
    )

    assert result.exit_code == 0, result.output
    assert not output.exists()
    images = [tmp_path / f"multi_path_{identity}.png" for identity in range(3)]
    assert all(image.exists() for image in images)
    colors = [_drawn_colors(image) for image in images]
    assert all(colors)
    # each identity's image is drawn in that identity's color alone
    assert not colors[0] & colors[1]
    assert not colors[1] & colors[2]


def test_frame_count_mismatch(tmp_path: Path, make_pose_file: PoseFileFactory) -> None:
    """A video whose frame count differs from the pose file's is refused."""
    pose = make_pose_file(tmp_path, "multi", "unified")
    video = _write_video(tmp_path / "multi.avi", frames=FRAMES - 10)
    output = tmp_path / "multi_path.png"

    result = _run("--pose-file", pose, "--video", video, "-o", output)

    assert result.exit_code != 0
    assert f"has {FRAMES - 10} frames but pose file" in result.output
    assert "do not belong together" in result.output
    assert not output.exists()


def test_unreadable_video(tmp_path: Path, make_pose_file: PoseFileFactory) -> None:
    """A video that cannot be opened is one clear error."""
    pose = make_pose_file(tmp_path, "multi", "unified")
    video = tmp_path / "broken.avi"
    video.write_bytes(b"not a video")

    result = _run("--pose-file", pose, "--video", video, "-o", tmp_path / "out.png")

    assert result.exit_code != 0
    assert "Could not read video" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_unreadable_pose(tmp_path: Path) -> None:
    """A pose file that cannot be read is one clear error."""
    pose = tmp_path / "broken_pose.h5"
    pose.write_bytes(b"not hdf5")
    video = _write_video(tmp_path / "broken.avi")

    result = _run("--pose-file", pose, "--video", video, "-o", tmp_path / "out.png")

    assert result.exit_code != 0
    assert "Error:" in result.output
    assert isinstance(result.exception, SystemExit)


def test_not_a_pose_file_name(tmp_path: Path) -> None:
    """A file not named like a pose file is refused before it is opened."""
    pose = tmp_path / "poses.h5"
    pose.write_bytes(b"")
    video = _write_video(tmp_path / "v.avi")

    result = _run("--pose-file", pose, "--video", video, "-o", tmp_path / "out.png")

    assert result.exit_code != 0
    assert "is not a pose file name" in result.output


def test_output_must_be_png(tmp_path: Path) -> None:
    """Only PNG output is written."""
    pose = _single_mouse_pose(tmp_path)
    video = _write_video(tmp_path / "single.avi")

    result = _run("--pose-file", pose, "--video", video, "-o", tmp_path / "out.jpg")

    assert result.exit_code != 0
    assert "--output must be a .png file" in result.output


@pytest.mark.parametrize("per_identity", [False, True], ids=["overlay", "per-identity"])
def test_existing_output_needs_force(
    tmp_path: Path, make_pose_file: PoseFileFactory, per_identity: bool
) -> None:
    """An existing output is kept unless --force is given."""
    pose = make_pose_file(tmp_path, "multi", "unified")
    video = _write_video(tmp_path / "multi.avi")
    output = tmp_path / "multi_path.png"
    existing = tmp_path / "multi_path_1.png" if per_identity else output
    existing.write_bytes(b"keep me")
    args = ["--pose-file", pose, "--video", video, "-o", output]
    if per_identity:
        args.append("--per-identity")

    refused = _run(*args)
    assert refused.exit_code != 0
    assert "Use --force to overwrite" in refused.output
    assert existing.read_bytes() == b"keep me"

    forced = _run(*args, "--force")
    assert forced.exit_code == 0, forced.output
    assert _drawn_colors(existing)


def _heat_levels(image_path: Path) -> tuple[int, int]:
    """Return how many pixels of a heat map are bright (much time) and untouched (none).

    Checks the legend strip is below the frame, and counts the frame alone.
    """
    image = cv2.imread(str(image_path))
    assert image is not None, f"{image_path} is not a readable image"
    assert image.shape == (_SIZE + heat_legend(_SIZE).shape[0], _SIZE, 3)
    np.testing.assert_array_equal(image[_SIZE:], heat_legend(_SIZE))
    image = image[:_SIZE]
    brightness = image.astype(int).mean(axis=2)
    # the video is uniform gray; where no time was spent the overlay is clear
    untouched = (np.abs(image.astype(int) - _GRAY) <= 3).all(axis=2)
    return int((brightness > 150).sum()), int(untouched.sum())


def test_single_mouse_heatmap(tmp_path: Path) -> None:
    """--style heatmap writes one map, bright where the mouse was, clear elsewhere."""
    pose = _single_mouse_pose(tmp_path)
    video = _write_video(tmp_path / "single.avi")
    output = tmp_path / "single_heat.png"

    result = _run("--pose-file", pose, "--video", video, "-o", output, "--style", "heatmap")

    assert result.exit_code == 0, result.output
    bright, untouched = _heat_levels(output)
    assert bright > 0
    assert untouched > 0


@pytest.mark.parametrize("per_identity", [False, True], ids=["pooled", "per-identity"])
def test_multi_mouse_heatmap(
    tmp_path: Path, make_pose_file: PoseFileFactory, per_identity: bool
) -> None:
    """Heat maps pool every identity's time, or give one map per identity."""
    pose = make_pose_file(tmp_path, "multi", "unified")
    video = _write_video(tmp_path / "multi.avi")
    output = tmp_path / "multi_heat.png"
    args = ["--pose-file", pose, "--video", video, "-o", output, "--style", "heatmap"]
    if per_identity:
        args.append("--per-identity")

    result = _run(*args)

    assert result.exit_code == 0, result.output
    if per_identity:
        expected = [f"multi_heat_{identity}.png" for identity in range(3)]
    else:
        expected = ["multi_heat.png"]
    assert sorted(p.name for p in tmp_path.glob("*.png")) == expected
    for name in expected:
        bright, untouched = _heat_levels(tmp_path / name)
        assert bright > 0
        assert untouched > 0
