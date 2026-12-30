"""Pose file discovery: which file belongs to a video, and how it is opened.

The naming and lookup rules themselves are tested with
:mod:`jabs.core.utils.pose_files` in jabs-core.
"""

import shutil
from pathlib import Path

import pytest

from jabs.io.pose_estimation import get_pose_path, open_pose_file
from jabs.io.pose_estimation.pose import Pose

from .conftest import build_pose_file
from .contract import sample_path


def _touch(directory: Path, *names: str) -> None:
    """Create empty files named ``names`` in ``directory``."""
    for name in names:
        (directory / name).touch()


def test_no_pose_file(tmp_path: Path) -> None:
    """get_pose_path raises ValueError for a video without a pose file."""
    _touch(tmp_path, "other_pose.h5", "vid2_pose.h5")
    with pytest.raises(ValueError):
        get_pose_path(tmp_path / "vid.mp4")


def test_pose_dir(tmp_path: Path) -> None:
    """get_pose_path searches pose_dir instead of the video's directory."""
    pose_dir = tmp_path / "poses"
    pose_dir.mkdir()
    _touch(tmp_path, "vid_pose_est_v6.h5")
    _touch(pose_dir, "vid_pose.h5")
    assert get_pose_path(tmp_path / "vid.mp4", pose_dir) == pose_dir / "vid_pose.h5"
    assert get_pose_path(tmp_path / "vid.mp4") == tmp_path / "vid_pose_est_v6.h5"


def test_open_pose_file_unified(tmp_path: Path) -> None:
    """A ``*_pose.h5`` file opens as Pose."""
    path = build_pose_file(tmp_path / "vid_pose.h5")
    with open_pose_file(path, tmp_path / "cache") as pose:
        assert isinstance(pose, Pose)
        assert pose.pose_file == path


def test_open_pose_file_converts_legacy(tmp_path: Path) -> None:
    """A legacy file is converted through the cache and opens as Pose."""
    source = tmp_path / "vid_pose_est_v4.h5"
    shutil.copyfile(sample_path(4), source)
    cache = tmp_path / "cache"
    with open_pose_file(source, cache) as pose:
        assert isinstance(pose, Pose)
        assert pose.pose_file == source
        assert pose.source_format == "pose_est_v4"
    assert len(list((cache / "converted").glob("vid.*.h5"))) == 1
