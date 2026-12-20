"""Tests for jabs.core.utils.pose_files."""

from pathlib import Path

import pytest

from jabs.core.utils.pose_files import (
    POSE_FILE_GLOBS,
    find_pose_file,
    is_pose_file,
    legacy_pose_version,
    pose_file_stem,
)


def _touch(directory: Path, *names: str) -> None:
    """Create empty files named ``names`` in ``directory``."""
    for name in names:
        (directory / name).touch()


def test_pose_file_globs() -> None:
    """The two accepted name patterns, unified first."""
    assert POSE_FILE_GLOBS == ("*_pose.h5", "*_pose_est_v*.h5")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("vid_pose.h5", True),
        ("vid_pose_est_v2.h5", True),
        ("vid_pose_est_v8.h5", True),
        ("vid_pose_est_v9.h5", False),
        ("vid_pose_est_vN.h5", False),
        ("vid_pose_est.h5", False),
        ("vid.h5", False),
        ("vid_pose.mp4", False),
        ("vid_pose.h5.bak", False),
        ("._vid_pose.h5", False),
        ("._vid_pose_est_v6.h5", False),
        (".vid_pose.h5", False),
    ],
)
def test_is_pose_file(name: str, expected: bool) -> None:
    """Unified and v2..v8 legacy names are pose files; dotfiles never are."""
    assert is_pose_file(Path("/data") / name) is expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("vid_pose_est_v2.h5", 2),
        ("vid_pose_est_v12.h5", 12),
        ("._vid_pose_est_v6.h5", 6),
        ("vid_pose.h5", None),
        ("vid_pose_est_vN.h5", None),
        ("vid_pose_est_v6.h5.bak", None),
    ],
)
def test_legacy_pose_version(name: str, expected: int | None) -> None:
    """Any legacy version is read from the name, dotfiles included."""
    assert legacy_pose_version(Path("/data") / name) == expected


def test_unified_beats_legacy(tmp_path: Path) -> None:
    """When a video has both, the unified file wins."""
    _touch(tmp_path, "vid_pose_est_v8.h5", "vid_pose.h5", "vid_pose_est_v6.h5")
    assert find_pose_file(tmp_path / "vid.mp4") == tmp_path / "vid_pose.h5"


def test_highest_legacy_version_wins(tmp_path: Path) -> None:
    """Among legacy files the highest version wins."""
    _touch(tmp_path, "vid_pose_est_v2.h5", "vid_pose_est_v6.h5", "vid_pose_est_v4.h5")
    assert find_pose_file(tmp_path / "vid.mp4") == tmp_path / "vid_pose_est_v6.h5"


def test_unsupported_legacy_version_is_not_found(tmp_path: Path) -> None:
    """A legacy version outside 2..8 is not a pose file for the video."""
    _touch(tmp_path, "vid_pose_est_v9.h5")
    assert find_pose_file(tmp_path / "vid.mp4") is None


def test_no_pose_file(tmp_path: Path) -> None:
    """A video without a pose file gives None, even beside other videos' pose files."""
    _touch(tmp_path, "other_pose.h5", "vid2_pose.h5")
    assert find_pose_file(tmp_path / "vid.mp4") is None


def test_dotfiles_are_skipped(tmp_path: Path) -> None:
    """AppleDouble files (``._*``) are never pose files, even for a dot-named video."""
    _touch(tmp_path, "._vid_pose.h5", "._vid_pose_est_v6.h5")
    assert find_pose_file(tmp_path / "._vid.mp4") is None


def test_pose_dir(tmp_path: Path) -> None:
    """pose_dir is searched instead of the video's directory."""
    pose_dir = tmp_path / "poses"
    pose_dir.mkdir()
    _touch(tmp_path, "vid_pose_est_v6.h5")
    _touch(pose_dir, "vid_pose.h5")
    assert find_pose_file(tmp_path / "vid.mp4", pose_dir) == pose_dir / "vid_pose.h5"
    assert find_pose_file(tmp_path / "vid.mp4") == tmp_path / "vid_pose_est_v6.h5"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("video_pose_est_v6.h5", "video"),
        ("video_pose_est_v2.h5", "video"),
        ("video_pose_est_v12.h5", "video"),
        ("/some/dir/video_pose_est_v6.h5", "video"),
        ("video.mp4", "video"),
        ("video.avi", "video"),
        ("nested_name_pose_est_v8.h5", "nested_name"),
        ("no_suffix.h5", "no_suffix"),
        ("plain_name", "plain_name"),
        ("trial_pose.h5", "trial"),
        ("/some/dir/trial_pose.h5", "trial"),
        ("trial_pose.mp4", "trial_pose"),
        ("trial_pose_pose_est_v6.h5", "trial_pose"),
        ("trial_pose_pose.h5", "trial_pose"),
    ],
    ids=[
        "pose-v6",
        "pose-v2",
        "pose-v12",
        "pose-with-dir",
        "video-mp4",
        "video-avi",
        "nested-underscore-name",
        "h5-no-pose-suffix",
        "no-extension",
        "unified-pose",
        "unified-pose-with-dir",
        "video-named-pose",
        "legacy-pose-of-video-named-pose",
        "unified-pose-of-video-named-pose",
    ],
)
def test_pose_file_stem(path: str, expected: str) -> None:
    """Pose-file suffix is stripped and other names are returned unchanged."""
    assert pose_file_stem(path) == expected


def test_pose_file_stem_accepts_path() -> None:
    """``pathlib.Path`` inputs are supported."""
    assert pose_file_stem(Path("/a/b/video_pose_est_v6.h5")) == "video"


def test_pose_file_stem_video_and_pose_match() -> None:
    """A video file and its matching pose file produce the same stem.

    This is what guarantees feature-cache directories are consistent whether the
    caller passes the pose file (jabs-classify, jabs-cli compute-features) or the
    video file (jabs-init, GUI).
    """
    assert pose_file_stem("video.mp4") == pose_file_stem("video_pose_est_v6.h5")
    assert pose_file_stem("video.mp4") == pose_file_stem("video_pose.h5")
