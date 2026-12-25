"""Tests for the file deletion helper the ``jabs-cli prune`` command uses.

``prune`` deletes four kinds of file per video (the video, its pose file, an
optional parquet file and every derived file). Those deletions used to be four
copies of the same ``try``/``except`` block, two of which reported a failure as
"video or pose file" without saying which. These tests pin the behavior the one
helper now has to provide for all four: a missing file is not an error, a
failure is reported rather than raised, and the report names the file.
"""

from pathlib import Path
from unittest import mock

import pytest

from jabs.scripts.cli.cli import _delete_pruned_file


def test_deletes_an_existing_file(tmp_path: Path) -> None:
    """The file is gone afterwards."""
    target = tmp_path / "video.mp4"
    target.write_bytes(b"")

    _delete_pruned_file(target, "video file")

    assert not target.exists()


def test_missing_file_is_not_an_error(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Most of a pruned video's files are optional, so an absent one is ignored."""
    _delete_pruned_file(tmp_path / "never-existed.parquet", "parquet file")

    assert capsys.readouterr().out == ""


def test_failure_is_reported_and_not_raised(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A file that cannot be deleted warns, so the remaining files still get pruned."""
    target = tmp_path / "video_pose.h5"
    target.write_bytes(b"")

    with mock.patch.object(Path, "unlink", side_effect=PermissionError("read-only")):
        _delete_pruned_file(target, "pose file")

    output = capsys.readouterr().out
    assert output.startswith("Warning: failed to delete pose file ")
    assert str(target) in output
    assert "read-only" in output


@pytest.mark.parametrize(
    "description",
    ["video file", "pose file", "parquet file", "derived file"],
    ids=["video", "pose", "parquet", "derived"],
)
def test_warning_names_the_kind_of_file(
    tmp_path: Path, capsys: pytest.CaptureFixture, description: str
) -> None:
    """The warning distinguishes the four kinds of file ``prune`` removes."""
    target = tmp_path / "doomed"
    target.write_bytes(b"")

    with mock.patch.object(Path, "unlink", side_effect=OSError("boom")):
        _delete_pruned_file(target, description)

    assert f"failed to delete {description} " in capsys.readouterr().out
