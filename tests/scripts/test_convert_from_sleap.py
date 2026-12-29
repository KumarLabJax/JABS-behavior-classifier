"""Tests for ``jabs-cli convert-from-sleap``."""

import os
from pathlib import Path
from unittest import mock

import cv2
import h5py
import numpy as np
import pytest
from click.testing import CliRunner

sleap_io = pytest.importorskip("sleap_io")

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import NVSN_CONNECTED_SEGMENTS
from jabs.feature_extraction.features import IdentityFeatures
from jabs.io.internal.pose_file import read_component, read_manifest
from jabs.io.pose_estimation import Pose
from jabs.scripts.cli.cli import cli

NODES = ["nose1", "earL1", "earR1", "tailstart1", "tailend1"]
SHAPE = np.array([(40, 0), (30, 8), (30, -8), (-30, 0), (-80, 0)], dtype=float)
FRAMES = 30


@pytest.fixture
def slp(tmp_path: Path) -> Path:
    """Tracking of two moving mice, with a one-frame false detection."""
    skeleton = sleap_io.Skeleton(nodes=[sleap_io.Node(n) for n in NODES], name="Skeleton-0")
    video = sleap_io.Video(filename="mice.mp4", open_backend=False)
    tracks = [sleap_io.Track(name) for name in ("a", "b", "noise")]
    frames = []
    for f in range(FRAMES):
        present = tracks if f == 5 else tracks[:2]
        instances = [
            sleap_io.PredictedInstance.from_numpy(
                SHAPE + np.array([100 + 60 * t + f, 100 + 40 * t]),
                skeleton=skeleton,
                point_scores=np.full(5, 0.9),
                score=0.9,
                track=track,
            )
            for t, track in enumerate(present)
        ]
        frames.append(sleap_io.LabeledFrame(video=video, frame_idx=f, instances=instances))
    path = tmp_path / "mice.slp"
    sleap_io.save_slp(sleap_io.Labels(frames, tracks=tracks), str(path))
    return path


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """A blank video two frames longer than the tracking."""
    path = tmp_path / "mice.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 40, (320, 240))
    for _ in range(FRAMES + 2):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    return path


def _run(*args: object) -> tuple[int, str]:
    """Run the command and return its exit code and output."""
    result = CliRunner().invoke(cli, ["convert-from-sleap", *(str(a) for a in args)])
    return result.exit_code, result.output


def test_converted_file_works_in_jabs(slp: Path, video: Path, tmp_path: Path) -> None:
    """JABS opens the file, draws the five-keypoint skeleton and computes features."""
    out = tmp_path / "mice_pose.h5"
    track_map = tmp_path / "tracks.json"
    track_map.write_text('{"m": ["a"], "f": ["b"]}')

    code, output = _run(slp, out, "--video", video, "--track-map", track_map)

    assert code == 0, output
    assert "SLEAP tracks dropped: noise" in output
    assert "Warning" not in output
    with Pose(out) as pose:
        assert (pose.num_frames, pose.num_identities, pose.fps) == (FRAMES + 2, 2, 40)
        assert pose.get_connected_segments() == NVSN_CONNECTED_SEGMENTS
        assert pose.identity_mask(0).tolist() == [1] * FRAMES + [0, 0]
        features = IdentityFeatures("mice.mp4", 0, None, pose, op_settings={"social": True})
        speed = features.get_per_frame()["centroid_velocity_mag"]
        values = np.concatenate([np.ravel(v) for v in speed.values()])
    # each mouse moves 1 pixel per frame at 40 frames per second
    np.testing.assert_allclose(np.nanmedian(values), 40, rtol=0.05)


def test_too_many_tracks_stops(slp: Path, tmp_path: Path) -> None:
    """Without a track map the false detection is reported, not converted."""
    out = tmp_path / "mice_pose.h5"

    code, output = _run(slp, out, "--num-animals", 2)

    assert code == 1
    assert "3 tracks for 2 animals" in output
    assert "'noise': 1 frames, 5 to 5" in output
    assert not out.exists()


def test_output_name_and_overwrite(slp: Path, tmp_path: Path) -> None:
    """The output needs a name JABS finds, and is not replaced by accident."""
    code, output = _run(slp, tmp_path / "mice.h5", "--num-animals", 3)
    assert (code, "_pose.h5" in output) == (2, True)

    out = tmp_path / "mice_pose.h5"
    out.write_bytes(b"keep")
    code, output = _run(slp, out, "--num-animals", 3)
    assert (code, "--overwrite" in output) == (1, True)
    assert out.read_bytes() == b"keep"

    code, output = _run(slp, out, "--num-animals", 3, "--overwrite")
    assert code == 0, output


def _label_video(video: "sleap_io.Video") -> "sleap_io.Labels":
    """Labels of one untracked mouse on three frames of an open video."""
    skeleton = sleap_io.Skeleton(nodes=[sleap_io.Node(n) for n in NODES], name="Skeleton-0")
    frames = [
        sleap_io.LabeledFrame(
            video=video,
            frame_idx=f,
            instances=[sleap_io.Instance.from_numpy(SHAPE + 100, skeleton=skeleton)],
        )
        for f in (0, 10, 20)
    ]
    return sleap_io.Labels(frames, videos=[video], skeletons=[skeleton])


@pytest.mark.parametrize("cropped", [False, True], ids=["whole", "cropped"])
@pytest.mark.parametrize("embedded", [False, True], ids=["linked", "embedded"])
def test_embedded_and_cropped_video(
    video: Path, tmp_path: Path, embedded: bool, cropped: bool
) -> None:
    """The pose describes the whole source video, whatever SLEAP was shown of it."""
    source = sleap_io.load_video(str(video))
    labels = _label_video(source.crop((20, 10, 300, 230)) if cropped else source)
    slp = tmp_path / ("mice.pkg.slp" if embedded else "mice.slp")
    sleap_io.save_slp(labels, str(slp), embed=embedded)
    out = tmp_path / "mice_pose.h5"

    code, output = _run(slp, out)

    assert code == 0, output
    assert "Warning" not in output
    manifest = read_manifest(out)["video"]
    assert (manifest["frame_count"], manifest["fps"]) == (FRAMES + 2, 40)
    assert (manifest["width"], manifest["height"]) == (320, 240)
    assert manifest["filename"] == "mice.mp4"
    nose = read_component(out, "jabs.pose.points")[10, 0, 0]
    np.testing.assert_allclose(nose, SHAPE[0] + 100 + ((20, 10) if cropped else (0, 0)))


def test_embedded_video_without_its_source(video: Path, tmp_path: Path) -> None:
    """The number of embedded images is not taken for the length of the video."""
    slp = tmp_path / "mice.pkg.slp"
    sleap_io.save_slp(_label_video(sleap_io.load_video(str(video))), str(slp), embed=True)
    with h5py.File(slp, "r+") as f:
        del f["video0/source_video"]
    out = tmp_path / "mice_pose.h5"

    code, output = _run(slp, out)

    assert code == 0, output
    assert "frame count is unknown" in output
    manifest = read_manifest(out)["video"]
    assert (manifest["frame_count"], manifest["width"], manifest["height"]) == (21, 320, 240)
    assert manifest.get("filename") is None


def test_fractional_frame_rate(slp: Path, tmp_path: Path) -> None:
    """The video's frame rate is not rounded."""
    path = tmp_path / "slow.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (320, 240))
    for _ in range(FRAMES):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    out = tmp_path / "mice_pose.h5"

    code, output = _run(slp, out, "--video", path, "--num-animals", 3)

    assert code == 0, output
    assert read_manifest(out)["video"]["fps"] == 12.5


def test_output_that_cannot_be_written(slp: Path, tmp_path: Path) -> None:
    """A folder that does not exist is an error message, not a traceback."""
    out = tmp_path / "missing" / "mice_pose.h5"

    result = CliRunner().invoke(
        cli, ["convert-from-sleap", str(slp), str(out), "--num-animals", "3"]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert str(out) in result.output


@pytest.mark.parametrize("option", ["--fps", "--cm-per-pixel"])
@pytest.mark.parametrize("value", ["nan", "inf"])
def test_unusable_number(slp: Path, tmp_path: Path, option: str, value: str) -> None:
    """Values click accepts as numbers but the pose file cannot hold are refused."""
    code, output = _run(slp, tmp_path / "mice_pose.h5", "--num-animals", 3, option, value)

    assert code == 1
    assert "finite and positive" in output


def test_missing_extra(slp: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error says which JABS extra to install."""
    error = MissingOptionalDependencyError("sleap-io is required", extra="sleap")
    monkeypatch.setattr(
        "jabs.scripts.cli.convert_from_sleap.convert_sleap", mock.Mock(side_effect=error)
    )

    code, output = _run(slp, tmp_path / "mice_pose.h5")

    assert code == 1
    assert "jabs-behavior-classifier[sleap]" in output


@pytest.mark.skipif(
    "JABS_SLEAP_MICE_HC" not in os.environ,
    reason="set JABS_SLEAP_MICE_HC to the SLEAP mice_hc example .slp, with its .mp4 beside it",
)
def test_real_mice_hc_clip(tmp_path: Path) -> None:
    """The published mice_hc example converts and opens in JABS."""
    source = Path(os.environ["JABS_SLEAP_MICE_HC"])
    out = tmp_path / "clip_pose.h5"

    code, output = _run(source, out, "--video", source.with_suffix(".mp4"), "--num-animals", 2)

    assert code == 0, output
    with Pose(out) as pose:
        assert pose.num_identities == 2
        assert pose.identity_mask(0).any()
