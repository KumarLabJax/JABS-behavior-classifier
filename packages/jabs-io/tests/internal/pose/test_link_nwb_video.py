"""Tests for linking NWB files to their videos and ``jabs-pose-file link-nwb-video``."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import KeypointIndex
from jabs.core.types import PoseData
from jabs.io.internal.pose import (
    NWBVideoLinkInfo,
    PoseNWBAdapter,
    link_nwb_video,
    read_video_link_info,
)
from jabs.io.internal.pose.link_nwb_video import (
    LinkResult,
    LinkStatus,
    VideoProbe,
    describe_mismatch,
    find_nwb_files,
    find_video,
    format_result,
    link_one,
    probe_video,
    require_link_support,
    summarize,
)
from jabs.io.internal.pose_file.cli import main

NUM_FRAMES = 12
FPS = 30.0
INFO = NWBVideoLinkInfo(num_frames=NUM_FRAMES, rate=FPS, external_files=[])
MATCHING_PROBE = VideoProbe(num_frames=NUM_FRAMES, fps=FPS, width=640, height=480)


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create an NWB directory and a video directory, each holding a ``clip`` file."""
    nwb_dir = tmp_path / "nwb"
    video_dir = tmp_path / "videos"
    nwb_dir.mkdir()
    video_dir.mkdir()
    (nwb_dir / "clip.nwb").write_bytes(b"nwb")
    (video_dir / "clip.mp4").write_bytes(b"mp4")
    return nwb_dir, video_dir


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Replace the NWB reader, video probe and NWB writer used by ``link_one``.

    Returns:
        A mock whose ``read``, ``probe`` and ``link`` attributes are the stand-ins.
    """
    stub = mock.Mock()
    stub.read.return_value = INFO
    stub.probe.return_value = MATCHING_PROBE
    stub.link.return_value = "../videos/clip.mp4"
    monkeypatch.setattr(link_nwb_video, "read_video_link_info", stub.read)
    monkeypatch.setattr(link_nwb_video, "probe_video", stub.probe)
    monkeypatch.setattr(link_nwb_video, "link_external_video", stub.link)
    return stub


# ---------------------------------------------------------------------------
# find_nwb_files / find_video
# ---------------------------------------------------------------------------


def test_find_nwb_files_lists_visible_nwb_files_sorted(tmp_path: Path) -> None:
    """Only .nwb files directly in the directory are listed, without hidden ones."""
    for name in ("b.nwb", "a.nwb", "notes.txt", ".c.nwb.linking", ".hidden.nwb"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.nwb").write_bytes(b"")
    (tmp_path / "dir.nwb").mkdir()

    assert [p.name for p in find_nwb_files(tmp_path)] == ["a.nwb", "b.nwb"]


def test_find_video_matches_on_name(dirs: tuple[Path, Path]) -> None:
    """The video has the NWB file's name with an .mp4 extension."""
    nwb_dir, video_dir = dirs

    assert find_video(nwb_dir / "clip.nwb", video_dir) == video_dir / "clip.mp4"


def test_find_video_of_a_per_identity_file(dirs: tuple[Path, Path]) -> None:
    """A <session>_<identity>.nwb file takes a video of its own name, else its session's."""
    nwb_dir, video_dir = dirs
    nwb_path = nwb_dir / "clip_mouse_a.nwb"

    assert find_video(nwb_path, video_dir) is None
    assert find_video(nwb_path, video_dir, "mouse_b") is None
    assert find_video(nwb_path, video_dir, "mouse_a") == video_dir / "clip.mp4"
    (video_dir / "clip_mouse_a.mp4").write_bytes(b"mp4")
    assert find_video(nwb_path, video_dir, "mouse_a") == video_dir / "clip_mouse_a.mp4"


def test_find_video_missing(dirs: tuple[Path, Path]) -> None:
    """No video is returned when only differently named videos exist."""
    nwb_dir, video_dir = dirs
    (video_dir / "clip.mp4").rename(video_dir / "other.mp4")

    assert find_video(nwb_dir / "clip.nwb", video_dir) is None


# ---------------------------------------------------------------------------
# probe_video / describe_mismatch
# ---------------------------------------------------------------------------


def test_probe_video_reads_header_properties(monkeypatch: pytest.MonkeyPatch) -> None:
    """Frame count, rate and size come from the capture, and the capture is released."""
    pytest.importorskip("cv2")
    capture = mock.Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = lambda prop: {
        link_nwb_video.cv2.CAP_PROP_FRAME_COUNT: 25.0,
        link_nwb_video.cv2.CAP_PROP_FPS: 29.97,
        link_nwb_video.cv2.CAP_PROP_FRAME_WIDTH: 64.0,
        link_nwb_video.cv2.CAP_PROP_FRAME_HEIGHT: 48.0,
    }[prop]
    monkeypatch.setattr(link_nwb_video.cv2, "VideoCapture", mock.Mock(return_value=capture))

    assert probe_video(Path("v.mp4")) == VideoProbe(25, 29.97, 64, 48)
    capture.release.assert_called_once()


def test_probe_video_unopenable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A video that cannot be opened raises OSError and is still released."""
    pytest.importorskip("cv2")
    capture = mock.Mock()
    capture.isOpened.return_value = False
    monkeypatch.setattr(link_nwb_video.cv2, "VideoCapture", mock.Mock(return_value=capture))

    with pytest.raises(OSError, match="Unable to open video file"):
        probe_video(Path("v.mp4"))
    capture.release.assert_called_once()


@pytest.mark.parametrize(
    ("probe", "expected"),
    [
        (MATCHING_PROBE, None),
        (VideoProbe(NUM_FRAMES, 29.97, 640, 480), None),
        (VideoProbe(NUM_FRAMES + 1, FPS, 640, 480), "video has 13 frames, pose has 12"),
        (VideoProbe(NUM_FRAMES, 25.0, 640, 480), "video is 25 fps, pose is 30 fps"),
        (
            VideoProbe(NUM_FRAMES - 2, 25.0, 640, 480),
            "video has 10 frames, pose has 12; video is 25 fps, pose is 30 fps",
        ),
    ],
    ids=["match", "ntsc-rate-tolerated", "frame-count", "frame-rate", "both"],
)
def test_describe_mismatch(probe: VideoProbe, expected: str | None) -> None:
    """Differences in frame count or rate are described; a rate within 1% is accepted."""
    assert describe_mismatch(probe, INFO) == expected


# ---------------------------------------------------------------------------
# link_one
# ---------------------------------------------------------------------------


def test_link_one_links_and_passes_timing_and_size(
    dirs: tuple[Path, Path], stubs: mock.Mock
) -> None:
    """A matching video is linked with the pose timing and the video's frame size."""
    nwb_dir, video_dir = dirs

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert (result.status, result.message) == (LinkStatus.LINKED, "../videos/clip.mp4")
    stubs.link.assert_called_once_with(
        nwb_dir / "clip.nwb",
        video_dir / "clip.mp4",
        num_frames=NUM_FRAMES,
        rate=FPS,
        dimension=(640, 480),
    )


def test_link_one_without_verify_does_not_open_the_video(
    dirs: tuple[Path, Path], stubs: mock.Mock
) -> None:
    """--no-verify links without probing the video and without a frame size."""
    nwb_dir, video_dir = dirs

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=False)

    assert result.status is LinkStatus.LINKED
    stubs.probe.assert_not_called()
    assert stubs.link.call_args.kwargs["dimension"] is None


def test_link_one_dry_run_does_not_modify(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """A dry run reports the link that would be stored and writes nothing."""
    nwb_dir, video_dir = dirs

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=True, verify=True)

    assert (result.status, result.message) == (LinkStatus.WOULD_LINK, "../videos/clip.mp4")
    stubs.link.assert_not_called()


def test_link_one_no_video(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """An NWB file with no matching video is reported and left alone."""
    nwb_dir, video_dir = dirs
    (video_dir / "clip.mp4").unlink()

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.NO_VIDEO
    assert "clip.mp4" in result.message
    stubs.link.assert_not_called()


def test_link_one_mismatch_is_not_linked(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """A video that disagrees with the pose data is reported, not linked."""
    nwb_dir, video_dir = dirs
    stubs.probe.return_value = VideoProbe(NUM_FRAMES + 5, FPS, 640, 480)

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.MISMATCH
    assert "17 frames" in result.message
    stubs.link.assert_not_called()


def test_link_one_unopenable_video(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """A video that cannot be opened is an error, not a crash."""
    nwb_dir, video_dir = dirs
    stubs.probe.side_effect = OSError("Unable to open video file: clip.mp4")

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.ERROR
    stubs.link.assert_not_called()


@pytest.mark.parametrize("error", [KeyError, OSError, TypeError], ids=lambda kind: kind.__name__)
def test_link_one_unreadable_nwb(
    dirs: tuple[Path, Path], stubs: mock.Mock, error: type[Exception]
) -> None:
    """A file that is not a JABS pose NWB file is an error, whatever reading it raises."""
    nwb_dir, video_dir = dirs
    stubs.read.side_effect = error("behavior")

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.ERROR
    assert "not a readable JABS pose NWB file" in result.message
    stubs.link.assert_not_called()


def test_link_one_already_linked_to_this_video(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """A file already linked to its video is skipped, so the command can be re-run."""
    nwb_dir, video_dir = dirs
    stubs.read.return_value = INFO._replace(external_files=["../videos/clip.mp4"])

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.ALREADY_LINKED
    stubs.link.assert_not_called()


def test_link_one_linked_to_a_different_video(dirs: tuple[Path, Path], stubs: mock.Mock) -> None:
    """A file linked somewhere else is an error and is not changed."""
    nwb_dir, video_dir = dirs
    stubs.read.return_value = INFO._replace(external_files=["elsewhere/clip.mp4"])

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert result.status is LinkStatus.ERROR
    assert "elsewhere/clip.mp4" in result.message
    stubs.link.assert_not_called()


@pytest.mark.parametrize("dry_run", [True, False])
def test_link_one_name_taken(dirs: tuple[Path, Path], stubs: mock.Mock, dry_run: bool) -> None:
    """A dry run refuses a file whose link name is taken, as the real run does."""
    nwb_dir, video_dir = dirs
    stubs.read.return_value = INFO._replace(name_taken=True)

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=dry_run, verify=True)

    assert result.status is LinkStatus.ERROR
    assert "already has an acquisition object named 'video'" in result.message
    stubs.link.assert_not_called()


@pytest.mark.parametrize(
    ("error", "logged"),
    [(ValueError, False), (PermissionError, False), (RuntimeError, True)],
    ids=["refusal", "os-error", "bug"],
)
def test_link_one_write_failure_is_reported(
    dirs: tuple[Path, Path],
    stubs: mock.Mock,
    caplog: pytest.LogCaptureFixture,
    error: type[Exception],
    logged: bool,
) -> None:
    """A write failure is the file's result; only an unexpected one logs a traceback."""
    nwb_dir, video_dir = dirs
    stubs.link.side_effect = error("disk on fire")

    result = link_one(nwb_dir / "clip.nwb", video_dir, dry_run=False, verify=True)

    assert (result.status, result.message) == (LinkStatus.ERROR, "disk on fire")
    assert ("Traceback" in caplog.text) is logged


# ---------------------------------------------------------------------------
# CLI, against real NWB files
# ---------------------------------------------------------------------------


@pytest.fixture
def real_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Write two real pose NWB files with a matching stand-in video for the first one.

    ``first.nwb`` has ``first.mp4``; ``second.nwb`` has no video. Video probing is
    replaced so the stand-in does not have to be decodable.
    """
    # The NWB writer needs the optional `nwb` extra, so skip when it is not installed
    pytest.importorskip("pynwb")
    pytest.importorskip("ndx_pose")
    pytest.importorskip("ndx_jabs")
    pytest.importorskip("ndx_multisubjects")
    pytest.importorskip("cv2")

    body_parts = [kpt.name for kpt in KeypointIndex]
    data = PoseData(
        points=np.zeros((1, NUM_FRAMES, len(body_parts), 2)),
        point_mask=np.ones((1, NUM_FRAMES, len(body_parts)), dtype=bool),
        identity_mask=np.ones((1, NUM_FRAMES), dtype=bool),
        body_parts=body_parts,
        edges=[],
        fps=int(FPS),
        external_ids=["mouse"],
    )
    nwb_dir = tmp_path / "nwb"
    video_dir = tmp_path / "videos"
    nwb_dir.mkdir()
    video_dir.mkdir()
    for stem in ("first", "second"):
        PoseNWBAdapter().write(data, nwb_dir / f"{stem}.nwb")
        (nwb_dir / f"{stem}_mouse.nwb").rename(nwb_dir / f"{stem}.nwb")
    (video_dir / "first.mp4").write_bytes(b"stand-in video")
    monkeypatch.setattr(link_nwb_video, "probe_video", mock.Mock(return_value=MATCHING_PROBE))
    return nwb_dir, video_dir


@dataclass(frozen=True)
class _Run:
    """What a run of the command returned and printed."""

    exit_code: int
    output: str


def _run(*args: str | Path) -> _Run:
    """Run ``jabs-pose-file link-nwb-video`` with the given arguments."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["link-nwb-video", *map(str, args)])
    return _Run(code, out.getvalue() + err.getvalue())


def test_cli_links_files_and_reports_the_ones_without_a_video(
    real_dirs: tuple[Path, Path],
) -> None:
    """The matched file is linked; the unmatched one is reported and fails the run."""
    nwb_dir, video_dir = real_dirs

    result = _run(nwb_dir, video_dir)

    assert result.exit_code == 1, result.output
    assert read_video_link_info(nwb_dir / "first.nwb").external_files == ["../videos/first.mp4"]
    assert read_video_link_info(nwb_dir / "second.nwb").external_files == []
    assert "second.nwb: second.mp4 not found" in result.output
    assert "1 linked, 1 no video" in result.output


def test_cli_links_the_converters_per_identity_files(real_dirs: tuple[Path, Path]) -> None:
    """A file still named as the converter names it is linked to its session's video."""
    nwb_dir, video_dir = real_dirs
    (nwb_dir / "first.nwb").rename(nwb_dir / "first_mouse.nwb")
    (nwb_dir / "second.nwb").rename(nwb_dir / "second_mouse.nwb")

    result = _run(nwb_dir, video_dir)

    linked = read_video_link_info(nwb_dir / "first_mouse.nwb")
    assert linked.external_files == ["../videos/first.mp4"]
    assert "second_mouse.nwb: second_mouse.mp4 or second.mp4 not found" in result.output


def test_cli_goes_on_past_a_file_that_is_not_nwb(real_dirs: tuple[Path, Path]) -> None:
    """An HDF5 file that is not NWB is one error line; the files after it are linked."""
    nwb_dir, video_dir = real_dirs
    with h5py.File(nwb_dir / "a_plain.nwb", "w") as h5:
        h5["x"] = 1

    result = _run(nwb_dir, video_dir)

    assert result.exit_code == 1
    assert "a_plain.nwb: not a readable JABS pose NWB file" in result.output
    assert "1 linked, 1 no video, 1 error" in result.output


def test_cli_goes_on_when_a_name_cannot_be_printed(
    dirs: tuple[Path, Path], stubs: mock.Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name the output's encoding lacks is escaped, and the files after it are linked."""
    nwb_dir, video_dir = dirs
    monkeypatch.setattr(link_nwb_video, "require_video_link_support", lambda: None)
    monkeypatch.setattr(link_nwb_video, "cv2", mock.Mock())
    for stem in ("d\u00e9", "e"):
        (nwb_dir / f"{stem}.nwb").write_bytes(b"nwb")
        (video_dir / f"{stem}.mp4").write_bytes(b"mp4")
    raw = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(raw, encoding="ascii"))

    assert main(["link-nwb-video", "--verbose", str(nwb_dir), str(video_dir)]) == 0

    assert stubs.link.call_count == 3
    output = raw.getvalue().decode("ascii")
    assert "d\\xe9.nwb" in output
    assert "3 NWB file(s): 3 linked" in output


@pytest.mark.skipif(sys.platform == "win32", reason="closed pipes differ on Windows")
def test_cli_goes_on_when_the_output_is_closed(
    dirs: tuple[Path, Path], stubs: mock.Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the reader of its output gone, as with head, the batch still links every file."""
    nwb_dir, video_dir = dirs
    monkeypatch.setattr(link_nwb_video, "require_video_link_support", lambda: None)
    monkeypatch.setattr(link_nwb_video, "cv2", mock.Mock())
    for stem in ("d", "e"):
        (nwb_dir / f"{stem}.nwb").write_bytes(b"nwb")
        (video_dir / f"{stem}.mp4").write_bytes(b"mp4")
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "w") as stdout:
        monkeypatch.setattr("sys.stdout", stdout)
        assert main(["link-nwb-video", "--verbose", str(nwb_dir), str(video_dir)]) == 0

    assert stubs.link.call_count == 3


def test_cli_second_run_skips_linked_files(real_dirs: tuple[Path, Path]) -> None:
    """Running again leaves a linked file alone and reports it as already linked."""
    nwb_dir, video_dir = real_dirs
    (video_dir / "second.mp4").write_bytes(b"stand-in video")
    assert _run(nwb_dir, video_dir).exit_code == 0
    linked = (nwb_dir / "first.nwb").read_bytes()

    result = _run(nwb_dir, video_dir)

    assert result.exit_code == 0, result.output
    assert "2 already linked" in result.output
    assert (nwb_dir / "first.nwb").read_bytes() == linked


def test_cli_dry_run_modifies_nothing(real_dirs: tuple[Path, Path]) -> None:
    """--dry-run reports what would be linked and leaves every file as it was."""
    nwb_dir, video_dir = real_dirs
    before = {p.name: p.read_bytes() for p in nwb_dir.iterdir()}

    result = _run("--dry-run", nwb_dir, video_dir)

    assert "would link" in result.output
    assert {p.name: p.read_bytes() for p in nwb_dir.iterdir()} == before


def test_cli_mismatched_video_is_not_linked(
    real_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video with the wrong frame count fails the run and leaves the file unlinked."""
    nwb_dir, video_dir = real_dirs
    wrong = VideoProbe(NUM_FRAMES + 1, FPS, 640, 480)
    monkeypatch.setattr(link_nwb_video, "probe_video", mock.Mock(return_value=wrong))

    result = _run(nwb_dir, video_dir)

    assert result.exit_code == 1
    assert "video has 13 frames, pose has 12" in result.output
    assert read_video_link_info(nwb_dir / "first.nwb").external_files == []


def test_cli_same_directory_for_nwb_and_videos(real_dirs: tuple[Path, Path]) -> None:
    """The NWB files and the videos may share one directory."""
    nwb_dir, video_dir = real_dirs
    (video_dir / "first.mp4").rename(nwb_dir / "first.mp4")

    result = _run(nwb_dir, nwb_dir)

    assert "1 linked" in result.output
    assert read_video_link_info(nwb_dir / "first.nwb").external_files == ["first.mp4"]


def test_cli_reports_missing_nwb_support_once(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing NWB dependencies fail the command up front, not once per file."""
    nwb_dir, video_dir = dirs
    monkeypatch.setattr(
        link_nwb_video,
        "require_video_link_support",
        mock.Mock(side_effect=ImportError("needs the nwb extra")),
    )

    result = _run(nwb_dir, video_dir)

    assert result.exit_code != 0
    assert "needs the nwb extra" in result.output


def test_cli_without_nwb_files_is_an_error(tmp_path: Path) -> None:
    """A directory with no .nwb files is reported rather than silently doing nothing."""
    result = _run(tmp_path, tmp_path)

    assert result.exit_code == 1
    assert "no .nwb files found" in result.output


def test_cli_empty_directory_name_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An empty directory name, such as an unset variable, does not mean the current one."""
    with pytest.raises(SystemExit) as exited:
        main(["link-nwb-video", "", str(tmp_path)])

    assert exited.value.code == 2
    assert "argument NWB_DIR: the path is empty" in capsys.readouterr().err


def test_cli_missing_directory_is_an_error(tmp_path: Path) -> None:
    """A directory that does not exist is reported in one error line."""
    result = _run(tmp_path / "missing", tmp_path)

    assert result.exit_code == 1
    assert result.output == f"error: {tmp_path / 'missing'} is not a directory\n"


def test_cli_lists_only_problems_unless_verbose(real_dirs: tuple[Path, Path]) -> None:
    """A linked file is listed only with --verbose; a problem file always is."""
    nwb_dir, video_dir = real_dirs

    quiet = _run(nwb_dir, video_dir)
    assert "first.nwb" not in quiet.output
    assert "second.nwb" in quiet.output

    verbose = _run("--verbose", nwb_dir, video_dir)
    assert "already linked  first.nwb" in verbose.output
    assert "second.nwb" in verbose.output


def test_cli_no_verify_does_not_open_videos(
    real_dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-verify links without probing the video."""
    nwb_dir, video_dir = real_dirs
    probe = mock.Mock(side_effect=AssertionError("probed"))
    monkeypatch.setattr(link_nwb_video, "probe_video", probe)

    result = _run("--no-verify", nwb_dir, video_dir)

    assert "1 linked" in result.output
    probe.assert_not_called()


# ---------------------------------------------------------------------------
# dependencies and output
# ---------------------------------------------------------------------------


def test_verify_needs_opencv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without OpenCV, checking videos names the extra; --no-verify does not need it."""
    monkeypatch.setattr(link_nwb_video, "require_video_link_support", lambda: None)
    monkeypatch.setattr(link_nwb_video, "cv2", None)

    with pytest.raises(MissingOptionalDependencyError) as raised:
        require_link_support(verify=True)
    assert raised.value.extra == "nwb"
    require_link_support(verify=False)


def test_format_result_and_summary() -> None:
    """A result is one line of status, name and detail; the summary counts each outcome."""
    results = [
        LinkResult(Path("a.nwb"), LinkStatus.LINKED, "../videos/a.mp4"),
        LinkResult(Path("b.nwb"), LinkStatus.NO_VIDEO, "b.mp4 not found"),
        LinkResult(Path("c.nwb"), LinkStatus.LINKED),
    ]

    assert format_result(results[1]) == "      no video  b.nwb: b.mp4 not found"
    assert format_result(results[2]) == "        linked  c.nwb"
    assert summarize(results) == "3 NWB file(s): 2 linked, 1 no video"
