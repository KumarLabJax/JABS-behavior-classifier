"""Tests for the sample-frames CLI subcommand."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import DEFAULT, MagicMock, patch

import numpy as np
import pytest
from click.testing import CliRunner, Result

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.io.annotations import PoseConflictError
from jabs.io.labels import Editor, LabelDocument, LabelValue
from jabs.scripts.cli.cli import cli
from jabs.scripts.cli.sample_frames import (
    collect_behavior_bouts,
    sample_frames_per_bout,
    sample_num_frames_total,
    sampleable_classes,
    write_frames,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_project(
    videos: list[str],
    video_labels_map: dict[str, LabelDocument | None],
    behaviors: list[str],
    classifier_mode: ClassifierMode = ClassifierMode.BINARY,
) -> MagicMock:
    """Return a minimal mock Project.

    Args:
        videos: List of video filenames the project contains.
        video_labels_map: Mapping from video filename to its labels
            (or ``None`` if no annotations exist for that video).
        behaviors: List of behavior names present in project.settings["behavior"].
        classifier_mode: Classifier mode reported by the project's settings manager.
    """
    project = MagicMock()
    project.video_manager.videos = videos
    project.load_label_document.side_effect = video_labels_map.get
    project.settings = {"behavior": {b: {} for b in behaviors}}
    project.settings_manager.classifier_mode = classifier_mode
    return project


def _make_video_labels(
    identity_behavior_blocks: list[tuple[str, str, list[dict]]],
) -> LabelDocument:
    """Build the labels of a video from (identity, behavior, blocks) triples.

    Args:
        identity_behavior_blocks: Each entry is ``(identity, behavior, blocks)`` where
            *blocks* is a list of dicts with keys ``"start"``, ``"end"``, ``"present"``.
    """
    document = LabelDocument.new("vid.mp4", 1000)
    for identity, behavior, blocks in identity_behavior_blocks:
        for block in blocks:
            value = LabelValue.BEHAVIOR if block["present"] else LabelValue.NOT_BEHAVIOR
            document.set_label(
                behavior, int(identity), block["start"], block["end"], value, Editor("alice")
            )
    return document


# ---------------------------------------------------------------------------
# collect_behavior_bouts
# ---------------------------------------------------------------------------


def test_collect_bouts_single_video_single_identity() -> None:
    """Bouts from one identity in one video are collected correctly."""
    vl = _make_video_labels(
        [
            ("0", "walking", [{"start": 10, "end": 20, "present": True}]),
        ]
    )
    project = _make_project(["vid.mp4"], {"vid.mp4": vl}, ["walking"])

    bouts = collect_behavior_bouts(project, "walking")
    assert bouts == [("vid.mp4", 10, 20)]


def test_collect_bouts_filters_not_behavior() -> None:
    """Blocks with present=False are not included."""
    vl = _make_video_labels(
        [
            (
                "0",
                "walking",
                [
                    {"start": 5, "end": 15, "present": True},
                    {"start": 16, "end": 25, "present": False},
                ],
            ),
        ]
    )
    project = _make_project(["vid.mp4"], {"vid.mp4": vl}, ["walking"])

    bouts = collect_behavior_bouts(project, "walking")
    assert bouts == [("vid.mp4", 5, 15)]


def test_collect_bouts_filters_other_behaviors() -> None:
    """Only bouts for the requested behavior are returned."""
    vl = _make_video_labels(
        [
            ("0", "walking", [{"start": 1, "end": 5, "present": True}]),
            ("0", "rearing", [{"start": 10, "end": 20, "present": True}]),
        ]
    )
    project = _make_project(["vid.mp4"], {"vid.mp4": vl}, ["walking", "rearing"])

    bouts = collect_behavior_bouts(project, "walking")
    assert bouts == [("vid.mp4", 1, 5)]


def test_collect_bouts_no_annotations() -> None:
    """Videos without annotations are skipped."""
    project = _make_project(["vid.mp4"], {"vid.mp4": None}, ["walking"])
    bouts = collect_behavior_bouts(project, "walking")
    assert bouts == []


def test_collect_bouts_multiple_videos() -> None:
    """Bouts from multiple videos are all returned."""
    vl_a = _make_video_labels([("0", "walking", [{"start": 0, "end": 9, "present": True}])])
    vl_b = _make_video_labels([("0", "walking", [{"start": 5, "end": 14, "present": True}])])
    project = _make_project(
        ["a.mp4", "b.mp4"],
        {"a.mp4": vl_a, "b.mp4": vl_b},
        ["walking"],
    )

    bouts = collect_behavior_bouts(project, "walking")
    assert ("a.mp4", 0, 9) in bouts
    assert ("b.mp4", 5, 14) in bouts
    assert len(bouts) == 2


# ---------------------------------------------------------------------------
# sample_frames_per_bout
# ---------------------------------------------------------------------------


def test_sample_frames_per_bout_returns_within_bout() -> None:
    """All sampled frames fall within the bout range."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 10, 50)]
    result = sample_frames_per_bout(bouts, frames_per_bout=5, rng=rng)
    # the bout has 41 frames, so exactly frames_per_bout of them are drawn
    assert len(result) == 5
    for video_name, frame in result:
        assert video_name == "v.mp4"
        assert 10 <= frame <= 50


def test_sample_frames_per_bout_short_bout() -> None:
    """When a bout is shorter than frames_per_bout, all frames are returned."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 0, 2)]  # 3 frames: 0, 1, 2
    result = sample_frames_per_bout(bouts, frames_per_bout=10, rng=rng)
    assert len(result) == 3
    assert {f for _, f in result} == {0, 1, 2}


def test_sample_frames_per_bout_deduplicates() -> None:
    """Overlapping bouts from different identities produce deduplicated output."""
    rng = np.random.default_rng(0)
    # Two identities covering the same 5-frame bout
    bouts = [("v.mp4", 0, 4), ("v.mp4", 0, 4)]
    result = sample_frames_per_bout(bouts, frames_per_bout=5, rng=rng)
    # Each copy of the bout yields all 5 frames; the result holds each frame exactly once
    assert result == [("v.mp4", frame) for frame in range(5)]


def test_sample_frames_per_bout_multiple_bouts() -> None:
    """Frames are sampled from every bout."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 0, 9), ("v.mp4", 100, 109)]
    result = sample_frames_per_bout(bouts, frames_per_bout=3, rng=rng)
    first_bout_frames = [f for _, f in result if 0 <= f <= 9]
    second_bout_frames = [f for _, f in result if 100 <= f <= 109]
    # both bouts have 10 frames, so each contributes exactly frames_per_bout of them
    assert len(first_bout_frames) == 3
    assert len(second_bout_frames) == 3
    assert len(result) == 6


# ---------------------------------------------------------------------------
# sample_num_frames_total
# ---------------------------------------------------------------------------


def test_sample_num_frames_total_count() -> None:
    """Exactly num_frames unique frames are returned when pool is large enough."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 0, 99)]  # 100 frames
    result = sample_num_frames_total(bouts, num_frames=20, rng=rng)
    assert len(result) == 20


def test_sample_num_frames_total_capped_at_pool() -> None:
    """When num_frames > pool size, all available frames are returned."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 0, 4)]  # 5 frames
    result = sample_num_frames_total(bouts, num_frames=100, rng=rng)
    assert len(result) == 5


def test_sample_num_frames_total_all_within_bouts() -> None:
    """Every returned frame falls within a labeled bout."""
    rng = np.random.default_rng(42)
    bouts = [("v.mp4", 10, 30), ("v.mp4", 50, 70)]
    result = sample_num_frames_total(bouts, num_frames=15, rng=rng)
    for _, frame in result:
        assert (10 <= frame <= 30) or (50 <= frame <= 70)


def test_sample_num_frames_total_deduplicates_across_bouts() -> None:
    """Overlapping bouts are merged before sampling; no duplicate frames."""
    rng = np.random.default_rng(0)
    bouts = [("v.mp4", 0, 9), ("v.mp4", 0, 9)]  # same range twice
    result = sample_num_frames_total(bouts, num_frames=10, rng=rng)
    assert len(result) == len(set(result))
    assert len(result) == 10


# ---------------------------------------------------------------------------
# CLI integration tests (via click.testing.CliRunner + mocks)
# ---------------------------------------------------------------------------


def test_cli_requires_at_least_one_mode(tmp_path: Path) -> None:
    """Omitting both --num-frames and --frames-per-bout shows a usage error."""
    runner = CliRunner()
    with patch("jabs.scripts.cli.sample_frames.Project") as MockProject:
        MockProject.is_valid_project_directory.return_value = True
        result = runner.invoke(cli, ["sample-frames", "--behavior", "walking", str(tmp_path)])
    # click.UsageError exits with status 2
    assert result.exit_code == 2
    assert "required" in result.output.lower()


def test_cli_mutual_exclusion(tmp_path: Path) -> None:
    """Providing both --num-frames and --frames-per-bout is an error."""
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "sample-frames",
            "--behavior",
            "walking",
            "--num-frames",
            "10",
            "--frames-per-bout",
            "5",
            str(tmp_path),
        ],
    )
    # click.UsageError exits with status 2
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output.lower()


def test_cli_invalid_project_dir(tmp_path: Path) -> None:
    """A directory that is not a JABS project produces a clear error."""
    runner = CliRunner()
    with patch("jabs.scripts.cli.sample_frames.Project") as MockProject:
        MockProject.is_valid_project_directory.return_value = False
        result = runner.invoke(
            cli,
            ["sample-frames", "--behavior", "walking", "--num-frames", "5", str(tmp_path)],
        )
    assert result.exit_code != 0
    assert "not a valid jabs project" in result.output.lower()


def test_cli_out_dir_created(tmp_path: Path) -> None:
    """--out-dir is created if it does not yet exist."""
    out_dir = tmp_path / "new" / "subdir"
    assert not out_dir.exists()

    runner = CliRunner()
    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
        patch("jabs.scripts.cli.sample_frames.sample_num_frames_total") as mock_sample,
        patch("jabs.scripts.cli.sample_frames.write_frames") as mock_write,
    ):
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"walking": {}}}
        MockProject.return_value = mock_project
        mock_collect.return_value = [("vid.mp4", 0, 99)]
        mock_sample.return_value = [("vid.mp4", 42)]
        mock_write.return_value = 1

        result = runner.invoke(
            cli,
            [
                "sample-frames",
                "--behavior",
                "walking",
                "--num-frames",
                "1",
                "--out-dir",
                str(out_dir),
                str(tmp_path),
            ],
        )

    assert result.exit_code == 0, result.output
    assert out_dir.exists()


@pytest.mark.parametrize(
    ("option", "value", "expected_sampler", "other_sampler"),
    [
        ("--num-frames", "1", "sample_num_frames_total", "sample_frames_per_bout"),
        ("--frames-per-bout", "5", "sample_frames_per_bout", "sample_num_frames_total"),
    ],
    ids=["num-frames", "frames-per-bout"],
)
def test_cli_mode_option_calls_correct_sampler(
    tmp_path: Path, option: str, value: str, expected_sampler: str, other_sampler: str
) -> None:
    """--num-frames and --frames-per-bout each invoke their own sampler and not the other.

    Args:
        tmp_path: Pytest temporary directory used as the project directory.
        option: The sampling-mode option passed to sample-frames.
        value: The value passed to ``option``.
        expected_sampler: Name of the sampler that must be called exactly once.
        other_sampler: Name of the sampler that must not be called.
    """
    runner = CliRunner()
    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
        patch.multiple(
            "jabs.scripts.cli.sample_frames",
            sample_num_frames_total=DEFAULT,
            sample_frames_per_bout=DEFAULT,
            write_frames=DEFAULT,
        ) as mocks,
    ):
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"walking": {}}}
        MockProject.return_value = mock_project
        mock_collect.return_value = [("v.mp4", 0, 9)]
        mocks["sample_num_frames_total"].return_value = [("v.mp4", 5)]
        mocks["sample_frames_per_bout"].return_value = [("v.mp4", 3)]
        mocks["write_frames"].return_value = 1

        result = runner.invoke(
            cli,
            ["sample-frames", "--behavior", "walking", option, value, str(tmp_path)],
        )

    assert result.exit_code == 0, result.output
    mocks[expected_sampler].assert_called_once()
    mocks[other_sampler].assert_not_called()


# ---------------------------------------------------------------------------
# collect_behavior_bouts — additional edge cases
# ---------------------------------------------------------------------------


def test_collect_bouts_empty_project() -> None:
    """A project with no videos returns an empty list."""
    project = _make_project([], {}, ["walking"])
    assert collect_behavior_bouts(project, "walking") == []


def test_collect_bouts_multiple_identities_same_video() -> None:
    """Bouts from multiple identities in the same video are all collected."""
    vl = _make_video_labels(
        [
            ("0", "walking", [{"start": 0, "end": 5, "present": True}]),
            ("1", "walking", [{"start": 3, "end": 8, "present": True}]),
        ]
    )
    project = _make_project(["v.mp4"], {"v.mp4": vl}, ["walking"])

    bouts = collect_behavior_bouts(project, "walking")
    assert len(bouts) == 2
    assert ("v.mp4", 0, 5) in bouts
    assert ("v.mp4", 3, 8) in bouts


# ---------------------------------------------------------------------------
# sample_frames_per_bout — additional edge cases
# ---------------------------------------------------------------------------


def test_sample_frames_per_bout_empty_bouts() -> None:
    """Empty bouts list returns empty result."""
    rng = np.random.default_rng(0)
    assert sample_frames_per_bout([], frames_per_bout=5, rng=rng) == []


def test_sample_frames_per_bout_single_frame_bout() -> None:
    """A single-frame bout with frames_per_bout=1 returns that one frame."""
    rng = np.random.default_rng(0)
    result = sample_frames_per_bout([("v.mp4", 42, 42)], frames_per_bout=1, rng=rng)
    assert result == [("v.mp4", 42)]


def test_sample_frames_per_bout_result_is_sorted() -> None:
    """Returned list is sorted by (video_name, frame_index)."""
    rng = np.random.default_rng(0)
    bouts = [("b.mp4", 0, 9), ("a.mp4", 0, 9)]
    result = sample_frames_per_bout(bouts, frames_per_bout=10, rng=rng)
    assert result == sorted(result)


# ---------------------------------------------------------------------------
# sample_num_frames_total — additional edge cases
# ---------------------------------------------------------------------------


def test_sample_num_frames_total_empty_bouts() -> None:
    """Empty bouts list returns empty result."""
    rng = np.random.default_rng(0)
    assert sample_num_frames_total([], num_frames=10, rng=rng) == []


def test_sample_num_frames_total_frames_from_multiple_videos_stay_separate() -> None:
    """Frame indices that are identical but from different videos are not deduplicated."""
    rng = np.random.default_rng(0)
    # Both videos have frame 0 — they should each appear in the pool independently.
    bouts = [("a.mp4", 0, 0), ("b.mp4", 0, 0)]
    result = sample_num_frames_total(bouts, num_frames=2, rng=rng)
    assert len(result) == 2
    assert ("a.mp4", 0) in result
    assert ("b.mp4", 0) in result


def test_sample_num_frames_total_result_is_sorted() -> None:
    """Returned list is sorted by (video_name, frame_index)."""
    rng = np.random.default_rng(0)
    bouts = [("b.mp4", 0, 4), ("a.mp4", 0, 4)]
    result = sample_num_frames_total(bouts, num_frames=10, rng=rng)
    assert result == sorted(result)


# ---------------------------------------------------------------------------
# write_frames
# ---------------------------------------------------------------------------


def _make_cv2_mock(imwrite_ok: bool = True) -> MagicMock:
    """Return a mock cv2 module whose imwrite reports ``imwrite_ok``."""
    mock_cv2 = MagicMock()
    mock_cv2.imwrite.return_value = imwrite_ok
    return mock_cv2


def _make_reader_mock(grabbed: bool = True) -> MagicMock:
    """Return a mock VideoReader class whose readers yield one frame per seek."""
    mock_reader_cls = MagicMock()
    reader = mock_reader_cls.return_value
    reader.__enter__.return_value = reader
    reader.seek.return_value = True
    reader.load_next_frame.return_value = {
        "data": np.zeros((4, 4, 3), dtype=np.uint8) if grabbed else None
    }
    return mock_reader_cls


def test_write_frames_output_filename_convention(tmp_path: Path) -> None:
    """Output filename matches {stem}_frame{N:06d}.png."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_cv2 = _make_cv2_mock()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", mock_cv2),
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock()),
    ):
        write_frames(tmp_path, [("session_2024.mp4", 1234)], out_dir)

    written_path = Path(mock_cv2.imwrite.call_args.args[0])
    assert written_path.name == "session_2024_frame001234.png"


def test_write_frames_zero_pads_frame_index(tmp_path: Path) -> None:
    """Frame index is zero-padded to 6 digits."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock()) as mock_cv2,
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock()),
    ):
        write_frames(tmp_path, [("v.mp4", 0), ("v.mp4", 999999)], out_dir)
        written_paths = [Path(c.args[0]).name for c in mock_cv2.imwrite.call_args_list]

    assert "v_frame000000.png" in written_paths
    assert "v_frame999999.png" in written_paths


def test_write_frames_groups_by_video(tmp_path: Path) -> None:
    """Multiple frames from the same video open the video only once, seeking to each."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_reader_cls = _make_reader_mock()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock()),
        patch("jabs.scripts.cli.sample_frames.VideoReader", mock_reader_cls),
    ):
        write_frames(tmp_path, [("v.mp4", 1), ("v.mp4", 2), ("v.mp4", 3)], out_dir)

    assert mock_reader_cls.call_count == 1
    seeks = [c.args[0] for c in mock_reader_cls.return_value.seek.call_args_list]
    assert seeks == [1, 2, 3]


def test_write_frames_unreadable_frame_is_skipped(tmp_path: Path) -> None:
    """A frame that cannot be read is skipped without raising."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_cv2 = _make_cv2_mock()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", mock_cv2),
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock(grabbed=False)),
    ):
        write_frames(tmp_path, [("v.mp4", 5)], out_dir)  # must not raise

    mock_cv2.imwrite.assert_not_called()


def test_write_frames_unopenable_video_raises(tmp_path: Path) -> None:
    """An unopenable video file raises OSError."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(OSError, match="unable to open"):
        write_frames(tmp_path, [("missing.mp4", 0)], out_dir)


def test_write_frames_skips_video_it_cannot_read(tmp_path: Path) -> None:
    """A video VideoReader rejects (e.g. a frame rate of 0) is skipped, not fatal."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_reader_cls = _make_reader_mock()
    good_reader = mock_reader_cls.return_value
    mock_reader_cls.side_effect = [ValueError("invalid frame rate"), good_reader]
    mock_cv2 = _make_cv2_mock()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", mock_cv2),
        patch("jabs.scripts.cli.sample_frames.VideoReader", mock_reader_cls),
    ):
        write_frames(tmp_path, [("bad.mp4", 1), ("good.mp4", 2)], out_dir)

    written = [Path(c.args[0]).name for c in mock_cv2.imwrite.call_args_list]
    assert written == ["good_frame000002.png"]


def test_write_frames_skips_frame_it_cannot_seek_to(tmp_path: Path) -> None:
    """A frame the reader can't seek to is skipped rather than written mislabeled."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_reader_cls = _make_reader_mock()
    mock_reader_cls.return_value.seek.return_value = False
    mock_cv2 = _make_cv2_mock()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", mock_cv2),
        patch("jabs.scripts.cli.sample_frames.VideoReader", mock_reader_cls),
    ):
        write_frames(tmp_path, [("v.mp4", 5)], out_dir)

    mock_cv2.imwrite.assert_not_called()


def test_write_frames_returns_number_written(tmp_path: Path) -> None:
    """The return value counts the PNGs produced, not the frames requested."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock()),
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock()),
    ):
        written = write_frames(tmp_path, [("v.mp4", 1), ("v.mp4", 2)], out_dir)

    assert written == 2


def test_write_frames_does_not_count_skipped_video(tmp_path: Path) -> None:
    """Frames belonging to a video VideoReader rejects are not counted as written."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mock_reader_cls = _make_reader_mock()
    good_reader = mock_reader_cls.return_value
    mock_reader_cls.side_effect = [ValueError("invalid frame rate"), good_reader]

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock()),
        patch("jabs.scripts.cli.sample_frames.VideoReader", mock_reader_cls),
    ):
        written = write_frames(tmp_path, [("bad.mp4", 1), ("good.mp4", 2)], out_dir)

    assert written == 1


def test_write_frames_does_not_count_unreadable_frame(tmp_path: Path) -> None:
    """A frame that cannot be read is not counted as written."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock()),
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock(grabbed=False)),
    ):
        written = write_frames(tmp_path, [("v.mp4", 5)], out_dir)

    assert written == 0


def test_write_frames_imwrite_failure_raises(tmp_path: Path) -> None:
    """A failed cv2.imwrite raises RuntimeError."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with (
        patch("jabs.scripts.cli.sample_frames.cv2", _make_cv2_mock(imwrite_ok=False)),
        patch("jabs.scripts.cli.sample_frames.VideoReader", _make_reader_mock()),
        pytest.raises(RuntimeError, match="Failed to write PNG"),
    ):
        write_frames(tmp_path, [("v.mp4", 0)], out_dir)


# ---------------------------------------------------------------------------
# CLI — additional cases
# ---------------------------------------------------------------------------


def test_cli_no_bouts_found_error(tmp_path: Path) -> None:
    """A clear error is shown when no frames are labeled with the behavior."""
    runner = CliRunner()
    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
    ):
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"walking": {}}}
        mock_project.video_manager.videos = []
        MockProject.return_value = mock_project
        mock_collect.return_value = []

        result = runner.invoke(
            cli,
            ["sample-frames", "--behavior", "walking", "--num-frames", "10", str(tmp_path)],
        )

    assert result.exit_code != 0
    assert "walking" in result.output


def test_cli_unknown_behavior_lists_available(tmp_path: Path) -> None:
    """The error for an unknown behavior includes the available behavior names."""
    runner = CliRunner()
    with patch("jabs.scripts.cli.sample_frames.Project") as MockProject:
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"rearing": {}, "grooming": {}}}
        MockProject.return_value = mock_project

        result = runner.invoke(
            cli,
            ["sample-frames", "--behavior", "walking", "--num-frames", "5", str(tmp_path)],
        )

    assert result.exit_code != 0
    assert "rearing" in result.output
    assert "grooming" in result.output


def test_cli_default_out_dir_is_cwd(tmp_path: Path) -> None:
    """When --out-dir is omitted, frames are written to the current working directory."""
    runner = CliRunner()
    captured_out_dir: list[Path] = []

    def _capture_write_frames(project_dir, sampled, out_dir, **kwargs):
        captured_out_dir.append(out_dir)
        return len(sampled)

    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
        patch("jabs.scripts.cli.sample_frames.sample_num_frames_total") as mock_sample,
        patch("jabs.scripts.cli.sample_frames.write_frames", side_effect=_capture_write_frames),
    ):
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"walking": {}}}
        mock_project.video_manager.videos = []
        MockProject.return_value = mock_project
        mock_collect.return_value = [("v.mp4", 0, 9)]
        mock_sample.return_value = [("v.mp4", 5)]

        result = runner.invoke(
            cli,
            ["sample-frames", "--behavior", "walking", "--num-frames", "1", str(tmp_path)],
        )

    assert result.exit_code == 0, result.output
    assert len(captured_out_dir) == 1
    assert captured_out_dir[0] == Path.cwd()


def _invoke_cli_with_written_count(
    tmp_path: Path, sampled: list[tuple[str, int]], written: int
) -> Result:
    """Run ``sample-frames`` with ``write_frames`` reporting *written* PNGs.

    Args:
        tmp_path: Pytest temporary directory used as the project directory.
        sampled: Frames the sampler is made to return.
        written: Count ``write_frames`` is made to return.

    Returns:
        The Click result.
    """
    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
        patch("jabs.scripts.cli.sample_frames.sample_num_frames_total") as mock_sample,
        patch("jabs.scripts.cli.sample_frames.write_frames") as mock_write,
    ):
        MockProject.is_valid_project_directory.return_value = True
        mock_project = MagicMock()
        mock_project.settings = {"behavior": {"walking": {}}}
        mock_project.video_manager.videos = []
        MockProject.return_value = mock_project
        mock_collect.return_value = [("v.mp4", 0, 99)]
        mock_sample.return_value = sampled
        mock_write.return_value = written

        return CliRunner().invoke(
            cli,
            [
                "sample-frames",
                "--behavior",
                "walking",
                "--num-frames",
                str(len(sampled)),
                "--out-dir",
                str(tmp_path / "out"),
                str(tmp_path),
            ],
        )


def test_cli_reports_frames_actually_written(tmp_path: Path) -> None:
    """The summary counts the PNGs written, not the frames that were sampled."""
    sampled = [("v.mp4", i) for i in range(5)]

    result = _invoke_cli_with_written_count(tmp_path, sampled, written=3)

    assert result.exit_code == 0, result.output
    assert "Done. 3 frame(s) written" in result.output
    assert "Done. 5 frame(s) written" not in result.output


def test_cli_warns_about_skipped_frames(tmp_path: Path) -> None:
    """Sampled frames that could not be read are reported as skipped."""
    sampled = [("v.mp4", i) for i in range(5)]

    result = _invoke_cli_with_written_count(tmp_path, sampled, written=3)

    assert result.exit_code == 0, result.output
    assert "2 of the 5 sampled frame(s) could not be read" in result.output


def test_cli_no_skip_warning_when_all_frames_written(tmp_path: Path) -> None:
    """No skip warning is printed when every sampled frame reached disk."""
    sampled = [("v.mp4", i) for i in range(5)]

    result = _invoke_cli_with_written_count(tmp_path, sampled, written=5)

    assert result.exit_code == 0, result.output
    assert "Done. 5 frame(s) written" in result.output
    assert "could not be read" not in result.output


# ---------------------------------------------------------------------------
# Multi-class projects (None class)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("classifier_mode", "expected"),
    [
        (ClassifierMode.BINARY, ["grooming", "walking"]),
        (ClassifierMode.MULTICLASS, [MULTICLASS_NONE_BEHAVIOR, "grooming", "walking"]),
    ],
    ids=["binary", "multiclass"],
)
def test_sampleable_classes(classifier_mode: ClassifierMode, expected: list[str]) -> None:
    """Only multi-class projects expose the None class alongside their behaviors."""
    project = _make_project([], {}, ["walking", "grooming"], classifier_mode=classifier_mode)

    assert sampleable_classes(project) == expected


def test_collect_bouts_none_class() -> None:
    """The None track is collected like any other behavior and not mixed with others."""
    vl = _make_video_labels(
        [
            ("0", MULTICLASS_NONE_BEHAVIOR, [{"start": 0, "end": 49, "present": True}]),
            ("0", "walking", [{"start": 50, "end": 99, "present": True}]),
        ]
    )
    project = _make_project(
        ["a.mp4"], {"a.mp4": vl}, ["walking"], classifier_mode=ClassifierMode.MULTICLASS
    )

    assert collect_behavior_bouts(project, MULTICLASS_NONE_BEHAVIOR) == [("a.mp4", 0, 49)]


def _invoke_cli_with_project(
    tmp_path: Path, project: MagicMock, behavior: str
) -> tuple[object, MagicMock]:
    """Run ``sample-frames --behavior <behavior>`` against a mock project.

    Args:
        tmp_path: Pytest temporary directory used as the project directory.
        project: Mock project returned by ``Project(...)``.
        behavior: Value passed to ``--behavior``.

    Returns:
        The Click result and the mock standing in for ``collect_behavior_bouts``.
    """
    with (
        patch("jabs.scripts.cli.sample_frames.Project") as MockProject,
        patch("jabs.scripts.cli.sample_frames.collect_behavior_bouts") as mock_collect,
        patch("jabs.scripts.cli.sample_frames.sample_num_frames_total") as mock_sample,
        patch("jabs.scripts.cli.sample_frames.write_frames") as mock_write,
    ):
        MockProject.is_valid_project_directory.return_value = True
        MockProject.return_value = project
        mock_collect.return_value = [("v.mp4", 0, 9)]
        mock_sample.return_value = [("v.mp4", 5)]
        mock_write.return_value = 1

        result = CliRunner().invoke(
            cli,
            ["sample-frames", "--behavior", behavior, "--num-frames", "1", str(tmp_path)],
        )
    return result, mock_collect


def test_cli_multiclass_accepts_none_class(tmp_path: Path) -> None:
    """--behavior None samples the None class in a multi-class project."""
    project = _make_project(["v.mp4"], {}, ["walking"], classifier_mode=ClassifierMode.MULTICLASS)

    result, mock_collect = _invoke_cli_with_project(tmp_path, project, MULTICLASS_NONE_BEHAVIOR)

    assert result.exit_code == 0, result.output
    mock_collect.assert_called_once_with(project, MULTICLASS_NONE_BEHAVIOR)


def test_cli_binary_rejects_none_class(tmp_path: Path) -> None:
    """--behavior None is not a valid behavior in a binary project."""
    project = _make_project(["v.mp4"], {}, ["walking"])

    result, mock_collect = _invoke_cli_with_project(tmp_path, project, MULTICLASS_NONE_BEHAVIOR)

    assert result.exit_code != 0
    assert "not found in project" in result.output
    mock_collect.assert_not_called()


def test_cli_multiclass_unknown_behavior_lists_none_class(tmp_path: Path) -> None:
    """The unknown-behavior error in a multi-class project offers the None class."""
    project = _make_project(["v.mp4"], {}, ["rearing"], classifier_mode=ClassifierMode.MULTICLASS)

    result, mock_collect = _invoke_cli_with_project(tmp_path, project, "walking")

    assert result.exit_code != 0
    assert f"{MULTICLASS_NONE_BEHAVIOR}, rearing" in result.output
    mock_collect.assert_not_called()


def test_collect_bouts_with_a_pose_refused_at_conversion(tmp_path: Path) -> None:
    """A labeled video whose pose cannot be opened still contributes its bouts."""
    import json
    import shutil

    from jabs.project import Project, VideoLabels

    corpus = Path(__file__).parents[2] / "packages" / "jabs-io" / "tests" / "data" / "legacy-pose"
    annotations = tmp_path / "jabs" / "annotations"
    annotations.mkdir(parents=True)
    for video, pose, start in (
        ("a", "v8-duplicate-embed.h5", 5),
        ("b", "v8-with-centers.h5", 50),
    ):
        (tmp_path / f"{video}.avi").touch()
        shutil.copyfile(corpus / pose, tmp_path / f"{video}_pose_est_v8.h5")
        labels = VideoLabels(f"{video}.avi", 120)
        labels.get_track_labels("0", "Walk").label_behavior(start, start + 4)
        (annotations / f"{video}.json").write_text(json.dumps(labels.as_dict(None)))
    project = Project(tmp_path, enable_session_tracker=False)

    assert sorted(collect_behavior_bouts(project, "Walk")) == [
        ("a.avi", 5, 9),
        ("b.avi", 50, 54),
    ]


def test_collect_bouts_needs_no_pose() -> None:
    """Which frames are labeled is the same whatever pose file the project has now."""
    labels = _make_video_labels([("0", "walking", [{"start": 1, "end": 5, "present": True}])])
    project = _make_project(["vid.mp4"], {"vid.mp4": labels}, ["walking"])
    project.video_manager.load_video_labels.side_effect = PoseConflictError("vid.mp4", "a", "b")

    assert collect_behavior_bouts(project, "walking") == [("vid.mp4", 1, 5)]
