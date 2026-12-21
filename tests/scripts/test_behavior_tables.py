"""Tests for the jabs-cli behavior-tables command."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from jabs import io
from jabs.core.types.prediction import BehaviorPrediction, ClassifierMetadata
from jabs.scripts.cli.behavior_table_file import read_table
from jabs.scripts.cli.behavior_tables import (
    VideoInfo,
    parse_start_time,
    run_behavior_tables,
    settings_from_stages,
    summary_table,
)
from jabs.scripts.cli.cli import cli

from .conftest import FRAMES, PoseFileFactory

_VIDEO = "LL1_2023-05-01_08-00-00"
_IDENTITIES = 3
_FPS = 30
_CLASSIFIER = ClassifierMetadata("c.pkl", "hash", "0.0.0", "2026-01-01")
_CONFIG = {
    "grooming": [
        {"stage_name": "GapInterpolationStage", "parameters": {"max_interpolation_gap": 5}},
        {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 30}},
        {"stage_name": "BoutDurationFilterStage", "parameters": {"min_duration": 9}},
    ]
}


def _postprocessed() -> np.ndarray:
    """Postprocessed classes: a bout crossing the 60-frame bin boundary, a no-prediction gap."""
    classes = np.zeros((_IDENTITIES, FRAMES), dtype=np.int8)
    classes[:, 10:20] = 1
    classes[:, 50:70] = 1
    classes[:, 100:110] = -1
    return classes


def _write_prediction(
    path: Path,
    behavior: str = "grooming",
    postprocessed: bool = True,
    n_frames: int = FRAMES,
) -> None:
    """Write a binary prediction for ``behavior`` to ``path``."""
    rng = np.random.default_rng(0)
    io.save(
        BehaviorPrediction(
            behavior=behavior,
            predicted_class=rng.integers(0, 2, (_IDENTITIES, n_frames), dtype=np.int8),
            probabilities=rng.random((_IDENTITIES, n_frames)).astype(np.float32),
            classifier=_CLASSIFIER,
            pose_file=f"{_VIDEO}_pose.h5",
            pose_hash="hash",
            predicted_class_postprocessed=_postprocessed() if postprocessed else None,
        ),
        path,
    )


@pytest.fixture
def video_dir(tmp_path: Path, make_pose_file: PoseFileFactory) -> Path:
    """A directory with a unified pose file and a postprocessed prediction file."""
    directory = tmp_path / "video"
    make_pose_file(directory, _VIDEO, "unified")
    _write_prediction(directory / f"{_VIDEO}_behavior.h5")
    return directory


def _compute_features(pose_file: Path, feature_dir: Path, *extra: str) -> None:
    """Compute the Parquet feature cache of ``pose_file``."""
    result = CliRunner().invoke(
        cli,
        [
            "compute-features",
            "--pose-file",
            str(pose_file),
            "--feature-dir",
            str(feature_dir),
            *extra,
        ],
    )
    assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# VideoInfo and settings_from_stages
# ---------------------------------------------------------------------------


def test_video_info_with_timestamp() -> None:
    """The timestamp splits the name into experiment prefix and start time."""
    info = VideoInfo.from_video_name("LL1-B2B_2023-05-01_08-30-00_extra")

    assert info.exp_prefix == "LL1-B2B_"
    assert info.start_time == datetime(2023, 5, 1, 8, 30)


@pytest.mark.parametrize("name", ["plain_video", "cage_2023-13-01_08-30-00"], ids=str)
def test_video_info_without_timestamp(name: str) -> None:
    """Without a valid timestamp the whole name is the prefix and the time is the epoch."""
    info = VideoInfo.from_video_name(name)

    assert info.exp_prefix == name
    assert info.start_time == datetime(1970, 1, 1)


def test_settings_from_stages() -> None:
    """Enabled stages fill their field, absent or disabled ones are 0, unknown is empty."""
    stages = [
        {"stage_name": "BoutStitchingStage", "parameters": {"max_stitch_gap": 300}},
        {
            "stage_name": "BoutDurationFilterStage",
            "enabled": False,
            "parameters": {"min_duration": 90},
        },
    ]

    settings = settings_from_stages("grooming", stages)

    assert (settings.interpolate_size, settings.stitch_gap, settings.min_bout_length) == (
        0,
        300,
        0,
    )
    unknown = settings_from_stages("grooming", None)
    assert (unknown.interpolate_size, unknown.stitch_gap, unknown.min_bout_length) == (
        None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# run_behavior_tables
# ---------------------------------------------------------------------------


def test_tables_from_postprocessed_predictions(video_dir: Path) -> None:
    """Bout and summary tables are written beside the predictions, header from the config."""
    written = run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", config=_CONFIG)

    bouts_path = video_dir / f"{_VIDEO}_grooming_bouts.csv"
    summaries_path = video_dir / f"{_VIDEO}_grooming_summaries.csv"
    assert written == [bouts_path, summaries_path]

    settings, bouts = read_table(bouts_path)
    assert (settings.behavior, settings.interpolate_size, settings.stitch_gap) == (
        "grooming",
        5,
        30,
    )
    assert settings.min_bout_length == 9
    # no --feature-dir, so no distances and no unit
    assert settings.distance_unit is None
    assert list(bouts.columns) == [
        "exp_prefix",
        "video_name",
        "time",
        "animal_idx",
        "longterm_idx",
        "start",
        "duration",
        "is_behavior",
    ]
    first = bouts[bouts["animal_idx"] == 0]
    assert first["start"].tolist() == [0, 10, 20, 50, 70, 100, 110]
    assert first["is_behavior"].tolist() == [0, 1, 0, 1, 0, -1, 0]
    assert (bouts["longterm_idx"] == bouts["animal_idx"] + 1).all()
    assert set(bouts["exp_prefix"]) == {"LL1_"}
    assert set(bouts["time"]) == {"2023-05-01 08:00:00"}

    _, summaries = read_table(summaries_path)
    # 120 frames at 30 fps in 1-minute bins: one bin per identity
    assert len(summaries) == _IDENTITIES
    assert summaries["time_behavior"].tolist() == [30] * _IDENTITIES
    assert summaries["time_no_pred"].tolist() == [10] * _IDENTITIES


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-12-11T19:51:59Z", datetime(2026, 12, 11, 19, 51, 59)),
        ("2026-12-11T19:51:59+00:00", datetime(2026, 12, 11, 19, 51, 59)),
        ("2026-12-11T14:51:59-05:00", datetime(2026, 12, 11, 19, 51, 59)),
        ("2026-12-12T01:21:59.5+05:30", datetime(2026, 12, 11, 19, 51, 59, 500000)),
    ],
    ids=["z", "utc-offset", "negative-offset", "fractional-and-half-hour"],
)
def test_parse_start_time(value: str, expected: datetime) -> None:
    """A start time with an offset is converted to UTC, without time zone."""
    assert parse_start_time(value) == expected


@pytest.mark.parametrize("value", ["2026-12-11T19:51:59", "not a time", ""], ids=str)
def test_parse_start_time_rejects(value: str) -> None:
    """A time without an offset, or not ISO 8601, is refused."""
    with pytest.raises(ValueError):
        parse_start_time(value)


def test_start_time_overrides_video_name(video_dir: Path) -> None:
    """--start-time replaces the name's start time in both tables; exp_prefix is unchanged."""
    run_behavior_tables(
        video_dir / f"{_VIDEO}_behavior.h5", start_time=datetime(2026, 12, 11, 19, 51, 59)
    )

    _, bouts = read_table(video_dir / f"{_VIDEO}_grooming_bouts.csv")
    _, summaries = read_table(video_dir / f"{_VIDEO}_grooming_summaries.csv")
    assert set(bouts["time"]) == {"2026-12-11 19:51:59"}
    assert set(summaries["time"]) == {"2026-12-11 19:51:59"}
    assert set(bouts["exp_prefix"]) == {"LL1_"}


def test_summary_table_bins_and_times() -> None:
    """Each bin's time is the recording start plus its offset; rows go identity by identity."""
    table = summary_table(_postprocessed(), VideoInfo.from_video_name(_VIDEO), 60, _FPS)

    assert len(table) == 2 * _IDENTITIES
    assert table["longterm_idx"].tolist()[:3] == [1, 1, 2]
    assert table["time"].tolist()[:2] == ["2023-05-01 08:00:00", "2023-05-01 08:00:02"]
    np.testing.assert_allclose(table["bout_behavior"].to_numpy()[:2], [1.5, 0.5])


def test_raw_predictions_header_is_zero(video_dir: Path) -> None:
    """Raw predictions were not postprocessed, so the header records zeros."""
    run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", raw=True)

    settings, _ = read_table(video_dir / f"{_VIDEO}_grooming_bouts.csv")
    assert (settings.interpolate_size, settings.stitch_gap, settings.min_bout_length) == (0, 0, 0)


def test_without_config_header_is_empty(video_dir: Path, tmp_path: Path) -> None:
    """Without the config the settings are unknown; out-dir and prefix are honored."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", out_dir=out_dir, out_prefix="run1")

    settings, _ = read_table(out_dir / "run1_grooming_bouts.csv")
    assert settings.stitch_gap is None


def test_failed_behavior_writes_no_tables(video_dir: Path) -> None:
    """Every behavior is checked before any table is written."""
    prediction = video_dir / f"{_VIDEO}_behavior.h5"
    _write_prediction(prediction, behavior="rearing", postprocessed=False)

    with pytest.raises(click.ClickException, match="no postprocessed predictions"):
        run_behavior_tables(prediction)

    assert not list(video_dir.glob("*.csv"))


def test_missing_postprocessed_predictions(
    tmp_path: Path, make_pose_file: PoseFileFactory
) -> None:
    """Predictions that were never postprocessed need --raw-predictions."""
    make_pose_file(tmp_path, _VIDEO, "unified")
    prediction = tmp_path / f"{_VIDEO}_behavior.h5"
    _write_prediction(prediction, postprocessed=False)

    with pytest.raises(click.ClickException, match="no postprocessed predictions"):
        run_behavior_tables(prediction)


def test_multiclass_predictions_rejected(tmp_path: Path, make_pose_file: PoseFileFactory) -> None:
    """Tables need binary predictions."""
    make_pose_file(tmp_path, _VIDEO, "unified")
    prediction = tmp_path / f"{_VIDEO}_behavior.h5"
    io.save(
        BehaviorPrediction(
            behavior="multi",
            predicted_class=np.zeros((_IDENTITIES, FRAMES), dtype=np.int8),
            probabilities=np.zeros((_IDENTITIES, FRAMES, 2), dtype=np.float32),
            classifier=_CLASSIFIER,
            pose_file="p",
            pose_hash="h",
            class_names=["None", "walk"],
        ),
        prediction,
    )

    with pytest.raises(click.ClickException, match="multi-class"):
        run_behavior_tables(prediction, raw=True)


def test_existing_tables_need_overwrite(video_dir: Path) -> None:
    """Existing tables are not replaced without overwrite."""
    prediction = video_dir / f"{_VIDEO}_behavior.h5"
    run_behavior_tables(prediction)

    with pytest.raises(click.ClickException, match="--overwrite"):
        run_behavior_tables(prediction)
    run_behavior_tables(prediction, overwrite=True)


def test_unknown_behavior(video_dir: Path) -> None:
    """A behavior missing from the prediction file is an error."""
    with pytest.raises(click.ClickException, match="not found in the prediction file"):
        run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", behavior="rearing")


def test_frame_count_mismatch(tmp_path: Path, make_pose_file: PoseFileFactory) -> None:
    """Predictions must match the pose file's identities and frames."""
    make_pose_file(tmp_path, _VIDEO, "unified")
    prediction = tmp_path / f"{_VIDEO}_behavior.h5"
    _write_prediction(prediction, postprocessed=False, n_frames=FRAMES - 1)

    with pytest.raises(click.ClickException, match="have shape"):
        run_behavior_tables(prediction, raw=True)


def test_no_pose_file(tmp_path: Path) -> None:
    """Without a pose file beside the predictions, --pose-file is needed."""
    prediction = tmp_path / f"{_VIDEO}_behavior.h5"
    _write_prediction(prediction)

    with pytest.raises(click.ClickException, match="No pose file"):
        run_behavior_tables(prediction)


def test_legacy_pose_file(tmp_path: Path, make_pose_file: PoseFileFactory) -> None:
    """A legacy pose file beside the predictions is found and opened."""
    make_pose_file(tmp_path, _VIDEO, "legacy")
    _write_prediction(tmp_path / f"{_VIDEO}_behavior.h5")

    run_behavior_tables(tmp_path / f"{_VIDEO}_behavior.h5")

    assert (tmp_path / f"{_VIDEO}_grooming_summaries.csv").exists()


# ---------------------------------------------------------------------------
# Distance columns
# ---------------------------------------------------------------------------


def test_distance_columns(video_dir: Path, tmp_path: Path) -> None:
    """With the feature cache, both tables carry the distance traveled."""
    feature_dir = tmp_path / "features"
    _compute_features(video_dir / f"{_VIDEO}_pose.h5", feature_dir)

    run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", feature_dir=feature_dir)

    settings, bouts = read_table(video_dir / f"{_VIDEO}_grooming_bouts.csv")
    summary_settings, summaries = read_table(video_dir / f"{_VIDEO}_grooming_summaries.csv")
    # the pose has a pixel-to-cm scale
    assert settings.distance_unit == summary_settings.distance_unit == "cm"
    assert {"distance", "distance_threshold", "distance_seg"} <= set(bouts.columns)
    assert (bouts["distance"] >= bouts["distance_threshold"]).all()
    # the pose has no segmentation
    assert bouts["distance_seg"].isna().all()
    behavior = bouts[bouts["is_behavior"] == 1].groupby("longterm_idx")["distance"].sum()
    np.testing.assert_allclose(
        summaries.set_index("longterm_idx")["behavior_dist"], behavior, rtol=1e-6
    )
    not_behavior = bouts[bouts["is_behavior"] == 0].groupby("longterm_idx")["distance"].sum()
    np.testing.assert_allclose(
        summaries.set_index("longterm_idx")["not_behavior_dist"], not_behavior, rtol=1e-6
    )


def test_pixel_feature_cache_rejected(video_dir: Path, tmp_path: Path) -> None:
    """A pose with a cm scale needs features in cm."""
    feature_dir = tmp_path / "features"
    _compute_features(video_dir / f"{_VIDEO}_pose.h5", feature_dir, "--use-pixel-distances")

    with pytest.raises(click.ClickException, match="not in cm"):
        run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", feature_dir=feature_dir)


def test_missing_feature_cache(video_dir: Path, tmp_path: Path) -> None:
    """A feature directory without the video's cache is an error."""
    with pytest.raises(click.ClickException, match="No feature cache"):
        run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", feature_dir=tmp_path)


def test_pose_hash_feature_cache(video_dir: Path, tmp_path: Path) -> None:
    """A cache written with compute-features --use-pose-hash is found."""
    feature_dir = tmp_path / "features"
    _compute_features(video_dir / f"{_VIDEO}_pose.h5", feature_dir, "--use-pose-hash")

    run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", feature_dir=feature_dir)

    _, bouts = read_table(video_dir / f"{_VIDEO}_grooming_bouts.csv")
    assert "distance" in bouts.columns


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_damaged_feature_cache(video_dir: Path, tmp_path: Path, damage: str) -> None:
    """A cache whose per_frame.parquet is missing or corrupt is a clear error."""
    feature_dir = tmp_path / "features"
    _compute_features(video_dir / f"{_VIDEO}_pose.h5", feature_dir)
    parquet = feature_dir / _VIDEO / "0" / "per_frame.parquet"
    if damage == "missing":
        parquet.unlink()
    else:
        parquet.write_bytes(b"not parquet")

    with pytest.raises(click.ClickException, match="Cannot read the feature cache"):
        run_behavior_tables(video_dir / f"{_VIDEO}_behavior.h5", feature_dir=feature_dir)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


def test_command(video_dir: Path, tmp_path: Path) -> None:
    """The command loads the config file and writes into a new out-dir."""
    config = tmp_path / "config.yaml"
    config.write_text("- stage_name: BoutStitchingStage\n  parameters:\n    max_stitch_gap: 300\n")
    out_dir = tmp_path / "tables"

    result = CliRunner().invoke(
        cli,
        [
            "behavior-tables",
            str(video_dir / f"{_VIDEO}_behavior.h5"),
            "--config",
            str(config),
            "--behavior",
            "grooming",
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    settings, data = read_table(out_dir / f"{_VIDEO}_grooming_summaries.csv")
    assert settings.stitch_gap == 300
    assert isinstance(data, pd.DataFrame)


def test_command_rejects_config_with_raw(video_dir: Path, tmp_path: Path) -> None:
    """--config describes postprocessing, so it cannot go with --raw-predictions."""
    config = tmp_path / "config.json"
    config.write_text("{}")

    result = CliRunner().invoke(
        cli,
        [
            "behavior-tables",
            str(video_dir / f"{_VIDEO}_behavior.h5"),
            "--config",
            str(config),
            "--raw-predictions",
        ],
    )

    assert result.exit_code != 0
    assert "cannot be used together" in result.output


def test_command_start_time(video_dir: Path) -> None:
    """--start-time on the command line reaches the tables in UTC."""
    result = CliRunner().invoke(
        cli,
        [
            "behavior-tables",
            str(video_dir / f"{_VIDEO}_behavior.h5"),
            "--start-time",
            "2026-12-11T14:51:59-05:00",
        ],
    )

    assert result.exit_code == 0, result.output
    _, bouts = read_table(video_dir / f"{_VIDEO}_grooming_bouts.csv")
    assert set(bouts["time"]) == {"2026-12-11 19:51:59"}


def test_command_rejects_start_time_without_offset(video_dir: Path) -> None:
    """A start time without an offset is a usage error, and no tables are written."""
    result = CliRunner().invoke(
        cli,
        [
            "behavior-tables",
            str(video_dir / f"{_VIDEO}_behavior.h5"),
            "--start-time",
            "2026-12-11T19:51:59",
        ],
    )

    assert result.exit_code == 2
    assert "--start-time" in result.output
    assert not list(video_dir.glob("*.csv"))
