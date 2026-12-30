"""Write bout and binned summary tables of one video's behavior predictions.

For each behavior in a JABS prediction file (<video>_behavior.h5) this
writes two CSV tables, in the layout JABS-postprocess's generate-tables
wrote:

\b
  <prefix>_<behavior>_bouts.csv      one row per bout per animal
  <prefix>_<behavior>_summaries.csv  statistics per animal in time bins

The tables are made from the postprocessed predictions that
jabs-cli postprocess writes, so run it first, or pass --raw-predictions to
use the classifier's predictions as they are. Pass the --config given to
jabs-cli postprocess to record its settings in each table's header.

With --feature-dir, both tables gain the distance each animal traveled, from
the Parquet feature cache jabs-cli compute-features writes there
(<feature-dir>/<video>/<identity>/). Distances are in cm when the pose file
has a pixel-to-cm scale, otherwise in pixels.

The tables' time column counts from the recording start: --start-time when
given (converted to UTC), else a YYYY-MM-DD_HH-MM-SS timestamp in the video
name (in the recorder's clock), else 1970-01-01 00:00:00.

Merge the tables of many videos with jabs-cli merge-behavior-tables.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from jabs import io
from jabs.behavior.tables import (
    BOUT_DISTANCE_COLUMNS,
    FrameDistances,
    bin_starts,
    identity_bouts,
    summarize_bins,
)
from jabs.core.enums import CacheFormat
from jabs.core.exceptions import (
    DistanceScaleException,
    FeatureVersionException,
    PoseHashException,
)
from jabs.core.types.prediction import BehaviorPrediction
from jabs.core.utils import pose_file_stem
from jabs.feature_extraction import FEATURE_VERSION
from jabs.io.feature_cache import detect_cache_format
from jabs.io.feature_cache.parquet import ParquetFeatureCacheReader
from jabs.io.pose_estimation import Pose, PoseOpenError, find_pose_file, open_pose_file

from .behavior_table_file import TableKind, TableSettings, table_path, write_table
from .postprocessing import _list_behaviors, load_config_file, resolve_behavior_configs

logger = logging.getLogger(__name__)

_PREDICTION_SUFFIX = "_behavior.h5"

# a recording start time in a video name, as JABS-postprocess parsed it
_TIMESTAMP_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}")
_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
_NO_TIMESTAMP = datetime(1970, 1, 1)
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

_CENTROID_SPEED_COLUMN = "centroid_velocity_mag centroid_velocity_mag"
_SEGMENTATION_SPEED_COLUMN = "shape_descriptor centroid_speed"

# the postprocessing stage parameter recorded in each table header field
_INTERPOLATE_PARAMETER = ("GapInterpolationStage", "max_interpolation_gap")
_STITCH_PARAMETER = ("BoutStitchingStage", "max_stitch_gap")
_MIN_BOUT_PARAMETER = ("BoutDurationFilterStage", "min_duration")


@dataclass(frozen=True)
class VideoInfo:
    """What the tables record about the video their rows come from.

    Attributes:
        video_name: Name of the video, without extension.
        exp_prefix: The video name up to its recording start time, or the whole
            name when it has none.
        start_time: Recording start time from the video name, or 1970-01-01
            00:00:00 when it has none.
    """

    video_name: str
    exp_prefix: str
    start_time: datetime

    @classmethod
    def from_video_name(cls, video_name: str) -> VideoInfo:
        """Parse a video name the way JABS-postprocess did.

        A name holding ``YYYY-MM-DD_HH-MM-SS`` is split there: what comes
        before it is the experiment prefix, and it is the recording start time.

        Args:
            video_name: Name of the video, without extension.

        Returns:
            The video's info.
        """
        match = _TIMESTAMP_RE.search(video_name)
        if match is not None:
            try:
                start_time = datetime.strptime(match.group(), _TIMESTAMP_FORMAT)
            except ValueError:
                match = None
        if match is None:
            return cls(video_name, video_name, _NO_TIMESTAMP)
        return cls(video_name, video_name[: match.start()], start_time)


def parse_start_time(value: str) -> datetime:
    """Parse an ISO 8601 recording start time with a UTC offset, as UTC.

    Args:
        value: Time such as ``2026-12-11T19:51:59Z`` or
            ``2026-12-11T14:51:59-05:00``.

    Returns:
        The time in UTC, without time zone.

    Raises:
        ValueError: If ``value`` is not ISO 8601 or has no offset.
    """
    parsed = datetime.fromisoformat(value.strip())
    if parsed.tzinfo is None:
        raise ValueError(f"start time {value!r} has no UTC offset or 'Z'")
    return parsed.astimezone(UTC).replace(tzinfo=None)


def settings_from_stages(behavior: str, stages: Sequence[dict[str, Any]] | None) -> TableSettings:
    """Return a table header recording a behavior's postprocessing stages.

    Args:
        behavior: The behavior.
        stages: The behavior's stage configs from a ``jabs-cli postprocess``
            config; an empty list for predictions that were not postprocessed;
            None when the stages are unknown.

    Returns:
        The header: each field is the parameter of its enabled stage, 0 when
        that stage is absent or disabled, and empty when ``stages`` is None.
    """
    if stages is None:
        return TableSettings(behavior, None, None, None)

    def parameter(stage_name: str, name: str) -> int:
        for stage in stages:
            if stage.get("stage_name") == stage_name and stage.get("enabled", True):
                return int(stage.get("parameters", {}).get(name, 0))
        return 0

    return TableSettings(
        behavior,
        interpolate_size=parameter(*_INTERPOLATE_PARAMETER),
        stitch_gap=parameter(*_STITCH_PARAMETER),
        min_bout_length=parameter(*_MIN_BOUT_PARAMETER),
    )


def read_frame_distances(
    feature_dir: Path, video_name: str, identity: int, pose: Pose
) -> FrameDistances:
    """Read one identity's per-frame distances from its Parquet feature cache.

    Args:
        feature_dir: Directory ``jabs-cli compute-features`` wrote features to.
        video_name: Name of the video, the cache's subdirectory.
        identity: Identity index.
        pose: The pose the features were computed from.

    Returns:
        The identity's per-frame distances.

    Raises:
        click.ClickException: If the cache is missing, is not Parquet, was not
            computed from this pose file with this version of JABS, is not in
            cm although the pose has a scale, or covers another number of frames.
    """
    identity_dir = feature_dir / video_name / str(identity)
    # compute-features --use-pose-hash adds the pose hash as a directory level
    hashed_dir = feature_dir / video_name / pose.hash / str(identity)
    if detect_cache_format(identity_dir) is None and hashed_dir.is_dir():
        identity_dir = hashed_dir
    cache_format = detect_cache_format(identity_dir)
    if cache_format is None:
        raise click.ClickException(f"No feature cache for identity {identity} in {identity_dir}")
    if cache_format is not CacheFormat.PARQUET:
        raise click.ClickException(
            f"The feature cache in {identity_dir} is {cache_format.value}; only Parquet "
            "feature caches are supported. Recompute it with jabs-cli compute-features."
        )

    reader = ParquetFeatureCacheReader(
        FEATURE_VERSION, pose.hash, pose.cm_per_pixel, pose.converter_revision
    )
    try:
        metadata = reader.read_metadata(identity_dir)
    except (FeatureVersionException, PoseHashException) as exc:
        raise click.ClickException(
            f"The feature cache in {identity_dir} was not computed from "
            f"{pose.pose_file.name} with this version of JABS. Recompute it with "
            "jabs-cli compute-features."
        ) from exc
    except DistanceScaleException as exc:
        raise click.ClickException(
            f"The feature cache in {identity_dir} is not in cm, but the pose file has a "
            "pixel-to-cm scale. Recompute it with jabs-cli compute-features."
        ) from exc
    except OSError as exc:
        raise click.ClickException(f"Cannot read feature cache {identity_dir}: {exc}") from exc
    if metadata.num_frames != pose.num_frames:
        raise click.ClickException(
            f"The feature cache in {identity_dir} covers {metadata.num_frames} frames, "
            f"the pose file {pose.num_frames}"
        )

    def select(columns: list[str]) -> list[str]:
        return [c for c in (_CENTROID_SPEED_COLUMN, _SEGMENTATION_SPEED_COLUMN) if c in columns]

    try:
        features, _frame_valid, columns = reader.read_per_frame_columns(identity_dir, select)
    except (OSError, pa.ArrowException) as exc:
        raise click.ClickException(
            f"Cannot read the feature cache in {identity_dir}: {exc}. Recompute it with "
            "jabs-cli compute-features."
        ) from exc
    if _CENTROID_SPEED_COLUMN not in columns:
        raise click.ClickException(
            f"The feature cache in {identity_dir} has no '{_CENTROID_SPEED_COLUMN}' column"
        )
    segmentation_speed = (
        features[:, columns.index(_SEGMENTATION_SPEED_COLUMN)]
        if _SEGMENTATION_SPEED_COLUMN in columns
        else None
    )
    return FrameDistances.from_speeds(
        features[:, columns.index(_CENTROID_SPEED_COLUMN)], pose.fps, segmentation_speed
    )


def bout_table(
    classes: npt.NDArray[np.integer],
    video: VideoInfo,
    distances: Sequence[FrameDistances] | None = None,
) -> pd.DataFrame:
    """Build the bout table of one behavior in one video.

    Args:
        classes: Predicted classes, shape (n_identities, n_frames).
        video: The video the predictions are for.
        distances: Each identity's per-frame distances, to add the distance
            columns; None to leave them out.

    Returns:
        One row per bout per identity, identities in order.
    """
    names = ["start", "duration", "is_behavior"]
    if distances is not None:
        names.extend(BOUT_DISTANCE_COLUMNS)
    parts: dict[str, list[npt.NDArray[np.generic]]] = {
        name: [] for name in ("animal_idx", "longterm_idx", *names)
    }
    for identity, identity_classes in enumerate(classes):
        columns = identity_bouts(
            identity_classes, distances[identity] if distances is not None else None
        )
        rows = len(columns["start"])
        parts["animal_idx"].append(np.full(rows, identity, dtype=np.int64))
        parts["longterm_idx"].append(np.full(rows, identity + 1, dtype=np.int64))
        for name in names:
            parts[name].append(columns[name])
    return _frame(video, parts, include_video_name=True)


def summary_table(
    classes: npt.NDArray[np.integer],
    video: VideoInfo,
    bin_size: int,
    fps: float,
    distances: Sequence[FrameDistances] | None = None,
) -> pd.DataFrame:
    """Build the binned summary table of one behavior in one video.

    Args:
        classes: Predicted classes, shape (n_identities, n_frames).
        video: The video the predictions are for.
        bin_size: Frames per bin; bins start at the first frame of the video.
        fps: Frame rate of the video, to time each bin.
        distances: Each identity's per-frame distances, to add the distance
            columns; None to leave them out.

    Returns:
        One row per bin per identity, identities in order. ``time`` is the
        bin's start: the recording start time plus the bin's offset.
    """
    first_frames = bin_starts(classes.shape[1], bin_size)
    times = np.array(
        [
            (video.start_time + timedelta(seconds=float(frame) / fps)).strftime(_TIME_FORMAT)
            for frame in first_frames
        ],
        dtype=object,
    )
    parts: dict[str, list[npt.NDArray[np.generic]]] = {"longterm_idx": [], "time": []}
    for identity, identity_classes in enumerate(classes):
        columns = summarize_bins(
            identity_classes, bin_size, distances[identity] if distances is not None else None
        )
        parts["longterm_idx"].append(np.full(len(times), identity + 1, dtype=np.int64))
        parts["time"].append(times)
        for name, values in columns.items():
            parts.setdefault(name, []).append(values)
    return _frame(video, parts, include_video_name=False)


def _frame(
    video: VideoInfo,
    parts: dict[str, list[npt.NDArray[np.generic]]],
    include_video_name: bool,
) -> pd.DataFrame:
    """Join per-identity column parts into a table led by the video's columns."""
    columns: dict[str, Any] = {
        name: np.concatenate(values) if values else np.array([], dtype=np.int64)
        for name, values in parts.items()
    }
    rows = len(next(iter(columns.values())))
    leading: dict[str, Any] = {"exp_prefix": [video.exp_prefix] * rows}
    if include_video_name:
        leading["video_name"] = [video.video_name] * rows
        leading["time"] = [video.start_time.strftime(_TIME_FORMAT)] * rows
    return pd.DataFrame({**leading, **columns})


def _resolve_pose_file(prediction_file: Path, pose_file: Path | None) -> Path:
    """Return the pose file given, or the one beside the prediction file."""
    if pose_file is not None:
        return pose_file
    if not prediction_file.name.endswith(_PREDICTION_SUFFIX):
        raise click.ClickException(
            f"Cannot tell the video of '{prediction_file.name}' (not named "
            f"'<video>{_PREDICTION_SUFFIX}'); use --pose-file."
        )
    video_name = prediction_file.name.removesuffix(_PREDICTION_SUFFIX)
    found = find_pose_file(prediction_file.parent / f"{video_name}.mp4")
    if found is None:
        raise click.ClickException(
            f"No pose file for '{video_name}' in {prediction_file.parent}; use --pose-file."
        )
    return found


def _load_prediction(prediction_file: Path, behavior: str, raw: bool) -> npt.NDArray[np.integer]:
    """Load one behavior's predicted classes, postprocessed unless ``raw``."""
    try:
        prediction: BehaviorPrediction = io.load(
            prediction_file, BehaviorPrediction, behavior=behavior
        )
    except Exception as exc:
        raise click.ClickException(
            f"Failed to read predictions for behavior '{behavior}' from '{prediction_file}': {exc}"
        ) from exc
    if prediction.class_names is not None:
        raise click.ClickException(
            f"Behavior '{behavior}' holds multi-class predictions; tables support binary "
            "predictions only."
        )
    if raw:
        return prediction.predicted_class
    if prediction.predicted_class_postprocessed is None:
        raise click.ClickException(
            f"Behavior '{behavior}' has no postprocessed predictions. Run jabs-cli "
            "postprocess first, or pass --raw-predictions."
        )
    return prediction.predicted_class_postprocessed


def run_behavior_tables(
    prediction_file: Path,
    *,
    pose_file: Path | None = None,
    feature_dir: Path | None = None,
    config: list[dict[str, Any]] | dict[str, list[dict[str, Any]]] | None = None,
    behavior: str | None = None,
    raw: bool = False,
    bin_minutes: int = 5,
    start_time: datetime | None = None,
    out_dir: Path | None = None,
    out_prefix: str | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """Write the bout and summary tables of a prediction file's behaviors.

    Args:
        prediction_file: The JABS prediction file.
        pose_file: The pose file the predictions came from; by default the one
            beside ``prediction_file`` for the same video.
        feature_dir: Directory holding the video's Parquet feature cache, to
            add the distance columns; None to leave them out.
        config: The ``jabs-cli postprocess`` config the predictions were
            postprocessed with, recorded in the table headers. Its behaviors
            are the ones tabled when ``behavior`` is None.
        behavior: Table only this behavior; by default every behavior in
            ``config``, or else in ``prediction_file``.
        raw: Table the classifier's predictions, not the postprocessed ones.
        bin_minutes: Length of the summary table's bins, in minutes.
        start_time: Recording start time, overriding the one in the video
            name; None to use the video name's.
        out_dir: Directory to write to; by default ``prediction_file``'s.
        out_prefix: Table file name prefix; by default the video name.
        overwrite: Replace existing tables.

    Returns:
        The tables written, bout then summary table of each behavior.

    Raises:
        click.ClickException: If an input is missing or does not match the
            others, a behavior is not binary or not postprocessed, or a table
            exists and ``overwrite`` is False.
    """
    if config is not None and raw:
        raise click.UsageError("--config and --raw-predictions cannot be used together.")
    available = _list_behaviors(prediction_file)
    if config is not None:
        stage_configs: dict[str, list[dict[str, Any]]] | None = resolve_behavior_configs(
            config, behavior
        )
        behaviors = list(stage_configs)
    else:
        stage_configs = None
        behaviors = [behavior] if behavior is not None else available
    missing = [b for b in behaviors if b not in available]
    if missing:
        raise click.ClickException(
            f"Behavior(s) not found in the prediction file: {', '.join(map(repr, missing))}. "
            f"Available behaviors: {', '.join(map(repr, available))}"
        )
    if not behaviors:
        raise click.ClickException(f"No behaviors in {prediction_file}")

    pose_path = _resolve_pose_file(prediction_file, pose_file)
    video = VideoInfo.from_video_name(pose_file_stem(pose_path))
    if start_time is not None:
        video = replace(video, start_time=start_time)
    out_dir = out_dir if out_dir is not None else prediction_file.parent
    prefix = out_prefix if out_prefix is not None else video.video_name
    paths = {
        b: (
            table_path(out_dir, prefix, b, TableKind.BOUTS),
            table_path(out_dir, prefix, b, TableKind.SUMMARIES),
        )
        for b in behaviors
    }
    existing = [p for pair in paths.values() for p in pair if p.exists()]
    if existing and not overwrite:
        raise click.ClickException(
            f"Table(s) exist: {', '.join(map(str, existing))}. Use --overwrite to replace them."
        )

    try:
        pose = open_pose_file(pose_path, temporary_conversion=True)
    except PoseOpenError as exc:
        raise click.ClickException(str(exc)) from exc
    with pose:
        # load and check every behavior before writing any table, so a failure
        # leaves no tables behind
        classes_by_behavior = {b: _load_prediction(prediction_file, b, raw) for b in behaviors}
        for b, classes in classes_by_behavior.items():
            if classes.shape != (pose.num_identities, pose.num_frames):
                raise click.ClickException(
                    f"Predictions for '{b}' have shape {classes.shape} (identities, frames), "
                    f"but {pose_path.name} has {pose.num_identities} identities and "
                    f"{pose.num_frames} frames"
                )
        distances = (
            [
                read_frame_distances(feature_dir, video.video_name, identity, pose)
                for identity in pose.identities
            ]
            if feature_dir is not None
            else None
        )
        # read_frame_distances refuses a cache not in cm when the pose has a scale
        distance_unit = (
            None if distances is None else "cm" if pose.cm_per_pixel is not None else "pixel"
        )
        bin_size = max(1, round(bin_minutes * 60 * pose.fps))
        written: list[Path] = []
        for b, classes in classes_by_behavior.items():
            if raw:
                settings = settings_from_stages(b, [])
            else:
                settings = settings_from_stages(
                    b, stage_configs[b] if stage_configs is not None else None
                )
            settings = replace(settings, distance_unit=distance_unit)
            bouts_path, summaries_path = paths[b]
            write_table(bouts_path, settings, bout_table(classes, video, distances), overwrite)
            write_table(
                summaries_path,
                settings,
                summary_table(classes, video, bin_size, pose.fps, distances),
                overwrite,
            )
            written.extend([bouts_path, summaries_path])
    return written


@click.command(
    name="behavior-tables",
    context_settings={"max_content_width": 120},
    help=__doc__,
)
@click.argument(
    "prediction_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--pose-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Pose file the predictions came from (unified *_pose.h5 or legacy "
        "*_pose_est_v<N>.h5). Default: the one beside the prediction file for the same video."
    ),
)
@click.option(
    "--feature-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Feature directory of jabs-cli compute-features, to add distance columns.",
)
@click.option(
    "--config",
    "config_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "The jabs-cli postprocess config the predictions were postprocessed with; its "
        "settings go in each table's header, which is otherwise left empty."
    ),
)
@click.option(
    "--behavior",
    default=None,
    help=(
        "Write tables for this behavior only. Default: every behavior in --config, "
        "or else in the prediction file."
    ),
)
@click.option(
    "--raw-predictions",
    is_flag=True,
    default=False,
    help="Use the classifier's predictions, not the postprocessed ones.",
)
@click.option(
    "--bin-size",
    "bin_minutes",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help="Length of the summary table's time bins, in minutes.",
)
@click.option(
    "--start-time",
    default=None,
    help=(
        "Recording start time, ISO 8601 with a UTC offset or Z (e.g. 2026-12-11T19:51:59Z). "
        "Written in UTC; overrides the timestamp in the video name."
    ),
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to write the tables to. Default: the prediction file's directory.",
)
@click.option(
    "--out-prefix",
    default=None,
    help="Table file name prefix. Default: the video name.",
)
@click.option("--overwrite", is_flag=True, default=False, help="Replace existing tables.")
def behavior_tables_command(
    prediction_file: Path,
    pose_file: Path | None,
    feature_dir: Path | None,
    config_file: Path | None,
    behavior: str | None,
    raw_predictions: bool,
    bin_minutes: int,
    start_time: str | None,
    out_dir: Path | None,
    out_prefix: str | None,
    overwrite: bool,
) -> None:
    """Write bout and binned summary tables of one video's behavior predictions."""
    try:
        start = parse_start_time(start_time) if start_time is not None else None
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--start-time") from exc
    config = load_config_file(config_file) if config_file is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    written = run_behavior_tables(
        prediction_file,
        pose_file=pose_file,
        feature_dir=feature_dir,
        config=config,
        behavior=behavior,
        raw=raw_predictions,
        bin_minutes=bin_minutes,
        start_time=start,
        out_dir=out_dir,
        out_prefix=out_prefix,
        overwrite=overwrite,
    )
    for path in written:
        click.echo(f"Wrote {path}")
