"""Plain-text labels BALE shows for videos, bouts, features and durations."""

import pytest

from jabs.ui.bale.display_labels import (
    CLUSTER_PALETTE,
    VIDEO_BUCKET_DISPLAY,
    VIDEO_BUCKET_SEVERITY,
    display_video_bucket,
    format_elapsed_duration,
    plain_feature_label,
    plural,
    short_feature_label,
    short_video_name,
)


def test_every_video_bucket_has_a_label_and_a_severity() -> None:
    """Each screening bucket is both labeled and colored."""
    assert set(VIDEO_BUCKET_DISPLAY) == set(VIDEO_BUCKET_SEVERITY)
    assert set(VIDEO_BUCKET_SEVERITY.values()) <= {"error", "warn", "info", "ok", "tag", "neutral"}


@pytest.mark.parametrize(
    ("bucket", "expected"),
    [
        ("E1 High Frames", "High Behavior Time"),
        ("E3b Near-Miss None", "Possible Missed Bouts"),
        ("Normal", "Normal"),
        ("Some New Bucket", "Some New Bucket"),
    ],
    ids=["high-frames", "near-miss", "normal", "unknown-passes-through"],
)
def test_display_video_bucket(bucket: str, expected: str) -> None:
    """Known buckets get their plain label; unknown ones are returned as given."""
    assert display_video_bucket(bucket) == expected


@pytest.mark.parametrize(
    ("ms", "expected"),
    [(840.0, "840 ms"), (999.4, "999 ms"), (1000.0, "1.0 s"), (12345.0, "12.3 s"), (-5.0, "0 ms")],
    ids=["ms", "just-under-a-second", "one-second", "seconds", "negative-is-zero"],
)
def test_format_elapsed_duration(ms: float, expected: str) -> None:
    """Durations under a second are in ms, from one second up in seconds."""
    assert format_elapsed_duration(ms) == expected


@pytest.mark.parametrize(
    ("name", "max_len", "expected"),
    [
        ("point_speeds NOSE_mean", 20, "speed NOSE mean"),
        ("angular_velocity_q90", 20, "ang vel p90"),
        ("centroid_velocity_mag", 20, "centroid speed"),
        ("pairwise_distances NOSE-BASE_TAIL_iqr", 20, "dist NOSE-BASE_TAIL…"),
        ("point_speeds NOSE_mean", 8, "speed N…"),
    ],
    ids=["mean", "q90", "no-suffix", "cut", "short-limit"],
)
def test_short_feature_label(name: str, max_len: int, expected: str) -> None:
    """Statistic suffixes and feature names are shortened, and long labels cut."""
    assert short_feature_label(name, max_len=max_len) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ellipse_major_length_median", "Body Length"),
        ("point_speeds NOSE_mean", "Speed Nose"),
        ("angular_velocity_q90", "Turn Rate"),
        ("hu_moments 3_mean", "Shape Hu 3"),
        ("huddle_features_x_std", "Huddle x"),
        ("pairwise_distances NOSE-BASE_TAIL_iqr", "Nose-Tail Base…"),
        ("dist NOSE-TIP_TAIL", "Nose-Tail Tip D…"),
    ],
    ids=["body-length", "speed", "turn-rate", "hu", "huddle", "distance-cut", "dist-prefix"],
)
def test_plain_feature_label(name: str, expected: str) -> None:
    """Feature names become short plain-English labels."""
    assert plain_feature_label(name) == expected


@pytest.mark.parametrize(
    ("video", "expected"),
    [
        ("study_275.cage_2155.2024-11-12.22.11.top.mp4", "cage_2155 • 11-12 22:11"),
        ("/x/y/cage_7_2025-01-02_03_04.avi", "cage_7 • 01-02 03:04"),
        ("cage_00.mp4", "cage_00"),
        ("video.top.mp4", "video"),
        (
            "a_really_long_video_name_without_a_cage_marker_here.mp4",
            "a_really_long_…marker_here",
        ),
    ],
    ids=["cage-and-date", "path", "cage-only", "top-suffix", "long-stem"],
)
def test_short_video_name(video: str, expected: str) -> None:
    """A cage and date/time give ``cage • MM-DD HH:MM``; otherwise the stem, shortened."""
    assert short_video_name(video) == expected


@pytest.mark.parametrize(
    ("count", "singular", "plural_form", "expected"),
    [
        (1, "bout", None, "1 bout"),
        (4, "bout", None, "4 bouts"),
        (0, "bout", None, "0 bouts"),
        (2, "mouse", "mice", "2 mice"),
        (1, "mouse", "mice", "1 mouse"),
    ],
    ids=["one", "many", "zero", "irregular", "irregular-one"],
)
def test_plural(count: int, singular: str, plural_form: str | None, expected: str) -> None:
    """The noun is singular only for exactly 1."""
    assert plural(count, singular, plural_form) == expected


def test_cluster_palette_is_hex_colors() -> None:
    """The cluster palette holds distinct ``#RRGGBB`` colors."""
    assert len(set(CLUSTER_PALETTE)) == len(CLUSTER_PALETTE)
    assert all(len(color) == 7 and color.startswith("#") for color in CLUSTER_PALETTE)
