"""Plain-text labels BALE shows for videos, bouts, features and durations."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .theme import IssueSeverity

logger = logging.getLogger(__name__)

# Severity of each internal video screening bucket, for coloring it.
VIDEO_BUCKET_SEVERITY: dict[str, IssueSeverity] = {
    "E1 High Frames & Bouts": "info",
    "E1 High Frames": "info",
    "E1 High Bouts": "info",
    "E1 Chiral Asymmetry": "tag",
    "E2 Long Bout": "info",
    "E3a+E3b Uncertain": "error",
    "E3a Low-Conf Beh": "error",
    "E3b Near-Miss None": "warn",
    "E4 Fragile / Disagree": "error",
    "E5 Zero (+ Near-Miss)": "warn",
    "E5 Zero (High-Conf)": "ok",
    "E5 Zero Behavior": "neutral",
    "Normal": "neutral",
}

# Plain label for each internal video screening bucket.
VIDEO_BUCKET_DISPLAY: dict[str, str] = {
    "E1 High Frames & Bouts": "High Time & Bouts",
    "E1 High Frames": "High Behavior Time",
    "E1 High Bouts": "High Bout Count",
    "E1 Chiral Asymmetry": "Left/Right Imbalance",
    "E2 Long Bout": "Long Bout",
    "E3a+E3b Uncertain": "Uncertain & Near-Miss",
    "E3a Low-Conf Beh": "Uncertain Bouts",
    "E3b Near-Miss None": "Possible Missed Bouts",
    "E4 Fragile / Disagree": "Borderline Filter Shift",
    "E5 Zero (+ Near-Miss)": "Zero (Possible Miss)",
    "E5 Zero (High-Conf)": "Zero (High Conf)",
    "E5 Zero Behavior": "Zero Behavior",
    "Normal": "Normal",
}


def display_video_bucket(bucket: str) -> str:
    """Return a plain behavioral label for an internal video screening bucket.

    Args:
        bucket: The internal bucket name, e.g. ``"E1 High Frames"``.

    Returns:
        The plain label, or ``bucket`` itself when it has none.
    """
    return VIDEO_BUCKET_DISPLAY.get(str(bucket), str(bucket))


def format_elapsed_duration(ms: float) -> str:
    """Format elapsed milliseconds as ``12.3 s`` from one second up, else ``840 ms``.

    Args:
        ms: Elapsed time in milliseconds; negative values count as 0.

    Returns:
        The formatted duration.
    """
    val = max(0.0, float(ms))
    if val >= 1000.0:
        return f"{val / 1000.0:.1f} s"
    return f"{val:.0f} ms"


_FEATURE_LABEL_REPLACEMENTS = (
    ("centroid_velocity_mag", "centroid speed"),
    ("angular_velocity", "ang vel"),
    ("huddle_features", "huddle"),
    ("pairwise_distances", "dist"),
    ("shape_descriptor", "shape"),
    ("point_speeds", "speed"),
    ("hu_moments", "hu"),
    ("connected group size", "grp sz"),
    ("angles", "angle"),
)


def short_feature_label(name: str, max_len: int = 20) -> str:
    """Shorten a verbose JABS per-frame feature statistic name for compact plots.

    Args:
        name: The feature statistic name, e.g. ``"point_speeds NOSE_mean"``.
        max_len: The longest label to return; longer ones are cut with ``…``.

    Returns:
        The short label.
    """
    txt = str(name)
    for stat_suf, short_suf in (
        ("_mean", " mean"),
        ("_q10", " p10"),
        ("_q25", " p25"),
        ("_q50", " p50"),
        ("_q75", " p75"),
        ("_q90", " p90"),
        ("_mad", " mad"),
        ("_iqr", " iqr"),
    ):
        if txt.endswith(stat_suf):
            txt = txt[: -len(stat_suf)] + short_suf
            break
    for src, dst in _FEATURE_LABEL_REPLACEMENTS:
        txt = txt.replace(src, dst)
    txt = " ".join(txt.split())
    if len(txt) <= max_len:
        return txt
    return f"{txt[: max(4, max_len - 1)].rstrip()}…"


_PLAIN_BODY_PARTS: tuple[tuple[str, str], ...] = (
    ("RIGHT_REAR_PAW", "R Rear"),
    ("LEFT_REAR_PAW", "L Rear"),
    ("RIGHT_FRONT_PAW", "R Front"),
    ("LEFT_FRONT_PAW", "L Front"),
    ("CENTER_SPINE", "Spine"),
    ("BASE_NECK", "Neck"),
    ("BASE_TAIL", "Tail Base"),
    ("MID_TAIL", "Mid Tail"),
    ("TIP_TAIL", "Tail Tip"),
    ("LEFT_EAR", "L Ear"),
    ("RIGHT_EAR", "R Ear"),
    ("NOSE", "Nose"),
)


def plain_feature_label(name: str, max_len: int = 16) -> str:
    """Convert a raw pose or kinematic feature name into a short plain-English label.

    Args:
        name: The feature statistic name.
        max_len: The longest label to return; longer ones are cut with ``…``.

    Returns:
        The plain label, e.g. ``"Body Length"`` or ``"Nose Speed"``.
    """
    txt = str(name)
    for stat_suf in (
        "_median",
        "_mean",
        "_mad",
        "_iqr",
        "_std",
        "_q10",
        "_q25",
        "_q50",
        "_q75",
        "_q90",
    ):
        if txt.endswith(stat_suf):
            txt = txt[: -len(stat_suf)]
            break
    for stat_word in (" median", " mean", " mad", " iqr"):
        if txt.endswith(stat_word):
            txt = txt[: -len(stat_word)]
            break
    if "ellipse_major_length" in txt:
        return "Body Length"
    if "ellipse_minor_length" in txt:
        return "Body Width"
    if "ellipse_ratio" in txt:
        return "Body Aspect"
    if "hole_area_ratio" in txt:
        return "Contour Gaps"
    for raw_part, plain_part in _PLAIN_BODY_PARTS:
        txt = txt.replace(raw_part, plain_part)
    txt = txt.replace("pairwise_distances", "Dist").replace("shape_descriptor", "Shape")
    txt = txt.replace("centroid_velocity_mag", "Speed").replace("angular_velocity", "Turn Rate")
    txt = txt.replace("point_speeds", "Speed").replace("huddle_features", "Huddle")
    txt = txt.replace("hu_moments", "Shape Hu").replace("moments hu", "Shape Hu")
    if txt.startswith("Dist ") and "-" in txt:
        txt = f"{txt.removeprefix('Dist ').strip()} Dist"
    elif txt.startswith("dist ") and "-" in txt:
        txt = f"{txt.removeprefix('dist ').strip()} Dist"
    txt = " ".join(txt.replace("_", " ").split())
    if len(txt) <= max_len:
        return txt
    return f"{txt[: max(4, max_len - 1)].rstrip()}…"


# High-contrast, colorblind-aware cluster palette (restrained journal tones)
CLUSTER_PALETTE: tuple[str, ...] = (
    "#1E40AF",
    "#0F766E",
    "#B91C1C",
    "#7C3AED",
    "#C2410C",
    "#0369A1",
    "#4D7C0F",
    "#BE185D",
)

# A cage id and recording date/time in a JABS video filename.
CAGE_DATE_RE = re.compile(r"(cage_\d+).*?(\d{4}-(\d{2}-\d{2}))[._](\d{2})[._](\d{2})")


def short_video_name(video: str) -> str:
    """Format a long JABS video filename as a scannable ``cage • MM-DD HH:MM`` label.

    Args:
        video: The video filename or path.

    Returns:
        ``cage • MM-DD HH:MM`` when the name holds a cage id and date/time;
        otherwise the stem (without a trailing ``.top``), shortened with ``…``
        when longer than 28 characters.
    """
    m = CAGE_DATE_RE.search(video)
    if m:
        return f"{m.group(1)} • {m.group(3)} {m.group(4)}:{m.group(5)}"
    stem = Path(video).stem
    if stem.endswith(".top"):
        stem = stem[:-4]
    return stem if len(stem) <= 28 else f"{stem[:14]}…{stem[-11:]}"


def plural(count: int, singular: str, plural: str | None = None) -> str:
    """Return a count with the right noun form, e.g. ``1 bout`` or ``4 bouts``.

    Args:
        count: The count.
        singular: The singular noun.
        plural: The plural noun; ``singular + "s"`` when omitted.

    Returns:
        The count followed by the noun.
    """
    form = singular if int(count) == 1 else (plural or f"{singular}s")
    return f"{int(count)} {form}"
