"""Tests for the shared dynamic object drawing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from jabs.core.types import DynamicObjectData
from jabs.io.pose_estimation import open_pose_file

from .conftest import LEGACY_CORPUS, POSE_KINDS, copy_pose

try:
    from PySide6 import QtGui

    from jabs.overlay_drawing import DYNAMIC_OBJECT_COLOR, draw_dynamic_object, sample_at_frame

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)

# A v7 file whose fecal boli are stored (y, x), sampled at frames 0, 30, 60 and 90
DYNAMIC_SOURCE = LEGACY_CORPUS / "v7-dynamic-objects.h5"

Mapping = Callable[[float, float], tuple[int, int] | None]


def _boli(
    points: list[list[list[float]]], counts: list[int], sample_indices: list[int]
) -> DynamicObjectData:
    """Build a single-keypoint dynamic object from ``(sample, object, xy)`` points."""
    return DynamicObjectData(
        points=np.array(points, dtype=np.float64)[:, :, None, :],
        counts=np.array(counts, dtype=np.int64),
        sample_indices=np.array(sample_indices, dtype=np.int64),
    )


def _identity(x: float, y: float) -> tuple[int, int]:
    return round(x), round(y)


def _draw(dynamic_object: DynamicObjectData, frame: int, to_output: Mapping = _identity):
    image = QtGui.QImage(200, 200, QtGui.QImage.Format.Format_RGB888)
    image.fill(QtGui.QColor(0, 0, 0))
    painter = QtGui.QPainter(image)
    try:
        draw_dynamic_object(
            painter, dynamic_object, frame, to_output=to_output, radius=5, line_width=1
        )
    finally:
        painter.end()
    return image


def _circled(image: QtGui.QImage, x: int, y: int, radius: int = 5) -> bool:
    """Return whether a circle of ``radius`` is drawn around ``(x, y)``, leaving it bare."""
    color = DYNAMIC_OBJECT_COLOR.getRgb()[:3]
    ring = QtGui.QColor(image.pixel(x + radius, y)).getRgb()[:3]
    center = QtGui.QColor(image.pixel(x, y)).getRgb()[:3]
    return ring == color and center == (0, 0, 0)


def _blank(image: QtGui.QImage) -> bool:
    return not np.frombuffer(image.constBits(), dtype=np.uint8).any()


@pytest.mark.parametrize(
    ("frame", "expected"),
    [(0, None), (9, None), (10, 0), (11, 0), (29, 0), (30, 1), (500, 2)],
    ids=["start", "just-before-first", "first", "after-first", "before-second", "second", "end"],
)
def test_a_frame_shows_the_most_recent_sample_at_or_before_it(
    frame: int, expected: int | None
) -> None:
    """Boli are only sampled, so a frame shows the last sample, and none before the first."""
    boli = _boli([[[0, 0]]] * 3, [0, 0, 0], [10, 30, 60])

    assert sample_at_frame(boli, frame) == expected


def test_an_object_with_no_samples_has_none_to_show() -> None:
    """A video shorter than the sampling interval gets an object with empty datasets."""
    empty = DynamicObjectData(
        points=np.zeros((0, 0, 1, 2)),
        counts=np.zeros(0, dtype=np.int64),
        sample_indices=np.zeros(0, dtype=np.int64),
    )

    assert sample_at_frame(empty, 100) is None
    assert _blank(_draw(empty, 100))


def test_each_counted_object_is_circled() -> None:
    """Each bolus is circled rather than covered, so it stays visible."""
    boli = _boli([[[30, 40], [80, 90]]], [2], [0])

    image = _draw(boli, 0)

    assert _circled(image, 30, 40)
    assert _circled(image, 80, 90)


def test_padding_past_the_count_is_not_drawn() -> None:
    """Rows past a sample's count are padding, not boli."""
    boli = _boli([[[30, 40], [80, 90]]], [1], [0])

    image = _draw(boli, 0)

    assert _circled(image, 30, 40)
    assert not _circled(image, 80, 90)


def test_nothing_is_drawn_before_the_first_sample() -> None:
    """Before the detector first ran there is nothing known to draw."""
    boli = _boli([[[30, 40]]], [1], [50])

    assert _blank(_draw(boli, 49))
    assert _circled(_draw(boli, 50), 30, 40)


def test_a_point_outside_the_crop_is_skipped() -> None:
    """A bolus the display crop leaves out is not drawn; the rest still are."""
    boli = _boli([[[30, 40], [80, 90]]], [2], [0])

    image = _draw(boli, 0, to_output=lambda x, y: (round(x), round(y)) if x < 60 else None)

    assert _circled(image, 30, 40)
    assert not _circled(image, 80, 90)


@pytest.mark.parametrize("kind", POSE_KINDS)
def test_real_pose_boli_are_drawn_in_xy(tmp_path: Path, kind: str) -> None:
    """A legacy file's (y, x) boli land at their (x, y) position in the frame.

    The fixture's sample at frame 30 has boli at (y, x) (210, 610) and (230, 655),
    which are drawn at a fifth of their position so they fit the test image.
    """
    with open_pose_file(copy_pose(DYNAMIC_SOURCE, tmp_path, "clip", kind, 7)) as pose:
        boli = pose.dynamic_objects["fecal_boli"]

    image = _draw(boli, 45, to_output=lambda x, y: (round(x / 5), round(y / 5)))

    assert _circled(image, 122, 42)
    assert _circled(image, 131, 46)
