"""Qt drawing primitives for the dynamic objects a pose file can carry.

Dynamic objects, such as fecal boli, can move or change in number over a video, but
unlike the animals they are detected only on sampled frames (for fecal boli, by default
every 1800th frame, one minute at 30 fps). A frame between samples shows the objects
as the most recent sample at or before it found them, so nothing is drawn before the
first sample. Drawn by the on-screen
:class:`~jabs.ui.player_widget.overlays.dynamic_object_overlay.DynamicObjectOverlay`.
"""

from collections.abc import Callable

import numpy as np
from PySide6 import QtCore, QtGui

from jabs.core.types import DynamicObjectData

DYNAMIC_OBJECT_COLOR = QtGui.QColor(255, 0, 255)

# Base sizes at the player's display scale; callers scale these with the zoom. Each
# object is circled rather than covered, so the object itself stays visible.
DYNAMIC_OBJECT_RADIUS = 8
DYNAMIC_OBJECT_LINE_WIDTH = 2


def sample_at_frame(dynamic_object: DynamicObjectData, frame: int) -> int | None:
    """Return the index of the sample that a frame shows for a dynamic object.

    Args:
        dynamic_object: The dynamic object; its ``sample_indices`` are in frame order.
        frame: Frame number.

    Returns:
        Index of the most recent sample at or before ``frame``, or None when the first
        sample comes after it.
    """
    position = int(np.searchsorted(dynamic_object.sample_indices, frame, side="right")) - 1
    return position if position >= 0 else None


def draw_dynamic_object(
    painter: QtGui.QPainter,
    dynamic_object: DynamicObjectData,
    frame: int,
    *,
    to_output: Callable[[float, float], tuple[int, int] | None],
    radius: int,
    line_width: int,
) -> None:
    """Circle each point of a dynamic object as of a frame, with ``painter``.

    Draws the sample :func:`sample_at_frame` picks, and nothing before the first one.

    Args:
        painter: The painter to draw with.
        dynamic_object: The dynamic object to draw.
        frame: Frame number.
        to_output: Maps an image-space ``(x, y)`` to the painter's coordinate space, or
            returns ``None`` to skip a point (e.g. a point outside a display crop).
        radius: Radius of the circle around each point, in pixels.
        line_width: Width of the circle's outline, in pixels.
    """
    sample = sample_at_frame(dynamic_object, frame)
    if sample is None:
        return
    count = int(dynamic_object.counts[sample])
    points = dynamic_object.points[sample, :count].reshape(-1, 2)

    pen = QtGui.QPen(DYNAMIC_OBJECT_COLOR)
    pen.setWidth(line_width)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    for x, y in points[np.isfinite(points).all(axis=1)]:
        out = to_output(float(x), float(y))
        if out is not None:
            painter.drawEllipse(QtCore.QPoint(out[0], out[1]), radius, radius)
