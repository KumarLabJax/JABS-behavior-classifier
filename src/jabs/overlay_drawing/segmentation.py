"""Qt drawing primitives for an identity's segmentation contours.

Drawn by the on-screen
:class:`~jabs.ui.player_widget.overlays.segmentation_overlay.SegmentationOverlay` at the
scaled and cropped display resolution, and by the frame and video exports at the video's
native resolution.

This replaces the cv2 drawing that used to bake contours into the frame as it was
decoded. Painting them as an overlay instead means toggling the contours redraws the
frame already on screen rather than needing it decoded again, and the player and the
exports now share one implementation, the way they already share the pose skeleton.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PySide6 import QtCore, QtGui

from .colors import BEHAVIOR_COLOR, NOT_BEHAVIOR_COLOR
from .mapping import visible_runs
from .scaling import native_overlay_scale

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike

# Contours of the active identity are red, every other identity's are blue. These are
# the colors the cv2 drawing used, converted from its BGR tuples.
SEGMENTATION_ACTIVE_COLOR = QtGui.QColor(255, 0, 0)
SEGMENTATION_INACTIVE_COLOR = QtGui.QColor(0, 0, 255)

# When contours are colored by prediction instead, a frame with no prediction is white.
# Behavior and not-behavior reuse the label marker colors so the two overlays agree.
SEGMENTATION_NO_PREDICTION_COLOR = QtGui.QColor(255, 255, 255)

# Binary prediction values, matching jabs.project.TrackLabels.Label. Repeated as plain
# integers for the same reason as in labels.py: jabs.project is too heavy to import here.
_PREDICTION_NOT_BEHAVIOR = 0
_PREDICTION_BEHAVIOR = 1

# Contour line width at the reference frame size, matching the single pixel cv2 drew.
_BASE_LINE_WIDTH = 1


def native_segmentation_line_width(width: int, height: int) -> int:
    """Return the contour line width for drawing at native video resolution.

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        Line width in pixels, scaled from the frame size by
        :func:`~jabs.overlay_drawing.scaling.native_overlay_scale`.
    """
    return max(_BASE_LINE_WIDTH, round(_BASE_LINE_WIDTH * native_overlay_scale(width, height)))


def segmentation_prediction_color(
    prediction: int, color_lut: npt.NDArray[np.uint8] | None = None
) -> QtGui.QColor:
    """Return the contour color for one identity's prediction on one frame.

    Args:
        prediction: The prediction for this identity and frame. With a ``color_lut`` this
            is an index into that table, where ``0`` means no prediction; without one it
            is a binary ``TrackLabels.Label`` value.
        color_lut: RGBA table of shape ``(N, 4)`` for multi-class coloring, or ``None``
            for binary behavior/not-behavior coloring. Out-of-range indices are clamped.

    Returns:
        :data:`SEGMENTATION_NO_PREDICTION_COLOR` when there is no prediction, otherwise
        the behavior or not-behavior color (binary) or the predicted class's color
        (multi-class).
    """
    value = int(prediction)
    if color_lut is not None:
        if value <= 0:
            return SEGMENTATION_NO_PREDICTION_COLOR
        r, g, b, _ = color_lut[min(value, len(color_lut) - 1)]
        # contours are a thin line, so draw them opaque whatever the table's alpha
        return QtGui.QColor(int(r), int(g), int(b))

    if value == _PREDICTION_BEHAVIOR:
        return BEHAVIOR_COLOR
    if value == _PREDICTION_NOT_BEHAVIOR:
        return NOT_BEHAVIOR_COLOR
    return SEGMENTATION_NO_PREDICTION_COLOR


def identity_contours(
    pose: "PoseLike", frame_index: int, identity: int
) -> list[npt.NDArray[np.int_]]:
    """Return one identity's segmentation contours for a frame.

    Reads the one-frame window ``[frame_index, frame_index + 1)``, whose valid
    contours are packed first, and keeps only each contour's real points.

    Args:
        pose: Pose for the video.
        frame_index: Frame to return contours for.
        identity: Identity to return contours for.

    Returns:
        A list of ``(n_points, 2)`` arrays of ``(x, y)`` image coordinates, empty when
        this identity has no contours on this frame, or when the pose file has no
        segmentation data at all.
    """
    if not pose.has_segmentation or frame_index < 0:
        return []
    num_frames = getattr(pose, "num_frames", None)
    if num_frames is not None and frame_index >= num_frames:
        return []

    window = pose.segmentation_window(identity, frame_index, frame_index + 1)
    count = int(window.contour_count[0])
    lengths = window.contour_length[0, :count]
    return [
        window.contours[0, c, : int(lengths[c])].astype(int)
        for c in range(count)
        if lengths[c] > 0
    ]


def draw_identity_segmentation(
    painter: QtGui.QPainter,
    pose: "PoseLike",
    frame_index: int,
    identity: int,
    *,
    to_output: Callable[[float, float], tuple[int, int] | None],
    line_width: int,
    active: bool,
    color: QtGui.QColor | None = None,
) -> None:
    """Draw one identity's segmentation contours with ``painter``.

    Args:
        painter: The painter to draw with.
        pose: Pose for the video.
        frame_index: Frame to draw the contours for.
        identity: Identity whose contours are drawn.
        to_output: Maps an image-space ``(x, y)`` to the painter's coordinate space, or
            returns ``None`` to skip a point (e.g. a point outside a display crop).
        line_width: Width of the contour outline in pixels.
        active: Whether this is the active identity, which is drawn in a different
            color. An export has no active identity and draws every identity the same.
        color: Color to draw the contours with, overriding the active/inactive colors
            (e.g. a color from :func:`segmentation_prediction_color`).
    """
    if color is None:
        color = SEGMENTATION_ACTIVE_COLOR if active else SEGMENTATION_INACTIVE_COLOR
    pen = QtGui.QPen(color)
    pen.setWidth(line_width)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    for contour in identity_contours(pose, frame_index, identity):
        mapped = [to_output(float(x), float(y)) for x, y in contour]
        for run, complete in visible_runs(mapped, closed=True):
            if len(run) == 1:
                # A contour can be a single point, and cv2 drew that as a pixel.
                painter.drawPoint(QtCore.QPoint(*run[0]))
                continue

            polygon = QtGui.QPolygon([QtCore.QPoint(x, y) for x, y in run])
            if complete:
                # A contour is a closed shape, so the last point joins the first. Only
                # safe to close a run that is the whole contour: closing a run that a
                # display crop cut short would draw a chord across the cropped region.
                painter.drawPolygon(polygon)
            else:
                painter.drawPolyline(polygon)
