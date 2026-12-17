"""Composite the JABS overlays onto a single video frame.

Shared by the GUI's "Export Frame", the GUI's "Export Video with Overlays", and
``jabs-cli export-video``, so an overlay looks the same whichever asked for it. They
do not ask for the same ones: only the video export passes a label marker overlay.
Every overlay is painted with the shared drawing in :mod:`jabs.overlay_drawing`, in the
order the player paints them: segmentation contours, then the arena landmarks, then the
pose keypoints and skeleton, then the per-identity label and prediction markers.
Bounding boxes, which the player paints after the markers, are drawn before them here
so the caption banner that goes with the markers stays on top.

Sharing the GUI's drawing is deliberate. A second reimplementation would inevitably
drift, and an exported video that does not match what the player shows is worse than no
export at all.

That means this module depends on Qt, which is fine: PySide6 is a hard dependency
of this package. Painting targets a ``QImage`` rather than a ``QPixmap``, and
``QImage`` needs no ``QGuiApplication``, so it works unchanged from a headless CLI
with no display and no offscreen platform plugin. The one exception is the caption
banner, which needs Qt's font database; see :mod:`jabs.video_export.caption`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PySide6 import QtGui

from jabs.core.utils.pose_util import identity_anchor_at
from jabs.overlay_drawing import (
    draw_identity_bounding_box,
    draw_identity_pose,
    draw_identity_segmentation,
    draw_label_marker,
    label_marker_color,
    native_label_marker_sizes,
    native_landmark_sizes,
    native_pose_sizes,
    native_segmentation_line_width,
    pose_has_bounding_boxes,
    pose_has_landmarks,
)
from jabs.overlay_drawing import draw_landmarks as paint_landmarks

from .caption import draw_overlay_caption

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike

    from .label_marker_overlay import LabelMarkerOverlay


def render_overlay_frame(
    frame: npt.NDArray[np.uint8],
    pose_est: PoseLike,
    frame_index: int,
    *,
    draw_pose: bool = True,
    draw_segmentation: bool = True,
    draw_bounding_boxes: bool = False,
    draw_landmarks: bool = False,
    label_overlay: LabelMarkerOverlay | None = None,
) -> npt.NDArray[np.uint8]:
    """Draw the requested overlays onto one frame.

    Every identity is drawn the same way, at full opacity, with no
    active-identity emphasis - an export has no notion of a selected animal.

    Args:
        frame: Source frame in BGR order, shape ``(height, width, 3)``.
        pose_est: Pose estimation for the video the frame came from.
        frame_index: Index of this frame within the video.
        draw_pose: Whether to draw the pose keypoints and skeleton.
        draw_segmentation: Whether to draw the segmentation contours as well.
            Ignored when the pose file carries no segmentation data.
        draw_bounding_boxes: Whether to draw each identity's bounding box and ID.
            Ignored when the pose file has no bounding boxes.
        draw_landmarks: Whether to draw the arena landmarks (corners, lixit and
            food hopper). Ignored when the pose file records none of them.
        label_overlay: Labels and/or predictions to mark next to each identity,
            with the caption explaining them, or ``None`` to draw no label markers.

    Returns:
        A new BGR frame with the overlays drawn. The input is not modified. With
        every overlay switched off this is simply a copy of the input.
    """
    img = frame.copy()
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    # checked once here, which skips a no-op call per identity per frame
    segmentation = draw_segmentation and pose_est.has_segmentation

    bounding_boxes = draw_bounding_boxes and pose_has_bounding_boxes(pose_est)

    landmarks = draw_landmarks and pose_has_landmarks(pose_est)

    if (
        not segmentation
        and not landmarks
        and not draw_pose
        and not bounding_boxes
        and label_overlay is None
    ):
        return img

    # QImage wraps this buffer, so painting below writes straight into `img`. Painting
    # in BGR888 avoids two full-frame channel-swap copies, which dominated export time.
    # `img` came from copy() or astype(), so it is C-contiguous as QImage requires.
    height, width, channels = img.shape
    qimage = QtGui.QImage(
        img.data, width, height, channels * width, QtGui.QImage.Format.Format_BGR888
    )

    def to_native(x: float, y: float) -> tuple[int, int]:
        return round(float(x)), round(float(y))

    painter = QtGui.QPainter(qimage)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    try:
        if segmentation:
            for identity in pose_est.identities:
                draw_identity_segmentation(
                    painter,
                    pose_est,
                    frame_index,
                    identity,
                    to_output=to_native,
                    line_width=native_segmentation_line_width(width, height),
                    active=True,
                )

        if landmarks:
            point_radius, landmark_line_width = native_landmark_sizes(width, height)
            paint_landmarks(
                painter,
                pose_est,
                to_output=to_native,
                point_radius=point_radius,
                line_width=landmark_line_width,
            )

        if draw_pose:
            keypoint_size, line_width = native_pose_sizes(width, height)
            for identity in pose_est.identities:
                draw_identity_pose(
                    painter,
                    pose_est,
                    frame_index,
                    identity,
                    to_output=to_native,
                    keypoint_size=keypoint_size,
                    line_width=line_width,
                    active=True,
                )

        if bounding_boxes:
            for identity in pose_est.identities:
                draw_identity_bounding_box(
                    painter, pose_est, frame_index, identity, width=width, height=height
                )

        if label_overlay is not None:
            _draw_label_markers(painter, pose_est, frame_index, label_overlay, width, height)
            draw_overlay_caption(
                painter,
                width,
                height,
                label_overlay.caption,
                label_overlay.legend,
            )
    finally:
        painter.end()

    return img


def _draw_label_markers(
    painter: QtGui.QPainter,
    pose_est: PoseLike,
    frame_index: int,
    label_overlay: LabelMarkerOverlay,
    width: int,
    height: int,
) -> None:
    """Draw the overlay's label markers beside each identity's label anchor.

    The anchor is the player's (see :func:`~jabs.core.utils.pose_util.identity_anchor_at`):
    the segmentation center on frames with segmentation, else the hull centroid. Placed
    to the left of it, the way the player places them in every identity overlay mode
    but the floating one, so the markers sit beside the animal rather than on top of
    its pose. Drawing both a label and a prediction puts them side by side in that
    order, again matching the player, and the group as a whole keeps clear of the
    anchor.
    """
    if frame_index < 0:
        return
    marker_size, gap, pair_gap = native_label_marker_sizes(width, height)
    stride = marker_size + pair_gap
    group_width = (
        label_overlay.marker_count * marker_size + (label_overlay.marker_count - 1) * pair_gap
    )

    for identity in pose_est.identities:
        values = label_overlay.marker_values(identity, frame_index)
        if all(value is None for value in values):
            continue

        center = identity_anchor_at(pose_est, identity, frame_index)
        if center is None:
            # No segmentation and no hull for this identity on this frame, so nothing
            # to sit beside.
            continue

        group_x = round(float(center.x)) - group_width - gap
        y = round(float(center.y)) - marker_size

        for position, value in enumerate(values):
            if value is None:
                # Keeps the rest of the group in place, so a marker always means the
                # same source whether or not its neighbor has a value.
                continue
            draw_label_marker(
                painter,
                group_x + position * stride,
                y,
                marker_size,
                label_marker_color(value, label_overlay.color_lut),
            )
