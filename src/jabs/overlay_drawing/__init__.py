"""Shared Qt drawing for the overlays JABS paints on a video frame.

Every overlay JABS paints on a frame is drawn by this package, so the player and the
exports cannot drift apart:

* the pose skeleton (:func:`draw_identity_pose`), drawn by the on-screen
  :class:`~jabs.ui.player_widget.overlays.pose_overlay.PoseOverlay` at the scaled and
  cropped display resolution, by the full-resolution frame export, and by the overlay
  video export in :mod:`jabs.video_export`.
* the per-identity behavior label/prediction marker (:func:`draw_label_marker`), drawn
  by the on-screen :class:`~jabs.ui.player_widget.overlays.label_overlay.LabelOverlay`
  and by the same video export.
* the per-identity segmentation contours (:func:`draw_identity_segmentation`), drawn by
  the on-screen
  :class:`~jabs.ui.player_widget.overlays.segmentation_overlay.SegmentationOverlay` and
  by both exports.
* the per-identity bounding box (:func:`draw_identity_bounding_box`), drawn by both
  exports; the on-screen overlay draws its own clickable, palette-colored boxes.
* the arena landmarks (:func:`draw_landmarks`), drawn by the on-screen
  :class:`~jabs.ui.player_widget.overlays.landmark_overlay.LandmarkOverlay` and by both
  exports.
* the dynamic objects, such as fecal boli (:func:`draw_dynamic_object`), drawn by the
  on-screen
  :class:`~jabs.ui.player_widget.overlays.dynamic_object_overlay.DynamicObjectOverlay`
  only so far.
* the movement track (:func:`draw_identity_track`) and the marker that calls out one
  animal (:func:`draw_identity_marker`), drawn by the player only so far, though the
  exports could offer them now that the drawing is shared.

The only thing that differs between callers is how image coordinates map to the
painter's coordinate space, so that mapping is passed in as ``to_output``, and how
large the markers should be, which :func:`native_overlay_scale` derives from the frame
size for the native-resolution exports.

This is its own top-level package rather than living inside an existing one on
purpose, and the alternatives are all worse:

* :mod:`jabs.ui` - ``jabs/ui/__init__.py`` imports ``MainWindow``, so anything
  importing from under ``jabs.ui`` drags in the whole GUI. That made
  :mod:`jabs.video_export` circular and would force the CLI to import the
  application just to draw a skeleton.
* :mod:`jabs.video_reader` - the obvious neighbour, since it already owns
  ``frame_annotation``. But that package is imported by
  ``jabs.project.parallel_workers``, which runs in process-pool workers, so putting
  Qt behind it would add Qt's import cost to every worker spawn.
* :mod:`jabs.video_export` - the on-screen overlays use this too, so the GUI would
  end up importing the *export* package to draw its live view.
* :mod:`jabs.utils` - that is a thin re-export shim for ``jabs-core``'s update-check
  helpers, not a general utility package. Putting Qt and ``distinctipy`` behind it
  would make ``from jabs.utils import check_for_update`` an order of magnitude more
  expensive for every caller.
"""

from .bounding_box import (
    BOUNDING_BOX_COLOR,
    draw_identity_bounding_box,
    native_bounding_box_sizes,
    pose_has_bounding_boxes,
)
from .colors import (
    BACKGROUND_COLOR,
    BEHAVIOR_COLOR,
    KEYPOINT_COLOR_MAP,
    NOT_BEHAVIOR_COLOR,
)
from .dynamic_objects import (
    DYNAMIC_OBJECT_COLOR,
    DYNAMIC_OBJECT_LINE_WIDTH,
    DYNAMIC_OBJECT_RADIUS,
    draw_dynamic_object,
    sample_at_frame,
)
from .labels import (
    LABEL_MARKER_GAP,
    LABEL_MARKER_PAIR_GAP,
    LABEL_MARKER_SIZE,
    draw_label_marker,
    label_marker_color,
    native_label_marker_sizes,
)
from .landmarks import (
    LANDMARK_CORNER_COLOR,
    LANDMARK_HOPPER_COLOR,
    LANDMARK_LINE_WIDTH,
    LANDMARK_LIXIT_COLOR,
    LANDMARK_POINT_RADIUS,
    draw_landmarks,
    native_landmark_sizes,
    pose_has_landmarks,
)
from .markers import (
    CLOSEST_FOV_MARKER_COLOR,
    CLOSEST_MARKER_COLOR,
    CLOSEST_MARKER_RADIUS,
    draw_identity_marker,
)
from .scaling import native_overlay_scale
from .segmentation import (
    SEGMENTATION_ACTIVE_COLOR,
    SEGMENTATION_INACTIVE_COLOR,
    SEGMENTATION_NO_PREDICTION_COLOR,
    draw_identity_segmentation,
    identity_contours,
    native_segmentation_line_width,
    segmentation_prediction_color,
)
from .skeleton import (
    KEYPOINT_SIZE,
    LINE_SEGMENT_COLOR,
    draw_identity_pose,
    native_pose_sizes,
)
from .track import (
    TRACK_FUTURE_COLOR,
    TRACK_LINE_WIDTH,
    TRACK_PAST_COLOR,
    TRACK_POINT_RADIUS,
    draw_identity_track,
)

__all__ = [
    "BACKGROUND_COLOR",
    "BEHAVIOR_COLOR",
    "BOUNDING_BOX_COLOR",
    "CLOSEST_FOV_MARKER_COLOR",
    "CLOSEST_MARKER_COLOR",
    "CLOSEST_MARKER_RADIUS",
    "DYNAMIC_OBJECT_COLOR",
    "DYNAMIC_OBJECT_LINE_WIDTH",
    "DYNAMIC_OBJECT_RADIUS",
    "KEYPOINT_COLOR_MAP",
    "KEYPOINT_SIZE",
    "LABEL_MARKER_GAP",
    "LABEL_MARKER_PAIR_GAP",
    "LABEL_MARKER_SIZE",
    "LANDMARK_CORNER_COLOR",
    "LANDMARK_HOPPER_COLOR",
    "LANDMARK_LINE_WIDTH",
    "LANDMARK_LIXIT_COLOR",
    "LANDMARK_POINT_RADIUS",
    "LINE_SEGMENT_COLOR",
    "NOT_BEHAVIOR_COLOR",
    "SEGMENTATION_ACTIVE_COLOR",
    "SEGMENTATION_INACTIVE_COLOR",
    "SEGMENTATION_NO_PREDICTION_COLOR",
    "TRACK_FUTURE_COLOR",
    "TRACK_LINE_WIDTH",
    "TRACK_PAST_COLOR",
    "TRACK_POINT_RADIUS",
    "draw_dynamic_object",
    "draw_identity_bounding_box",
    "draw_identity_marker",
    "draw_identity_pose",
    "draw_identity_segmentation",
    "draw_identity_track",
    "draw_label_marker",
    "draw_landmarks",
    "identity_contours",
    "label_marker_color",
    "native_bounding_box_sizes",
    "native_label_marker_sizes",
    "native_landmark_sizes",
    "native_overlay_scale",
    "native_pose_sizes",
    "native_segmentation_line_width",
    "pose_has_bounding_boxes",
    "pose_has_landmarks",
    "sample_at_frame",
    "segmentation_prediction_color",
]
