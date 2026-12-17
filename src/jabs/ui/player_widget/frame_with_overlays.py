import enum
import math
from collections.abc import Set

import numpy as np
import numpy.typing as npt
from intervaltree import IntervalTree
from PySide6 import QtCore, QtGui, QtWidgets
from shapely import Point

from jabs.core.pose_protocol import PoseLike
from jabs.core.utils.pose_util import identity_anchor_at
from jabs.ui.constants import MIN_CROP_SIZE

from .follow_stabilizer import (
    MAX_CACHED_FOLLOW_TRACKS,
    SEEK_SNAP_FRAME_GAP,
    build_stabilized_follow_track,
    compute_follow_camera_center,
)
from .overlays.annotation_overlay import AnnotationOverlay
from .overlays.bounding_box import BoundingBoxOverlay
from .overlays.closest_identity_overlay import ClosestIdentityOverlay
from .overlays.control_overlay import ControlOverlay
from .overlays.dynamic_object_overlay import DynamicObjectOverlay
from .overlays.floating_id_overlay import FloatingIdOverlay
from .overlays.label_overlay import LabelOverlay
from .overlays.landmark_overlay import LandmarkOverlay
from .overlays.overlay import Overlay
from .overlays.pose_overlay import PoseOverlay
from .overlays.segmentation_overlay import SegmentationOverlay
from .overlays.track_overlay import TrackOverlay


class FrameWithOverlaysWidget(QtWidgets.QLabel):
    """
    A Video Frame with interactive overlays.

    This widget displays a number of interactive overlays on top of the video frame, including
      * a controls overlay, which is displayed when the mouse is over the frame pixmap area.
      * an overlay for displaying timeline annotations for the current frame.
      * an overlay for displaying the active identity's movement track.
      * an overlay for displaying segmentation contours.
      * an overlay marking the animal closest to the active identity.
      * an overlay for displaying the arena landmarks from the pose file.
      * an overlay for displaying dynamic objects, such as fecal boli, from the pose file.
      * an overlay for displaying pose estimation keypoints and skeletons.
      * an overlay for displaying identity labels, which can be in different modes.
      * an overlay for displaying labels next to each mouse, which can be manual labels,
        predictions, or both side by side.

    Signals:
        playback_speed_changed (float): Emitted when the playback speed is changed by the user.
        id_label_clicked (int): Emitted when an identity label is clicked, passing the identity index.
        pixmap_clicked (dict): Emitted when the user clicks on the pixmap, passing the x and y coordinates of the click.
        follow_active_animal_changed (bool): Emitted when auto-following the active animal is toggled.

    Implements some additional properties and methods so that overlays can access
    information from the frame widget.
    """

    class PoseOverlayMode(enum.IntEnum):
        """Enum to define the mode for overlaying pose estimation on the frame."""

        ALL = enum.auto()
        ACTIVE_IDENTITY = enum.auto()
        NONE = enum.auto()

    class IdentityOverlayMode(enum.IntEnum):
        """Enum for identity overlay options."""

        MINIMAL = enum.auto()
        CENTROID = enum.auto()
        FLOATING = enum.auto()
        BBOX = enum.auto()

    class SegmentationColorMode(enum.IntEnum):
        """Enum for how segmentation contours are colored."""

        IDENTITY = enum.auto()  # active identity red, every other identity blue
        PREDICTION = enum.auto()  # each identity colored by its prediction on the frame

    pixmap_clicked = QtCore.Signal(dict)
    playback_speed_changed = QtCore.Signal(float)
    id_label_clicked = QtCore.Signal(int)
    follow_active_animal_changed = QtCore.Signal(bool)

    _WHEEL_ZOOM_STEP = 1.2
    _FULL_FRAME_RESET_RATIO = 0.98
    _WHEEL_FORCED_STEP_THRESHOLD = 30.0
    _PINCH_FORCED_STEP_THRESHOLD = 0.04

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored
        )
        self.setMinimumSize(400, 400)
        self.setMouseTracking(True)

        self._scaled_pix_x = 0
        self._scaled_pix_y = 0
        self._scaled_pix_width = 0
        self._scaled_pix_height = 0
        self._frame_number = 0
        self._active_identity = 0
        self._pose: PoseLike | None = None
        self._annotations: IntervalTree | None = None
        self._manual_labels: list[np.ndarray] | None = None
        self._predicted_labels: list[np.ndarray] | None = None
        self._crop_rect: QtCore.QRect | None = None
        self._keep_crop_on_video_change: bool = True
        self._follow_active_animal: bool = False
        self._follow_track_cache: dict[int, npt.NDArray[np.float64]] = {}
        self._follow_cam_center: tuple[float, float] | None = None
        self._last_follow_frame: int | None = None
        # label anchors of the frame (pose, frame number) the cache was filled for
        self._anchor_cache_key: tuple[PoseLike | None, int] | None = None
        self._anchor_cache: dict[int, Point | None] = {}
        self._pan_press_pos: QtCore.QPoint | None = None
        self._pan_start_rect: QtCore.QRect | None = None
        self._is_panning: bool = False
        self._wheel_delta_accum: float = 0.0
        self._pinch_delta_accum: float = 0.0
        self._brightness = 1.0
        self._contrast = 1.0

        self._pose_overlay_mode = self.PoseOverlayMode.NONE
        self._id_overlay_mode = self.IdentityOverlayMode.BBOX
        self._label_color_lut: npt.NDArray[np.uint8] | None = None
        self._emphasize_active_identity = True
        self._segmentation_color_mode = self.SegmentationColorMode.IDENTITY
        self._segmentation_predictions: list[np.ndarray] | None = None
        self._segmentation_color_lut: npt.NDArray[np.uint8] | None = None

        self._control_overlay = ControlOverlay(self)
        self._control_overlay.playback_speed_changed.connect(self.playback_speed_changed)
        self._control_overlay.cropping_changed.connect(self._on_cropping_changed)
        self._control_overlay.follow_active_toggled.connect(self.toggle_follow_active_animal)
        self._control_overlay.brightness_changed.connect(self._on_brightness_changed)
        self._control_overlay.contrast_changed.connect(self._on_contrast_changed)

        self._annotation_overlay = AnnotationOverlay(self)
        self._track_overlay = TrackOverlay(self)
        self._segmentation_overlay = SegmentationOverlay(self)
        self._closest_identity_overlay = ClosestIdentityOverlay(self)
        self._landmark_overlay = LandmarkOverlay(self)
        self._dynamic_object_overlay = DynamicObjectOverlay(self)
        floating_id_overlay = FloatingIdOverlay(self)
        floating_id_overlay.id_label_clicked.connect(self.id_label_clicked)
        self._bbox_overlay = BoundingBoxOverlay(self)
        self._bbox_overlay.id_label_clicked.connect(self.id_label_clicked)

        # overlays are listed in the order they should be painted
        # an overlay on top of another overlay will have priority when handling click events
        self.overlays: list[Overlay] = [
            # The first four were drawn into the frame itself by the decoder until they
            # became overlays. This is the order they were composited in then, so the
            # track stays under the contours and the landmarks stay on top of them.
            self._track_overlay,
            self._segmentation_overlay,
            self._closest_identity_overlay,
            self._landmark_overlay,
            self._dynamic_object_overlay,
            PoseOverlay(self),
            LabelOverlay(self),
            self._bbox_overlay,
            self._annotation_overlay,
            floating_id_overlay,
            self._control_overlay,
        ]

    @property
    def overlay_annotations_enabled(self) -> bool:
        """Get whether the annotation overlay is enabled."""
        return self._annotation_overlay.enabled

    @overlay_annotations_enabled.setter
    def overlay_annotations_enabled(self, enabled: bool) -> None:
        """Set whether the annotation overlay is enabled."""
        if self._annotation_overlay.enabled != enabled:
            self._annotation_overlay.enabled = enabled
            self.update()

    @property
    def track_overlay_enabled(self) -> bool:
        """Get whether the movement track overlay is enabled."""
        return self._track_overlay.enabled

    @track_overlay_enabled.setter
    def track_overlay_enabled(self, enabled: bool) -> None:
        """Set whether the movement track overlay is enabled."""
        if self._track_overlay.enabled != enabled:
            self._track_overlay.enabled = enabled
            self.update()

    @property
    def closest_identity_overlay_enabled(self) -> bool:
        """Get whether the closest-animal marker overlay is enabled."""
        return self._closest_identity_overlay.enabled

    @closest_identity_overlay_enabled.setter
    def closest_identity_overlay_enabled(self, enabled: bool) -> None:
        """Set whether the closest-animal marker overlay is enabled."""
        if self._closest_identity_overlay.enabled != enabled:
            self._closest_identity_overlay.enabled = enabled
            self.update()

    @property
    def landmark_overlay_enabled(self) -> bool:
        """Get whether the arena landmark overlay is enabled."""
        return self._landmark_overlay.enabled

    @landmark_overlay_enabled.setter
    def landmark_overlay_enabled(self, enabled: bool) -> None:
        """Set whether the arena landmark overlay is enabled."""
        if self._landmark_overlay.enabled != enabled:
            self._landmark_overlay.enabled = enabled
            self.update()

    @property
    def dynamic_objects_drawn(self) -> frozenset[str]:
        """Get the names of the pose file's dynamic objects being drawn."""
        return self._dynamic_object_overlay.names

    @dynamic_objects_drawn.setter
    def dynamic_objects_drawn(self, names: Set[str]) -> None:
        """Set the names of the pose file's dynamic objects to draw, e.g. ``"fecal_boli"``."""
        if self._dynamic_object_overlay.names != names:
            self._dynamic_object_overlay.names = names
            self.update()

    @property
    def segmentation_overlay_enabled(self) -> bool:
        """Get whether the segmentation overlay is enabled."""
        return self._segmentation_overlay.enabled

    @segmentation_overlay_enabled.setter
    def segmentation_overlay_enabled(self, enabled: bool) -> None:
        """Set whether the segmentation overlay is enabled."""
        if self._segmentation_overlay.enabled != enabled:
            self._segmentation_overlay.enabled = enabled
            self.update()

    @property
    def segmentation_color_mode(self) -> "FrameWithOverlaysWidget.SegmentationColorMode":
        """Get how segmentation contours are colored."""
        return self._segmentation_color_mode

    @segmentation_color_mode.setter
    def segmentation_color_mode(
        self, mode: "FrameWithOverlaysWidget.SegmentationColorMode"
    ) -> None:
        """Set how segmentation contours are colored."""
        if self._segmentation_color_mode != mode:
            self._segmentation_color_mode = mode
            self.update()

    @property
    def segmentation_predictions(self) -> list[np.ndarray] | None:
        """Per-identity prediction arrays used to color segmentation contours, or None."""
        return self._segmentation_predictions

    @property
    def segmentation_color_lut(self) -> npt.NDArray[np.uint8] | None:
        """RGBA color LUT for multi-class segmentation prediction colors, or None (binary)."""
        return self._segmentation_color_lut

    def set_segmentation_predictions(
        self,
        predictions: list[np.ndarray] | None,
        color_lut: npt.NDArray[np.uint8] | None = None,
    ) -> None:
        """Set the predictions used when segmentation contours are colored by prediction.

        Args:
            predictions: One array per identity, in sorted identity order, or None when
                there is nothing to color by (every contour is then drawn as having no
                prediction).
            color_lut: RGBA table of shape ``(N, 4)`` when the values are multi-class LUT
                indices, or None when they are binary prediction values.
        """
        self._segmentation_predictions = predictions
        self._segmentation_color_lut = color_lut
        self.update()

    @property
    def bounding_box_overlay_enabled(self) -> bool:
        """Get whether bounding boxes are drawn in the bounding box identity mode."""
        return self._bbox_overlay.enabled

    @bounding_box_overlay_enabled.setter
    def bounding_box_overlay_enabled(self, enabled: bool) -> None:
        """Set whether bounding boxes are drawn in the bounding box identity mode."""
        if self._bbox_overlay.enabled != enabled:
            self._bbox_overlay.enabled = enabled
            self.update()

    @property
    def identity_overlay_mode(self) -> IdentityOverlayMode:
        """Get the current identity overlay mode."""
        return self._id_overlay_mode

    @identity_overlay_mode.setter
    def identity_overlay_mode(self, mode: IdentityOverlayMode) -> None:
        """Set the identity overlay mode for the frame widget.

        Args:
            mode (IdentityOverlayMode): The mode to set for overlaying identities.
        """
        if self._id_overlay_mode != mode:
            self._id_overlay_mode = mode
            self.update()

    @property
    def pose_overlay_mode(self) -> PoseOverlayMode:
        """Get the current pose overlay mode."""
        return self._pose_overlay_mode

    @pose_overlay_mode.setter
    def pose_overlay_mode(self, mode: PoseOverlayMode) -> None:
        """Set the pose overlay mode for the frame widget.

        Args:
            mode (PoseOverlayMode): The mode to set for overlaying pose estimation.
        """
        if self._pose_overlay_mode != mode:
            self._pose_overlay_mode = mode
            self.update()

    @property
    def scaled_pix_x(self):
        """Get the scaled x-coordinate of the pixmap in the widget."""
        return self._scaled_pix_x

    @property
    def scaled_pix_y(self):
        """Get the scaled y-coordinate of the pixmap in the widget."""
        return self._scaled_pix_y

    @property
    def scaled_pix_height(self):
        """Get the scaled height of the pixmap in the widget."""
        return self._scaled_pix_height

    @property
    def scaled_pix_width(self):
        """Get the scaled width of the pixmap in the widget."""
        return self._scaled_pix_width

    @property
    def current_frame(self) -> int:
        """Get the current frame number."""
        return self._frame_number

    @property
    def playback_speed(self) -> float:
        """Returns the current playback speed set by the control overlay."""
        return self._control_overlay.playback_speed

    @property
    def annotations(self) -> IntervalTree | None:
        """Returns the interval annotations for the annotation overlay."""
        return self._annotations

    @annotations.setter
    def annotations(self, value: IntervalTree | None) -> None:
        """Sets the interval annotations for the annotation overlay."""
        self._annotations = value

    @property
    def pose(self) -> PoseLike:
        """Returns the pose estimation object associated with this widget."""
        return self._pose

    @property
    def active_identity(self) -> int | None:
        """Returns the currently active identity index, or None if no identity is active."""
        return self._active_identity

    @property
    def manual_labels(self) -> list[np.ndarray] | None:
        """Returns the per-identity manual label values for overlaying on the frame."""
        return self._manual_labels

    @property
    def predicted_labels(self) -> list[np.ndarray] | None:
        """Returns the per-identity predicted label values for overlaying on the frame."""
        return self._predicted_labels

    @property
    def is_cropped(self) -> bool:
        """Check if the frame is currently cropped."""
        return self._crop_rect is not None

    @property
    def crop_rect(self) -> QtCore.QRect | None:
        """Return a copy of the active crop rectangle in image coordinates, or None."""
        return QtCore.QRect(self._crop_rect) if self._crop_rect is not None else None

    @property
    def is_panning(self) -> bool:
        """Return whether the user is currently dragging to pan the cropped viewport."""
        return self._is_panning

    @property
    def keep_crop_on_video_change(self) -> bool:
        """Return whether the zoomed/cropped viewport is preserved when switching videos."""
        return self._keep_crop_on_video_change

    @keep_crop_on_video_change.setter
    def keep_crop_on_video_change(self, enabled: bool) -> None:
        """Set whether the zoomed/cropped viewport is preserved when switching videos."""
        self._keep_crop_on_video_change = bool(enabled)

    @property
    def can_follow_active_animal(self) -> bool:
        """Return whether auto-following the active animal is available in this view."""
        return (
            self.is_cropped
            and self._pose is not None
            and bool(self._pose.identities)
            and self._emphasize_active_identity
        )

    @property
    def follow_active_animal(self) -> bool:
        """Return whether the cropped viewport automatically follows the active animal."""
        return self._follow_active_animal

    @follow_active_animal.setter
    def follow_active_animal(self, enabled: bool) -> None:
        """Enable or disable automatically centering the crop on the active animal."""
        new_state = bool(enabled) and self.can_follow_active_animal
        if new_state == self._follow_active_animal:
            return
        self._follow_active_animal = new_state
        if self._follow_active_animal:
            self._center_crop_on_active_animal(snap=True)
        else:
            self._clear_follow_camera_state()
        self.follow_active_animal_changed.emit(self._follow_active_animal)
        self.update()

    def toggle_follow_active_animal(self) -> None:
        """Toggle auto-following the active animal while the viewport is cropped."""
        if not self.can_follow_active_animal:
            if self._follow_active_animal:
                self.follow_active_animal = False
            return
        self.follow_active_animal = not self._follow_active_animal

    @classmethod
    def _clamp_crop_rect(cls, rect: QtCore.QRect, img_w: int, img_h: int) -> QtCore.QRect | None:
        """Normalize and clamp ``rect`` within image bounds ``[0, img_w) x [0, img_h)``."""
        if img_w <= 0 or img_h <= 0:
            return None
        normalized = rect.normalized()
        min_w = min(MIN_CROP_SIZE, img_w)
        min_h = min(MIN_CROP_SIZE, img_h)
        w = max(min_w, min(normalized.width(), img_w))
        h = max(min_h, min(normalized.height(), img_h))
        if w >= img_w and h >= img_h:
            return None
        x = max(0, min(normalized.x(), img_w - w))
        y = max(0, min(normalized.y(), img_h - h))
        return QtCore.QRect(x, y, w, h)

    def set_crop_rect(self, rect: QtCore.QRect | None) -> None:
        """Set or clear the cropped viewport rectangle in image coordinates.

        Args:
            rect: Target crop region in image coordinates, or None to reset to full frame.
        """
        self._control_overlay.cancel_crop_selection()
        self._clear_follow_camera_state()
        if rect is None:
            self._crop_rect = None
            self._pan_press_pos = None
            self._pan_start_rect = None
            self._is_panning = False
            self._wheel_delta_accum = 0.0
            self._pinch_delta_accum = 0.0
            if self._follow_active_animal:
                self._follow_active_animal = False
                self.follow_active_animal_changed.emit(False)
            self.update()
            return

        normalized = rect.normalized()
        pix = self.pixmap()
        if pix is not None and not pix.isNull():
            clamped = self._clamp_crop_rect(normalized, pix.width(), pix.height())
            if clamped is None:
                self.set_crop_rect(None)
                return
            self._crop_rect = clamped
        else:
            self._crop_rect = normalized
        self.update()

    def reset_crop(self) -> None:
        """Reset the zoomed/cropped viewport back to the full video frame."""
        self.set_crop_rect(None)

    def reset(self, *, preserve_crop: bool = False) -> None:
        """Reset state of frame widget.

        Args:
            preserve_crop: When True, retain the active crop rectangle and auto-follow
                state across the reset (e.g. when switching videos).
        """
        self._control_overlay.cancel_crop_selection()
        self._clear_follow_cache()
        self._scaled_pix_x = 0
        self._scaled_pix_y = 0
        self._scaled_pix_width = 0
        self._scaled_pix_height = 0
        self._pose = None
        self._frame_number = 0
        self._active_identity = 0
        self._pan_press_pos = None
        self._pan_start_rect = None
        self._is_panning = False
        self._wheel_delta_accum = 0.0
        self._pinch_delta_accum = 0.0
        if not preserve_crop:
            self._crop_rect = None
            if self._follow_active_animal:
                self._follow_active_animal = False
                self.follow_active_animal_changed.emit(False)
        self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        self.clear()

    def convert_identity_to_external(self, identity: int) -> str:
        """Convert an internal identity index to an external identity index.

        This is useful when the pose estimation uses external identities so that we can display
        the external identity instead of the internal jabs identity index.
        """
        if self._pose:
            return self._pose.identity_index_to_display(identity)
        return str(identity)

    def set_pose(self, pose: PoseLike | None) -> None:
        """Set the pose estimation for the frame widget.

        Pose is used to annotate the frame, this method muse be called any time the
        a new video is loaded.
        """
        self._pose = pose
        self._clear_follow_cache()
        if self._follow_active_animal and not self.can_follow_active_animal:
            self.follow_active_animal = False

    @property
    def emphasize_active_identity(self) -> bool:
        """Get whether the pose and segmentation overlays emphasize the active identity."""
        return self._emphasize_active_identity

    @emphasize_active_identity.setter
    def emphasize_active_identity(self, enabled: bool) -> None:
        """Set whether the pose and segmentation overlays emphasize the active identity.

        When disabled, every identity is drawn as the active one would be, matching the
        video export, for a viewer with no notion of a selected animal.
        """
        if self._emphasize_active_identity != enabled:
            self._emphasize_active_identity = enabled
            if self._follow_active_animal and not self.can_follow_active_animal:
                self.follow_active_animal = False
            self.update()

    def identity_anchor(self, identity: int) -> Point | None:
        """Return the point an identity's labels attach to on the current frame.

        The segmentation center of mass, falling back to the convex hull centroid (see
        :func:`~jabs.core.utils.pose_util.identity_anchor_at`). Several overlays ask
        for the same anchors on every paint, so they are kept for the current frame and
        recomputed once the frame or the pose changes.

        Args:
            identity: Identity index.

        Returns:
            The anchor in image coordinates, or None when there is no pose or the
            identity has neither segmentation nor a convex hull on the current frame.
        """
        if self._pose is None:
            return None
        cached_pose, cached_frame = self._anchor_cache_key or (None, None)
        if cached_pose is not self._pose or cached_frame != self._frame_number:
            self._anchor_cache_key = (self._pose, self._frame_number)
            self._anchor_cache = {}
        if identity not in self._anchor_cache:
            self._anchor_cache[identity] = identity_anchor_at(
                self._pose, identity, self._frame_number
            )
        return self._anchor_cache[identity]

    def is_drawn_active(self, identity: int) -> bool:
        """Return whether an identity's overlays are drawn as the active identity's."""
        return not self._emphasize_active_identity or identity == self._active_identity

    def set_active_identity(self, identity: int) -> None:
        """Set the active identity for the frame widget.

        This identity will be highlighted in the frame. Repaints, because the pose,
        label, segmentation, track and closest-animal overlays all draw the active
        identity differently - before those moved out of the decoder, the repaint came
        from the frame being decoded again.

        When the viewport is cropped and active-identity emphasis is enabled, switching
        to a different animal also re-centers the crop rectangle on the newly selected
        animal while preserving the current crop size (without changing the auto-follow
        toggle state).
        """
        identity_changed = self._active_identity != identity
        if not identity_changed and not self._follow_active_animal:
            return
        self._active_identity = identity
        if identity_changed:
            self._clear_follow_camera_state()
        if (
            self._crop_rect is not None
            and self._emphasize_active_identity
            and (identity_changed or self._follow_active_animal)
        ):
            self._center_crop_on_active_animal(snap=identity_changed)
        self.update()

    @property
    def label_color_lut(self) -> npt.NDArray[np.uint8] | None:
        """Return the per-class RGBA color LUT used by the label overlay, or None for binary mode."""
        return self._label_color_lut

    def set_label_color_lut(self, lut: npt.NDArray[np.uint8] | None) -> None:
        """Set the color LUT for label overlay rendering.

        When set, the label overlay treats each label value as a LUT index and
        looks up its RGBA color directly, enabling multi-class coloring. When
        ``None``, the overlay falls back to the hardcoded binary color scheme.

        Args:
            lut: RGBA array of shape ``(N, 4)`` dtype ``uint8``, or ``None`` to
                restore binary-mode coloring.
        """
        self._label_color_lut = lut
        self.update()

    def set_label_overlay(
        self,
        manual_labels: list[np.ndarray] | None = None,
        predicted_labels: list[np.ndarray] | None = None,
    ) -> None:
        """set label values to use for overlaying on the frame.

        Labels are used to indicate the behavior or not behavior label or prediction for
        each identity. The overlay draws a marker for each source it is given, so passing
        both shows the manual label and the prediction side by side.

        Args:
            manual_labels: list of manual label arrays, one for each identity, or None to
                omit the manual label marker.
            predicted_labels: list of prediction arrays, one for each identity, or None to
                omit the prediction marker.

        Notes:
            Each array should contain one value for each frame in the video for the given
            identity, and each list must match the sorted order of identities.
        """
        self._manual_labels = manual_labels
        self._predicted_labels = predicted_labels

    def _clear_follow_camera_state(self) -> None:
        """Reset transient Auto-Follow camera center and frame tracking state."""
        self._follow_cam_center = None
        self._last_follow_frame = None

    def _clear_follow_cache(self) -> None:
        """Clear the per-pose caches (follow tracks, label anchors) and camera state."""
        self._follow_track_cache.clear()
        # the anchor cache key holds the pose, which must not outlive the widget's use
        self._anchor_cache_key = None
        self._anchor_cache = {}
        self._clear_follow_camera_state()

    def _get_stabilized_follow_track(self, identity: int) -> npt.NDArray[np.float64] | None:
        """Return the cached stabilized follow track for identity, building on miss."""
        if self._pose is None or identity not in self._pose.identities:
            return None
        if identity in self._follow_track_cache:
            track = self._follow_track_cache.pop(identity)
            self._follow_track_cache[identity] = track
            return track

        track = build_stabilized_follow_track(self._pose, identity)
        if len(self._follow_track_cache) >= MAX_CACHED_FOLLOW_TRACKS:
            oldest_key = next(iter(self._follow_track_cache))
            self._follow_track_cache.pop(oldest_key)
        self._follow_track_cache[identity] = track
        return track

    def _get_active_animal_centroid(self) -> tuple[float, float] | None:
        """Return the active animal's stabilized center for the current frame, or None."""
        if self._active_identity is None:
            return None
        track = self._get_stabilized_follow_track(self._active_identity)
        if track is None or self._frame_number < 0 or self._frame_number >= len(track):
            return None
        x, y = track[self._frame_number]
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return float(x), float(y)

    def _center_crop_on_active_animal(
        self, img_w: int | None = None, img_h: int | None = None, *, snap: bool = True
    ) -> None:
        """Update the active crop rectangle toward the active animal while preserving size."""
        if self._crop_rect is None:
            return
        if img_w is None or img_h is None:
            pix = self.pixmap()
            if pix is None or pix.isNull():
                return
            img_w, img_h = pix.width(), pix.height()
        if img_w <= 0 or img_h <= 0:
            return
        target = self._get_active_animal_centroid()
        if target is None:
            return

        w, h = self._crop_rect.width(), self._crop_rect.height()
        should_snap = (
            snap
            or self._follow_cam_center is None
            or self._last_follow_frame is None
            or abs(self._frame_number - self._last_follow_frame) > SEEK_SNAP_FRAME_GAP
        )
        cam_x, cam_y = compute_follow_camera_center(
            target=target,
            current_center=self._follow_cam_center,
            crop_width=w,
            crop_height=h,
            img_width=img_w,
            img_height=img_h,
            snap=should_snap,
        )
        self._follow_cam_center = (cam_x, cam_y)
        self._last_follow_frame = self._frame_number
        new_x = max(0, min(round(cam_x - w / 2.0), img_w - w))
        new_y = max(0, min(round(cam_y - h / 2.0), img_h - h))
        self._crop_rect = QtCore.QRect(new_x, new_y, w, h)

    def setPixmap(self, pixmap: QtGui.QPixmap) -> None:
        """Set the displayed pixmap, clamping any active crop to the new dimensions."""
        if self._crop_rect is not None and not pixmap.isNull():
            clamped = self._clamp_crop_rect(self._crop_rect, pixmap.width(), pixmap.height())
            if clamped is None:
                self._crop_rect = None
                self._clear_follow_camera_state()
                if self._follow_active_animal:
                    self._follow_active_animal = False
                    self.follow_active_animal_changed.emit(False)
            else:
                self._crop_rect = clamped
        super().setPixmap(pixmap)

    def update_frame(self, frame: QtGui.QImage, frame_number: int) -> None:
        """Update the frame displayed in the widget."""
        self._frame_number = frame_number
        if self._crop_rect is not None and not frame.isNull():
            clamped = self._clamp_crop_rect(self._crop_rect, frame.width(), frame.height())
            if clamped is None:
                self.set_crop_rect(None)
            else:
                self._crop_rect = clamped
                if self._follow_active_animal:
                    self._center_crop_on_active_animal(frame.width(), frame.height(), snap=False)
        self.setPixmap(QtGui.QPixmap.fromImage(frame))

    def _point_in_scaled_pixmap(self, point: QtCore.QPoint) -> bool:
        """Return whether a widget-coordinate point lies inside the scaled video pixmap."""
        return (
            self._scaled_pix_x <= point.x() < self._scaled_pix_x + self._scaled_pix_width
            and self._scaled_pix_y <= point.y() < self._scaled_pix_y + self._scaled_pix_height
        )

    def _update_cursor(self, pos: QtCore.QPoint | None) -> None:
        """Synchronize the widget cursor shape with the active viewport/overlay state."""
        if self._is_panning:
            self.setCursor(QtCore.Qt.CursorShape.ClosedHandCursor)
        elif (
            self._control_overlay.is_selecting_crop
            and pos is not None
            and self._point_in_scaled_pixmap(pos)
        ):
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
        elif pos is not None and self._control_overlay.is_over_control(pos):
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
        elif self.is_cropped and pos is not None and self._point_in_scaled_pixmap(pos):
            self.setCursor(QtCore.Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)

    def widget_to_image_coords(self, x: int, y: int) -> tuple[int, int]:
        """Convert widget x, y coordinates to original image coordinates.

        Accounts for image scaling, widget letterboxing, and any active crop rectangle.
        """
        pixmap = self.pixmap()
        if (
            pixmap is not None
            and not pixmap.isNull()
            and self._scaled_pix_width >= 1
            and self._scaled_pix_height >= 1
        ):
            src = (
                self._crop_rect
                if self._crop_rect is not None
                else QtCore.QRect(0, 0, pixmap.width(), pixmap.height())
            )
            img_x = src.left() + (x - self._scaled_pix_x) * (src.width() / self._scaled_pix_width)
            img_y = src.top() + (y - self._scaled_pix_y) * (src.height() / self._scaled_pix_height)
            return round(img_x), round(img_y)

        return x, y

    def image_to_widget_coords(self, pix_x: int, pix_y: int) -> tuple[int, int]:
        """Convert true image coordinates to FrameWidget (QLabel) coordinates

        Accounts for scaling and centering to fit image in FrameWidget.

        Args:
            pix_x (int): x coordinate in pixmap coordinates
            pix_y (int): y coordinate in pixmap coordinates

        Returns:
            tuple[int, int]: x, y coordinates in FrameWidget coordinates
        """
        pixmap = self.pixmap()
        if pixmap is not None and self._scaled_pix_width >= 1 and self._scaled_pix_height >= 1:
            # Scale pixmap coordinates to scaled pixmap size
            x = pix_x * self._scaled_pix_width / pixmap.width()
            y = pix_y * self._scaled_pix_height / pixmap.height()

            # Offset by the scaled pixmap's position in the widget
            x += self._scaled_pix_x
            y += self._scaled_pix_y
            return int(x), int(y)
        return pix_x, pix_y

    def image_to_widget_coords_cropped(
        self, img_x: int, img_y: int, crop_rect: QtCore.QRect
    ) -> tuple[int, int] | None:
        """
        Convert image coordinates to widget coordinates within a cropped region.

        Args:
            img_x (int): X coordinate in image space.
            img_y (int): Y coordinate in image space.
            crop_rect (QtCore.QRect): Cropped rectangle region in image coordinates.

        Returns:
            tuple[int, int] | None: Widget coordinates if inside crop_rect, otherwise None.
        """
        # Only draw overlays if inside crop_rect
        if not crop_rect.contains(img_x, img_y):
            return None

        # Translate image coordinates to cropped region
        x = img_x - crop_rect.left()
        y = img_y - crop_rect.top()

        # Scale to widget coordinates
        pixmap_width = crop_rect.width()
        pixmap_height = crop_rect.height()
        if self._scaled_pix_width >= 1 and self._scaled_pix_height >= 1:
            x = x * self._scaled_pix_width / pixmap_width
            y = y * self._scaled_pix_height / pixmap_height
            x += self._scaled_pix_x
            y += self._scaled_pix_y
            return int(x), int(y)
        return None

    def sizeHint(self) -> QtCore.QSize:
        """Override QLabel.sizeHint to give an initial starting size."""
        return QtCore.QSize(1024, 1024)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """Handles the paint event for the widget and draws all overlays.

        Will handle cropping and scaling of the pixmap before drawing it.

        Args:
            event (QtGui.QPaintEvent): The paint event containing region to be updated.
        """
        if self.pixmap() is None or self.pixmap().isNull():
            return

        size = self.size()
        pix = self.pixmap()

        # Step 1: Resolve and apply crop before brightness/contrast so zoomed pans only process
        # the visible region rather than the full 4K frame.
        crop_rect = (
            self._clamp_crop_rect(self._crop_rect, pix.width(), pix.height())
            if self._crop_rect is not None
            else None
        )
        if crop_rect is not None:
            pix = pix.copy(crop_rect)
        else:
            crop_rect = QtCore.QRect(0, 0, pix.width(), pix.height())

        pix = self._adjust_brightness_contrast(pix)

        # Step 2: Scale cropped pixmap to widget size
        scaled_pix = pix.scaled(
            size,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        point = QtCore.QPoint(
            (size.width() - scaled_pix.width()) // 2,
            (size.height() - scaled_pix.height()) // 2,
        )

        self._scaled_pix_x = point.x()
        self._scaled_pix_y = point.y()
        self._scaled_pix_width = scaled_pix.width()
        self._scaled_pix_height = scaled_pix.height()

        # Step 3: Draw the scaled pixmap in the center of the widget
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
            painter.drawPixmap(point, scaled_pix)

            # Step 4: Draw overlays in widget coordinates, but only if inside crop_rect
            for overlay in self.overlays:
                overlay.paint(painter, crop_rect)
        finally:
            painter.end()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """Handle mouse move events for viewport panning and overlay hover interaction.

        Args:
            event (QtGui.QMouseEvent): The mouse move event.
        """
        pos = event.position().toPoint()
        if self._pan_press_pos is not None:
            if not (event.buttons() & QtCore.Qt.MouseButton.LeftButton):
                self._pan_press_pos = None
                self._pan_start_rect = None
                self._is_panning = False
            elif self._pan_start_rect is not None:
                if (
                    not self._is_panning
                    and (pos - self._pan_press_pos).manhattanLength()
                    >= QtWidgets.QApplication.startDragDistance()
                ):
                    self._is_panning = True
                    if self._follow_active_animal:
                        self.follow_active_animal = False

                if self._is_panning:
                    pix = self.pixmap()
                    if (
                        pix is not None
                        and not pix.isNull()
                        and self._scaled_pix_width >= 1
                        and self._scaled_pix_height >= 1
                    ):
                        dx_w = pos.x() - self._pan_press_pos.x()
                        dy_w = pos.y() - self._pan_press_pos.y()
                        dx_img = round(
                            dx_w * self._pan_start_rect.width() / self._scaled_pix_width
                        )
                        dy_img = round(
                            dy_w * self._pan_start_rect.height() / self._scaled_pix_height
                        )
                        w, h = self._pan_start_rect.width(), self._pan_start_rect.height()
                        new_x = max(0, min(self._pan_start_rect.x() - dx_img, pix.width() - w))
                        new_y = max(0, min(self._pan_start_rect.y() - dy_img, pix.height() - h))
                        self._crop_rect = QtCore.QRect(new_x, new_y, w, h)
                        self.update()
                    self._update_cursor(pos)
                    return

        super().mouseMoveEvent(event)
        for overlay in self.overlays:
            overlay.handle_mouse_move(event)
        self._update_cursor(pos)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        """Handle leave events and reset hover/cursor state across overlays.

        Args:
            event (QtCore.QEvent): The leave event.
        """
        super().leaveEvent(event)
        for overlay in self.overlays:
            overlay.handle_leave(event)
        if not self._is_panning:
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            self.setToolTip("")

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Handle mouse press events for overlays, cropped panning, and click selection.

        Args:
            event (QtGui.QMouseEvent): The mouse press event.

        Note:
            Overlays are checked in reverse order (top-most first) to allow overlays drawn on top
            to have priority in handling the event. When cropped and no overlay consumes a left
            button press over the video, panning is armed and `pixmap_clicked` is deferred until
            release so drags pan cleanly without triggering animal selection.
        """
        pos = event.position().toPoint()
        handled = False
        for overlay in reversed(self.overlays):
            if overlay.handle_mouse_press(event):
                handled = True
                break
        if handled:
            self._update_cursor(pos)
            return

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        if self.is_cropped and self._point_in_scaled_pixmap(pos) and self._crop_rect is not None:
            self._pan_press_pos = pos
            self._pan_start_rect = QtCore.QRect(self._crop_rect)
            self._is_panning = False
            return

        if self._point_in_scaled_pixmap(pos):
            pix_x, pix_y = self.widget_to_image_coords(pos.x(), pos.y())
            self.pixmap_clicked.emit({"x": pix_x, "y": pix_y})

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """Handle mouse release events for cropped panning and overlays.

        Args:
            event (QtGui.QMouseEvent): The mouse release event.
        """
        pos = event.position().toPoint()
        if self._pan_press_pos is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
            was_panning = self._is_panning
            press_pos = self._pan_press_pos
            self._pan_press_pos = None
            self._pan_start_rect = None
            self._is_panning = False
            self._update_cursor(pos)
            if not was_panning and self._point_in_scaled_pixmap(press_pos):
                pix_x, pix_y = self.widget_to_image_coords(press_pos.x(), press_pos.y())
                self.pixmap_clicked.emit({"x": pix_x, "y": pix_y})
            return

        super().mouseReleaseEvent(event)
        for overlay in reversed(self.overlays):
            overlay.handle_mouse_release(event)
        self._update_cursor(pos)

    def _apply_zoom_step(
        self, zoom_factor: float, pos: QtCore.QPointF, *, force_step: bool
    ) -> bool:
        """Apply one multiplicative zoom step around ``pos`` (or active animal centroid).

        Returns:
            True if the caller should clear its accumulated gesture/wheel delta, or
            False when waiting for more sub-pixel delta to cross a 2 px step.
        """
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return True

        self._control_overlay.cancel_crop_selection()
        self._pan_press_pos = None
        self._pan_start_rect = None
        self._is_panning = False

        if zoom_factor < 1.0 and not self.is_cropped:
            return True
        if zoom_factor == 1.0:
            return True

        pos_pt = pos.toPoint()
        img_w, img_h = pix.width(), pix.height()
        src = self._crop_rect if self._crop_rect is not None else QtCore.QRect(0, 0, img_w, img_h)
        rel_x = min(1.0, max(0.0, (pos.x() - self._scaled_pix_x) / self._scaled_pix_width))
        rel_y = min(1.0, max(0.0, (pos.y() - self._scaled_pix_y) / self._scaled_pix_height))
        anchor_x = src.left() + rel_x * src.width()
        anchor_y = src.top() + rel_y * src.height()

        min_w = min(MIN_CROP_SIZE, img_w)
        min_h = min(MIN_CROP_SIZE, img_h)

        if zoom_factor > 1.0:
            min_scale = max(min_w / src.width(), min_h / src.height())
            scale = max(1.0 / zoom_factor, min_scale)
            new_w = max(min_w, min(img_w, round(src.width() * scale)))
            new_h = max(min_h, min(img_h, round(src.height() * scale)))
            if new_w == src.width() and new_h == src.height():
                if src.width() <= min_w or src.height() <= min_h:
                    return True
                if not force_step:
                    return False
                new_w = max(min_w, src.width() - 2)
                new_h = max(min_h, round(src.height() * (new_w / src.width())))
        else:
            scale = 1.0 / zoom_factor
            new_w = min(img_w, max(min_w, round(src.width() * scale)))
            new_h = min(img_h, max(min_h, round(src.height() * scale)))
            if new_w == src.width() and new_h == src.height():
                if not force_step:
                    return False
                new_w = min(img_w, src.width() + 2)
                new_h = min(
                    img_h,
                    max(src.height() + 2, round(src.height() * (new_w / src.width()))),
                )
            if (
                new_w >= img_w * self._FULL_FRAME_RESET_RATIO
                and new_h >= img_h * self._FULL_FRAME_RESET_RATIO
            ):
                self.reset_crop()
                self._update_cursor(pos_pt)
                return True

        follow_centroid: tuple[float, float] | None = None
        if self._follow_active_animal:
            follow_centroid = self._get_active_animal_centroid()
            if follow_centroid is not None:
                cx, cy = follow_centroid
            else:
                cx = src.left() + src.width() / 2.0
                cy = src.top() + src.height() / 2.0
            new_x = max(0, min(round(cx - new_w / 2.0), img_w - new_w))
            new_y = max(0, min(round(cy - new_h / 2.0), img_h - new_h))
        else:
            new_x = max(0, min(round(anchor_x - rel_x * new_w), img_w - new_w))
            new_y = max(0, min(round(anchor_y - rel_y * new_h), img_h - new_h))
        self.set_crop_rect(QtCore.QRect(new_x, new_y, new_w, new_h))
        if (
            self._follow_active_animal
            and self._crop_rect is not None
            and follow_centroid is not None
        ):
            self._follow_cam_center = compute_follow_camera_center(
                target=follow_centroid,
                current_center=None,
                crop_width=self._crop_rect.width(),
                crop_height=self._crop_rect.height(),
                img_width=img_w,
                img_height=img_h,
                snap=True,
            )
            self._last_follow_frame = self._frame_number
        self._update_cursor(pos_pt)
        return True

    def _handle_pinch_zoom(self, event: QtGui.QNativeGestureEvent) -> bool:
        """Zoom the cropped viewport from a native trackpad pinch gesture."""
        pix = self.pixmap()
        value = float(event.value())
        pos = event.position()
        pos_pt = pos.toPoint()
        if (
            pix is None
            or pix.isNull()
            or self._scaled_pix_width < 1
            or self._scaled_pix_height < 1
            or not math.isfinite(value)
            or value == 0.0
            or not self._point_in_scaled_pixmap(pos_pt)
        ):
            return False

        self._wheel_delta_accum = 0.0
        if self._pinch_delta_accum * value < 0.0:
            self._pinch_delta_accum = 0.0
        self._pinch_delta_accum += value

        zoom_factor = math.exp(max(-10.0, min(10.0, self._pinch_delta_accum)))
        consumed = self._apply_zoom_step(
            zoom_factor,
            pos,
            force_step=abs(self._pinch_delta_accum) >= self._PINCH_FORCED_STEP_THRESHOLD,
        )
        if consumed:
            self._pinch_delta_accum = 0.0
        event.accept()
        return True

    def event(self, event: QtCore.QEvent) -> bool:
        """Handle native trackpad pinch-to-zoom gestures alongside standard widget events."""
        if event.type() == QtCore.QEvent.Type.NativeGesture and isinstance(
            event, QtGui.QNativeGestureEvent
        ):
            gesture_type = event.gestureType()
            if gesture_type in (
                QtCore.Qt.NativeGestureType.BeginNativeGesture,
                QtCore.Qt.NativeGestureType.EndNativeGesture,
            ):
                self._pinch_delta_accum = 0.0
            elif (
                gesture_type == QtCore.Qt.NativeGestureType.ZoomNativeGesture
                and self._handle_pinch_zoom(event)
            ):
                return True
        return super().event(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """Zoom the viewport in or out around the cursor position using wheel or trackpad."""
        pix = self.pixmap()
        angle_y = event.angleDelta().y()
        pixel_y = event.pixelDelta().y()
        if angle_y != 0:
            delta_y = float(angle_y)
        elif pixel_y != 0:
            delta_y = float(pixel_y) * 2.0
        else:
            delta_y = 0.0
        pos = event.position()
        pos_pt = pos.toPoint()
        if (
            pix is None
            or pix.isNull()
            or self._scaled_pix_width < 1
            or self._scaled_pix_height < 1
            or delta_y == 0.0
            or not self._point_in_scaled_pixmap(pos_pt)
        ):
            super().wheelEvent(event)
            return

        self._pinch_delta_accum = 0.0
        if self._wheel_delta_accum * delta_y < 0.0:
            self._wheel_delta_accum = 0.0
        self._wheel_delta_accum += delta_y

        zoom_factor = self._WHEEL_ZOOM_STEP ** (self._wheel_delta_accum / 120.0)
        consumed = self._apply_zoom_step(
            zoom_factor,
            pos,
            force_step=abs(self._wheel_delta_accum) >= self._WHEEL_FORCED_STEP_THRESHOLD,
        )
        if consumed:
            self._wheel_delta_accum = 0.0
        event.accept()

    def eventFilter(self, obj: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Filters events before they reach the target object and delegates to overlays.

        Args:
            obj (QtCore.QObject): The object that is the target of the event.
            event (QtCore.QEvent): The event to be filtered.

        Returns:
            bool: True if the event should be filtered out, False otherwise.

        Note:
            This method allows overlays to filter out events before they reach the target object.
            If any overlay returns True for event_filter, the event is considered handled.
            Overlays are checked in reverse order to allow the "top-most" overlay to have priority.
        """
        for overlay in reversed(self.overlays):
            # allow any overlay to filter out events
            if overlay.event_filter(obj, event):
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Clear cached follow tracks when the widget closes."""
        self._clear_follow_cache()
        super().closeEvent(event)

    def _on_cropping_changed(self, p1: QtCore.QPoint | None, p2: QtCore.QPoint | None) -> None:
        """Handle cropping changes from the control overlay."""
        if p1 is None or p2 is None or p1 == p2:
            self.reset_crop()
        else:
            self.set_crop_rect(
                QtCore.QRect(
                    min(p1.x(), p2.x()),
                    min(p1.y(), p2.y()),
                    abs(p2.x() - p1.x()),
                    abs(p2.y() - p1.y()),
                )
            )

    def _on_brightness_changed(self, brightness: float) -> None:
        """Handles brightness changes from the control overlay."""
        if self._brightness != brightness:
            self._brightness = brightness
            self.update()

    def _on_contrast_changed(self, contrast: float) -> None:
        """Handles contrast changes from the control overlay."""
        if self._contrast != contrast:
            self._contrast = contrast
            self.update()

    def _adjust_brightness_contrast(self, pixmap: QtGui.QPixmap) -> QtGui.QPixmap:
        """Adjust the brightness of the given pixmap based on the current brightness setting."""
        # use a threshold to avoid unnecessary processing if brightness and contrast are very close to default
        if abs(self._brightness - 1.0) < 0.01 and abs(self._contrast - 1.0) < 0.01:
            return pixmap

        # convert Qt pixmap to numpy array for brightness and contrast manipulation
        img = pixmap.toImage()
        width, height = img.width(), img.height()
        bytes_per_pixel = img.depth() // 8
        bytes_per_line = img.bytesPerLine()

        # Read the full image buffer including any per-row alignment padding bytes.
        # .copy() is required: as_strided bypasses numpy's writeable=False flag, so
        # without it the in-place assignment would write directly into the QImage's
        # internal memory, and the new QImage would alias the same Qt-owned buffer —
        # both leading to undefined behavior and image corruption.
        arr = np.frombuffer(img.bits(), dtype=np.uint8, count=height * bytes_per_line).copy()

        # Use as_strided to create a view that correctly skips any row-padding bytes.
        # Without this, reshaping a flat buffer with count=width*height*bpp incorrectly
        # shifts row boundaries whenever bytesPerLine > width * bytes_per_pixel, causing
        # image corruption at certain window/frame sizes.
        pixel_data = np.lib.stride_tricks.as_strided(
            arr,
            shape=(height, width, bytes_per_pixel),
            strides=(bytes_per_line, bytes_per_pixel, 1),
        )

        # Adjust the RGB channels only, leave alpha channel unchanged.
        # Apply contrast first (scale around midpoint 128), then brightness as an
        # independent additive offset so the two controls do not interact.
        # Cast scalars to float32 so all arithmetic stays in float32 and avoids
        # promoting the entire computation to float64.
        contrast = np.float32(self._contrast)
        offset = np.float32(128.0 + (self._brightness - 1.0) * 128.0)
        pixel_data[..., :3] = np.clip(
            (pixel_data[..., :3].astype(np.float32) - np.float32(128.0)) * contrast + offset,
            0,
            255,
        )

        return QtGui.QPixmap.fromImage(
            QtGui.QImage(arr.data, width, height, bytes_per_line, img.format())
        )
