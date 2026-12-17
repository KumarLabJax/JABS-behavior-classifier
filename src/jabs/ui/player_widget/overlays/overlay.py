from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui
from PySide6.QtCore import QEvent, QObject
from shapely import Point

if TYPE_CHECKING:
    from ..frame_with_overlays import FrameWithOverlaysWidget


class Overlay(QObject):
    """Base class for interactive overlays in the frame widget."""

    _MAX_PRIORITY = 1000  # Maximum priority for painting order

    def __init__(self, parent: "FrameWithOverlaysWidget"):
        super().__init__(parent)
        self._parent = parent  # Reference to the parent frame widget
        self._priority = 0  # Default priority for painting order
        self._enabled = True  # Flag to enable or disable the overlay

    @property
    def parent(self) -> "FrameWithOverlaysWidget":
        """Returns the parent frame widget."""
        return self._parent

    @property
    def priority(self) -> int:
        """Returns the priority of the overlay for painting order."""
        return self._priority

    @property
    def enabled(self) -> bool:
        """Returns whether the overlay is enabled."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        """Sets whether the overlay is enabled."""
        self._enabled = value

    def paint(self, painter: QtGui.QPainter, crop_rect: QtCore.QRect) -> None:
        """Paints the overlay on the parent widget."""
        pass

    def handle_mouse_press(self, event: QtGui.QMouseEvent) -> None:
        """Handles mouse press events on the overlay."""
        pass

    def handle_mouse_move(self, event: QtGui.QMouseEvent) -> None:
        """Handles mouse move events on the overlay."""
        pass

    def handle_mouse_release(self, event: QtGui.QMouseEvent) -> None:
        """Handles mouse release events on the overlay."""
        pass

    def event_filter(self, obj: QObject, event: QEvent) -> bool:
        """Filters events for the overlay."""
        return False

    def handle_leave(self, event: QEvent) -> None:
        """Handles leave events for the overlay."""
        pass

    def get_centroid(self, identity: int) -> Point | None:
        """Get the point the given identity's labels attach to in the current frame.

        The center of mass of the identity's largest segmentation blob, or the centroid
        of its keypoint convex hull when it has no segmentation on the frame.

        Args:
            identity (int): The identity index to get the anchor point for.

        Returns:
            Point | None: The anchor point or None if the identity has neither
                segmentation nor a convex hull in the current frame.
        """
        return self.parent.identity_anchor(identity)
