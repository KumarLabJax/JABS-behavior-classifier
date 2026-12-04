"""On-screen overlay for the dynamic objects, such as fecal boli, a pose file records."""

from collections.abc import Set
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui

from jabs.overlay_drawing import (
    DYNAMIC_OBJECT_LINE_WIDTH,
    DYNAMIC_OBJECT_RADIUS,
    draw_dynamic_object,
)

from .overlay import Overlay

if TYPE_CHECKING:
    from ..frame_with_overlays import FrameWithOverlaysWidget


class DynamicObjectOverlay(Overlay):
    """Overlay showing the dynamic objects a pose file records.

    Draws only the objects named in :attr:`names`, none by default, and skips any name
    the pose file does not record.
    """

    def __init__(self, parent: "FrameWithOverlaysWidget") -> None:
        super().__init__(parent)
        self._names: frozenset[str] = frozenset()

    @property
    def names(self) -> frozenset[str]:
        """Names of the dynamic objects to draw, e.g. ``"fecal_boli"``."""
        return self._names

    @names.setter
    def names(self, names: Set[str]) -> None:
        """Set the names of the dynamic objects to draw."""
        self._names = frozenset(names)

    def paint(self, painter: QtGui.QPainter, crop_rect: QtCore.QRect) -> None:
        """Paint the chosen dynamic objects as of the current frame.

        Args:
            painter: The painter used to draw on the widget.
            crop_rect: The rectangle defining the cropped area of the frame.
        """
        if (
            not self._enabled
            or not self._names
            or self.parent.pixmap().isNull()
            or self.parent.pose is None
        ):
            return

        zoom = self.parent.scaled_pix_width / max(crop_rect.width(), 1)
        dynamic_objects = self.parent.pose.dynamic_objects
        for name in sorted(self._names & dynamic_objects.keys()):
            draw_dynamic_object(
                painter,
                dynamic_objects[name],
                self.parent.current_frame,
                to_output=lambda x, y: self.parent.image_to_widget_coords_cropped(x, y, crop_rect),
                radius=max(1, round(DYNAMIC_OBJECT_RADIUS * zoom)),
                line_width=max(1, round(DYNAMIC_OBJECT_LINE_WIDTH * zoom)),
            )
