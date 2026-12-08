"""Video player settings group for the JABS preferences dialog."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QSizePolicy, QWidget

from ..constants import KEEP_CROP_ON_VIDEO_CHANGE_KEY
from .settings_group import SettingsGroup

logger = logging.getLogger(__name__)


def _coerce_bool(value: object, *, default: bool = True) -> bool:
    """Coerce a QSettings value (bool or INI-serialized string) to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
        return default
    if value is None:
        return default
    return bool(value)


class VideoPlayerSettingsGroup(SettingsGroup):
    """Settings group for JABS Video Player viewport behavior."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the video player settings group.

        Args:
            parent: Parent widget for this settings group.
        """
        super().__init__("Video Player", parent)

    def _create_controls(self) -> None:
        """Create the video player settings controls."""
        self._keep_crop_on_video_change: QCheckBox = QCheckBox(self)
        self._keep_crop_on_video_change.setChecked(True)
        self._keep_crop_on_video_change.setToolTip(
            "Keep the current zoomed/cropped viewport when switching to another video"
        )
        self.add_control_row(
            "Keep zoom/crop when switching videos:",
            self._keep_crop_on_video_change,
        )

    def _create_documentation(self) -> QLabel:
        """Create help documentation for video player settings."""
        help_label = QLabel(self)
        help_label.setTextFormat(Qt.TextFormat.RichText)
        help_label.setWordWrap(True)
        help_label.setText(
            """
            <h3>Zoomed Viewport Persistence</h3>
            <p>When <b>Keep zoom/crop when switching videos</b> is enabled (the default),
            switching to another video in the project keeps your current zoom/crop region,
            clamped cleanly to the new video's frame dimensions if resolutions differ.</p>

            <p>Disable this option to reset the viewport back to the full uncropped frame
            every time a new video is loaded.</p>

            <p>You can zoom directly with the mouse scroll wheel, two-finger scroll, or
            trackpad pinch, and click and drag to pan the viewport even while the video is
            playing. When zoomed, click the <b>Follow active animal</b> crosshair badge to
            follow the selected mouse automatically (smoothing pose jitter, holding steady on
            small in-place movements, and re-centering immediately on timeline seeks or animal
            switches).</p>
            """
        )
        help_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        return help_label

    def get_values(self) -> dict[str, bool]:
        """Get current video player settings values.

        Returns:
            Dictionary mapping setting keys to their current values.
        """
        return {
            KEEP_CROP_ON_VIDEO_CHANGE_KEY: self._keep_crop_on_video_change.isChecked(),
        }

    def set_values(self, values: Mapping[str, object]) -> None:
        """Load setting values from mapping.

        Args:
            values: Mapping with setting names and values to apply.
        """
        raw_value = values.get(KEEP_CROP_ON_VIDEO_CHANGE_KEY, True)
        self._keep_crop_on_video_change.setChecked(_coerce_bool(raw_value, default=True))
