"""Tests for the player's dynamic object overlay."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

try:
    from PySide6 import QtCore
    from PySide6.QtWidgets import QApplication

    from jabs.ui.player_widget.frame_with_overlays import FrameWithOverlaysWidget
    from jabs.ui.player_widget.overlays import dynamic_object_overlay as overlay_module
    from jabs.ui.player_widget.overlays.dynamic_object_overlay import DynamicObjectOverlay

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)

BOLI = object()


@pytest.fixture(scope="module", autouse=True)
def qapp():
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _overlay(names: set[str], dynamic_objects: dict) -> "DynamicObjectOverlay":
    """A DynamicObjectOverlay on a stand-in frame widget, with a stub pose."""
    parent = SimpleNamespace(
        pixmap=lambda: SimpleNamespace(isNull=lambda: False),
        pose=SimpleNamespace(dynamic_objects=dynamic_objects),
        current_frame=7,
        scaled_pix_width=800,
        image_to_widget_coords_cropped=lambda x, y, rect: (int(x), int(y)),
    )
    overlay = DynamicObjectOverlay.__new__(DynamicObjectOverlay)
    overlay._parent = parent
    overlay._priority = 0
    overlay._enabled = True
    overlay.names = names
    return overlay


def _paint(overlay: "DynamicObjectOverlay") -> None:
    overlay.paint(MagicMock(), QtCore.QRect(0, 0, 800, 800))


def test_dynamic_objects_are_drawn_over_the_landmarks_and_under_the_pose() -> None:
    """Boli lie on the arena floor, so the animals' skeletons are drawn over them."""
    names = [type(overlay).__name__ for overlay in FrameWithOverlaysWidget().overlays]

    assert names.index("LandmarkOverlay") < names.index("DynamicObjectOverlay")
    assert names.index("DynamicObjectOverlay") < names.index("PoseOverlay")


def test_nothing_is_drawn_by_default(monkeypatch) -> None:
    """The overlay starts with no objects chosen, so the labeling GUI is unaffected."""
    draw = MagicMock()
    monkeypatch.setattr(overlay_module, "draw_dynamic_object", draw)

    widget = FrameWithOverlaysWidget()

    assert widget.dynamic_objects_drawn == frozenset()
    _paint(_overlay(set(), {"fecal_boli": BOLI}))
    draw.assert_not_called()


def test_only_chosen_objects_the_pose_file_records_are_drawn(monkeypatch) -> None:
    """A name the pose file does not record, carried over from another file, is skipped."""
    draw = MagicMock()
    monkeypatch.setattr(overlay_module, "draw_dynamic_object", draw)

    _paint(_overlay({"fecal_boli", "other"}, {"fecal_boli": BOLI, "unchosen": object()}))

    draw.assert_called_once()
    _painter, dynamic_object, frame = draw.call_args.args
    assert dynamic_object is BOLI
    assert frame == 7
