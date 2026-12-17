"""Tests for the per-frame label anchor cache of FrameWithOverlaysWidget."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest import mock

import pytest
from shapely import Point

try:
    from PySide6 import QtCore, QtGui
    from PySide6.QtWidgets import QApplication

    from jabs.ui.player_widget import frame_with_overlays
    from jabs.ui.player_widget.frame_with_overlays import FrameWithOverlaysWidget

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as exc:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {exc}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


@pytest.fixture(scope="module", autouse=True)
def qapp() -> Iterator[QApplication]:
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _frame() -> QtGui.QImage:
    """Return a small solid frame."""
    img = QtGui.QImage(100, 100, QtGui.QImage.Format.Format_RGB888)
    img.fill(QtGui.QColor(0, 0, 0))
    return img


@pytest.fixture
def widget() -> Iterator[FrameWithOverlaysWidget]:
    """Return a frame widget, closed after the test."""
    w = FrameWithOverlaysWidget()
    yield w
    w.close()
    w.deleteLater()
    QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.fixture
def anchor_spy(monkeypatch: pytest.MonkeyPatch) -> mock.Mock:
    """Replace the anchor computation with a spy returning a point per call."""
    spy = mock.Mock(side_effect=lambda pose, identity, frame: Point(identity, frame))
    monkeypatch.setattr(frame_with_overlays, "identity_anchor_at", spy)
    return spy


def test_identity_anchor_without_pose_is_none(
    widget: FrameWithOverlaysWidget, anchor_spy: mock.Mock
) -> None:
    """No pose means no anchor, and nothing is computed."""
    assert widget.identity_anchor(0) is None
    anchor_spy.assert_not_called()


def test_identity_anchor_is_computed_once_per_frame(
    widget: FrameWithOverlaysWidget, anchor_spy: mock.Mock
) -> None:
    """Repeated lookups on the same frame reuse the first computation."""
    pose = SimpleNamespace()
    widget.set_pose(pose)
    widget.update_frame(_frame(), 3)

    first = widget.identity_anchor(1)
    assert widget.identity_anchor(1) is first
    assert (first.x, first.y) == (1, 3)
    widget.identity_anchor(2)

    assert anchor_spy.call_args_list == [mock.call(pose, 1, 3), mock.call(pose, 2, 3)]


def test_identity_anchor_recomputed_when_frame_changes(
    widget: FrameWithOverlaysWidget, anchor_spy: mock.Mock
) -> None:
    """A new frame number discards the previous frame's anchors."""
    widget.set_pose(SimpleNamespace())
    widget.update_frame(_frame(), 3)
    widget.identity_anchor(0)
    widget.update_frame(_frame(), 4)

    anchor = widget.identity_anchor(0)

    assert (anchor.x, anchor.y) == (0, 4)
    assert anchor_spy.call_count == 2


def test_identity_anchor_recomputed_when_pose_changes(
    widget: FrameWithOverlaysWidget, anchor_spy: mock.Mock
) -> None:
    """A different pose on the same frame number discards the cached anchors."""
    widget.set_pose(SimpleNamespace())
    widget.update_frame(_frame(), 3)
    widget.identity_anchor(0)
    new_pose = SimpleNamespace()
    widget.set_pose(new_pose)

    widget.identity_anchor(0)

    assert anchor_spy.call_args_list[-1] == mock.call(new_pose, 0, 3)
    assert anchor_spy.call_count == 2


class _Pose:
    """A pose stand-in that can be weakly referenced, unlike ``SimpleNamespace``."""


@pytest.mark.parametrize(
    "release",
    [lambda w: w.set_pose(None), lambda w: w.reset()],
    ids=["set_pose-none", "reset"],
)
def test_identity_anchor_cache_lets_go_of_the_pose(
    widget: FrameWithOverlaysWidget,
    anchor_spy: mock.Mock,
    release: Callable[[FrameWithOverlaysWidget], None],
) -> None:
    """Once the widget drops its pose, the anchor cache does not keep it alive."""
    pose = _Pose()
    widget.set_pose(pose)
    widget.update_frame(_frame(), 3)
    widget.identity_anchor(0)
    pose_ref = weakref.ref(pose)

    release(widget)
    anchor_spy.reset_mock()  # the spy's recorded calls hold the pose too
    del pose
    gc.collect()

    assert pose_ref() is None
