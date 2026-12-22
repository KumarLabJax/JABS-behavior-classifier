"""Tests for timeline annotation marks, bottom-edge second ticks, and clickable #tag links."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from jabs.behavior_search import TimelineAnnotationSearchQuery
from jabs.core.enums import ClassifierMode
from jabs.project.timeline_annotations import TimelineAnnotations

try:
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QMouseEvent
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QWidget

    from jabs.ui.behavior_timeline.behavior_timeline_widget import BehaviorTimelineWidget
    from jabs.ui.behavior_timeline.track_widgets.annotation_marks import (
        DEFAULT_MARK_COLOR,
        MIN_DETAIL_MARK_WIDTH_PX,
        detail_mark_rect,
        extract_annotation_marks,
        format_mark_tooltip,
        hit_test_detail_marks,
    )
    from jabs.ui.behavior_timeline.track_widgets.label_detail_bar import LabelDetailBar
    from jabs.ui.behavior_timeline.track_widgets.label_overview_bar import LabelOverviewBar
    from jabs.ui.behavior_timeline.video_annotation_strip import VideoAnnotationStripWidget
    from jabs.ui.dialogs.annotation_info_dialog import (
        AnnotationInfoDialog,
        format_description_with_hashtag_links,
    )
    from jabs.ui.main_window.central_widget import CentralWidget

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


@pytest.fixture(scope="module", autouse=True)
def qapp() -> QApplication:
    """Ensure a QApplication exists for widget tests."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakePose:
    """Minimal PoseLike stub for BehaviorTimelineWidget tests."""

    def __init__(self, num_identities: int = 2, num_frames: int = 300) -> None:
        self.num_identities = num_identities
        self.num_frames = num_frames
        self.identities = list(range(num_identities))

    def identity_index_to_display(self, idx: int) -> str:
        return str(idx)


def _sample_annotations() -> TimelineAnnotations:
    ann = TimelineAnnotations()
    ann.add_annotation(
        TimelineAnnotations.Annotation(
            start=90,
            end=110,
            tag="shake",
            color="#ff0000",
            description="#shake head tremor and looks #sick",
            identity_index=0,
            display_identity="0",
            id="id-animal-0",
        )
    )
    ann.add_annotation(
        TimelineAnnotations.Annotation(
            start=100,
            end=100,
            tag="point",
            color="#00aa00",
            description="single frame note",
            identity_index=1,
            display_identity="1",
            id="id-animal-1",
        )
    )
    ann.add_annotation(
        TimelineAnnotations.Annotation(
            start=95,
            end=105,
            tag="glare",
            color="#0055ff",
            description="whole video #glare artifact",
            identity_index=None,
            display_identity=None,
            id="id-video",
        )
    )
    return ann


def _left_click(widget: QWidget, x: float, y: float) -> QMouseEvent:
    pos = QPointF(x, y)
    event = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        widget.mapToGlobal(pos),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mousePressEvent(event)
    return event


def _left_release(widget: QWidget, x: float, y: float) -> QMouseEvent:
    pos = QPointF(x, y)
    event = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pos,
        widget.mapToGlobal(pos),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mouseReleaseEvent(event)
    return event


def _left_double_click(widget: QWidget, x: float, y: float) -> QMouseEvent:
    pos = QPointF(x, y)
    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        pos,
        widget.mapToGlobal(pos),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mouseDoubleClickEvent(event)
    return event


class TestAnnotationMarksHelpers:
    """Unit tests for annotation mark extraction, geometry, and hit-testing."""

    def test_extract_filters_by_identity_and_preserves_metadata(self) -> None:
        """Marks filter by identity and preserve id, hashtags, and color metadata."""
        annotations = _sample_annotations()

        animal0 = extract_annotation_marks(annotations, identity=0)
        assert len(animal0) == 1
        assert animal0[0].start == 90
        assert animal0[0].end == 110
        assert animal0[0].data["id"] == "id-animal-0"
        assert animal0[0].data["hashtags"] == ("shake", "sick")
        assert animal0[0].color == QColor("#ff0000")

        video_marks = extract_annotation_marks(annotations, identity=None)
        assert len(video_marks) == 1
        assert video_marks[0].data["tag"] == "glare"
        assert video_marks[0].data["identity"] is None

    def test_extract_invalid_color_uses_fallback(self) -> None:
        """Invalid color strings fall back cleanly to DEFAULT_MARK_COLOR."""
        annotations = TimelineAnnotations()
        annotations.add_annotation(
            TimelineAnnotations.Annotation(
                start=10,
                end=12,
                tag="badcolor",
                color="not-a-color",
                identity_index=0,
            )
        )
        marks = extract_annotation_marks(annotations, identity=0)
        assert len(marks) == 1
        assert marks[0].color == DEFAULT_MARK_COLOR

    def test_single_frame_detail_rect_clamped_to_min_width(self) -> None:
        """Single-frame annotations clamp to at least MIN_DETAIL_MARK_WIDTH_PX."""
        rect = detail_mark_rect(
            start=100,
            end=100,
            window_start=0,
            window_frames_total=201,
            frame_width=1.5,
        )
        assert rect is not None
        assert rect.width() >= MIN_DETAIL_MARK_WIDTH_PX

    def test_detail_rect_outside_window_returns_none(self) -> None:
        """Annotations outside the visible sliding window return None."""
        assert (
            detail_mark_rect(
                start=250,
                end=260,
                window_start=0,
                window_frames_total=201,
                frame_width=2.0,
            )
            is None
        )

    def test_hit_test_prefers_topmost_overlapping_mark(self) -> None:
        """Overlapping marks return the topmost drawn mark and respect hit y-bounds."""
        annotations = TimelineAnnotations()
        annotations.add_annotation(
            TimelineAnnotations.Annotation(
                start=90, end=110, tag="alpha", color="#ff0000", identity_index=0, id="a"
            )
        )
        annotations.add_annotation(
            TimelineAnnotations.Annotation(
                start=95, end=105, tag="beta", color="#00ff00", identity_index=0, id="b"
            )
        )
        marks = extract_annotation_marks(annotations, identity=0)
        # Center of frame 100 in a [0..200] window at 2 px/frame is x = 201
        hit = hit_test_detail_marks(
            x=201.0,
            y=3.0,
            marks=marks,
            window_start=0,
            window_frames_total=201,
            frame_width=2.0,
        )
        assert hit is not None
        assert hit.data["tag"] == "beta"

        # Below the clickable top strip returns None
        assert (
            hit_test_detail_marks(
                x=201.0,
                y=20.0,
                marks=marks,
                window_start=0,
                window_frames_total=201,
                frame_width=2.0,
            )
            is None
        )

    def test_format_mark_tooltip_single_and_range(self) -> None:
        """Hover tooltips format single-frame and multi-frame spans clearly."""
        annotations = _sample_annotations()
        animal0 = extract_annotation_marks(annotations, identity=0)[0]
        animal1 = extract_annotation_marks(annotations, identity=1)[0]
        assert "#shake (frames 90-110)" in format_mark_tooltip(animal0)
        assert "#point (frame 100)" in format_mark_tooltip(animal1)


class TestLabelDetailBarTicksAndMarks:
    """Verify bottom-edge 1s ticks and clickable top-edge marks in LabelDetailBar."""

    def test_second_ticks_draw_at_bottom_edge_not_top(self) -> None:
        """One-second ticks paint along the bottom edge rather than the top edge."""
        bar = LabelDetailBar()
        try:
            bar.resize(402, 30)
            bar.set_num_frames(300)
            bar.set_framerate(30)
            bar.set_labels(np.zeros(300, dtype=np.int16), np.ones(300, dtype=np.int16))
            bar.set_current_frame(100)

            image = QImage(bar.size(), QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            bar.render(image)

            # Frame 90 is a multiple of 30; window_start = 0, so slot 90 is at x = floor(90 * 2) = 180
            tick_x = 180
            border_rgb = bar._BORDER_COLOR.rgb()
            # Bottom edge inside border (y = 27) has the 1s tick color
            assert image.pixel(tick_x, 27) == border_rgb
            # Top edge inside border (y = 2) must NOT have the tick color
            assert image.pixel(tick_x, 2) != border_rgb
        finally:
            bar.close()

    def test_annotation_mark_renders_on_top_and_emits_on_click(self) -> None:
        """Top-edge marks render in mark color and emit annotation_clicked on left click."""
        bar = LabelDetailBar()
        try:
            bar.resize(402, 30)
            bar.set_num_frames(300)
            bar.set_framerate(30)
            bar.set_labels(np.zeros(300, dtype=np.int16), np.ones(300, dtype=np.int16))
            bar.set_current_frame(100)

            marks = extract_annotation_marks(_sample_annotations(), identity=0)
            bar.set_annotations(marks)

            # Verify top-edge pixel inside frame 95 (x ~ 190, y = 2) is painted red
            image = QImage(bar.size(), QImage.Format.Format_ARGB32)
            bar.render(image)
            assert image.pixelColor(190, 2) == QColor("#ff0000")

            clicked: list[dict] = []
            bar.annotation_clicked.connect(clicked.append)
            seeks: list[int] = []
            bar.frame_seek_requested.connect(seeks.append)

            # Single-click inside top stripe starts the timer on press until double-click window elapses
            _left_click(bar, 190.0, 3.0)
            assert bar._annotation_click_timer.isActive()
            bar._emit_pending_annotation_click()
            assert len(clicked) == 1
            assert clicked[0]["tag"] == "shake"
            assert clicked[0]["id"] == "id-animal-0"

            # Double-clicking over the same mark cancels the pending annotation click and seeks
            _left_click(bar, 190.0, 3.0)
            assert bar._annotation_click_timer.isActive()
            _left_double_click(bar, 190.0, 3.0)
            assert not bar._annotation_click_timer.isActive()
            assert len(clicked) == 1
            assert len(seeks) == 1

            # Compact bar restricts hit band to painted top stripe (y <= 4)
            bar.compact = True
            assert bar._hit_test_annotation(190.0, 3.0) is not None
            assert bar._hit_test_annotation(190.0, 6.0) is None
            bar.compact = False

            # Click below the top stripe -> does not queue annotation_clicked
            _left_click(bar, 190.0, 22.0)
            assert not bar._annotation_click_timer.isActive()
            assert len(clicked) == 1

            # Hovering sets pointing cursor; leaveEvent resets cursor cleanly
            move_pos = QPointF(190.0, 3.0)
            bar.mouseMoveEvent(
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    move_pos,
                    bar.mapToGlobal(move_pos),
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
            assert bar.cursor().shape() == Qt.CursorShape.PointingHandCursor
            bar.leaveEvent(QEvent(QEvent.Type.Leave))
            assert bar.cursor().shape() != Qt.CursorShape.PointingHandCursor
        finally:
            bar.close()


class TestLabelOverviewBarAnnotations:
    """Verify overview bar draws annotation marks in its top padding."""

    def test_overview_bar_paints_marks_in_top_padding(self) -> None:
        """Overview bar draws annotation marks in its top padding and clears on reset."""
        bar = LabelOverviewBar()
        try:
            bar.resize(300, bar.sizeHint().height())
            bar.set_num_frames(300)
            bar.set_labels(np.zeros(300, dtype=np.int16))
            bar.set_annotations(extract_annotation_marks(_sample_annotations(), identity=0))

            image = QImage(bar.size(), QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            bar.render(image)
            # Frames 90..110 map to x = 90..110 on a 300px wide bar; y = 0 is top padding
            assert image.pixelColor(100, 0) == QColor("#ff0000")

            # Out-of-range marks (>= num_frames) must be skipped rather than clamped to edge
            oob_ann = TimelineAnnotations()
            oob_ann.add_annotation(
                TimelineAnnotations.Annotation(
                    start=400, end=420, tag="oob", color="#00ff00", identity_index=0
                )
            )
            bar.set_annotations(extract_annotation_marks(oob_ann, identity=0))
            image2 = QImage(bar.size(), QImage.Format.Format_ARGB32)
            image2.fill(Qt.GlobalColor.transparent)
            bar.render(image2)
            assert image2.pixelColor(299, 0) != QColor("#00ff00")

            bar.reset()
            assert bar._annotations == []
        finally:
            bar.close()


class TestVideoAnnotationStripAndTimelineIntegration:
    """Verify whole-video strip visibility across view modes and click forwarding."""

    def test_video_strip_visibility_and_predictions_mode(self) -> None:
        """Whole-video strip shows when populated, persists in PREDICTIONS mode, and forwards clicks."""
        timeline = BehaviorTimelineWidget()
        try:
            timeline.resize(500, 200)
            timeline.pose = _FakePose(num_identities=2, num_frames=300)
            timeline.framerate = 30
            timeline.set_classifier_mode(ClassifierMode.BINARY, ["groom"])
            timeline.set_current_frame(100)
            timeline.show()

            # Hidden when there are no whole-video annotations
            assert not timeline._video_annotation_strip.isVisibleTo(timeline)

            annotations = _sample_annotations()
            timeline.set_timeline_annotations(annotations)
            assert timeline._video_annotation_strip.isVisibleTo(timeline)

            # Remains visible in ViewMode.PREDICTIONS when manual bars are hidden
            timeline.view_mode = BehaviorTimelineWidget.ViewMode.PREDICTIONS
            assert timeline._video_annotation_strip.isVisibleTo(timeline)

            # Clicking the whole-video mark forwards annotation_clicked through BehaviorTimelineWidget
            clicked: list[dict] = []
            timeline.annotation_clicked.connect(clicked.append)
            strip = timeline._video_annotation_strip
            x0, bar_width = strip._bar_span()
            center_x = x0 + bar_width / 2.0
            ev = _left_click(strip, center_x, 3.0)
            assert ev.isAccepted()
            assert len(clicked) == 1
            assert clicked[0]["tag"] == "glare"
            assert clicked[0]["identity"] is None

            # Clearing annotations hides the strip again
            timeline.set_timeline_annotations(None)
            assert not timeline._video_annotation_strip.isVisibleTo(timeline)
        finally:
            timeline.close()

    def test_video_strip_standalone_click(self) -> None:
        """Clicking a whole-video mark on VideoAnnotationStripWidget emits its payload."""
        strip = VideoAnnotationStripWidget()
        try:
            strip.resize(402, strip.sizeHint().height())
            strip.set_num_frames(300)
            strip.set_current_frame(100)
            strip.set_annotations(extract_annotation_marks(_sample_annotations(), identity=None))

            clicked: list[dict] = []
            strip.annotation_clicked.connect(clicked.append)
            ev = _left_click(strip, 200.0, 3.0)
            assert ev.isAccepted()
            assert len(clicked) == 1
            assert clicked[0]["id"] == "id-video"

            # Hovering sets pointing cursor; leaveEvent clears it
            move_pos = QPointF(200.0, 3.0)
            strip.mouseMoveEvent(
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    move_pos,
                    strip.mapToGlobal(move_pos),
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
            assert strip.cursor().shape() == Qt.CursorShape.PointingHandCursor
            strip.leaveEvent(QEvent(QEvent.Type.Leave))
            assert strip.cursor().shape() != Qt.CursorShape.PointingHandCursor
        finally:
            strip.close()

    def test_clicking_inactive_animal_mark_in_all_mode_keeps_row_activation_and_double_click_seek(
        self,
    ) -> None:
        """Clicking an inactive animal's mark in All-animals mode still opens details after layout shift.

        Wires ``identity_selected`` to ``active_identity_index`` the same way
        ``CentralWidget`` does in multi-class mode with inactive per-class bars
        collapsed so pressing on animal 1 collapses animal 0's bars and moves
        animal 1's detail bar upward before mouse release.
        """
        timeline = BehaviorTimelineWidget()
        try:
            timeline.resize(600, 400)
            timeline.pose = _FakePose(num_identities=2, num_frames=300)
            timeline.framerate = 30
            timeline.set_classifier_mode(ClassifierMode.MULTICLASS, ["groom", "rear", "sniff"])
            timeline.identity_mode = BehaviorTimelineWidget.IdentityMode.ALL
            timeline.collapse_inactive_per_class_bars = True
            timeline.active_identity_index = 0
            timeline.set_current_frame(100)
            timeline.set_timeline_annotations(_sample_annotations())
            timeline.show()
            QApplication.processEvents()

            clicked_marks: list[dict] = []
            seeks: list[int] = []
            timeline.annotation_clicked.connect(clicked_marks.append)
            timeline.frame_seek_requested.connect(seeks.append)
            # Mirror CentralWidget._select_identity_by_index updating active_identity_index
            timeline.identity_selected.connect(
                lambda idx: setattr(timeline, "active_identity_index", idx)
            )

            bar1 = timeline._label_overview_widgets[1].detail_bar
            bar1_y_before = bar1.mapTo(timeline, QPoint(0, 0)).y()
            center_x = bar1.width() / 2.0

            # Real Qt press propagates to animal 1's row, switching active animal and shifting bar1 up
            press_pos = QPointF(center_x, 3.0)
            press_event = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                press_pos,
                bar1.mapToGlobal(press_pos),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(bar1, press_event)
            QApplication.processEvents()

            assert timeline.active_identity_index == 1
            assert bar1.mapTo(timeline, QPoint(0, 0)).y() < bar1_y_before
            # Even if release lands outside bar1's shifted rect (or never reaches bar1), timer stays active
            _left_release(bar1, center_x, float(bar1.height() + 40))
            assert bar1._annotation_click_timer.isActive()
            bar1._emit_pending_annotation_click()
            assert len(clicked_marks) == 1
            assert clicked_marks[0]["tag"] == "point"
            assert clicked_marks[0]["id"] == "id-animal-1"

            # Double-clicking an inactive animal's mark cancels the pending annotation click even when
            # the layout shift moves a different widget under the second press
            timeline.active_identity_index = 0
            QApplication.processEvents()
            press_event2 = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                press_pos,
                bar1.mapToGlobal(press_pos),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(bar1, press_event2)
            QApplication.processEvents()
            assert timeline.active_identity_index == 1
            assert bar1._annotation_click_timer.isActive()

            # Second press lands on animal 1's row frame after the bar shifted upward
            row1 = next(w for w, i in timeline._widget_to_identity_index.items() if i == 1)
            dbl_pos = QPointF(1.0, 1.0)
            dbl_event = QMouseEvent(
                QEvent.Type.MouseButtonDblClick,
                dbl_pos,
                row1.mapToGlobal(dbl_pos),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(row1, dbl_event)
            assert not bar1._annotation_click_timer.isActive()
            assert len(clicked_marks) == 1
            assert len(seeks) == 1
        finally:
            timeline.close()


class TestAnnotationInfoDialogClickableTags:
    """Verify HTML formatting and clickable #tag links in AnnotationInfoDialog."""

    def test_format_description_links_only_valid_hashtags_and_escapes_html(self) -> None:
        """Description HTML escapes prose and links only valid extracted hashtags."""
        raw = "Mouse #2 <looks> & #Shake #sick- https://example.com/#frag\nnext #ok_tag"
        rendered = format_description_with_hashtag_links(raw)
        assert "&lt;looks&gt; &amp;" in rendered
        assert "Mouse #2" in rendered
        assert 'href="tag:2"' not in rendered
        assert 'href="tag:frag"' not in rendered
        assert '<a href="tag:shake">#Shake</a>' in rendered
        assert '<a href="tag:sick">#sick</a>-' in rendered
        assert '<a href="tag:ok_tag">#ok_tag</a>' in rendered
        assert "<br>" in rendered
        # Non-string descriptions (e.g. externally written JSON numbers/lists) do not raise TypeError
        assert format_description_with_hashtag_links(5) == "5"
        assert format_description_with_hashtag_links(0) == "0"
        assert format_description_with_hashtag_links(["a<b"]) == "[&#x27;a&lt;b&#x27;]"
        assert format_description_with_hashtag_links(None) == ""

    def test_annotation_info_dialog_handles_non_string_description(self) -> None:
        """AnnotationInfoDialog opens cleanly when external JSON stores a non-string description."""
        dialog = AnnotationInfoDialog(
            {
                "start": 10,
                "end": 20,
                "tag": "glare",
                "color": "#0055ff",
                "description": 5,
                "identity": None,
            }
        )
        try:
            label_texts = [lbl.text() for lbl in dialog.findChildren(QLabel)]
            assert "5" in label_texts
        finally:
            dialog.close()

    def test_clicking_tag_link_emits_signal_searches_and_closes(self) -> None:
        """Activating a tag link emits tag_search_requested, triggers search, and closes dialog."""

        class _StubCentralWidget(QWidget):
            def __init__(self) -> None:
                super().__init__()
                self.searched_tags: list[str] = []

            def search_timeline_annotation_tag(self, tag: str) -> None:
                self.searched_tags.append(tag)

        stub = _StubCentralWidget()
        data = {
            "id": "id-1",
            "start": 90,
            "end": 110,
            "tag": "shake",
            "color": "#ff0000",
            "description": "head tremor #sick",
            "hashtags": ("shake", "sick", " #padded ", "bad tag!"),
            "extras": {"hashtags": ["from_extras"]},
            "identity": 0,
            "display_identity": "0",
        }
        dialog = AnnotationInfoDialog(data, parent=stub)
        try:
            # Verify valid extra tags from both hashtags and extras appear, invalid filtered out
            label_texts = [lbl.text() for lbl in dialog.findChildren(QLabel)]
            assert any('href="tag:shake"' in t for t in label_texts)
            assert any('href="tag:sick"' in t for t in label_texts)
            assert any('href="tag:padded"' in t for t in label_texts)
            assert any('href="tag:from_extras"' in t for t in label_texts)
            assert not any("bad tag!" in t for t in label_texts)

            emitted: list[str] = []
            dialog.tag_search_requested.connect(emitted.append)

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(
                    "jabs.ui.dialogs.annotation_info_dialog.find_central_widget",
                    lambda _w: stub,
                )
                dialog._on_tag_link_activated("tag:sick")

            assert emitted == ["sick"]
            assert stub.searched_tags == ["sick"]
            assert dialog.result() == QDialog.DialogCode.Accepted
        finally:
            dialog.close()
            stub.close()

    def test_central_widget_search_timeline_annotation_tag_builds_query(self) -> None:
        """CentralWidget.search_timeline_annotation_tag builds a TimelineAnnotationSearchQuery."""
        cw = CentralWidget.__new__(CentralWidget)
        cw._search_bar_widget = MagicMock()
        cw.search_timeline_annotation_tag("#Shake")
        cw._search_bar_widget.update_search.assert_called_once()
        query = cw._search_bar_widget.update_search.call_args.args[0]
        assert isinstance(query, TimelineAnnotationSearchQuery)
        assert query.tags == ("Shake",)
        assert query.match_all is False
