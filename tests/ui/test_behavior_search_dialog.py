"""UI and background tag-discovery tests for BehaviorSearchDialog timeline search."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest import mock

import pytest

from jabs.behavior_search import (
    SearchHit,
    TimelineAnnotationSearchQuery,
)

if TYPE_CHECKING:
    from jabs.project import Project
from jabs.core.enums import ClassifierMode
from jabs.io.labels import LabelDocument

from ._fakes import label_document_from_stub

try:
    from PySide6 import QtWidgets

    from jabs.ui.dialogs.behavior_search_dialog import (
        BehaviorSearchDialog,
        GatherTimelineAnnotationTagsThread,
        _SearchMethod,
    )
    from jabs.ui.dialogs.message_dialog import MessageDialog
    from jabs.ui.search_bar_widget import SearchBarWidget

    SKIP_UI_TESTS = False
except ImportError as exc:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {exc}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


def _ensure_qapp() -> QtWidgets.QApplication:
    """Return the active QApplication instance, creating one when needed."""
    app = QtWidgets.QApplication.instance()
    if isinstance(app, QtWidgets.QApplication):
        return app
    return QtWidgets.QApplication([])


def _make_stub_project(annotations_by_video: dict[str, dict[str, object] | None]) -> Project:
    """Build a lightweight stub Project for BehaviorSearchDialog and SearchBarWidget."""
    videos = list(annotations_by_video.keys())
    video_manager = SimpleNamespace(
        videos=videos,
        load_label_document=lambda video: label_document_from_stub(
            video, annotations_by_video.get(video)
        ),
    )
    settings: dict[str, object] = {"behavior": {"Grooming": {}}}
    settings_manager = SimpleNamespace(
        project_settings=settings, classifier_mode=ClassifierMode.BINARY
    )
    return cast(
        "Project",
        SimpleNamespace(
            settings=settings,
            settings_manager=settings_manager,
            video_manager=video_manager,
        ),
    )


def _wait_until_worker_settles(
    dialog: BehaviorSearchDialog, *, timeout_s: float = 2.0
) -> list[str]:
    """Spin the Qt event loop until the dialog's background tag worker finishes."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        if dialog._tag_gather_thread is None:
            break
        time.sleep(0.01)
    return [
        dialog.timeline_anno_tag_combo.itemText(i)
        for i in range(dialog.timeline_anno_tag_combo.count())
    ]


def test_zero_tag_project_disables_picker_and_accepts_all_annotations() -> None:
    """When a project has zero tags, Add Tag... stays disabled and OK accepts all annotations."""
    _ensure_qapp()
    project = _make_stub_project({"vid_empty.mp4": {"annotations": []}})
    dialog = BehaviorSearchDialog(project)
    try:
        items = _wait_until_worker_settles(dialog)
        assert items == ["Add Tag..."]
        assert not dialog.timeline_anno_tag_combo.isEnabled()
        assert (
            dialog.timeline_anno_tag_combo.toolTip()
            == "No timeline annotation tags found in this project"
        )

        dialog.method_combo.setCurrentIndex(int(_SearchMethod.TIMELINE_ANNOTATION))
        dialog.radio_anno_match_all.setChecked(True)
        dialog.validate_and_accept()
        assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
        assert dialog.behavior_search_query == TimelineAnnotationSearchQuery(tag=None)
    finally:
        dialog.close()


def test_dialog_tag_picker_frame_limits_and_search_bar_navigation_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Picker, ANY/ALL modes, 1-frame limits, and SearchBarWidget next/prev work end-to-end."""
    _ensure_qapp()
    warn_spy = mock.Mock()
    monkeypatch.setattr(MessageDialog, "warning", warn_spy)

    project = _make_stub_project(
        {
            "vid_a.mp4": {
                "annotations": [
                    {
                        "start": 5,
                        "end": 5,
                        "tag": "note",
                        "description": "Whole-cage 1-frame #shake bookmark",
                        "identity": None,
                    },
                    {
                        "start": 10,
                        "end": 20,
                        "tag": "Shake",
                        "description": "Mouse also looks #sick",
                        "identity": 1,
                    },
                    {
                        "start": 30,
                        "end": 40,
                        "tag": "note",
                        "description": "Only #shake here",
                        "identity": 0,
                    },
                ]
            }
        }
    )

    dialog = BehaviorSearchDialog(project)
    try:
        items = _wait_until_worker_settles(dialog)
        assert items == ["Add Tag...", "note", "shake", "sick"]
        assert dialog.timeline_anno_tag_combo.isEnabled()

        dialog.method_combo.setCurrentIndex(int(_SearchMethod.TIMELINE_ANNOTATION))
        QtWidgets.QApplication.processEvents()

        # Picking a tag from Add Tag... appends once, resets combo to index 0, and ignores repeats.
        shake_idx = items.index("shake")
        dialog.timeline_anno_tag_combo.setCurrentIndex(shake_idx)
        assert dialog.timeline_anno_tag_combo.currentIndex() == 0
        assert dialog.timeline_anno_tags_edit.text() == "shake"

        dialog.timeline_anno_tag_combo.setCurrentIndex(shake_idx)
        assert dialog.timeline_anno_tags_edit.text() == "shake"
        assert dialog.behavior_search_query == TimelineAnnotationSearchQuery(tag="shake")

        # Add a second tag via the picker and test ANY vs ALL + next/prev navigation.
        sick_idx = items.index("sick")
        dialog.timeline_anno_tag_combo.setCurrentIndex(sick_idx)
        assert dialog.timeline_anno_tags_edit.text() == "shake, sick"

        bar = SearchBarWidget()
        bar.update_project(project)

        any_query = dialog.behavior_search_query
        assert any_query == TimelineAnnotationSearchQuery(
            tags=("shake", "sick"),
            match_all=False,
        )
        bar.update_search(any_query)
        assert bar.text_label.text() == "Timeline annotations with any of tags 'shake', 'sick'"
        assert bar.search_results == [
            SearchHit(file="vid_a.mp4", identity=None, behavior=None, start_frame=5, end_frame=5),
            SearchHit(file="vid_a.mp4", identity="1", behavior=None, start_frame=10, end_frame=20),
            SearchHit(file="vid_a.mp4", identity="0", behavior=None, start_frame=30, end_frame=40),
        ]

        bar.next_button.click()
        assert bar.current_search_hit == bar.search_results[0]
        bar.next_button.click()
        assert bar.current_search_hit == bar.search_results[1]
        bar.prev_button.click()
        assert bar.current_search_hit == bar.search_results[0]

        dialog.radio_anno_match_all.setChecked(True)
        all_query = dialog.behavior_search_query
        assert all_query == TimelineAnnotationSearchQuery(
            tags=("shake", "sick"),
            match_all=True,
        )
        bar.update_search(all_query)
        assert bar.text_label.text() == "Timeline annotations with all of tags 'shake', 'sick'"
        assert bar.search_results == [
            SearchHit(file="vid_a.mp4", identity="1", behavior=None, start_frame=10, end_frame=20),
        ]

        # Test frame-count filter (max=1 for 1-frame bookmarks) and invalid min > max rejection.
        dialog.radio_anno_match_any.setChecked(True)
        dialog.timeline_anno_min_frame_count.setText("10")
        dialog.timeline_anno_max_frame_count.setText("5")
        dialog.validate_and_accept()
        warn_spy.assert_called_once()
        assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)

        dialog.timeline_anno_min_frame_count.setText("")
        dialog.timeline_anno_max_frame_count.setText("1")
        point_query = dialog.behavior_search_query
        bar.update_search(point_query)
        assert bar.text_label.text() == (
            "Timeline annotations with any of tags 'shake', 'sick' "
            "having at most 1 contiguous frame"
        )
        assert bar.search_results == [
            SearchHit(file="vid_a.mp4", identity=None, behavior=None, start_frame=5, end_frame=5),
        ]
    finally:
        dialog.close()


def test_dialog_rejects_invalid_tag_input_with_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid tag characters in the search input warn via MessageDialog and do not accept."""
    _ensure_qapp()
    project = _make_stub_project({"vid_a.mp4": {"annotations": []}})
    warn_spy = mock.Mock()
    monkeypatch.setattr(MessageDialog, "warning", warn_spy)

    dialog = BehaviorSearchDialog(project)
    try:
        dialog.method_combo.setCurrentIndex(int(_SearchMethod.TIMELINE_ANNOTATION))
        dialog.timeline_anno_tags_edit.setText("#shake, bad!tag")
        dialog.validate_and_accept()

        warn_spy.assert_called_once()
        assert dialog.result() != int(QtWidgets.QDialog.DialogCode.Accepted)

        dialog.timeline_anno_tags_edit.setText("#Shake; #SICK")
        dialog.validate_and_accept()
        assert dialog.result() == int(QtWidgets.QDialog.DialogCode.Accepted)
    finally:
        dialog.close()


def test_dialog_close_while_slow_loader_still_blocked_drains_safely() -> None:
    """Closing BehaviorSearchDialog mid-I/O retains the running QThread until run() exits."""
    _ensure_qapp()
    entered_load = threading.Event()
    release_load = threading.Event()

    def slow_load(video: str) -> LabelDocument | None:
        entered_load.set()
        release_load.wait(timeout=2.0)
        return label_document_from_stub(
            video, {"annotations": [{"start": 0, "end": 5, "tag": "shake"}]}
        )

    project = cast(
        "Project",
        SimpleNamespace(
            settings={"behavior": {}},
            settings_manager=SimpleNamespace(project_settings={"behavior": {}}),
            video_manager=SimpleNamespace(
                videos=["vid_1.mp4", "vid_2.mp4"],
                load_label_document=slow_load,
            ),
        ),
    )

    dialog = BehaviorSearchDialog(project)
    assert entered_load.wait(timeout=1.0)

    # Close the dialog BEFORE unblocking slow_load so the QThread is genuinely still running.
    dialog.close()
    QtWidgets.QApplication.processEvents()
    assert dialog._tag_gather_thread is None
    assert len(GatherTimelineAnnotationTagsThread._draining_threads) >= 1

    # Unblock slow_load and verify the retained thread finishes and drains cleanly.
    release_load.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and GatherTimelineAnnotationTagsThread._draining_threads:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.01)
    assert not GatherTimelineAnnotationTagsThread._draining_threads
