from unittest.mock import MagicMock

import pytest

from jabs.behavior_search import (
    BehaviorSearchQuery,
    CustomBoutListSearchQuery,
    LabelBehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    PredictionSearchKind,
    SearchHit,
    TimelineAnnotationSearchQuery,
)
from jabs.core.enums import ClassifierMode

# Try to import the functions; if Qt/EGL is not available (e.g., headless CI),
# mark all tests in this module to be skipped
try:
    from PySide6.QtWidgets import QApplication

    import jabs.ui.search_bar_widget as search_bar_module
    from jabs.ui.search_bar_widget import (
        SearchBarWidget,
        _binary_search_with_comparator,
        _compare_file_frame_vs_search_hit,
        _describe_query,
    )

    SKIP_UI_TESTS = False
except ImportError as e:
    # Qt/PySide6 not available (likely headless environment)
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(
    SKIP_UI_TESTS,
    reason=SKIP_REASON if SKIP_UI_TESTS else "",
)


def test_compare_file_frame_vs_search_hit_before():
    """Test that a frame before the hit returns -1."""
    hit = SearchHit(file="video1", identity="0", behavior=None, start_frame=10, end_frame=20)
    key = {"video_name": "video1", "frame_index": 5}
    assert _compare_file_frame_vs_search_hit(key, hit) == -1


def test_compare_file_frame_vs_search_hit_after():
    """Test that a frame after the hit returns 1."""
    hit = SearchHit(file="video1", identity="0", behavior=None, start_frame=10, end_frame=20)
    key = {"video_name": "video1", "frame_index": 25}
    assert _compare_file_frame_vs_search_hit(key, hit) == 1


@pytest.mark.parametrize(
    ("frame_index", "expected"),
    [(9, -1), (10, 0), (15, 0), (20, 0), (21, 1)],
    ids=["just-before", "first-frame", "middle", "last-frame", "just-after"],
)
def test_compare_file_frame_vs_search_hit_overlap(frame_index: int, expected: int) -> None:
    """A frame within the hit returns 0, and both end frames count as within it.

    Args:
        frame_index: Frame to compare against a hit spanning frames 10 to 20.
        expected: Expected comparison result.
    """
    hit = SearchHit(file="video1", identity="0", behavior=None, start_frame=10, end_frame=20)
    key = {"video_name": "video1", "frame_index": frame_index}
    assert _compare_file_frame_vs_search_hit(key, hit) == expected


def test_compare_file_frame_vs_search_hit_different_video():
    """Test that a frame from a different video returns -1 or 1 as appropriate."""
    hit = SearchHit(file="video2", identity="0", behavior=None, start_frame=10, end_frame=20)
    key = {"video_name": "video1", "frame_index": 15}
    assert _compare_file_frame_vs_search_hit(key, hit) == -1
    key = {"video_name": "video3", "frame_index": 15}
    assert _compare_file_frame_vs_search_hit(key, hit) == 1


def test_binary_search_with_comparator_found():
    """Test that binary search finds an existing element."""
    arr = [10, 20, 30, 40]

    def cmp(key, elem):
        return key - elem

    found, idx = _binary_search_with_comparator(arr, 20, cmp)
    assert found == 20
    assert idx == 1


def test_binary_search_with_comparator_not_found():
    """Test that binary search returns correct index for missing element."""
    arr = [10, 20, 30, 40]

    def cmp(key, elem):
        return key - elem

    found, idx = _binary_search_with_comparator(arr, 25, cmp)
    assert found is None
    assert idx == 2


def test_binary_search_with_comparator_empty():
    """Test that binary search on empty list returns index 0."""
    arr = []

    def cmp(key, elem):
        return key - elem

    found, idx = _binary_search_with_comparator(arr, 10, cmp)
    assert found is None
    assert idx == 0


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (TimelineAnnotationSearchQuery(tag=None), "All timeline annotations"),
        (
            TimelineAnnotationSearchQuery(tag="#Shake"),
            "Timeline annotations with tag 'shake'",
        ),
        (
            TimelineAnnotationSearchQuery(
                tags=("#Shake", "SICK"), match_all=False, min_contiguous_frames=5
            ),
            "Timeline annotations with any of tags 'shake', 'sick' "
            "having at least 5 contiguous frames",
        ),
        (
            TimelineAnnotationSearchQuery(
                tags=("shake", "sick"),
                match_all=True,
                min_contiguous_frames=2,
                max_contiguous_frames=10,
            ),
            "Timeline annotations with all of tags 'shake', 'sick' "
            "having 2 to 10 contiguous frames",
        ),
        (
            TimelineAnnotationSearchQuery(tag="shake", max_contiguous_frames=1),
            "Timeline annotations with tag 'shake' having at most 1 contiguous frame",
        ),
        (
            TimelineAnnotationSearchQuery(tag="##shake"),
            "Timeline annotations matching invalid tag",
        ),
        (
            TimelineAnnotationSearchQuery(tags=("shake", ""), match_all=True),
            "Timeline annotations matching invalid tag",
        ),
    ],
    ids=[
        "all-tags",
        "single-tag",
        "multi-any-min-frames",
        "multi-all-frame-range",
        "single-frame-upper-bound",
        "invalid-double-hash",
        "unsatisfiable-match-all",
    ],
)
def test_describe_timeline_annotation_query(
    query: TimelineAnnotationSearchQuery, expected: str
) -> None:
    """_describe_query() formats single-tag and multi-tag timeline queries clearly."""
    assert _describe_query(query) == expected


@pytest.mark.parametrize(
    ("query", "searches"),
    [
        (LabelBehaviorSearchQuery("Walk", negative=True), 2),
        (PredictionBehaviorSearchQuery(PredictionSearchKind.POSITIVE_PREDICTION, "Walk"), 2),
        (TimelineAnnotationSearchQuery(tag="note"), 1),
        (CustomBoutListSearchQuery(), 1),
    ],
    ids=["label", "prediction", "annotation", "custom"],
)
def test_mode_change_repeats_searches_that_depend_on_the_mode(
    monkeypatch: pytest.MonkeyPatch, query: BehaviorSearchQuery, searches: int
) -> None:
    """Only a label or prediction search runs again, and only if the mode has changed."""
    _app = QApplication.instance() or QApplication([])
    search = MagicMock(return_value=[])
    monkeypatch.setattr(search_bar_module, "search_behaviors", search)
    project = MagicMock()
    project.settings_manager.classifier_mode = ClassifierMode.BINARY
    bar = SearchBarWidget()
    bar.update_project(project)
    bar.update_search(query)

    bar.refresh_after_mode_change()
    assert search.call_count == 1

    project.settings_manager.classifier_mode = ClassifierMode.MULTICLASS
    bar.refresh_after_mode_change()
    bar.refresh_after_mode_change()
    assert search.call_count == searches


def test_a_failed_search_clears_the_previous_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hits from before a failed search aren't left on display, and the search is retried."""
    _app = QApplication.instance() or QApplication([])
    hits = [SearchHit("video1", "0", "Walk", 5, 9)]
    search = MagicMock(side_effect=[hits, OSError("truncated file"), hits])
    monkeypatch.setattr(search_bar_module, "search_behaviors", search)
    project = MagicMock()
    project.settings_manager.classifier_mode = ClassifierMode.BINARY
    bar = SearchBarWidget()
    bar.update_project(project)
    emitted: list[list[SearchHit]] = []
    bar.search_results_changed.connect(emitted.append)
    bar.update_search(LabelBehaviorSearchQuery("Walk", positive=True))

    project.settings_manager.classifier_mode = ClassifierMode.MULTICLASS
    with pytest.raises(OSError, match="truncated file"):
        bar.refresh_after_mode_change()
    assert bar.result_count_label.text() == "(Not found)"

    bar.refresh_after_mode_change()
    assert bar.result_count_label.text() == "(1 results)"
    assert emitted == [hits, [], hits]
