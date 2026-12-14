"""Which bouts BALE's triage queue shows, in what order, and its tab counts."""

from types import SimpleNamespace

import numpy as np
import pytest

from jabs.bale.models import BoutRecord
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.ui.bale.triage_queue import (
    backdrop_enabled,
    bout_in_queue_tab,
    bout_matches_search_query,
    is_backdrop_bout,
    matches_selection_filter,
    mode_eligible_indices,
    queue_indices,
    queue_tab_counts,
)

NO_IDS: frozenset[int] = frozenset()


def _bout(
    bout_id: int,
    source: str = "labeled",
    *,
    behavior: str = "Grooming",
    class_name: str = "Grooming",
    is_positive: bool = True,
    origin_source: str | None = None,
    origin_behavior: str = "",
    is_label_halo: bool = False,
    video: str = "cage_1_video.mp4",
    identity: int = 0,
) -> BoutRecord:
    """Build one bout with the fields the queue functions read."""
    rec = BoutRecord(
        bout_id=bout_id,
        source=source,
        video=video,
        identity=identity,
        behavior=behavior,
        class_name=class_name,
        is_positive=is_positive,
        start_frame=0,
        end_frame=9,
        duration_frames=10,
        is_label_halo=is_label_halo,
    )
    if origin_source is not None:
        rec.origin_source = origin_source
    if origin_behavior:
        rec.origin_behavior = origin_behavior
    return rec


def _eligible(records: list[BoutRecord], mode: str, **kwargs: object) -> list[int]:
    """Call ``mode_eligible_indices`` with defaults for the settings a test does not vary."""
    settings: dict[str, object] = {
        "deleted_ids": NO_IDS,
        "single_behavior": None,
        "is_multiclass": False,
        "subtype_scope": "all_labeled",
    }
    settings.update(kwargs)
    return mode_eligible_indices(records, mode=mode, **settings)


def test_predict_mode_takes_bouts_that_were_predictions() -> None:
    """Review Predictions takes predictions, including ones promoted to labels this session."""
    records = [
        _bout(0, "predicted"),
        _bout(1, "labeled"),
        _bout(2, "labeled", origin_source="predicted"),
    ]

    assert _eligible(records, "predict") == [0, 2]


def test_predict_mode_filters_by_the_original_behavior() -> None:
    """In Review Predictions, the selected behavior is matched against the original behavior."""
    records = [
        _bout(0, "predicted", behavior="Rearing", origin_behavior="Grooming"),
        _bout(1, "predicted", behavior="Rearing"),
    ]

    assert _eligible(records, "predict", single_behavior="Grooming") == [0]


def test_audit_mode_takes_manual_labels_and_skips_deleted() -> None:
    """Audit Labels takes manual labels, never deleted ones."""
    records = [_bout(0), _bout(1, "predicted"), _bout(2)]

    assert _eligible(records, "audit", deleted_ids={2}) == [0]


@pytest.mark.parametrize(
    ("is_multiclass", "expected"),
    [(True, [0, 2]), (False, [0, 1, 2])],
    ids=["multiclass-keeps-behavior-and-none", "binary-ignores-behavior"],
)
def test_audit_mode_behavior_filter(is_multiclass: bool, expected: list[int]) -> None:
    """In a multi-class project, labels of other behaviors are left out; None stays."""
    records = [
        _bout(0, behavior="Grooming"),
        _bout(1, behavior="Rearing"),
        _bout(2, behavior=MULTICLASS_NONE_BEHAVIOR),
    ]

    eligible = _eligible(records, "audit", single_behavior="Grooming", is_multiclass=is_multiclass)

    assert eligible == expected


@pytest.mark.parametrize(
    ("positives", "scope", "expected"),
    [
        ([True, False], "pos_only", [0]),
        ([False, False], "pos_only", [0, 1]),
        ([True, False], "all_labeled", [0, 1]),
    ],
    ids=["positives-only", "falls-back-when-none-positive", "all-labeled"],
)
def test_subtypes_scope(positives: list[bool], scope: str, expected: list[int]) -> None:
    """The positive-only Sub-Types scope falls back to every label when none is positive."""
    records = [_bout(i, is_positive=pos) for i, pos in enumerate(positives)]

    assert _eligible(records, "subtypes", subtype_scope=scope) == expected


@pytest.mark.parametrize(
    ("b_idx", "cohort", "filters", "expected"),
    [
        (0, set(), set(), True),
        (0, {0}, None, True),
        (1, {0}, None, False),
        (1, {0}, {"unselected"}, True),
        (0, {0}, {"unselected"}, False),
        (0, {0}, set(), False),
    ],
    ids=[
        "no-cohort",
        "selected-by-default",
        "unselected-hidden-by-default",
        "unselected-checked",
        "selected-unchecked",
        "nothing-checked",
    ],
)
def test_matches_selection_filter(
    b_idx: int, cohort: set[int], filters: set[str] | None, expected: bool
) -> None:
    """The cohort filter shows the checked side of the selection; no cohort shows all."""
    assert matches_selection_filter(b_idx, cohort, filters) is expected


def _search(rec: BoutRecord, q: str, **kwargs: object) -> bool:
    """Call ``bout_matches_search_query`` with defaults for the display texts."""
    settings: dict[str, object] = {
        "short_name": "cage_1 • 01-02 03:04",
        "animal_text": "animal 7",
        "cluster_label": 3,
        "comment_text": "",
        "is_unlabeled": False,
    }
    settings.update(kwargs)
    return bout_matches_search_query(rec, q, **settings)


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("", True),
        ("cage_1_video", True),
        ("01-02", True),
        ("animal 7", True),
        ("7", True),
        ("c3", True),
        ("c4", False),
        ("grooming", True),
        ("pos", True),
        ("+", True),
        ("rearing", False),
    ],
    ids=[
        "empty",
        "video",
        "short-name",
        "animal",
        "animal-number",
        "cluster",
        "other-cluster",
        "class",
        "pos-word",
        "plus",
        "other-class",
    ],
)
def test_search_on_a_positive_bout(q: str, expected: bool) -> None:
    """A positive bout matches by video, animal, cluster and its class or "pos"."""
    assert _search(_bout(0), q) is expected


@pytest.mark.parametrize(
    ("q", "expected"),
    [("grooming", False), ("not-groo", True), ("neg", True), ("not-", True)],
    ids=["no-false-hit-on-behavior", "not-prefix", "neg-word", "not-dash"],
)
def test_search_on_a_not_behavior_bout(q: str, expected: bool) -> None:
    """Searching a behavior does not match its ``Not-`` bouts."""
    rec = _bout(0, class_name="Not-Grooming", is_positive=False)

    assert _search(rec, q, short_name="x", animal_text="animal 9") is expected


@pytest.mark.parametrize(
    ("q", "expected"),
    [("none", True), ("n", True), ("o", True), ("neg", True), ("grooming", False)],
    ids=["none", "substring-n", "substring-o", "neg", "behavior"],
)
def test_search_on_a_none_bout(q: str, expected: bool) -> None:
    """Multi-class None bouts match any substring of "none" (current behavior)."""
    rec = _bout(0, class_name=MULTICLASS_NONE_BEHAVIOR, is_positive=False)

    assert _search(rec, q, short_name="x", animal_text="animal 9", cluster_label=8) is expected


@pytest.mark.parametrize(
    ("q", "expected"),
    [("no label", True), ("unlabeled", True), ("grooming", False)],
    ids=["no-label", "unlabeled", "old-class"],
)
def test_search_on_an_unlabeled_bout(q: str, expected: bool) -> None:
    """A bout cleared to No Label matches "no label" / "unlabeled", not its old class."""
    rec = _bout(0)

    assert _search(rec, q, short_name="x", animal_text="animal 9", is_unlabeled=True) is expected


def test_search_matches_comment_text() -> None:
    """A bout matches text from its overlapping comments."""
    rec = _bout(0, class_name="Rearing")

    assert _search(rec, "#odd", short_name="x", comment_text="#odd odd") is True


def _diag(confusion: list[float]) -> SimpleNamespace:
    """Build Audit-mode diagnostics where only the confusion score varies."""
    n = len(confusion)
    return SimpleNamespace(
        confusion_scores=np.array(confusion),
        transition_scores=np.zeros(n),
        outlier_scores=np.zeros(n),
        outlier_votes=np.zeros(n, dtype=int),
        suggested_trim_bounds=[None] * n,
        suggested_split_frame=[None] * n,
    )


@pytest.mark.parametrize(
    ("queue_filter", "bout_id", "reviewed", "pinned", "deleted", "confusion", "expected"),
    [
        ("needs_review", 0, set(), set(), set(), 0.9, True),
        ("needs_review", 0, set(), set(), set(), 0.1, False),
        ("needs_review", 0, set(), {0}, set(), 0.1, True),
        ("needs_review", 0, set(), {0}, {0}, 0.1, False),
        ("reviewed", 0, {0}, set(), set(), 0.1, True),
        ("reviewed", 0, set(), set(), set(), 0.9, False),
        ("all", 0, set(), set(), set(), 0.1, True),
    ],
    ids=[
        "to-do",
        "clean",
        "pinned",
        "pinned-but-deleted",
        "done",
        "not-done",
        "all",
    ],
)
def test_bout_in_queue_tab(
    queue_filter: str,
    bout_id: int,
    reviewed: set[int],
    pinned: set[int],
    deleted: set[int],
    confusion: float,
    expected: bool,
) -> None:
    """To Do holds bouts needing review plus pinned ones; Done holds reviewed ones."""
    in_tab = bout_in_queue_tab(
        _bout(bout_id),
        0,
        _diag([confusion]),
        queue_filter=queue_filter,
        mode="audit",
        reviewed_ids=reviewed,
        deleted_ids=deleted,
        pinned_ids=pinned,
    )

    assert in_tab is expected


def _queue(eligible: list[int], **kwargs: object) -> list[int]:
    """Call ``queue_indices`` with simple callables: even indices are in the tab."""
    settings: dict[str, object] = {
        "lasso_indices": [],
        "cohort_filters": None,
        "queue_filter": "needs_review",
        "query": "",
        "in_queue_tab": lambda i: i % 2 == 0,
        "matches_query": lambda i, q: i != 4,
        "priority": lambda i: float(i),
    }
    settings.update(kwargs)
    return queue_indices(eligible, **settings)


def test_queue_is_the_tab_sorted_by_priority() -> None:
    """Without a selection, the queue is the tab's bouts, highest priority first."""
    assert _queue([0, 1, 2, 3, 4]) == [4, 2, 0]


def test_all_tab_keeps_every_eligible_bout() -> None:
    """The All tab is every eligible bout."""
    assert _queue([0, 1, 2], queue_filter="all") == [2, 1, 0]


def test_search_narrows_the_queue() -> None:
    """The search removes non-matching bouts."""
    assert _queue([0, 1, 2, 3, 4], query="x") == [2, 0]


def test_selected_cohort_keeps_selection_order_and_ignores_the_tab() -> None:
    """A map selection shows the selected eligible bouts in selection order, unsorted."""
    assert _queue([0, 1, 2, 3], lasso_indices=[3, 9, 1]) == [3, 1]


def test_unselected_cohort_shows_the_rest() -> None:
    """With only Unselected checked, the queue shows the eligible bouts outside the selection."""
    assert _queue([0, 1, 2, 3], lasso_indices=[3], cohort_filters={"unselected"}) == [0, 1, 2]


def test_empty_eligible_gives_an_empty_queue() -> None:
    """No eligible bouts means an empty queue."""
    assert _queue([]) == []


def test_queue_tab_counts() -> None:
    """To Do counts bouts needing review, Done counts reviewed ones, All counts every bout."""
    records = [_bout(i) for i in range(4)]

    counts = queue_tab_counts(
        [0, 1, 2], records, needs_review=lambda i: i == 0, reviewed_ids={1, 2, 3}
    )

    assert counts == (1, 2, 3)


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, True),
        ({"mode": "audit"}, False),
        ({"show_backdrop": False}, False),
        ({"has_cohort": True}, False),
        ({"state_filters": set()}, False),
        ({"class_filters": {"unlabeled"}}, False),
        ({"class_filters": {"unlabeled", "pos"}}, True),
    ],
    ids=["on", "other-mode", "option-off", "cohort", "status-filter", "no-label-only", "mixed"],
)
def test_backdrop_enabled(kw: dict, expected: bool) -> None:
    """The labeled backdrop shows in Review Predictions unless the view is narrowed."""
    args: dict = {
        "mode": "predict",
        "show_backdrop": True,
        "has_cohort": False,
        "state_filters": None,
        "class_filters": None,
    }
    args.update(kw)
    assert backdrop_enabled(**args) is expected


@pytest.mark.parametrize(
    ("source", "origin", "behavior", "deleted", "single", "is_mc", "expected"),
    [
        ("labeled", None, "Grooming", False, None, False, True),
        ("labeled", None, "Grooming", True, None, False, False),
        ("predicted", None, "Grooming", False, None, False, False),
        ("predicted", "labeled", "Grooming", False, None, False, True),
        ("labeled", None, "Rearing", False, "Grooming", True, False),
        ("labeled", None, MULTICLASS_NONE_BEHAVIOR, False, "Grooming", True, True),
        ("labeled", None, "Rearing", False, "Grooming", False, True),
    ],
    ids=[
        "label",
        "deleted",
        "prediction",
        "cleared-label",
        "other-behavior",
        "none-label",
        "binary-ignores-behavior",
    ],
)
def test_is_backdrop_bout(
    source: str,
    origin: str | None,
    behavior: str,
    deleted: bool,
    single: str | None,
    is_mc: bool,
    expected: bool,
) -> None:
    """Backdrop bouts are undeleted labels, of the shown behavior or None."""
    rec = BoutRecord(
        bout_id=1,
        source=source,
        video="v.mp4",
        identity=0,
        behavior=behavior,
        class_name=behavior,
        is_positive=True,
        start_frame=0,
        end_frame=9,
        duration_frames=10,
    )
    if origin is not None:
        rec.origin_source = origin
    assert (
        is_backdrop_bout(
            rec, deleted_ids={1} if deleted else set(), single_behavior=single, is_multiclass=is_mc
        )
        is expected
    )
