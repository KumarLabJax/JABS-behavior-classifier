"""BALE's category filter menus (``jabs.ui.bale.category_filters``)."""

from typing import Any

import pytest

from jabs.bale import DEFAULT_TAG_COLOR, UNTAGGED_FILTER_KEY
from jabs.ui.bale.category_filters import (
    category_filter_spec,
    class_chip_summary,
    class_filter_rows,
    cohort_chip_summary,
    has_active_category_filter,
    normalize_class_selection,
    normalize_cohort_selection,
    normalize_state_selection,
    selection_filter_rows,
    state_chip_summary,
    state_filter_rows,
    tag_chip_summary,
    tag_filter_rows,
    toggled_selection,
    video_tag_chip_text,
    video_tag_filter_spec,
)

COLORS = {"Grooming": "#111111", "Rearing": "#222222"}


def _class_rows(keys: list[str], **kw: Any) -> list[dict[str, Any]]:
    """Call ``class_filter_rows`` with single-behavior "Grooming" defaults."""
    args: dict[str, Any] = {
        "mode": "audit",
        "subtype_scope": "all_labeled",
        "all_multiclass_view": False,
        "behavior": "Grooming",
        "is_multiclass": False,
        "behavior_colors": COLORS,
        "selected": None,
    }
    args.update(kw)
    return class_filter_rows(keys, **args)


def _row(key: str, short: str, checked: bool = True, count: int = 1) -> dict[str, Any]:
    """Build a minimal filter row."""
    return {"key": key, "short": short, "checked": checked, "count": count}


def test_class_rows_single_behavior() -> None:
    """A single-behavior view lists positive and negative rows, and No Label when present."""
    rows = _class_rows(["pos", "pos", "neg", "unlabeled"], selected={"pos"})
    assert rows == [
        {
            "key": "pos",
            "label": "+ Grooming (2)",
            "short": "+ Grooming",
            "count": 2,
            "color": "#111111",
            "checked": True,
        },
        {
            "key": "neg",
            "label": "- Not-Grooming (1)",
            "short": "- Not-Grooming",
            "count": 1,
            "color": "#475569",
            "checked": False,
        },
        {
            "key": "unlabeled",
            "label": "○ No Label (1)",
            "short": "No Label",
            "count": 1,
            "color": "#64748B",
            "checked": False,
        },
    ]


def test_class_rows_multiclass_single_behavior_negative_is_none() -> None:
    """In a multi-class project the negative row is "None"; No Label is left out at 0."""
    rows = _class_rows(["neg"], is_multiclass=True)
    assert [r["label"] for r in rows] == ["+ Grooming (0)", "- None (1)"]


def test_class_rows_all_multiclass_view() -> None:
    """The all-behaviors view lists each class, sorted, then None."""
    rows = _class_rows(
        ["class:Rearing", "class:Grooming", "class:Rearing", "class:Other"],
        all_multiclass_view=True,
    )
    assert [(r["key"], r["label"], r["color"]) for r in rows] == [
        ("class:Grooming", "● Grooming (1)", "#111111"),
        ("class:Other", "● Other (1)", "#1E40AF"),
        ("class:Rearing", "● Rearing (2)", "#222222"),
        ("neg", "- None (0)", "#377EB8"),
    ]
    assert all(r["checked"] for r in rows)


@pytest.mark.parametrize(
    ("mode", "scope", "keys", "has_neg"),
    [
        ("subtypes", "pos_only", ["pos"], False),
        ("subtypes", "pos_only", ["pos", "neg"], True),
        ("subtypes", "all_labeled", ["pos"], True),
        ("audit", "pos_only", ["pos"], True),
    ],
    ids=["subtypes-pos-only-no-neg", "subtypes-pos-only-with-neg", "all-labeled", "audit"],
)
def test_class_rows_negative_row_hidden_for_positive_only_subtypes(
    mode: str, scope: str, keys: list[str], has_neg: bool
) -> None:
    """The negative row is hidden only in positive-only Sub-Types with no negative bouts."""
    for all_mc in (False, True):
        rows = _class_rows(keys, mode=mode, subtype_scope=scope, all_multiclass_view=all_mc)
        assert any(r["key"] == "neg" for r in rows) == has_neg


@pytest.mark.parametrize(
    ("mode", "expected_keys"),
    [
        ("predict", ["predicted", "label_edge", "flagged", "reviewed"]),
        ("audit", ["unreviewed", "flagged", "reviewed"]),
        ("subtypes", ["unreviewed", "reviewed"]),
    ],
)
def test_state_rows_per_mode(mode: str, expected_keys: list[str]) -> None:
    """Each mode lists its own statuses, including those with no bouts."""
    rows = state_filter_rows(["reviewed", "reviewed", "flagged"], mode=mode, selected={"reviewed"})
    assert [r["key"] for r in rows] == expected_keys
    by_key = {r["key"]: r for r in rows}
    assert by_key["reviewed"]["label"] == "✓ Reviewed (2)"
    assert by_key["reviewed"]["checked"] is True
    assert all(not r["checked"] for k, r in by_key.items() if k != "reviewed")


def test_selection_rows() -> None:
    """Selected and Unselected count the eligible bouts in and out of the cohort."""
    rows = selection_filter_rows([0, 1, 2, 3], [1, 3, 9], None)
    assert [(r["label"], r["checked"]) for r in rows] == [
        ("◎ Selected (2)", True),
        ("○ Unselected (2)", False),
    ]
    rows = selection_filter_rows([0, 1], [1], {"unselected"})
    assert [r["checked"] for r in rows] == [False, True]


def test_selection_rows_empty_without_a_cohort() -> None:
    """With no cohort there is no Selection Cohort section."""
    assert selection_filter_rows([0, 1], [], None) == []


def test_tag_rows() -> None:
    """Tags are listed most common first, then alphabetically, then the untagged row."""
    rows = tag_filter_rows(
        {"b": 2, "a": 2, "c": 5},
        {"c": "#cccccc"},
        3,
        {"a", UNTAGGED_FILTER_KEY},
        untagged_color="#999999",
    )
    assert [(r["key"], r["label"], r["color"], r["checked"]) for r in rows] == [
        ("c", "#c (5)", "#cccccc", False),
        ("a", "#a (2)", DEFAULT_TAG_COLOR, True),
        ("b", "#b (2)", DEFAULT_TAG_COLOR, False),
        (UNTAGGED_FILTER_KEY, "(No Tag / Comment) (3)", "#999999", True),
    ]


def test_tag_rows_empty_without_tags() -> None:
    """With no tags there are no rows, not even the untagged row."""
    assert tag_filter_rows({}, {}, 4, None, untagged_color="#999999") == []


@pytest.mark.parametrize(
    ("selected", "valid", "expected"),
    [
        (set(), {"pos", "neg"}, set()),
        ({"bogus"}, {"pos", "neg"}, None),
        ({"pos", "neg"}, {"pos", "neg"}, None),
        ({"pos", "bogus"}, {"pos", "neg"}, {"pos"}),
        ({"pos"}, set(), None),
    ],
    ids=["empty", "none-listed", "all-listed", "subset", "no-rows"],
)
def test_normalize_class_selection(
    selected: set[str], valid: set[str], expected: set[str] | None
) -> None:
    """Class selections drop unlisted keys and collapse to None when unfiltered."""
    assert normalize_class_selection(selected, valid) == expected


@pytest.mark.parametrize(
    ("selected", "valid", "expected"),
    [
        (set(), {"reviewed", "flagged"}, set()),
        ({"reviewed", "flagged", "bogus"}, {"reviewed", "flagged"}, None),
        ({"reviewed", "bogus"}, {"reviewed", "flagged"}, {"reviewed", "bogus"}),
        ({"reviewed"}, set(), {"reviewed"}),
    ],
    ids=["empty", "covers-all", "keeps-unlisted", "no-rows"],
)
def test_normalize_state_selection(
    selected: set[str], valid: set[str], expected: set[str] | None
) -> None:
    """Status selections keep unlisted keys and collapse to None only when they cover all."""
    assert normalize_state_selection(selected, valid) == expected


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        ({"selected"}, None),
        ({"selected", "unselected"}, {"selected", "unselected"}),
        (set(), set()),
    ],
    ids=["default", "both", "empty"],
)
def test_normalize_cohort_selection(selected: set[str], expected: set[str] | None) -> None:
    """Selected only is the cohort default, stored as None."""
    assert normalize_cohort_selection(selected) == expected


@pytest.mark.parametrize(
    ("selected", "key", "checked", "expected"),
    [
        (None, "b", False, {"a", "c"}),
        ({"a"}, "b", True, {"a", "b"}),
        ({"a"}, "a", False, set()),
        ({"a"}, "z", False, {"a"}),
    ],
    ids=["uncheck-from-unfiltered", "check", "uncheck-last", "uncheck-absent"],
)
def test_toggled_selection(
    selected: set[str] | None, key: str, checked: bool, expected: set[str]
) -> None:
    """Toggling starts from every key when unfiltered, and never mutates the input."""
    before = set(selected) if selected is not None else None
    assert toggled_selection(selected, {"a", "b", "c"}, key, checked) == expected
    assert selected == before


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, False),
        ({"class_filters": set()}, True),
        ({"state_filters": {"reviewed"}}, True),
        ({"tag_filters": {"a"}}, True),
        ({"has_cohort": True, "cohort_filters": {"selected"}}, False),
        ({"has_cohort": True, "cohort_filters": {"unselected"}}, True),
        ({"has_cohort": False, "cohort_filters": {"unselected"}}, False),
    ],
    ids=["none", "class", "state", "tag", "cohort-default", "cohort-override", "stale-cohort"],
)
def test_has_active_category_filter(kw: dict[str, Any], expected: bool) -> None:
    """Any set selection is active; a cohort counts only when overridden and present."""
    args: dict[str, Any] = {
        "has_cohort": False,
        "class_filters": None,
        "state_filters": None,
        "tag_filters": None,
        "cohort_filters": None,
    }
    args.update(kw)
    assert has_active_category_filter(**args) is expected


def _spec(**kw: Any) -> dict[str, Any]:
    """Call ``category_filter_spec`` with no tag or cohort rows and nothing selected."""
    args: dict[str, Any] = {
        "class_rows": [_row("pos", "+ Grooming"), _row("neg", "- Not-Grooming")],
        "state_rows": [_row("reviewed", "Reviewed"), _row("unreviewed", "Unreviewed")],
        "tag_rows": [],
        "selection_rows": [],
        "class_filters": None,
        "state_filters": None,
        "tag_filters": None,
        "cohort_filters": None,
        "n_shown": 3,
        "n_eligible": 5,
        "is_filtered": False,
    }
    args.update(kw)
    return category_filter_spec(
        args.pop("class_rows"),
        args.pop("state_rows"),
        args.pop("tag_rows"),
        args.pop("selection_rows"),
        **args,
    )


def test_category_filter_spec_unfiltered() -> None:
    """With nothing selected, the class and status sections are listed at their defaults."""
    spec = _spec()
    assert [s["group"] for s in spec["sections"]] == ["class", "state"]
    assert all(s["is_default"] for s in spec["sections"])
    assert spec["button_text"] == "Filter ▾"
    assert spec["tooltip"] == "Filter by behavior class or flag\nShowing 3 / 5 bouts"
    assert (spec["n_shown"], spec["n_eligible"], spec["is_filtered"]) == (3, 5, False)


def test_category_filter_spec_summarizes_each_filtered_section() -> None:
    """Each filtered section adds a part to the button and a line to the tooltip."""
    spec = _spec(
        class_rows=[_row("pos", "+ Grooming"), _row("neg", "- Not-Grooming", checked=False)],
        state_rows=[_row(k, k, checked=True) for k in ("a", "b", "c")],
        tag_rows=[_row("t", "#t", checked=False), _row(UNTAGGED_FILTER_KEY, "Untagged", False)],
        selection_rows=[_row("selected", "Selected", False), _row("unselected", "Unselected")],
        class_filters={"pos"},
        state_filters={"a", "b", "c"},
        tag_filters=set(),
        cohort_filters={"unselected"},
        is_filtered=True,
    )
    assert [s["group"] for s in spec["sections"]] == ["class", "state", "tag", "selection"]
    assert spec["button_text"] == "Filter (4) ▾"
    assert spec["tooltip"] == (
        "Classes: + Grooming\n"
        "Status: a, b, c\n"
        "Tags: None checked\n"
        "Cohort: Unselected\n"
        "Showing 3 / 5 bouts"
    )
    assert spec["is_filtered"] is True


@pytest.mark.parametrize(
    ("tag_filters", "untagged_count", "extra_enabled"),
    [(None, 1, True), ({"t"}, 1, False), (None, 0, False)],
    ids=["unfiltered", "already-any-tag", "no-untagged"],
)
def test_category_filter_spec_any_tag_button(
    tag_filters: set[str] | None, untagged_count: int, extra_enabled: bool
) -> None:
    """Any Tag is offered only when there are untagged bouts and it is not already chosen."""
    spec = _spec(
        tag_rows=[_row("t", "#t"), _row(UNTAGGED_FILTER_KEY, "Untagged", count=untagged_count)],
        tag_filters=tag_filters,
    )
    tag_section = spec["sections"][2]
    assert tag_section["extra_label"] == "Any Tag"
    assert tag_section["extra_enabled"] is extra_enabled


def test_category_filter_spec_cohort_default_is_not_summarized() -> None:
    """A cohort left at Selected only adds no part to the button text."""
    spec = _spec(
        selection_rows=[_row("selected", "Selected"), _row("unselected", "Unselected", False)],
        cohort_filters={"selected"},
    )
    assert spec["button_text"] == "Filter ▾"
    assert spec["sections"][2]["is_default"] is False


VTAG_ROWS = [_row("a", "#a"), _row("b", "#b"), _row(UNTAGGED_FILTER_KEY, "Untagged")]


@pytest.mark.parametrize(
    ("checked", "effective", "button", "tooltip"),
    [
        (
            {"a", "b", UNTAGGED_FILTER_KEY},
            None,
            "Tags ▾",
            "Filter videos by JABS timeline #hashtags and comments\nShowing 2 / 6 videos",
        ),
        (set(), set(), "Tags: None ▾", "No tags selected\nShowing 0 videos"),
        ({"a", "b"}, {"a", "b"}, "Tags: Any Tag ▾", "Tagged videos only\nShowing 2 / 6 videos"),
        ({"a"}, {"a"}, "Tags: #a ▾", "Tag: #a\nShowing 2 / 6 videos"),
        (
            {"a", UNTAGGED_FILTER_KEY},
            {"a", UNTAGGED_FILTER_KEY},
            "Tags (2) ▾",
            "Tags: #a, Untagged\nShowing 2 / 6 videos",
        ),
    ],
    ids=["unfiltered", "none", "any-tag", "one", "several"],
)
def test_video_tag_filter_spec(
    checked: set[str], effective: set[str] | None, button: str, tooltip: str
) -> None:
    """The Tags button names what is selected."""
    rows = [dict(r, checked=r["key"] in checked) for r in VTAG_ROWS]
    spec = video_tag_filter_spec(rows, effective, n_shown=2, n_eligible=6)
    assert (spec["button_text"], spec["tooltip"]) == (button, tooltip)
    assert spec["is_filtered"] is (effective is not None)
    assert spec["unit_label"] == "videos"
    assert spec["sections"][0]["group"] == "vtag"


@pytest.mark.parametrize(
    ("checked", "selected", "expected"),
    [
        (set(), set(), "✕ Tags: None"),
        ({"a", "b"}, {"a", "b"}, "✕ Any Tag"),
        ({"a"}, {"a"}, "✕ #a"),
        ({"a", UNTAGGED_FILTER_KEY}, {"a", UNTAGGED_FILTER_KEY}, "✕ Tags (2)"),
    ],
    ids=["none", "any-tag", "one", "several"],
)
def test_video_tag_chip_text(checked: set[str], selected: set[str], expected: str) -> None:
    """The Videos clear-tags chip names what is selected."""
    rows = [dict(r, checked=r["key"] in checked) for r in VTAG_ROWS]
    assert video_tag_chip_text(rows, selected) == expected


@pytest.mark.parametrize(
    ("n_checked", "expected_class", "expected_state"),
    [(0, "None", "None"), (2, "k0 + k1", "k0 + k1"), (3, "3 classes", "3 states")],
    ids=["none", "two", "three"],
)
def test_class_and_state_chip_summaries(
    n_checked: int, expected_class: str, expected_state: str
) -> None:
    """Class and status chips list up to two names, then a count."""
    rows = [_row(f"k{i}", f"k{i}", checked=i < n_checked) for i in range(4)]
    assert class_chip_summary(rows) == expected_class
    assert state_chip_summary(rows) == expected_state


@pytest.mark.parametrize(
    ("checked", "selected", "expected"),
    [
        (set(), set(), "None"),
        ({"a", "b"}, {"a", "b"}, "Any Tag"),
        ({"a", UNTAGGED_FILTER_KEY}, {"a", UNTAGGED_FILTER_KEY}, "#a + Untagged"),
        ({"a", "b", UNTAGGED_FILTER_KEY}, {"a", "b", UNTAGGED_FILTER_KEY}, "3 tags"),
    ],
    ids=["none", "any-tag", "two", "three"],
)
def test_tag_chip_summary(checked: set[str], selected: set[str], expected: str) -> None:
    """The Tags chip lists up to two tags, names Any Tag, or counts."""
    rows = [dict(r, checked=r["key"] in checked) for r in VTAG_ROWS]
    assert tag_chip_summary(rows, selected) == expected


def test_cohort_chip_summary() -> None:
    """The Cohort chip joins every checked row, or says None."""
    rows = [_row("selected", "Selected"), _row("unselected", "Unselected")]
    assert cohort_chip_summary(rows) == "Selected + Unselected"
    assert cohort_chip_summary([dict(r, checked=False) for r in rows]) == "None"
