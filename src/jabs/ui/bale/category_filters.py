"""The rows, selection rules and button text of BALE's category filter menus.

The bout table's Filter menu has Behavior Class, Status / Category, Hashtags & Comments
and Selection Cohort sections; the Videos tab's Tags menu has one Hashtags & Comments
section. Each section is a list of row dicts that the filter popup renders. A section's
selection is a set of row keys, where ``None`` means unfiltered (every row checked).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

from jabs.bale import DEFAULT_TAG_COLOR, UNTAGGED_FILTER_KEY

if TYPE_CHECKING:
    from jabs.bale.models import ExplorerWorkflowMode, SubtypeScope

logger = logging.getLogger(__name__)

# One filter-menu row: key, label, short (for summaries), count, color and checked.
FilterRow: TypeAlias = dict[str, Any]


def class_filter_rows(
    class_keys: Iterable[str],
    *,
    mode: ExplorerWorkflowMode,
    subtype_scope: SubtypeScope,
    all_multiclass_view: bool,
    behavior: str,
    is_multiclass: bool,
    behavior_colors: Mapping[str, str],
    selected: Collection[str] | None,
) -> list[FilterRow]:
    """Return the Behavior Class rows, with counts, for the eligible bouts.

    Args:
        class_keys: The class filter key of each eligible bout.
        mode: The workflow mode.
        subtype_scope: The effective Sub-Types scope.
        all_multiclass_view: Whether the view shows every multi-class behavior.
        behavior: The behavior shown in a single-behavior view.
        is_multiclass: Whether the report is for a multi-class project.
        behavior_colors: Hex color for each behavior name.
        selected: The selected class keys, or None for all.

    Returns:
        One row per class in the all-behaviors multi-class view, otherwise a
        positive and a negative row, plus a No Label row when any bout is
        unlabeled. The negative row is left out in Sub-Types mode with the
        positive-only scope when no bout is negative.
    """
    counts: dict[str, int] = {}
    for ck in class_keys:
        counts[ck] = counts.get(ck, 0) + 1

    selected_classes = selected
    hide_neg_row = mode == "subtypes" and subtype_scope == "pos_only" and counts.get("neg", 0) == 0
    rows: list[FilterRow] = []
    if all_multiclass_view:
        cls_keys = sorted(k for k in counts if k.startswith("class:"))
        for k in cls_keys:
            cname = k.split(":", 1)[1]
            n = counts.get(k, 0)
            rows.append(
                {
                    "key": k,
                    "label": f"● {cname} ({n})",
                    "short": cname,
                    "count": n,
                    "color": behavior_colors.get(cname, "#1E40AF"),
                    "checked": selected_classes is None or k in selected_classes,
                }
            )
        if not hide_neg_row:
            n_neg = counts.get("neg", 0)
            rows.append(
                {
                    "key": "neg",
                    "label": f"- None ({n_neg})",
                    "short": "None",
                    "count": n_neg,
                    "color": "#377EB8",
                    "checked": selected_classes is None or "neg" in selected_classes,
                }
            )
    else:
        beh = behavior
        neg_lbl = "None" if is_multiclass else f"Not-{beh}"
        n_pos = counts.get("pos", 0)
        n_neg = counts.get("neg", 0)
        rows.append(
            {
                "key": "pos",
                "label": f"+ {beh} ({n_pos})",
                "short": f"+ {beh}",
                "count": n_pos,
                "color": behavior_colors.get(beh, "#1E40AF"),
                "checked": selected_classes is None or "pos" in selected_classes,
            }
        )
        if not hide_neg_row:
            rows.append(
                {
                    "key": "neg",
                    "label": f"- {neg_lbl} ({n_neg})",
                    "short": f"- {neg_lbl}",
                    "count": n_neg,
                    "color": "#475569",
                    "checked": selected_classes is None or "neg" in selected_classes,
                }
            )

    n_unlbl = counts.get("unlabeled", 0)
    if n_unlbl > 0:
        rows.append(
            {
                "key": "unlabeled",
                "label": f"○ No Label ({n_unlbl})",
                "short": "No Label",
                "count": n_unlbl,
                "color": "#64748B",
                "checked": selected_classes is None or "unlabeled" in selected_classes,
            }
        )
    return rows


def state_filter_rows(
    state_keys: Iterable[str],
    *,
    mode: ExplorerWorkflowMode,
    selected: Collection[str] | None,
) -> list[FilterRow]:
    """Return the Status / Category rows, with counts, for the eligible bouts.

    Args:
        state_keys: The status filter key of each eligible bout.
        mode: The workflow mode, which decides which statuses are listed.
        selected: The selected status keys, or None for all.

    Returns:
        One row per status the mode uses, matching the map legend, including
        statuses no bout has.
    """
    counts: dict[str, int] = {}
    for sk in state_keys:
        counts[sk] = counts.get(sk, 0) + 1

    selected_states = selected
    if mode == "predict":
        defs = [
            ("predicted", "◆ Predicted", "Predicted", "#D97706"),
            ("label_edge", "▲ Label Edge", "Label Edge", "#6D28D9"),
            ("flagged", "◉ Flagged (Priority)", "Flagged", "#B91C1C"),
            ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
        ]
    elif mode == "audit":
        defs = [
            ("unreviewed", "○ Unreviewed", "Unreviewed", "#334155"),
            ("flagged", "◉ Flagged (Priority)", "Flagged", "#B91C1C"),
            ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
        ]
    else:
        defs = [
            ("unreviewed", "○ Unreviewed", "Unreviewed", "#334155"),
            ("reviewed", "✓ Reviewed", "Reviewed", "#15803D"),
        ]
    rows: list[FilterRow] = []
    for key, lbl, short, col in defs:
        n = counts.get(key, 0)
        rows.append(
            {
                "key": key,
                "label": f"{lbl} ({n})",
                "short": short,
                "count": n,
                "color": col,
                "checked": selected_states is None or key in selected_states,
            }
        )
    return rows


def selection_filter_rows(
    eligible: Sequence[int],
    cohort: Collection[int],
    selected: Collection[str] | None,
) -> list[FilterRow]:
    """Return the Selected and Unselected rows for a Box, Lasso or Quick-Select cohort.

    Args:
        eligible: The eligible bout indices.
        cohort: The selected cohort's bout indices.
        selected: The selected cohort keys, or None for the default (Selected only).

    Returns:
        A Selected and an Unselected row, or no rows when there is no cohort.
    """
    if not cohort:
        return []
    cohort_set = set(cohort)
    n_sel = sum(1 for gi in eligible if gi in cohort_set)
    n_unsel = len(eligible) - n_sel
    active = selected if selected is not None else {"selected"}
    return [
        {
            "key": "selected",
            "label": f"◎ Selected ({n_sel})",
            "short": "Selected",
            "count": n_sel,
            "color": "#1D4ED8",
            "checked": "selected" in active,
        },
        {
            "key": "unselected",
            "label": f"○ Unselected ({n_unsel})",
            "short": "Unselected",
            "count": n_unsel,
            "color": "#475569",
            "checked": "unselected" in active,
        },
    ]


def tag_filter_rows(
    counts: dict[str, int],
    colors: dict[str, str],
    untagged_cnt: int,
    selected_tags: set[str] | None,
    *,
    untagged_color: str,
) -> list[FilterRow]:
    """Return the Hashtags & Comments rows for counted tags.

    Args:
        counts: Number of items with each tag.
        colors: Hex color for each tag; a missing tag uses the default tag color.
        untagged_cnt: Number of items with no tag or comment.
        selected_tags: The selected tag keys, or None for all.
        untagged_color: Hex color of the untagged row.

    Returns:
        One row per tag, most common first, then the untagged row; no rows when
        there are no tags.
    """
    if not counts:
        return []
    rows: list[FilterRow] = [
        {
            "key": tag,
            "label": f"#{tag} ({cnt})",
            "short": f"#{tag}",
            "count": cnt,
            "color": colors.get(tag, DEFAULT_TAG_COLOR),
            "checked": selected_tags is None or tag in selected_tags,
        }
        for tag, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    rows.append(
        {
            "key": UNTAGGED_FILTER_KEY,
            "label": f"(No Tag / Comment) ({untagged_cnt})",
            "short": "Untagged",
            "count": untagged_cnt,
            "color": untagged_color,
            "checked": selected_tags is None or UNTAGGED_FILTER_KEY in selected_tags,
        }
    )
    return rows


def normalize_class_selection(selected: set[str], valid_keys: set[str]) -> set[str] | None:
    """Return a Behavior Class selection limited to the listed classes.

    Args:
        selected: The requested class keys.
        valid_keys: The keys of the listed class rows.

    Returns:
        An empty set when nothing was requested; None (unfiltered) when no
        requested key is listed or every listed key is requested; otherwise the
        requested keys that are listed.
    """
    if not selected:
        return set()
    kept = selected & valid_keys
    if not kept or (valid_keys and kept >= valid_keys):
        return None
    return kept


def normalize_state_selection(selected: set[str], valid_keys: set[str]) -> set[str] | None:
    """Return a Status / Category selection, or None when it covers every listed status.

    Unlike the class selection, keys that are not listed are kept.

    Args:
        selected: The requested status keys.
        valid_keys: The keys of the listed status rows.

    Returns:
        None (unfiltered) when every listed key is requested, otherwise ``selected``.
    """
    if valid_keys and selected >= valid_keys:
        return None
    return selected


def normalize_cohort_selection(selected: set[str]) -> set[str] | None:
    """Return a Selection Cohort selection, or None when it is the default (Selected only).

    Args:
        selected: The requested cohort keys.

    Returns:
        None for ``{"selected"}``, otherwise ``selected``.
    """
    return None if selected == {"selected"} else selected


def toggled_selection(
    selected: Collection[str] | None,
    unfiltered_keys: Collection[str],
    key: str,
    checked: bool,
) -> set[str]:
    """Return a section's selection after one row is checked or unchecked.

    Args:
        selected: The current selection, or None when unfiltered.
        unfiltered_keys: The keys an unfiltered (None) selection stands for.
        key: The toggled row's key.
        checked: Whether the row is now checked.

    Returns:
        The new selection, not yet normalized.
    """
    cur = set(unfiltered_keys) if selected is None else set(selected)
    if checked:
        cur.add(key)
    else:
        cur.discard(key)
    return cur


def has_active_category_filter(
    *,
    has_cohort: bool,
    class_filters: set[str] | None,
    state_filters: set[str] | None,
    tag_filters: set[str] | None,
    cohort_filters: set[str] | None,
) -> bool:
    """Return whether any section of the bout Filter menu narrows the table.

    Args:
        has_cohort: Whether a Box, Lasso or Quick-Select cohort is active.
        class_filters: The Behavior Class selection.
        state_filters: The Status / Category selection.
        tag_filters: The Hashtags & Comments selection.
        cohort_filters: The Selection Cohort selection.

    Returns:
        True when a class, status or tag selection is set, or a cohort's
        selection is set to something other than Selected only.
    """
    has_cohort_override = bool(
        has_cohort and cohort_filters is not None and cohort_filters != {"selected"}
    )
    return bool(
        class_filters is not None
        or state_filters is not None
        or tag_filters is not None
        or has_cohort_override
    )


def category_filter_spec(
    class_rows: list[FilterRow],
    state_rows: list[FilterRow],
    tag_rows: list[FilterRow],
    selection_rows: list[FilterRow],
    *,
    class_filters: set[str] | None,
    state_filters: set[str] | None,
    tag_filters: set[str] | None,
    cohort_filters: set[str] | None,
    n_shown: int,
    n_eligible: int,
    is_filtered: bool,
) -> dict[str, Any]:
    """Return the bout Filter menu's sections, button text and tooltip.

    Args:
        class_rows: The Behavior Class rows.
        state_rows: The Status / Category rows.
        tag_rows: The Hashtags & Comments rows; the section is left out when empty.
        selection_rows: The Selection Cohort rows; the section is left out when empty.
        class_filters: The Behavior Class selection.
        state_filters: The Status / Category selection.
        tag_filters: The Hashtags & Comments selection.
        cohort_filters: The Selection Cohort selection.
        n_shown: Number of bouts the table shows.
        n_eligible: Number of bouts eligible in the current mode.
        is_filtered: Whether any section narrows the table.

    Returns:
        The popup spec: ``sections``, ``n_shown``, ``n_eligible``, ``is_filtered``,
        ``button_text`` and ``tooltip``.
    """
    sections: list[dict[str, Any]] = [
        {
            "group": "class",
            "title": "BEHAVIOR CLASS",
            "all_label": "All",
            "is_default": class_filters is None,
            "rows": class_rows,
        },
        {
            "group": "state",
            "title": "STATUS / CATEGORY",
            "all_label": "All",
            "is_default": state_filters is None,
            "rows": state_rows,
        },
    ]
    if tag_rows:
        real_tag_keys = {str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
        has_untagged = any(
            str(r["key"]) == UNTAGGED_FILTER_KEY and int(r["count"]) > 0 for r in tag_rows
        )
        sections.append(
            {
                "group": "tag",
                "title": "HASHTAGS & COMMENTS",
                "all_label": "All",
                "extra_label": "Any Tag",
                "extra_enabled": bool(real_tag_keys)
                and has_untagged
                and (tag_filters != real_tag_keys),
                "is_default": tag_filters is None,
                "rows": tag_rows,
            }
        )
    sel_rows = selection_rows
    if sel_rows:
        is_sel_both = cohort_filters == {"selected", "unselected"}
        sections.append(
            {
                "group": "selection",
                "title": "SELECTION COHORT",
                "all_label": "Both",
                "is_default": is_sel_both,
                "rows": sel_rows,
            }
        )

    parts: list[str] = []
    tip_lines: list[str] = []
    if class_filters is not None:
        sel_names = [str(r["short"]) for r in class_rows if r["checked"]]
        if not sel_names:
            parts.append("No Class")
            tip_lines.append("Classes: None checked")
        else:
            parts.append(
                " + ".join(sel_names) if len(sel_names) <= 2 else f"{len(sel_names)} Classes"
            )
            tip_lines.append("Classes: " + ", ".join(sel_names))
    if state_filters is not None:
        sel_states = [str(r["short"]) for r in state_rows if r["checked"]]
        if not sel_states:
            parts.append("No Status")
            tip_lines.append("Status: None checked")
        else:
            parts.append(
                " + ".join(sel_states) if len(sel_states) <= 2 else f"{len(sel_states)} States"
            )
            tip_lines.append("Status: " + ", ".join(sel_states))
    if tag_filters is not None and tag_rows:
        sel_tags = [str(r["short"]) for r in tag_rows if r["checked"]]
        if not sel_tags:
            parts.append("No Tags")
            tip_lines.append("Tags: None checked")
        else:
            parts.append(" + ".join(sel_tags) if len(sel_tags) <= 2 else f"{len(sel_tags)} Tags")
            tip_lines.append("Tags: " + ", ".join(sel_tags))
    if sel_rows and cohort_filters is not None and cohort_filters != {"selected"}:
        sel_coh = [str(r["short"]) for r in sel_rows if r["checked"]]
        if not sel_coh:
            parts.append("No Cohort")
            tip_lines.append("Cohort: None checked")
        else:
            parts.append(" + ".join(sel_coh))
            tip_lines.append("Cohort: " + ", ".join(sel_coh))

    if parts:
        btn_text = f"Filter ({len(parts)}) ▾"
        tip = "\n".join(tip_lines) + f"\nShowing {n_shown} / {n_eligible} bouts"
    else:
        btn_text = "Filter ▾"
        tip = f"Filter by behavior class or flag\nShowing {n_shown} / {n_eligible} bouts"

    return {
        "sections": sections,
        "n_shown": n_shown,
        "n_eligible": n_eligible,
        "is_filtered": is_filtered,
        "button_text": btn_text,
        "tooltip": tip,
    }


def video_tag_filter_spec(
    tag_rows: list[FilterRow],
    effective_tags: set[str] | None,
    *,
    n_shown: int,
    n_eligible: int,
) -> dict[str, Any]:
    """Return the Videos tab Tags menu's section, button text and tooltip.

    Args:
        tag_rows: The Hashtags & Comments rows, checked per ``effective_tags``.
        effective_tags: The tag selection limited to the listed tags, or None for all.
        n_shown: Number of videos the table shows.
        n_eligible: Number of videos before the tag filter.

    Returns:
        The popup spec: ``sections``, ``n_shown``, ``n_eligible``, ``unit_label``,
        ``is_filtered``, ``button_text`` and ``tooltip``.
    """
    real_tag_keys = {str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
    has_untagged = any(
        str(r["key"]) == UNTAGGED_FILTER_KEY and int(r["count"]) > 0 for r in tag_rows
    )
    sections = [
        {
            "group": "vtag",
            "title": "HASHTAGS & COMMENTS",
            "all_label": "All",
            "extra_label": "Any Tag",
            "extra_enabled": bool(real_tag_keys)
            and has_untagged
            and (effective_tags != real_tag_keys),
            "is_default": effective_tags is None,
            "rows": tag_rows,
        }
    ]
    is_filtered = effective_tags is not None

    if not is_filtered:
        btn_text = "Tags ▾"
        tip = (
            f"Filter videos by JABS timeline #hashtags and comments\n"
            f"Showing {n_shown} / {n_eligible} videos"
        )
    else:
        sel_rows = [r for r in tag_rows if r["checked"]]
        if not sel_rows:
            btn_text = "Tags: None ▾"
            tip = "No tags selected\nShowing 0 videos"
        elif real_tag_keys and effective_tags == real_tag_keys:
            btn_text = "Tags: Any Tag ▾"
            tip = f"Tagged videos only\nShowing {n_shown} / {n_eligible} videos"
        elif len(sel_rows) == 1:
            btn_text = f"Tags: {sel_rows[0]['short']} ▾"
            tip = f"Tag: {sel_rows[0]['short']}\nShowing {n_shown} / {n_eligible} videos"
        else:
            btn_text = f"Tags ({len(sel_rows)}) ▾"
            tip = (
                "Tags: "
                + ", ".join(str(r["short"]) for r in sel_rows)
                + f"\nShowing {n_shown} / {n_eligible} videos"
            )

    return {
        "sections": sections,
        "n_shown": n_shown,
        "n_eligible": n_eligible,
        "unit_label": "videos",
        "is_filtered": is_filtered,
        "button_text": btn_text,
        "tooltip": tip,
    }


def class_chip_summary(class_rows: list[FilterRow]) -> str:
    """Return the checked classes as shown on the active Class filter chip.

    Args:
        class_rows: The Behavior Class rows.

    Returns:
        ``"None"``, up to two class names joined by ``" + "``, or a count of classes.
    """
    sel_names = [str(r["short"]) for r in class_rows if r["checked"]]
    return (
        "None"
        if not sel_names
        else (" + ".join(sel_names) if len(sel_names) <= 2 else f"{len(sel_names)} classes")
    )


def state_chip_summary(state_rows: list[FilterRow]) -> str:
    """Return the checked statuses as shown on the active Status filter chip.

    Args:
        state_rows: The Status / Category rows.

    Returns:
        ``"None"``, up to two statuses joined by ``" + "``, or a count of states.
    """
    sel_states = [str(r["short"]) for r in state_rows if r["checked"]]
    return (
        "None"
        if not sel_states
        else (" + ".join(sel_states) if len(sel_states) <= 2 else f"{len(sel_states)} states")
    )


def tag_chip_summary(tag_rows: list[FilterRow], selected_tags: set[str] | None) -> str:
    """Return the checked tags as shown on the active Tags filter chip.

    Args:
        tag_rows: The Hashtags & Comments rows.
        selected_tags: The tag selection.

    Returns:
        ``"None"``, ``"Any Tag"`` when exactly the real tags are selected, up to
        two tags joined by ``" + "``, or a count of tags.
    """
    sel_tags = [str(r["short"]) for r in tag_rows if r["checked"]]
    real_keys = {str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
    if not sel_tags:
        tag_summary = "None"
    elif real_keys and selected_tags == real_keys:
        tag_summary = "Any Tag"
    elif len(sel_tags) <= 2:
        tag_summary = " + ".join(sel_tags)
    else:
        tag_summary = f"{len(sel_tags)} tags"
    return tag_summary


def cohort_chip_summary(selection_rows: list[FilterRow]) -> str:
    """Return the checked cohort rows as shown on the active Cohort filter chip.

    Args:
        selection_rows: The Selection Cohort rows.

    Returns:
        The checked rows joined by ``" + "``, or ``"None"``.
    """
    sel_coh = [str(r["short"]) for r in selection_rows if r["checked"]]
    return " + ".join(sel_coh) if sel_coh else "None"


def video_tag_chip_text(tag_rows: list[FilterRow], selected_tags: set[str] | None) -> str:
    """Return the text of the Videos tab's clear-tags chip.

    Args:
        tag_rows: The Hashtags & Comments rows.
        selected_tags: The video tag selection.

    Returns:
        ``"✕ Tags: None"``, ``"✕ Any Tag"`` when exactly the real tags are
        selected, the one checked tag, or a count of tags.
    """
    real_keys = {str(r["key"]) for r in tag_rows if str(r["key"]) != UNTAGGED_FILTER_KEY}
    sel_rows = [r for r in tag_rows if r["checked"]]
    if not sel_rows:
        chip_txt = "✕ Tags: None"
    elif real_keys and selected_tags == real_keys:
        chip_txt = "✕ Any Tag"
    elif len(sel_rows) == 1:
        chip_txt = f"✕ {sel_rows[0]['short']}"
    else:
        chip_txt = f"✕ Tags ({len(sel_rows)})"
    return chip_txt
