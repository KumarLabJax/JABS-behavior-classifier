"""Stateless Qt combo population and styling helpers for ``ContinuumControlsBar``."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import cast

from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from jabs.continuum.models import (
    ALL_BEHAVIORS_KEY,
    BvLensKey,
    EmbeddingOrderMethod,
    FilterOption,
)
from jabs.continuum.representation import (
    LENS_SPECS,
    ORDER_SPECS,
    default_order_for_mode,
    orders_for_mode,
)

logger = logging.getLogger(__name__)

SECTION_HEADER_ROLE = Qt.ItemDataRole.UserRole + 2
REQ_SUPERVISED_ROLE = Qt.ItemDataRole.UserRole + 1
COUNT_ROLE = Qt.ItemDataRole.UserRole + 3


def add_filter_section_header(combo: QtWidgets.QComboBox, title: str) -> None:
    """Insert a non-selectable small-caps section header inside the Filter popup.

    Args:
        combo: Target Filter combo box.
        title: Uppercase section title.
    """
    combo.addItem(title, "__hdr__")
    row = combo.count() - 1
    combo.setItemData(row, True, SECTION_HEADER_ROLE)
    model = combo.model()
    if isinstance(model, QtGui.QStandardItemModel):
        item = model.item(row)
        if item is not None:
            item.setEnabled(False)
            font = item.font()
            font.setPointSizeF(max(9.0, font.pointSizeF() - 1.5))
            font.setBold(True)
            item.setFont(font)


def sync_filter_combo_states(
    combo: QtWidgets.QComboBox,
    *,
    supervised_available: bool,
    active_key: str = "all",
) -> None:
    """Disable 0-count or unsupervised-unavailable Filter entries while keeping all visible.

    Args:
        combo: Target Filter combo box.
        supervised_available: Whether RF/CV supervised diagnostics are present.
        active_key: Currently active filter key kept enabled even at ``0`` matches.
    """
    model = combo.model()
    if not isinstance(model, QtGui.QStandardItemModel):
        return
    for row in range(combo.count()):
        if combo.itemData(row, SECTION_HEADER_ROLE):
            continue
        key = str(combo.itemData(row) or "all")
        req_sup = bool(combo.itemData(row, REQ_SUPERVISED_ROLE))
        cnt = int(combo.itemData(row, COUNT_ROLE) or 0)
        enabled = (key in ("all", active_key) or cnt > 0) and (supervised_available or not req_sup)
        item = model.item(row)
        if item is not None:
            item.setEnabled(enabled)


def sync_filter_highlight(combo: QtWidgets.QComboBox, filter_key: str) -> None:
    """Tint the Filter selector with warm amber highlight when a subset slice is active.

    Args:
        combo: Target Filter combo box.
        filter_key: Active filter key string.
    """
    active = bool(filter_key) and filter_key != "all"
    if combo.property("filterActive") != active:
        combo.setProperty("filterActive", active)
        combo.style().unpolish(combo)
        combo.style().polish(combo)


def populate_filter_combo(
    combo: QtWidgets.QComboBox,
    options: Sequence[FilterOption],
    *,
    active_key: str,
    supervised_available: bool,
) -> None:
    """Repopulate the grouped Filter combo box with behavior-scoped counts.

    Args:
        combo: Target Filter combo box.
        options: Ordered :class:`FilterOption` items.
        active_key: Currently active filter key to re-select.
        supervised_available: Whether supervised BALE diagnostics exist.
    """
    combo.blockSignals(True)
    combo.clear()
    added_checks = False
    added_comments = False
    for opt in options:
        if opt.group == "checks" and not added_checks:
            add_filter_section_header(combo, "BALE CHECKS")
            added_checks = True
        elif opt.group == "comments" and not added_comments:
            add_filter_section_header(combo, "COMMENTS & TAGS")
            added_comments = True
        combo.addItem(opt.label, opt.key)
        row = combo.count() - 1
        combo.setItemData(row, opt.requires_supervised, REQ_SUPERVISED_ROLE)
        combo.setItemData(row, opt.count, COUNT_ROLE)

    sync_filter_combo_states(
        combo, supervised_available=supervised_available, active_key=active_key
    )
    idx = combo.findData(active_key)
    combo.setCurrentIndex(idx if idx >= 0 else 0)
    sync_filter_highlight(combo, str(combo.currentData() or "all"))
    combo.blockSignals(False)


def apply_supervised_combo_states(
    lens_combo: QtWidgets.QComboBox,
    order_combo: QtWidgets.QComboBox,
    *,
    supervised_available: bool,
) -> None:
    """Enable or disable RF/supervised items cleanly based on cohort supervision.

    Args:
        lens_combo: Feature Space combo box.
        order_combo: Ordering metric combo box.
        supervised_available: Whether RF weights and proximity exist.
    """
    for combo, spec_map in (
        (lens_combo, {s.key: s for s in LENS_SPECS}),
        (order_combo, {s.key: s for s in ORDER_SPECS}),
    ):
        model = combo.model()
        if not isinstance(model, QtGui.QStandardItemModel):
            continue
        for row in range(combo.count()):
            key = str(combo.itemData(row) or "")
            spec = spec_map.get(cast(BvLensKey, key)) or spec_map.get(
                cast(EmbeddingOrderMethod, key)
            )
            item = model.item(row)
            if item is None or spec is None:
                continue
            enabled = supervised_available or not spec.requires_supervised
            item.setEnabled(enabled)
            item.setToolTip(
                ""
                if enabled
                else "Requires manual labels in at least 2 classes. "
                "Switch Source to Labels or Both to use classifier-based distance."
            )


def refresh_order_combo(
    lens_combo: QtWidgets.QComboBox,
    order_combo: QtWidgets.QComboBox,
    *,
    mode: str,
    supervised_available: bool,
) -> None:
    """Repopulate Sort combo with metrics supported by ``mode`` cleanly.

    Args:
        lens_combo: Feature Space combo box.
        order_combo: Sort metric combo box.
        mode: Active view mode key.
        supervised_available: Whether supervised BALE diagnostics exist.
    """
    prev = str(order_combo.currentData() or "")
    eff_mode = "review" if mode == "review" else ("continuum" if mode == "continuum" else "rows")
    specs = orders_for_mode(eff_mode)
    order_combo.blockSignals(True)
    order_combo.clear()
    for spec in specs:
        order_combo.addItem(spec.label, spec.key)
    apply_supervised_combo_states(
        lens_combo, order_combo, supervised_available=supervised_available
    )
    target = prev if any(s.key == prev for s in specs) else default_order_for_mode(eff_mode)
    idx = order_combo.findData(target)
    if idx >= 0:
        order_combo.setCurrentIndex(idx)
    order_combo.blockSignals(False)


def populate_class_combos(
    class_a_combo: QtWidgets.QComboBox,
    class_b_combo: QtWidgets.QComboBox,
    review_combo: QtWidgets.QComboBox,
    classes: list[str],
    class_counts: dict[str, int] | None,
) -> None:
    """Populate Class A, Class B, and Review Behavior dropdowns preserving selection.

    Args:
        class_a_combo: Continuum left-pole selector.
        class_b_combo: Continuum right-pole selector.
        review_combo: Review single-behavior selector.
        classes: Ordered class list.
        class_counts: Optional per-class bout counts.
    """
    prev_a = class_a_combo.currentData()
    prev_b = class_b_combo.currentData()
    prev_rev = review_combo.currentData()
    for combo in (class_a_combo, class_b_combo, review_combo):
        combo.blockSignals(True)
        combo.clear()
    if len(classes) > 1:
        total = (
            sum(int(class_counts.get(c, 0)) for c in classes) if class_counts is not None else None
        )
        all_lbl = f"All Behaviors ({total})" if total is not None else "All Behaviors"
        review_combo.addItem(all_lbl, ALL_BEHAVIORS_KEY)
    for combo in (class_a_combo, class_b_combo, review_combo):
        for cls_name in classes:
            cnt = class_counts.get(cls_name) if class_counts is not None else None
            label = f"{cls_name} ({cnt})" if cnt is not None else cls_name
            combo.addItem(label, cls_name)
    if classes:
        idx_a = class_a_combo.findData(prev_a)
        class_a_combo.setCurrentIndex(idx_a if idx_a >= 0 else 0)
        idx_b = class_b_combo.findData(prev_b)
        class_b_combo.setCurrentIndex(idx_b if idx_b >= 0 else (1 if len(classes) > 1 else 0))
        idx_r = review_combo.findData(prev_rev)
        if idx_r >= 0:
            review_combo.setCurrentIndex(idx_r)
        else:
            first_real = review_combo.findData(classes[0])
            review_combo.setCurrentIndex(first_real if first_real >= 0 else 0)
    for combo in (class_a_combo, class_b_combo, review_combo):
        combo.blockSignals(False)
