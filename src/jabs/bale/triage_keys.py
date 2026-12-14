"""Which edit each BALE triage key asks for on the selected bout.

The keys are Z (behavior), C (not-behavior / None), X (no label), 1 (primary action)
and 2 (secondary action). A key keeps the bout's label as it is, leaves a prediction
unlabeled, or asks for a guarded label edit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

if TYPE_CHECKING:
    from .models import BoutRecord
    from .relabel_guard import EditAction

logger = logging.getLogger(__name__)

TriageKey = Literal["z", "c", "x", "1", "2"]


@dataclass(frozen=True)
class TriageKeyEdit:
    """What a triage key does to the selected bout.

    Attributes:
        kind: ``"keep"`` to keep the label as it is, ``"no_label"`` to leave a
            prediction unlabeled, or ``"edit"`` for a guarded label edit.
        action: The edit action, for ``"edit"``.
        target_is_positive: The edit's target polarity, or None.
        target_behavior: The edit's target behavior, or None.
    """

    kind: Literal["keep", "no_label", "edit"]
    action: EditAction | None = None
    target_is_positive: bool | None = None
    target_behavior: str | None = None


KEEP = TriageKeyEdit("keep")
NO_LABEL = TriageKeyEdit("no_label")


def _edit(
    action: EditAction,
    target_is_positive: bool | None = None,
    target_behavior: str | None = None,
) -> TriageKeyEdit:
    """Return a guarded edit."""
    return TriageKeyEdit("edit", action, target_is_positive, target_behavior)


def triage_key_edit(
    key: TriageKey,
    rec: BoutRecord,
    *,
    is_manual: bool,
    is_multiclass: bool,
    report_behavior: str,
    target_class: str,
    display_behavior: str,
) -> TriageKeyEdit:
    """Return what a triage key does to a bout.

    A prediction (no manual label) is promoted to a label by Z and 1 (positive) or
    by C and 2 (negative), and left unlabeled by X. For a manual label:

    - Z labels it the target class, keeping it if it already is.
    - C labels it negative (None in a multi-class project), keeping it if it already is.
    - X removes the label.
    - 1 keeps it, except that a multi-class label of another behavior is switched
      to the target class.
    - 2 switches it: to the opposite polarity, or in a multi-class project from
      None to the target class and from a behavior to None.

    Args:
        key: The triage key.
        rec: The selected bout.
        is_manual: Whether the bout holds an active manual label.
        is_multiclass: Whether the project is multi-class.
        report_behavior: The report's behavior, the target of binary edits.
        target_class: The class chosen as the positive target.
        display_behavior: The bout's most informative behavior name, used when a
            multi-class prediction is promoted to a negative label.

    Returns:
        The edit the key asks for.
    """
    if key == "x":
        return NO_LABEL if not is_manual else _edit("delete")

    if not is_manual:
        if key in ("z", "1"):
            return _edit(
                "promote_prediction",
                target_is_positive=True,
                target_behavior=target_class if is_multiclass else report_behavior,
            )
        return _edit(
            "promote_prediction",
            target_is_positive=False,
            target_behavior=display_behavior if is_multiclass else report_behavior,
        )

    if key == "z":
        if is_multiclass:
            if rec.class_name == target_class:
                return KEEP
            return _edit("flip", target_is_positive=True, target_behavior=target_class)
        if rec.is_positive:
            return KEEP
        return _edit("flip", target_is_positive=True, target_behavior=report_behavior)

    if key == "c":
        if is_multiclass:
            if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
                return KEEP
            return _edit("flip", target_is_positive=False, target_behavior=rec.class_name)
        if not rec.is_positive:
            return KEEP
        return _edit("flip", target_is_positive=False, target_behavior=report_behavior)

    if key == "1":
        if (
            is_multiclass
            and rec.class_name != MULTICLASS_NONE_BEHAVIOR
            and target_class != rec.class_name
        ):
            return _edit("flip", target_is_positive=True, target_behavior=target_class)
        return KEEP

    # key == "2"
    if is_multiclass:
        if rec.class_name == MULTICLASS_NONE_BEHAVIOR:
            return _edit("flip", target_is_positive=True, target_behavior=target_class)
        return _edit("flip", target_is_positive=False, target_behavior=rec.class_name)
    return _edit("flip", target_is_positive=not rec.is_positive, target_behavior=report_behavior)
