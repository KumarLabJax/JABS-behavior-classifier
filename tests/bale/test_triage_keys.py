"""Which edit each BALE triage key asks for (``jabs.bale.triage_keys``)."""

import pytest

from jabs.bale.models import BoutRecord
from jabs.bale.triage_keys import KEEP, NO_LABEL, TriageKeyEdit, triage_key_edit


def _bout(class_name: str = "Grooming", is_positive: bool = True) -> BoutRecord:
    """Build one bout."""
    return BoutRecord(
        bout_id=0,
        source="labeled",
        video="v.mp4",
        identity=0,
        behavior="Grooming",
        class_name=class_name,
        is_positive=is_positive,
        start_frame=0,
        end_frame=9,
        duration_frames=10,
    )


def _key(
    key: str,
    rec: BoutRecord | None = None,
    *,
    is_manual: bool = True,
    is_multiclass: bool = False,
    target_class: str = "Rearing",
) -> TriageKeyEdit:
    """Call ``triage_key_edit`` for a "Grooming" report."""
    return triage_key_edit(
        key,
        rec if rec is not None else _bout(),
        is_manual=is_manual,
        is_multiclass=is_multiclass,
        report_behavior="Grooming",
        target_class=target_class,
        display_behavior="Sniffing",
    )


def _edit(action: str, pos: bool | None = None, beh: str | None = None) -> TriageKeyEdit:
    """Build an expected guarded edit."""
    return TriageKeyEdit("edit", action, pos, beh)


@pytest.mark.parametrize(
    ("key", "is_multiclass", "expected"),
    [
        ("z", False, _edit("promote_prediction", True, "Grooming")),
        ("1", False, _edit("promote_prediction", True, "Grooming")),
        ("z", True, _edit("promote_prediction", True, "Rearing")),
        ("1", True, _edit("promote_prediction", True, "Rearing")),
        ("c", False, _edit("promote_prediction", False, "Grooming")),
        ("2", False, _edit("promote_prediction", False, "Grooming")),
        ("c", True, _edit("promote_prediction", False, "Sniffing")),
        ("2", True, _edit("promote_prediction", False, "Sniffing")),
        ("x", False, NO_LABEL),
        ("x", True, NO_LABEL),
    ],
)
def test_prediction(key: str, is_multiclass: bool, expected: TriageKeyEdit) -> None:
    """Keys promote a prediction to a label, or leave it unlabeled."""
    assert _key(key, is_manual=False, is_multiclass=is_multiclass) == expected


@pytest.mark.parametrize("is_multiclass", [False, True], ids=["binary", "multiclass"])
def test_x_removes_a_manual_label(is_multiclass: bool) -> None:
    """X removes a manual label."""
    assert _key("x", is_multiclass=is_multiclass) == _edit("delete")


@pytest.mark.parametrize(
    ("key", "is_positive", "expected"),
    [
        ("z", True, KEEP),
        ("z", False, _edit("flip", True, "Grooming")),
        ("c", False, KEEP),
        ("c", True, _edit("flip", False, "Grooming")),
        ("1", True, KEEP),
        ("1", False, KEEP),
        ("2", True, _edit("flip", False, "Grooming")),
        ("2", False, _edit("flip", True, "Grooming")),
    ],
)
def test_binary_manual_label(key: str, is_positive: bool, expected: TriageKeyEdit) -> None:
    """In a binary project, keys keep or flip a manual label of the report's behavior."""
    assert _key(key, _bout(is_positive=is_positive)) == expected


@pytest.mark.parametrize(
    ("key", "class_name", "expected"),
    [
        ("z", "Rearing", KEEP),
        ("z", "Grooming", _edit("flip", True, "Rearing")),
        ("z", "None", _edit("flip", True, "Rearing")),
        ("c", "None", KEEP),
        ("c", "Grooming", _edit("flip", False, "Grooming")),
        ("1", "Rearing", KEEP),
        ("1", "None", KEEP),
        ("1", "Grooming", _edit("flip", True, "Rearing")),
        ("2", "None", _edit("flip", True, "Rearing")),
        ("2", "Grooming", _edit("flip", False, "Grooming")),
    ],
)
def test_multiclass_manual_label(key: str, class_name: str, expected: TriageKeyEdit) -> None:
    """In a multi-class project, keys compare the label with the target class and None."""
    assert _key(key, _bout(class_name=class_name), is_multiclass=True) == expected
