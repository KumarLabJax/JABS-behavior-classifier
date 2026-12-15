"""BALE's per-bout triage rules (``jabs.bale.triage``)."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from jabs.bale.models import BoutRecord
from jabs.bale.triage import (
    bout_class_key,
    bout_is_flagged,
    bout_is_label_halo,
    bout_needs_review,
    bout_priority_score,
    bout_state_key,
    recommended_action,
)
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR

NO_IDS: frozenset[int] = frozenset()


def _bout(
    source: str = "labeled",
    *,
    bout_id: int = 0,
    is_positive: bool = True,
    class_name: str = "Grooming",
    is_label_halo: bool = False,
    postproc_fragility: float = 0.0,
) -> BoutRecord:
    """Build one bout with the fields the triage rules read."""
    return BoutRecord(
        bout_id=bout_id,
        source=source,
        video="v.mp4",
        identity=0,
        behavior="Grooming",
        class_name=class_name,
        is_positive=is_positive,
        start_frame=0,
        end_frame=9,
        duration_frames=10,
        postproc_fragility=postproc_fragility,
        is_label_halo=is_label_halo,
    )


def _diag(
    *,
    confusion: float = 0.0,
    knn: float = 0.0,
    transition: float = 0.0,
    outlier_score: float = 0.0,
    outlier_votes: int = 0,
    trim: tuple[int, int] | None = None,
    split: int | None = None,
) -> SimpleNamespace:
    """Build diagnostics for a single bout (index 0) with the arrays the rules read."""
    return SimpleNamespace(
        confusion_scores=np.array([confusion]),
        knn_disagreement=np.array([knn]),
        transition_scores=np.array([transition]),
        outlier_scores=np.array([outlier_score]),
        outlier_votes=np.array([outlier_votes]),
        suggested_trim_bounds=[trim],
        suggested_split_frame=[split],
    )


def _needs_review(rec: BoutRecord, diag: SimpleNamespace, mode: str, **ids: frozenset) -> bool:
    """Call ``bout_needs_review`` for bout 0 with empty id sets unless given."""
    return bout_needs_review(
        rec,
        0,
        diag,
        mode=mode,
        reviewed_ids=ids.get("reviewed", NO_IDS),
        deleted_ids=ids.get("deleted", NO_IDS),
    )


@pytest.mark.parametrize(
    ("source", "origin_source", "is_label_halo", "expected"),
    [
        ("predicted", None, True, True),
        ("predicted", None, False, False),
        ("labeled", None, True, False),
        ("labeled", "predicted", True, True),
    ],
    ids=["predicted-halo", "predicted-plain", "labeled-halo", "relabeled-from-prediction"],
)
def test_bout_is_label_halo(
    source: str, origin_source: str | None, is_label_halo: bool, expected: bool
) -> None:
    """A halo is judged by the bout's original source, so it survives relabeling."""
    rec = _bout(source, is_label_halo=is_label_halo)
    if origin_source is not None:
        rec.origin_source = origin_source

    assert bout_is_label_halo(rec) is expected


@pytest.mark.parametrize(
    ("diag", "expected"),
    [
        (_diag(confusion=0.55), True),
        (_diag(confusion=0.54), False),
        (_diag(trim=(1, 2), transition=0.50), True),
        (_diag(trim=(1, 2), transition=0.49), False),
        (_diag(split=5, transition=0.50), True),
        (_diag(transition=0.90), False),
        (_diag(outlier_votes=4), True),
        (_diag(outlier_votes=3), False),
    ],
    ids=[
        "confusion-at-threshold",
        "confusion-below",
        "trim",
        "trim-weak-transition",
        "split",
        "transition-without-suggestion",
        "four-outlier-votes",
        "three-outlier-votes",
    ],
)
def test_audit_needs_review(diag: SimpleNamespace, expected: bool) -> None:
    """Audit Labels reviews a manual label that looks mislabeled, sloppy or unusual."""
    assert _needs_review(_bout("labeled"), diag, "audit") is expected


def test_audit_never_reviews_predictions() -> None:
    """Audit Labels only reviews manual labels."""
    assert _needs_review(_bout("predicted"), _diag(confusion=0.99), "audit") is False


@pytest.mark.parametrize(
    ("diag", "expected"),
    [
        (_diag(outlier_votes=3), True),
        (_diag(outlier_votes=2), False),
        (_diag(outlier_score=0.78), True),
        (_diag(outlier_score=0.77), False),
    ],
    ids=["three-votes", "two-votes", "score-at-threshold", "score-below"],
)
def test_subtypes_needs_review(diag: SimpleNamespace, expected: bool) -> None:
    """Sub-Types reviews labeled outliers by vote count or outlier score."""
    assert _needs_review(_bout("labeled"), diag, "subtypes") is expected


@pytest.mark.parametrize(
    ("rec", "expected"),
    [
        (_bout("predicted"), True),
        (_bout("predicted", is_label_halo=True), False),
        (_bout("labeled"), False),
    ],
    ids=["standalone-prediction", "label-edge-halo", "manual-label"],
)
def test_predict_needs_review(rec: BoutRecord, expected: bool) -> None:
    """Review Predictions reviews standalone predictions, not halos or manual labels."""
    assert _needs_review(rec, _diag(), "predict") is expected


@pytest.mark.parametrize("which", ["reviewed", "deleted"])
def test_reviewed_or_deleted_bouts_never_need_review(which: str) -> None:
    """A bout reviewed or deleted this session leaves the queue in every mode."""
    for mode in ("audit", "predict", "subtypes"):
        assert _needs_review(_bout("labeled"), _diag(confusion=1.0), mode, **{which: {0}}) is False


@pytest.mark.parametrize(
    ("mode", "rec", "confusion", "expected"),
    [
        ("audit", _bout("labeled"), 0.65, True),
        ("audit", _bout("labeled"), 0.64, False),
        ("predict", _bout("predicted"), 0.65, True),
        ("subtypes", _bout("labeled"), 1.0, False),
    ],
    ids=["audit-at-threshold", "audit-below", "predict", "never-in-subtypes"],
)
def test_bout_is_flagged(mode: str, rec: BoutRecord, confusion: float, expected: bool) -> None:
    """Flagged means needs review with high confusion, and never applies in Sub-Types."""
    flagged = bout_is_flagged(
        rec, 0, _diag(confusion=confusion), mode=mode, reviewed_ids=NO_IDS, deleted_ids=NO_IDS
    )

    assert flagged is expected


@pytest.mark.parametrize(
    ("rec", "diag", "expected"),
    [
        (_bout("predicted", postproc_fragility=0.5), _diag(confusion=0.5, knn=0.5), 0.5),
        (
            _bout("predicted", is_label_halo=True, postproc_fragility=0.5),
            _diag(confusion=0.5, knn=0.5),
            -0.5 + 0.4 * 0.5,
        ),
    ],
    ids=["standalone", "halo-ranks-below"],
)
def test_predict_priority(rec: BoutRecord, diag: SimpleNamespace, expected: float) -> None:
    """Predictions rank by weighted doubt; halos are pushed below standalone predictions."""
    score = bout_priority_score(rec, 0, diag, mode="predict", orig_boundary_flags={})

    assert score == pytest.approx(expected)


def test_subtypes_priority_is_the_outlier_score() -> None:
    """Sub-Types ranks by outlier score."""
    score = bout_priority_score(
        _bout(), 0, _diag(outlier_score=0.42), mode="subtypes", orig_boundary_flags={}
    )

    assert score == pytest.approx(0.42)


@pytest.mark.parametrize(
    ("diag", "flags", "expected"),
    [
        (_diag(confusion=0.3), {}, 0.3),
        (_diag(confusion=0.3, transition=0.9, trim=(1, 2)), {}, 0.88 * 0.9),
        (_diag(confusion=0.3, transition=0.9), {}, 0.3),
        (_diag(confusion=0.3, transition=0.9), {0: (True, False)}, 0.88 * 0.9),
        (_diag(confusion=0.3, transition=0.9, trim=(1, 2)), {0: (False, False)}, 0.3),
        (_diag(confusion=0.3, outlier_score=0.9, outlier_votes=4), {}, 0.75 * 0.9),
        (_diag(confusion=0.3, outlier_score=0.9, outlier_votes=3), {}, 0.3),
    ],
    ids=[
        "confusion",
        "current-trim",
        "no-suggestion",
        "original-trim-flag-wins",
        "original-no-flags-wins",
        "outlier-votes",
        "too-few-votes",
    ],
)
def test_audit_priority(
    diag: SimpleNamespace, flags: dict[int, tuple[bool, bool]], expected: float
) -> None:
    """Audit Labels ranks by the strongest signal; boundary flags from load time take precedence."""
    score = bout_priority_score(_bout(), 0, diag, mode="audit", orig_boundary_flags=flags)

    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    ("rec", "is_unlabeled", "all_mc", "expected"),
    [
        (_bout(), True, False, "unlabeled"),
        (_bout(is_positive=True), False, False, "pos"),
        (_bout(is_positive=False), False, False, "neg"),
        (_bout(is_positive=True, class_name="Rearing"), False, True, "class:Rearing"),
        (_bout(is_positive=True, class_name=MULTICLASS_NONE_BEHAVIOR), False, True, "pos"),
        (_bout(is_positive=False, class_name="Rearing"), False, True, "neg"),
    ],
    ids=["unlabeled", "pos", "neg", "all-mc-class", "all-mc-none", "all-mc-negative"],
)
def test_bout_class_key(rec: BoutRecord, is_unlabeled: bool, all_mc: bool, expected: str) -> None:
    """Class keys split pos/neg, or by class in the all-behaviors multi-class view."""
    assert bout_class_key(rec, is_unlabeled=is_unlabeled, all_multiclass_view=all_mc) == expected


@pytest.mark.parametrize(
    ("mode", "rec", "diag", "reviewed", "expected"),
    [
        ("audit", _bout("labeled"), _diag(), {0}, "reviewed"),
        ("predict", _bout("labeled"), _diag(), set(), "reviewed"),
        (
            "predict",
            _bout("predicted", is_label_halo=True),
            _diag(confusion=0.9),
            set(),
            "label_edge",
        ),
        ("predict", _bout("predicted"), _diag(confusion=0.9), set(), "flagged"),
        ("predict", _bout("predicted"), _diag(confusion=0.1), set(), "predicted"),
        ("audit", _bout("labeled"), _diag(confusion=0.9), set(), "flagged"),
        ("audit", _bout("labeled"), _diag(confusion=0.1), set(), "unreviewed"),
        ("subtypes", _bout("labeled"), _diag(confusion=0.9), set(), "unreviewed"),
    ],
    ids=[
        "reviewed",
        "predict-manual-label-counts-as-reviewed",
        "predict-halo-before-flagged",
        "predict-flagged",
        "predict-plain",
        "audit-flagged",
        "audit-unreviewed",
        "subtypes-never-flagged",
    ],
)
def test_bout_state_key(
    mode: str, rec: BoutRecord, diag: SimpleNamespace, reviewed: set[int], expected: str
) -> None:
    """Status keys are disjoint; a Label Edge halo is never reported as Flagged."""
    key = bout_state_key(rec, 0, diag, mode=mode, reviewed_ids=reviewed, deleted_ids=NO_IDS)

    assert key == expected


def _export_diag(**kw: Any) -> SimpleNamespace:
    """Build single-bout diagnostics with every score the export reads, all low unless given."""
    fields: dict[str, Any] = {
        "confusion": 0.0,
        "knn": 0.0,
        "transition": 0.0,
        "ood": 0.0,
        "votes": 0,
        "trim": None,
        "split": None,
    }
    fields.update(kw)
    return SimpleNamespace(
        confusion_scores=np.array([fields["confusion"]]),
        knn_disagreement=np.array([fields["knn"]]),
        transition_scores=np.array([fields["transition"]]),
        ood_scores=np.array([fields["ood"]]),
        outlier_votes=np.array([fields["votes"]]),
        suggested_trim_bounds=[fields["trim"]],
        suggested_split_frame=[fields["split"]],
    )


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"confusion": 0.65}, "Flip -> Neg (Inspect)"),
        ({"confusion": 0.65, "transition": 0.9, "trim": (2, 7)}, "Flip -> Neg (Inspect)"),
        ({"transition": 0.50, "trim": (2, 7)}, "Trim Ends -> 2-7"),
        ({"transition": 0.50, "split": 5}, "Split @ 5"),
        ({"transition": 0.49, "trim": (2, 7)}, "Keep (Clean)"),
        ({"confusion": 0.55}, "Borderline -> Keep or Flip to Neg (Inspect)"),
        ({"votes": 4}, "Inspect Outlier (4/5 votes)"),
        ({"votes": 3}, "Keep (Clean)"),
        ({}, "Keep (Clean)"),
    ],
    ids=[
        "mislabel",
        "mislabel-before-trim",
        "trim",
        "split",
        "weak-transition",
        "borderline",
        "outlier",
        "few-votes",
        "clean",
    ],
)
def test_recommended_action_for_a_label(kw: dict[str, Any], expected: str) -> None:
    """A label gets the Audit Labels badge's action, with the queue's thresholds."""
    assert recommended_action(_bout(), 0, _export_diag(**kw)) == expected


def test_recommended_action_flips_a_negative_label_to_positive() -> None:
    """A negative label's flip target is Pos."""
    rec = _bout(is_positive=False)
    assert recommended_action(rec, 0, _export_diag(confusion=0.7)) == "Flip -> Pos (Inspect)"


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"confusion": 0.65, "knn": 0.5}, "Mark False Pos -> Add Neg (0-9)"),
        ({"confusion": 0.65, "knn": 0.49}, "Confirm -> Add Pos (0-9)"),
        ({"ood": 0.85}, "Inspect OOD Novelty"),
        ({}, "Confirm -> Add Pos (0-9)"),
    ],
    ids=["false-positive", "neighbors-agree", "novel", "confirm"],
)
def test_recommended_action_for_a_prediction(kw: dict[str, Any], expected: str) -> None:
    """A prediction is flagged as a false positive at the Flagged confusion threshold."""
    assert recommended_action(_bout("predicted"), 0, _export_diag(**kw)) == expected


def test_recommended_action_for_a_label_edge_and_stitched_gap() -> None:
    """Label Edge halos and stitched gaps keep their own actions."""
    halo = _bout("predicted", is_label_halo=True)
    halo.halo_side = "after"
    assert recommended_action(halo, 0, _export_diag(confusion=0.9, knn=0.9)) == (
        "Label Edge (offset halo, 0-9)"
    )
    gap = _bout("predicted", postproc_fragility=0.35)
    assert recommended_action(gap, 0, _export_diag()) == "Split Stitched Gap"
