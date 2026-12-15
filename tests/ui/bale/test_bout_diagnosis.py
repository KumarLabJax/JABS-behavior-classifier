"""The issue BALE shows for one bout (``jabs.ui.bale.bout_diagnosis``)."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from jabs.bale.models import BoutRecord
from jabs.ui.bale.bout_diagnosis import BoutIssue, describe_bout_issue


def _bout(
    source: str = "labeled",
    *,
    behavior: str = "Grooming",
    class_name: str = "Grooming",
    is_positive: bool = True,
    duration_frames: int = 10,
    postproc_fragility: float = 0.0,
    is_label_halo: bool = False,
    halo_side: str = "",
    halo_distance_frames: int | None = None,
) -> BoutRecord:
    """Build one bout with the fields the diagnosis reads."""
    return BoutRecord(
        bout_id=7,
        source=source,
        video="v.mp4",
        identity=0,
        behavior=behavior,
        class_name=class_name,
        is_positive=is_positive,
        start_frame=0,
        end_frame=duration_frames - 1,
        duration_frames=duration_frames,
        postproc_fragility=postproc_fragility,
        is_label_halo=is_label_halo,
        halo_side=halo_side,
        halo_distance_frames=halo_distance_frames,
    )


def _diag(
    *,
    confusion: float = 0.0,
    knn: float = 0.0,
    transition: float = 0.0,
    mean_p: float = 0.5,
    ood: float = 0.0,
    outlier_score: float = 0.0,
    outlier_votes: int = 0,
    trim: tuple[int, int] | None = None,
    split: int | None = None,
    knn_class: str | None = None,
    oof_class: str | None = None,
) -> SimpleNamespace:
    """Build diagnostics for a single bout (index 0) with the fields the diagnosis reads."""
    return SimpleNamespace(
        confusion_scores=np.array([confusion]),
        knn_disagreement=np.array([knn]),
        transition_scores=np.array([transition]),
        oof_mean_probs=np.array([mean_p]),
        ood_scores=np.array([ood]),
        outlier_scores=np.array([outlier_score]),
        outlier_votes=np.array([outlier_votes]),
        suggested_trim_bounds=[trim],
        suggested_split_frame=[split],
        knn_majority_class=[knn_class] if knn_class is not None else [],
        oof_top_class=[oof_class] if oof_class is not None else [],
    )


def _emb(
    *,
    cluster: int = 2,
    top_feats: list[tuple[str, float]] | None = None,
    cluster_feats: list[tuple[str, float]] | None = None,
) -> SimpleNamespace:
    """Build an embedding for a single bout (index 0) in ``cluster`` of 3 groups."""
    return SimpleNamespace(
        cluster_labels=np.array([cluster]),
        top_z_diffs_per_bout=[top_feats] if top_feats is not None else [],
        cluster_top_features={cluster: cluster_feats} if cluster_feats is not None else {},
        optimal_k=3,
    )


def _describe(
    rec: BoutRecord,
    diag: SimpleNamespace | None = None,
    emb: SimpleNamespace | None = None,
    *,
    mode: str = "audit",
    is_multiclass: bool = False,
    saved_note: str | None = None,
    is_unlabeled: bool = False,
    fps: float = 30.0,
) -> BoutIssue:
    """Call ``describe_bout_issue`` for bout 0 of a "Grooming" report."""
    return describe_bout_issue(
        rec,
        0,
        diag if diag is not None else _diag(),
        emb if emb is not None else _emb(),
        mode=mode,
        is_multiclass=is_multiclass,
        report_behavior="Grooming",
        saved_note=saved_note,
        is_unlabeled=is_unlabeled,
        fps_for_video=lambda _video: fps,
    )


def test_result_is_a_named_tuple_that_unpacks_four_ways() -> None:
    """Callers unpack the result into four values and index its badge."""
    issue = _describe(_bout())
    badge, fix, diagnosis, severity = issue
    assert (badge, fix, diagnosis, severity) == (
        issue.badge,
        issue.suggested_fix,
        issue.diagnosis,
        issue.severity,
    )
    assert issue[0] == "Clean"


@pytest.mark.parametrize(
    ("is_unlabeled", "expected"),
    [
        (
            False,
            BoutIssue(
                "✓ Saved",
                "Kept",
                "Kept. Annotation saved to disk and synced with the JABS timeline.",
                "ok",
            ),
        ),
        (
            True,
            BoutIssue(
                "○ No Label",
                "Kept",
                "Kept. Saved as examined for this project — press [V] to unmark or [Z]/[C] to label.",
                "neutral",
            ),
        ),
    ],
    ids=["labeled", "unlabeled"],
)
def test_saved_note_takes_precedence(is_unlabeled: bool, expected: BoutIssue) -> None:
    """A saved note wins over a diagnosis that would otherwise flag the bout."""
    issue = _describe(_bout(), _diag(confusion=0.9), saved_note="Kept", is_unlabeled=is_unlabeled)
    assert issue == expected


def test_empty_saved_note_still_counts_as_saved() -> None:
    """A saved note of ``""`` is still a saved note; only ``None`` means none."""
    assert _describe(_bout(), saved_note="").badge == "✓ Saved"


@pytest.mark.parametrize(
    ("side", "distance", "badge", "dist_text"),
    [
        ("before", 0, "Label Edge (Onset)", "touching an existing label"),
        ("after", 3, "Label Edge (Offset)", "3f from an existing label"),
        ("between", None, "Label Edge (Bridge)", "adjacent to an existing label"),
        ("", None, "Label Edge (Halo)", "adjacent to an existing label"),
    ],
    ids=["onset", "offset", "bridge", "halo"],
)
def test_predicted_label_edge(side: str, distance: int | None, badge: str, dist_text: str) -> None:
    """A predicted halo fragment is a Label Edge, named for its side and distance."""
    rec = _bout(
        "predicted",
        duration_frames=15,
        is_label_halo=True,
        halo_side=side,
        halo_distance_frames=distance,
    )
    issue = _describe(rec, _diag(confusion=0.9, knn=0.9, mean_p=0.42))
    assert issue.badge == badge
    assert issue.suggested_fix == "Extend [Z], Skip [X], or Seen [V]"
    assert issue.severity == "tag"
    assert f"(15f / 0.50s, {dist_text}, mean P=0.42)" in issue.diagnosis
    assert "[C] for Not-Grooming" in issue.diagnosis


def test_frame_rate_is_resolved_only_for_a_label_edge() -> None:
    """The frame-rate callable is called for a Label Edge only, since it can read files."""
    fps = mock.Mock(return_value=30.0)
    for rec in (_bout("predicted"), _bout("labeled"), _bout("predicted", is_label_halo=True)):
        describe_bout_issue(
            rec,
            0,
            _diag(),
            _emb(),
            mode="predict",
            is_multiclass=False,
            report_behavior="Grooming",
            saved_note=None,
            is_unlabeled=False,
            fps_for_video=fps,
        )
    fps.assert_called_once_with("v.mp4")


@pytest.mark.parametrize(
    ("is_multiclass", "knn_class", "fix", "nearest"),
    [
        (False, None, "Mark Not-Grooming [C]", "Not-Grooming"),
        (True, "Rearing", "Assign Rearing [Z] or None [C]", "Rearing"),
        (True, "Grooming", "Mark None [C]", "None"),
    ],
    ids=["binary", "multiclass-other-class", "multiclass-same-class"],
)
def test_predicted_false_positive(
    is_multiclass: bool, knn_class: str | None, fix: str, nearest: str
) -> None:
    """A confusing prediction whose neighbors disagree is a suspected false positive."""
    issue = _describe(
        _bout("predicted"),
        _diag(confusion=0.65, knn=0.5, knn_class=knn_class),
        is_multiclass=is_multiclass,
    )
    assert issue.badge == "False Pos? (65%)"
    assert issue.suggested_fix == fix
    assert issue.severity == "error"
    assert issue.diagnosis.endswith(f"4/7 nearest human-labeled bouts are {nearest}.")


def test_predicted_stitched_gap() -> None:
    """A prediction stitched across many dropout frames is a Stitched Gap."""
    issue = _describe(_bout("predicted", postproc_fragility=0.35), _diag(confusion=0.65))
    assert issue[:2] == ("Stitched Gap", "Play Clip & Confirm [Z] or Split")
    assert "(35% gap frames)" in issue.diagnosis
    assert issue.severity == "warn"


@pytest.mark.parametrize(
    ("top_feats", "snippet"),
    [
        ([("speed", 1.25), ("turn", -2.0), ("other", 0.1)], "speed (+1.2 SD), turn (-2.0 SD)"),
        (None, "core features"),
    ],
    ids=["top-features", "no-features"],
)
def test_predicted_novel(top_feats: list[tuple[str, float]] | None, snippet: str) -> None:
    """A prediction far outside the training data is Novel, citing its top two features."""
    issue = _describe(_bout("predicted"), _diag(ood=0.85), _emb(top_feats=top_feats))
    assert issue.badge == "Novel / Unseen"
    assert f"training coverage ({snippet})" in issue.diagnosis
    assert issue.severity == "warn"


@pytest.mark.parametrize(
    ("is_multiclass", "oof_class", "nearest_text"),
    [
        (False, None, None),
        (True, "Rearing", "nearest class: Rearing"),
        (True, "None", None),
    ],
    ids=["binary", "multiclass-alternative", "multiclass-alternative-is-none"],
)
def test_predicted_uncertain(
    is_multiclass: bool, oof_class: str | None, nearest_text: str | None
) -> None:
    """Any other prediction is Uncertain, naming a different nearest class when there is one."""
    issue = _describe(
        _bout("predicted"),
        _diag(confusion=0.3, mean_p=0.61, oof_class=oof_class),
        is_multiclass=is_multiclass,
    )
    assert issue.badge == "Uncertain (30%)"
    assert issue.suggested_fix == "Confirm Grooming [Z], Skip [X], or Not [C]"
    assert issue.severity == "info"
    assert issue.diagnosis.startswith("Predicted Grooming (mean P=0.61")
    if nearest_text is None:
        assert "nearest class" not in issue.diagnosis
        assert issue.diagnosis.endswith("[C] to mark as hard negative.")
    else:
        assert nearest_text in issue.diagnosis


@pytest.mark.parametrize(
    ("votes", "score"),
    [(3, 0.0), (0, 0.78)],
    ids=["votes", "score"],
)
def test_subtypes_outlier(votes: int, score: float) -> None:
    """In Sub-Types mode, a labeled bout with enough outlier votes or score is an Outlier."""
    issue = _describe(
        _bout(),
        _diag(outlier_votes=votes, outlier_score=score),
        _emb(cluster=2, top_feats=[("speed", 1.0)]),
        mode="subtypes",
    )
    assert issue.badge == f"Outlier ({votes}/5) • G2"
    assert issue.diagnosis.endswith("Deviates most on speed (+1.0 SD).")
    assert issue.severity == "warn"


@pytest.mark.parametrize(
    ("cluster_feats", "description"),
    [
        ([("speed", 1.0), ("turn", -0.5)], "speed (+1.0 SD), turn (-0.5 SD)"),
        (None, "core features"),
    ],
    ids=["group-features", "no-group-features"],
)
def test_subtypes_group(cluster_feats: list[tuple[str, float]] | None, description: str) -> None:
    """In Sub-Types mode, any other labeled bout shows its group's defining features."""
    issue = _describe(_bout(), _diag(), _emb(cluster_feats=cluster_feats), mode="subtypes")
    assert issue == BoutIssue(
        "Group 2",
        f"Group profile: {description[:42]}",
        f"Assigned to behavioral Group 2 (of 3). Defining kinematics: {description}.",
        "ok",
    )


@pytest.mark.parametrize(
    ("is_positive", "is_multiclass", "oof_class", "fix"),
    [
        (True, False, None, "Switch to Not-Grooming [C]"),
        (False, False, None, "Switch to Grooming [Z]"),
        (True, True, "Rearing", "Assign Rearing [Z] or None [C]"),
    ],
    ids=["positive", "negative", "multiclass-alternative"],
)
def test_audit_likely_mislabel(
    is_positive: bool, is_multiclass: bool, oof_class: str | None, fix: str
) -> None:
    """In Audit Labels mode, a very confusing label is a Likely Mislabel."""
    issue = _describe(
        _bout(is_positive=is_positive),
        _diag(confusion=0.65, knn=1.0, oof_class=oof_class),
        is_multiclass=is_multiclass,
    )
    assert issue.badge == "Likely Mislabel (65%)"
    assert issue.suggested_fix == fix
    assert issue.severity == "error"
    assert f"{fix}, clear [X], or keep Grooming." in issue.diagnosis


def test_audit_none_behavior_falls_back_to_report_behavior() -> None:
    """A bout whose behavior is "None" uses the report's behavior as its opposite."""
    issue = _describe(_bout(behavior="None", is_positive=False), _diag(confusion=0.65))
    assert issue.suggested_fix == "Switch to Grooming [Z]"


@pytest.mark.parametrize(
    ("is_positive", "trim", "split", "badge", "fix", "keep_key"),
    [
        (True, (3, 8), None, "Trim Boundary", "Trim to 3\u20138 [T]", "Z"),
        (False, None, 5, "Chimeric Bout", "Split @ frame 5", "C"),
    ],
    ids=["trim", "split"],
)
def test_audit_boundary(
    is_positive: bool,
    trim: tuple[int, int] | None,
    split: int | None,
    badge: str,
    fix: str,
    keep_key: str,
) -> None:
    """In Audit Labels mode, a strong transition with a suggested trim or split shows it."""
    issue = _describe(
        _bout(is_positive=is_positive), _diag(transition=0.5, trim=trim, split=split)
    )
    assert issue[:2] == (badge, fix)
    assert issue.diagnosis.endswith(f"or [{keep_key}] to keep as-is.")
    assert issue.severity == "warn"


def test_audit_boundary_needs_a_strong_transition() -> None:
    """A suggested trim with a weak transition score is not a boundary issue."""
    assert _describe(_bout(), _diag(transition=0.49, trim=(3, 8))).badge == "Clean"


def test_audit_borderline() -> None:
    """In Audit Labels mode, a moderately confusing label is Borderline."""
    issue = _describe(_bout(), _diag(confusion=0.55))
    assert issue[:2] == ("Borderline (55%)", "Keep Grooming or Switch (Not-Grooming)")
    assert issue.severity == "warn"


@pytest.mark.parametrize(
    ("is_positive", "keep_key"), [(True, "Z"), (False, "C")], ids=["positive", "negative"]
)
def test_audit_outlier(is_positive: bool, keep_key: str) -> None:
    """In Audit Labels mode, a label with many outlier votes is an Outlier to verify."""
    issue = _describe(_bout(is_positive=is_positive), _diag(outlier_votes=4))
    assert issue[:2] == ("Outlier (4/5)", f"Keep [{keep_key}] after verifying clip")
    assert issue.severity == "warn"


def test_audit_clean() -> None:
    """In Audit Labels mode, a label with no issue is Clean."""
    assert _describe(_bout(), _diag(confusion=0.2)) == BoutIssue(
        "Clean",
        "No change needed",
        "Consistent Grooming bout (80% out-of-fold agreement, Group 2).",
        "ok",
    )
