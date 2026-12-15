"""Tests for jabs.bale.models."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from jabs.bale.models import BaleReport


def _row(source: str, **kw: Any) -> dict[str, Any]:
    """One export row with neutral scores, overridden by ``kw``."""
    row: dict[str, Any] = {
        "source": source,
        "confusion_or_doubt_score": 0.0,
        "transition_score": 0.0,
        "outlier_score": 0.0,
        "outlier_votes_5": 0,
        "suggested_trim_start": None,
        "suggested_split_frame": None,
    }
    row.update(kw)
    return row


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run ``BaleReport.to_dict`` over ``rows`` with stand-ins for the rest of the report."""
    report = SimpleNamespace(
        to_dataframe=lambda: pd.DataFrame(rows),
        project_dir="/project",
        behavior="grooming",
        is_multiclass=False,
        space="features",
        feature_matrix=SimpleNamespace(
            skipped_stale_cache_tracks=0, skipped_missing_cache_tracks=0
        ),
        cv_groups_count=0,
        jabs_threshold_met=False,
        dual_class_cv_met=False,
        embedding=SimpleNamespace(
            optimal_k=2, silhouette=0.5, pca_explained_variance_ratio=np.array([0.5])
        ),
        timings_ms={},
        origin_source=None,
    )
    return BaleReport.to_dict(report)  # type: ignore[arg-type]


def test_summary_counts_use_the_review_queue_thresholds() -> None:
    """The flagged-bout counts match the thresholds behind each row's recommended action.

    Each row sits between the old export thresholds and the review queue's, so the
    counts would be wrong if they drifted from recommended_action again.
    """
    summary = _summary(
        [
            # Flipped at confusion >= 0.65 (the old count needed 0.70)
            _row("labeled", confusion_or_doubt_score=0.67),
            # Trimmed at transition >= 0.50 with a suggested trim (the old count needed 0.55)
            _row("labeled", transition_score=0.52, suggested_trim_start=10),
            # Split at transition >= 0.50 with a suggested split
            _row("labeled", transition_score=0.52, suggested_split_frame=20),
            # High transition but nothing to trim or split: not chimeric
            _row("labeled", transition_score=0.90),
            # An outlier by 4 of 5 votes, whatever its score (the old count needed 0.80)
            _row("labeled", outlier_votes_5=4, outlier_score=0.60),
            # A high outlier score with too few votes: not an outlier
            _row("labeled", outlier_votes_5=3, outlier_score=0.95),
            # A doubtful prediction at >= 0.65 (the old count needed 0.70)
            _row("predicted", confusion_or_doubt_score=0.67),
        ]
    )

    assert summary["high_confusion_labeled_count"] == 1
    assert summary["chimeric_labeled_count"] == 2
    assert summary["outlier_labeled_count"] == 1
    assert summary["high_doubt_predicted_count"] == 1
