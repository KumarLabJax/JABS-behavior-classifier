"""Shared offscreen stubs and synthetic cohort fixtures for BV UI tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from jabs.bale.models import BoutFeatureMatrix, BoutRecord
from jabs.bale.outlier_and_confusion import compute_confusion_and_outliers
from jabs.continuum.models import (
    CohortScope,
    ContinuumCohort,
    ContinuumCohortBundle,
    ContinuumSample,
    TileFrameBuffer,
)
from jabs.core.enums import ClassifierMode

try:
    from PySide6 import QtCore, QtWidgets

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class StubSettingsManager:
    """Minimal multiclass settings_manager stub for BoutContinuumDialog tests."""

    classifier_mode = ClassifierMode.MULTICLASS
    behavior_names: ClassVar[list[str]] = ["BodyTwitch", "Startle", "HTR"]


class StubBinarySettingsManager:
    """Minimal binary-mode settings_manager stub."""

    classifier_mode = ClassifierMode.BINARY
    behavior_names: ClassVar[list[str]] = ["HTR"]


class StubProject:
    """Minimal multiclass JABS Project stub for offscreen dialog tests."""

    settings_manager = StubSettingsManager()


class StubBinaryProject:
    """Minimal binary JABS Project stub."""

    settings_manager = StubBinarySettingsManager()


def make_buffer_for_record(
    bout_idx: int,
    rec: BoutRecord,
    *,
    score: float = 0.0,
    rank: int | None = None,
    grid_row: int = 0,
    grid_col: int = 0,
) -> TileFrameBuffer:
    """Build a lightweight synthetic :class:`TileFrameBuffer` for UI tests.

    Args:
        bout_idx: Index into ``cohort.records``.
        rec: Backing :class:`BoutRecord`.
        score: Continuum/embedding scalar coordinate.
        rank: Optional 1-based global rank.
        grid_row: Target grid row coordinate.
        grid_col: Target grid column coordinate.

    Returns:
        Populated :class:`TileFrameBuffer`.
    """
    sample = ContinuumSample(
        bout_index=bout_idx,
        record=rec,
        continuum_score=score,
        rank=rank if rank is not None else bout_idx + 1,
        role_tag="border",
        anchor_frame=rec.start_frame + 5,
        fps=30.0,
        context_start_frame=max(0, rec.start_frame - 10),
        context_end_frame=rec.end_frame + 10,
        grid_row=grid_row,
        grid_col=grid_col,
    )
    t_sec = np.linspace(-0.5, 0.5, 11, dtype=np.float64)
    ego = np.full((11, 64, 64, 3), 120, dtype=np.uint8)
    arena = np.full((11, 64, 64), 80, dtype=np.uint8)
    return TileFrameBuffer(
        sample=sample,
        egocentric_rgb=ego,
        arena_gray=arena,
        relative_time_sec=t_sec,
        bout_start_sec=-0.1,
        bout_end_sec=0.1,
        actual_fps=30.0,
        alignment_mode="onset_12h",
        unrotated_fallback=False,
    )


def make_fake_cohort_and_buffers(
    n_rows: int = 2, n_cols: int = 5
) -> tuple[ContinuumCohort, list[TileFrameBuffer]]:
    """Build deterministic Y x X cohort and pre-populated tile buffers.

    Args:
        n_rows: Number of rows.
        n_cols: Number of columns per row.

    Returns:
        Tuple ``(cohort, buffers)``.
    """
    records: list[BoutRecord] = []
    buffers: list[TileFrameBuffer] = []
    total = n_rows * n_cols
    X_std = np.zeros((total, 4), dtype=np.float64)
    for idx in range(total):
        r, c = idx // n_cols, idx % n_cols
        cls_name = "BodyTwitch" if r == 0 else "Startle"
        X_std[idx, 0] = -2.0 + 0.45 * idx
        rec = BoutRecord(
            bout_id=idx,
            source="labeled",
            video=f"study_393.cage_{3500 + idx}.mp4",
            identity=0,
            behavior=cls_name,
            class_name=cls_name,
            is_positive=True,
            start_frame=100 + idx,
            end_frame=110 + idx,
            duration_frames=11,
        )
        records.append(rec)
        buffers.append(
            make_buffer_for_record(
                idx,
                rec,
                score=float(X_std[idx, 0]),
                grid_row=r,
                grid_col=c,
            )
        )
    cohort = ContinuumCohort(
        records=records,
        X_std=X_std,
        feature_names=["f0", "f1", "f2", "f3"],
        available_classes=["BodyTwitch", "Startle", "HTR"],
        is_multiclass=True,
        skipped_stale_cache_count=0,
    )
    return cohort, buffers


def make_ui_bundle(
    *,
    scope: CohortScope = "labeled_only",
    n_per_class: int = 16,
    classes: tuple[str, ...] = ("BodyTwitch", "Startle"),
) -> ContinuumCohortBundle:
    """Build a synthetic :class:`ContinuumCohortBundle` with real BALE diagnostics.

    Args:
        scope: ``"labeled_only"``, ``"preds_only"``, or ``"labeled_and_preds"``.
        n_per_class: Bouts generated per class.
        classes: Class names to populate.

    Returns:
        Populated :class:`ContinuumCohortBundle`.
    """
    rng = np.random.default_rng(19)
    records: list[BoutRecord] = []
    source = "predicted" if scope == "preds_only" else "labeled"
    bid = 0
    for cls_idx, cls_name in enumerate(classes):
        for k in range(n_per_class):
            records.append(
                BoutRecord(
                    bout_id=bid,
                    source=source,
                    video=f"study_393.cage_{3500 + (k % 3)}.mp4",
                    identity=0,
                    behavior=cls_name,
                    class_name=cls_name,
                    is_positive=True,
                    start_frame=40 + k * 25 + cls_idx * 5,
                    end_frame=50 + k * 25 + cls_idx * 5,
                    duration_frames=11,
                    mean_pred_prob=0.81 if source == "predicted" else 1.0,
                )
            )
            bid += 1

    base_names = ["head_speed_cm_s", "body_length_px", "social_pair_dist_cm"]
    stat_names = [f"{b}_mean" for b in base_names]
    stat_to_base = np.array([0, 1, 2], dtype=np.int32)
    X = rng.normal(0.0, 0.3, size=(len(records), 3)).astype(np.float32)
    for cls_idx in range(len(classes)):
        sl = slice(cls_idx * n_per_class, (cls_idx + 1) * n_per_class)
        X[sl, 0] += cls_idx * 3.0

    fm = BoutFeatureMatrix(
        records=records,
        X_bout=X,
        stat_names=stat_names,
        base_feature_names=base_names,
        stat_to_base_idx=stat_to_base,
    )
    diag = compute_confusion_and_outliers(fm)
    return ContinuumCohortBundle(
        scope=scope,
        feature_matrix=fm,
        diagnostics=diag,
        available_classes=tuple(classes),
        is_multiclass=True,
        has_supervised_model=diag.rf_proximity_matrix is not None,
        skipped_stale_cache_count=0,
    )


if QT_AVAILABLE:

    class StubCentralWidget(QtWidgets.QWidget):
        """Minimal CentralWidget stub recording seek and external label sync calls."""

        labels_modified = QtCore.Signal()

        def __init__(self) -> None:
            """Initialize call trackers."""
            super().__init__()
            self.loaded_video: Path | None = None
            self.pose_est: object | None = None
            self.seek_calls: list[tuple[str, int, int, int | None, str | None, bool]] = []
            self.sync_calls: list[tuple[str, object]] = []

        def seek_to_bout(
            self,
            video_name: str,
            identity: int,
            start_frame: int,
            end_frame: int | None = None,
            behavior: str | None = None,
            *,
            select_span: bool = True,
        ) -> None:
            """Record jump request from BoutContinuumDialog."""
            self.seek_calls.append(
                (video_name, identity, start_frame, end_frame, behavior, select_span)
            )

        def sync_external_video_labels(
            self, video_name: str, updated_labels: object = None
        ) -> None:
            """Record external label sync calls."""
            self.sync_calls.append((video_name, updated_labels))

else:

    class StubCentralWidget:  # type: ignore[no-redef]
        """Fallback stub when PySide6 is unavailable."""


def ensure_qapp() -> object:
    """Return existing QApplication or create one offscreen."""
    if not QT_AVAILABLE:
        raise RuntimeError("PySide6 not available")
    app = QtWidgets.QApplication.instance()
    if isinstance(app, QtWidgets.QApplication):
        return app
    return QtWidgets.QApplication([])
