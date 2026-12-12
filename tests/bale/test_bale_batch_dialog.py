"""Focused headless UI tests for `jabs.ui.dialogs.bale_batch_dialog`."""

from __future__ import annotations

from pathlib import Path

import pytest

from jabs.bale.models import BoutRecord, CVGroupImpact

try:
    from PySide6 import QtCore, QtWidgets

    from jabs.ui.dialogs.bale_batch_dialog import BatchLabelConfirmDialog

    SKIP_UI_TESTS = False
    SKIP_REASON = ""
except ImportError as e:
    SKIP_UI_TESTS = True
    SKIP_REASON = f"Qt/UI dependencies not available: {e}"

pytestmark = pytest.mark.skipif(SKIP_UI_TESTS, reason=SKIP_REASON)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _sample_records(tmp_path: Path) -> list[BoutRecord]:
    return [
        BoutRecord(
            bout_id=1,
            video=str(tmp_path / "v1.mp4"),
            identity=0,
            start_frame=10,
            end_frame=39,
            duration_frames=30,
            source="predicted",
            behavior="Grooming",
            class_name="Grooming",
            is_positive=True,
            mean_pred_prob=0.9,
            postproc_fragility=0.0,
        ),
        BoutRecord(
            bout_id=2,
            video=str(tmp_path / "v1.mp4"),
            identity=0,
            start_frame=60,
            end_frame=119,
            duration_frames=60,
            source="labeled",
            behavior="Grooming",
            class_name="Grooming",
            is_positive=True,
            mean_pred_prob=1.0,
            postproc_fragility=0.0,
        ),
    ]


def test_batch_confirm_dialog_manual_safeguard_and_cv_warning(tmp_path: Path) -> None:
    """Verify manual safeguard excludes labeled bouts until explicitly enabled."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    recs = _sample_records(tmp_path)
    dlg = BatchLabelConfirmDialog(
        host,
        action="set_not_behavior",
        target_behavior="Grooming",
        source_label="Lasso",
        records=recs,
        candidate_indices=[0, 1],
        reviewed_bout_ids=set(),
        unlabeled_bout_ids=set(),
        deleted_bout_ids=set(),
        evaluate_impact_fn=lambda _idxs: CVGroupImpact(
            before_groups=15,
            after_groups=14,
            jabs_threshold_met_before=True,
            jabs_threshold_met_after=True,
            dual_class_cv_met_before=True,
            dual_class_cv_met_after=False,
            safe_to_apply=False,
            warning_message="Drops below 15 CV tracks",
        ),
    )
    try:
        dlg.show()
        assert dlg.effective_indices() == [0]
        assert dlg.cv_warning_label.isVisible() is True
        dlg.include_manual_checkbox.setChecked(True)
        assert dlg.effective_indices() == [0, 1]
    finally:
        dlg.close()
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_batch_confirm_dialog_uses_per_video_fps_in_duration_summary(tmp_path: Path) -> None:
    """Verify total duration summary scales frames using injected video fps."""
    _ensure_qapp()
    host = QtWidgets.QWidget()
    recs = [_sample_records(tmp_path)[1]]  # 60 frames
    dlg = BatchLabelConfirmDialog(
        host,
        action="set_behavior",
        target_behavior="Grooming",
        source_label="Table Selection",
        records=recs,
        candidate_indices=[0],
        reviewed_bout_ids=set(),
        unlabeled_bout_ids=set(),
        deleted_bout_ids=set(),
        evaluate_impact_fn=lambda _idxs: CVGroupImpact(
            before_groups=15,
            after_groups=16,
            jabs_threshold_met_before=True,
            jabs_threshold_met_after=True,
            dual_class_cv_met_before=True,
            dual_class_cv_met_after=True,
            safe_to_apply=True,
        ),
        fps_for_video=lambda _v: 60.0,
    )
    try:
        assert "1.0 s total" in dlg.summary_label.text()
    finally:
        dlg.close()
        host.close()
        QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
