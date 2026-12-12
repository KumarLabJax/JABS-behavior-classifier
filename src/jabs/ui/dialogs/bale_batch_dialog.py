"""Safeguarded batch confirmation dialog for bulk-labeling or clearing BALE bouts."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6 import QtWidgets

from jabs.bale.bout_ops import (
    DEFAULT_VIDEO_FPS,
    filter_batch_action_indices,
    frames_to_seconds,
    select_batch_targets,
)
from jabs.bale.models import BoutRecord
from jabs.bale.relabel_guard import BatchEditAction, CVGroupImpact
from jabs.ui.dialogs.bale_theme import (
    BATCH_CONFIRM_DIALOG_QSS,
    BATCH_CV_WARN_QSS,
    BATCH_SUMMARY_CARD_QSS,
    BATCH_TIP_CARD_QSS,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    UNBIASED_ACTION_BTN_QSS,
    UTIL_BTN_QSS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _BatchSelectionStats:
    """Summary counts rendered inside the batch confirmation dialog."""

    n_videos: int
    n_tracks: int
    total_seconds: float
    n_reviewed: int


class BatchLabelConfirmDialog(QtWidgets.QDialog):
    """Safeguarded confirmation dialog for bulk-labeling or clearing selected bouts."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        *,
        action: BatchEditAction,
        target_behavior: str,
        neg_label: str | None = None,
        source_label: str,
        records: Sequence[BoutRecord],
        candidate_indices: Sequence[int],
        reviewed_bout_ids: set[int],
        unlabeled_bout_ids: set[int],
        deleted_bout_ids: set[int],
        evaluate_impact_fn: Callable[[list[int]], CVGroupImpact],
        fps_for_video: Callable[[str], float] | None = None,
    ) -> None:
        """Build the safeguard dialog summarizing candidate bouts and overwrite status.

        Args:
            parent: Optional parent widget hosting the modal dialog.
            action: Batch action to confirm (``"set_behavior"``, ``"set_not_behavior"``,
                or ``"clear_label"``).
            target_behavior: Target behavior name for labeling or fallback display.
            neg_label: Optional custom label text for ``"set_not_behavior"``.
            source_label: Short plain-English origin label (e.g., ``"Map Selection"``).
            records: Full ``BoutRecord`` list from the active report.
            candidate_indices: Indices into ``records`` selected by the user.
            reviewed_bout_ids: Bout IDs already reviewed in the current session.
            unlabeled_bout_ids: Bout IDs whose manual labels were cleared in the session.
            deleted_bout_ids: Bout IDs already deleted from disk in the session.
            evaluate_impact_fn: Callback returning ``CVGroupImpact`` for chosen bout indices.
            fps_for_video: Optional lookup returning video frame rate for duration seconds.
        """
        super().__init__(parent)
        self.setObjectName("baleBatchConfirmDialog")
        self.setModal(True)
        self._action = action
        self._target_behavior = target_behavior
        self._source_label = source_label
        self._evaluate_impact_fn = evaluate_impact_fn
        self._reviewed_bout_ids = reviewed_bout_ids
        self._fps_for_video = fps_for_video or (lambda _v: DEFAULT_VIDEO_FPS)

        self._selection = select_batch_targets(
            records,
            candidate_indices,
            deleted_bout_ids=deleted_bout_ids,
            unlabeled_bout_ids=unlabeled_bout_ids,
        )
        self._all_indices = self._selection.all_indices
        self._pred_indices = self._selection.prediction_indices
        self._manual_indices = self._selection.manual_indices
        self._records_by_idx: dict[int, BoutRecord] = {gi: records[gi] for gi in self._all_indices}

        if action == "set_behavior":
            action_title = f"Mark Selected Bouts as {target_behavior}"
        elif action == "set_not_behavior":
            neg_lbl = neg_label or f"Not-{target_behavior}"
            action_title = f"Mark Selected Bouts as {neg_lbl}"
        else:
            action_title = "Remove Manual Labels from Selected Bouts"

        self.setWindowTitle(action_title)
        self.setMinimumWidth(460)
        self.setStyleSheet(BATCH_CONFIRM_DIALOG_QSS)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        head_lbl = QtWidgets.QLabel(action_title)
        head_lbl.setWordWrap(True)
        head_lbl.setStyleSheet(f"font-size: 14.5px; font-weight: 700; color: {INK_PRIMARY};")
        root.addWidget(head_lbl)

        src_lbl = QtWidgets.QLabel(f"Source: {source_label} ({len(self._all_indices)} selected)")
        src_lbl.setWordWrap(True)
        src_lbl.setStyleSheet(f"font-size: 12px; color: {INK_SECONDARY};")
        root.addWidget(src_lbl)

        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(BATCH_SUMMARY_CARD_QSS)
        root.addWidget(self.summary_label)

        tip_lbl = QtWidgets.QLabel(
            "Tip: spot-check 2-3 clips from this group first (for example, to rule out "
            "tracking glitches or an animal hanging from the cage lid) before applying in bulk."
        )
        tip_lbl.setWordWrap(True)
        tip_lbl.setStyleSheet(BATCH_TIP_CARD_QSS)
        root.addWidget(tip_lbl)

        self.include_manual_checkbox = QtWidgets.QCheckBox("")
        self.include_manual_checkbox.setChecked(False)
        self.include_manual_checkbox.toggled.connect(self._refresh_dynamic_state)
        root.addWidget(self.include_manual_checkbox)

        n_manual = len(self._manual_indices)
        n_pred = len(self._pred_indices)
        if action == "clear_label":
            if n_manual > 0:
                extra = f" (leave {n_pred} prediction(s) unchanged)" if n_pred > 0 else ""
                self.include_manual_checkbox.setText(
                    f"I confirm removing {n_manual} existing manual label(s){extra}"
                )
            else:
                self.include_manual_checkbox.setVisible(False)
        else:
            if n_manual > 0 and n_pred > 0:
                self.include_manual_checkbox.setText(
                    f"Also overwrite {n_manual} existing manual label(s) (skipped by default)"
                )
            elif n_manual > 0:
                self.include_manual_checkbox.setText(
                    f"I confirm overwriting {n_manual} existing manual label(s)"
                )
            else:
                self.include_manual_checkbox.setVisible(False)

        self.cv_warning_label = QtWidgets.QLabel("")
        self.cv_warning_label.setWordWrap(True)
        self.cv_warning_label.setVisible(False)
        self.cv_warning_label.setStyleSheet(BATCH_CV_WARN_QSS)
        root.addWidget(self.cv_warning_label)

        undo_note = QtWidgets.QLabel(
            "Writes each video annotation file once. "
            "One press of Undo (Cmd+Z / Ctrl+Z) reverts the entire batch."
        )
        undo_note.setWordWrap(True)
        undo_note.setStyleSheet(f"font-size: 11px; color: {INK_MUTED};")
        root.addWidget(undo_note)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setStyleSheet(UTIL_BTN_QSS)
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.apply_btn = QtWidgets.QPushButton("")
        self.apply_btn.setStyleSheet(UNBIASED_ACTION_BTN_QSS)
        self.apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.apply_btn)
        root.addLayout(btn_row)

        self._refresh_dynamic_state()

    def effective_indices(self) -> list[int]:
        """Return exact bout indices that will be mutated given safeguard checkbox state.

        Returns:
            List of record indices eligible for the active batch action.
        """
        return filter_batch_action_indices(
            self._selection,
            self._action,
            include_manual=self.include_manual_checkbox.isChecked(),
        )

    def _stats_for_indices(self, indices: list[int]) -> _BatchSelectionStats:
        """Return distinct video count, track count, total seconds, and reviewed count."""
        vids = {self._records_by_idx[i].video for i in indices}
        tracks = {
            (self._records_by_idx[i].video, int(self._records_by_idx[i].identity)) for i in indices
        }
        tot_s = sum(
            frames_to_seconds(
                int(self._records_by_idx[i].duration_frames),
                self._fps_for_video(self._records_by_idx[i].video),
            )
            for i in indices
        )
        n_seen = sum(
            1 for i in indices if self._records_by_idx[i].bout_id in self._reviewed_bout_ids
        )
        return _BatchSelectionStats(
            n_videos=len(vids),
            n_tracks=len(tracks),
            total_seconds=tot_s,
            n_reviewed=n_seen,
        )

    def _refresh_dynamic_state(self) -> None:
        """Update live counts, Apply enablement, and Dual-Class CV impact warning."""
        eff = self.effective_indices()
        n_eff = len(eff)
        n_manual = len(self._manual_indices)
        n_pred = len(self._pred_indices)

        if self._action == "clear_label" and n_manual == 0:
            self.summary_label.setText(
                "None of the selected bouts carry a manual label to remove.\n"
                f"Selected: {len(self._all_indices)} unlabeled prediction(s)."
            )
            self.apply_btn.setText("Remove Labels (0)")
            self.apply_btn.setEnabled(False)
            self.cv_warning_label.setVisible(False)
            return

        if self._action == "clear_label" and not self.include_manual_checkbox.isChecked():
            preview = list(self._manual_indices)
            st = self._stats_for_indices(preview)
            self.summary_label.setText(
                f"Manual labels pending confirmation: {len(preview)} bout(s) across "
                f"{st.n_videos} video(s) and {st.n_tracks} animal track(s) "
                f"({st.total_seconds:.1f} s total)\n"
                f"Spot-checked so far: {st.n_reviewed} of {len(preview)} bout(s)"
            )
            self.apply_btn.setText(f"Remove {len(preview)} Label(s)")
            self.apply_btn.setEnabled(False)
            impact = self._evaluate_impact_fn(preview)
        elif self._action in ("set_behavior", "set_not_behavior") and n_pred == 0 and n_manual > 0:
            preview = list(self._manual_indices)
            st = self._stats_for_indices(preview)
            self.summary_label.setText(
                f"Manual labels pending overwrite confirmation: {len(preview)} bout(s) across "
                f"{st.n_videos} video(s) and {st.n_tracks} animal track(s) "
                f"({st.total_seconds:.1f} s total)\n"
                f"Spot-checked so far: {st.n_reviewed} of {len(preview)} bout(s)"
            )
            self.apply_btn.setText(f"Apply to {len(preview)} Bout(s)")
            self.apply_btn.setEnabled(self.include_manual_checkbox.isChecked())
            impact = self._evaluate_impact_fn(eff if eff else preview)
        else:
            st = self._stats_for_indices(eff)
            lines = [
                f"Bouts to update: {n_eff} bout(s) across {st.n_videos} video(s) and "
                f"{st.n_tracks} animal track(s) ({st.total_seconds:.1f} s total)",
                f"Spot-checked so far: {st.n_reviewed} of {n_eff} bout(s)",
            ]
            if self._action == "clear_label":
                if n_pred > 0:
                    lines.append(f"Protected: {n_pred} prediction(s) will be left unchanged.")
            elif n_manual > 0 and not self.include_manual_checkbox.isChecked():
                lines.append(
                    f"Protected: {n_manual} existing manual label(s) will be left untouched."
                )
            elif n_manual > 0:
                lines.append(
                    f"Includes {n_pred} prediction(s) + overwriting {n_manual} manual label(s)."
                )
            self.summary_label.setText("\n".join(lines))
            if self._action == "clear_label":
                self.apply_btn.setText(f"Remove {n_eff} Label(s)")
            else:
                self.apply_btn.setText(f"Apply to {n_eff} Bout(s)")
            self.apply_btn.setEnabled(n_eff > 0)
            impact = self._evaluate_impact_fn(eff) if n_eff > 0 else None

        if impact is not None and not impact.safe_to_apply and impact.warning_message:
            self.cv_warning_label.setText(f"Dual-Class CV Guard: {impact.warning_message}")
            self.cv_warning_label.setVisible(True)
        else:
            self.cv_warning_label.setVisible(False)
