"""Dialog for configuring label, prediction, and timeline annotation searches."""

from __future__ import annotations

import logging
import threading
from enum import IntEnum, auto
from typing import TYPE_CHECKING, ClassVar

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QThread, Signal

from jabs.behavior_search import (
    BehaviorSearchQuery,
    LabelBehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    PredictionSearchKind,
    TimelineAnnotationSearchQuery,
    collect_project_timeline_annotation_tags,
    parse_search_tag_input,
)
from jabs.project.timeline_annotations import MAX_TAG_LEN

from .message_dialog import MessageDialog

if TYPE_CHECKING:
    from jabs.project import Project

logger = logging.getLogger(__name__)


class _SearchMethod(IntEnum):
    """Enumeration for different search methods in the behavior search dialog."""

    LABEL = 0
    PREDICTION = auto()
    TIMELINE_ANNOTATION = auto()


class GatherTimelineAnnotationTagsThread(QThread):
    """Background thread that gathers project timeline annotation tags and ``#hashtags``.

    Retains active instances in ``_draining_threads`` until ``finished`` fires on
    the main thread so closing the dialog while storage I/O is still in flight
    never destroys a running ``QThread``.
    """

    tags_ready = Signal(list)
    scan_failed = Signal()
    _draining_threads: ClassVar[set[GatherTimelineAnnotationTagsThread]] = set()

    def __init__(self, project: Project) -> None:
        """Initialize the background tag collector for ``project``."""
        super().__init__()
        self._project = project
        self._cancel_event = threading.Event()
        self.finished.connect(self._on_thread_finished)

    def cancel(self) -> None:
        """Request cooperative cancellation before the next video read."""
        self._cancel_event.set()

    @property
    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._cancel_event.is_set()

    def start_tracked(self) -> None:
        """Retain a strong reference until ``finished`` fires and start the thread."""
        self._draining_threads.add(self)
        try:
            self.start()
        except Exception:
            self._draining_threads.discard(self)
            raise

    @classmethod
    def drain_all_threads(cls, timeout_ms: int = 2000, terminate_wait_ms: int = 500) -> None:
        """Stop and wait for all active tag-gathering threads before shutdown.

        Args:
            timeout_ms: Cooperative wait timeout per running thread in milliseconds.
            terminate_wait_ms: Wait timeout after ``terminate()`` fallback in milliseconds.
        """
        for thread in list(cls._draining_threads):
            thread.cancel()
            if not thread.wait(timeout_ms):
                logger.warning(
                    "Tag gather thread did not stop within %d ms; terminating thread",
                    timeout_ms,
                )
                thread.terminate()
                if not thread.wait(terminate_wait_ms):
                    logger.error("Tag gather thread could not be stopped before shutdown")

    def _on_thread_finished(self) -> None:
        """Release the strong reference and schedule deletion once ``run()`` has exited."""
        self._draining_threads.discard(self)
        self.deleteLater()

    def run(self) -> None:
        """Scan project annotation documents and emit sorted unique tag names."""
        try:
            tags = collect_project_timeline_annotation_tags(
                self._project, cancel_event=self._cancel_event
            )
        except Exception:
            logger.exception("Failed to gather timeline annotation tags")
            if not self._cancel_event.is_set():
                self.scan_failed.emit()
            return
        if not self._cancel_event.is_set():
            self.tags_ready.emit(tags)


class BehaviorSearchDialog(QtWidgets.QDialog):
    """Dialog for selecting behavior and timeline annotation search parameters.

    Allows the user to choose between three search modes:
    1. Label Search: Searches manual behavior and not-behavior labels.
    2. Prediction Search: Searches classifier predictions and probability ranges.
    3. Timeline Annotation Search: Searches timeline annotation tags and
       ``#hashtags`` in annotation descriptions case-insensitively across one or
       more tags.
    """

    def __init__(self, project: Project, parent: QtWidgets.QWidget | None = None) -> None:
        """Initialize the search dialog controls and start background tag discovery.

        Args:
            project: Active JABS project to search.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Behavior Search")
        self.setModal(True)
        self.resize(520, 340)

        self._tag_gather_thread: GatherTimelineAnnotationTagsThread | None = None
        self._tag_thread_connected: bool = False

        proj_settings = project.settings
        self._behavior_labels = sorted(proj_settings.get("behavior", {}).keys())

        # === Main Layout ===
        main_layout = QtWidgets.QVBoxLayout(self)

        # select search method
        method_layout = QtWidgets.QHBoxLayout()
        method_label = QtWidgets.QLabel("Search method:")
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItems(
            [
                "Label Search",
                "Prediction Search",
                "Timeline Annotation Search",
            ]
        )
        method_layout.addWidget(method_label)
        method_layout.addWidget(self.method_combo)
        method_layout.addStretch()
        main_layout.addLayout(method_layout)

        # === GroupBox container with stacked widget ===
        group_box = QtWidgets.QGroupBox()
        group_box_layout = QtWidgets.QVBoxLayout(group_box)
        group_box.setStyleSheet("QGroupBox { margin-top: 10px; }")

        self.stacked_widget = QtWidgets.QStackedWidget()
        group_box_layout.addWidget(self.stacked_widget)
        main_layout.addWidget(group_box)

        # --- Label Search Panel ---
        label_widget = QtWidgets.QWidget()
        label_layout = QtWidgets.QVBoxLayout(label_widget)

        # behavior dropdown
        behavior_row = QtWidgets.QHBoxLayout()
        behavior_label = QtWidgets.QLabel("Behavior Label:")
        self.behavior_combo = QtWidgets.QComboBox()
        self.behavior_combo.addItems(["All Behaviors", *self._behavior_labels])
        behavior_row.addWidget(behavior_label)
        behavior_row.addWidget(self.behavior_combo)
        behavior_row.addStretch()
        label_layout.addLayout(behavior_row)

        # Radio buttons for label selection
        self.label_radio_group = QtWidgets.QButtonGroup(label_widget)
        self.radio_both = QtWidgets.QRadioButton("Positive and negative behavior labels")
        self.radio_positive = QtWidgets.QRadioButton("Only positive behavior labels")
        self.radio_negative = QtWidgets.QRadioButton("Only negative behavior labels")
        self.radio_both.setChecked(True)

        self.label_radio_group.addButton(self.radio_both, 0)
        self.label_radio_group.addButton(self.radio_positive, 1)
        self.label_radio_group.addButton(self.radio_negative, 2)

        label_layout.addWidget(self.radio_both)
        label_layout.addWidget(self.radio_positive)
        label_layout.addWidget(self.radio_negative)
        label_layout.addStretch()
        self.stacked_widget.addWidget(label_widget)

        # --- Prediction Search Panel ---
        prediction_widget = QtWidgets.QWidget()
        prediction_layout = QtWidgets.QVBoxLayout(prediction_widget)

        # prediction behavior dropdown
        prediction_behavior_row = QtWidgets.QHBoxLayout()
        prediction_behavior_label = QtWidgets.QLabel("Behavior:")
        self.prediction_behavior_combo = QtWidgets.QComboBox()
        self.prediction_behavior_combo.addItems(["All Behaviors", *self._behavior_labels])
        prediction_behavior_row.addWidget(prediction_behavior_label)
        prediction_behavior_row.addWidget(self.prediction_behavior_combo)
        prediction_behavior_row.addStretch()
        prediction_layout.addLayout(prediction_behavior_row)

        # Prediction radio buttons
        self.pred_radio_group = QtWidgets.QButtonGroup(prediction_widget)
        self.radio_pred_positive = QtWidgets.QRadioButton("Positive behavior predictions")
        self.radio_pred_negative = QtWidgets.QRadioButton("Negative behavior predictions")
        self.radio_pred_range = QtWidgets.QRadioButton("Behavior probability range:")
        self.radio_pred_positive.setChecked(True)

        self.pred_radio_group.addButton(self.radio_pred_positive, 0)
        self.pred_radio_group.addButton(self.radio_pred_negative, 1)
        self.pred_radio_group.addButton(self.radio_pred_range, 2)

        prediction_layout.addWidget(self.radio_pred_positive)
        prediction_layout.addWidget(self.radio_pred_negative)
        prediction_layout.addWidget(self.radio_pred_range)

        # Probability range row
        prob_range_layout = QtWidgets.QHBoxLayout()
        self.prob_greater_value = QtWidgets.QLineEdit()
        self.prob_greater_value.setValidator(QtGui.QDoubleValidator(0.0, 1.0, 3))
        self.prob_greater_value.setText("0.0")
        prob_range_layout.addWidget(self.prob_greater_value)

        prob_range_layout.addWidget(QtWidgets.QLabel("≤ probability ≤"))

        self.prob_less_value = QtWidgets.QLineEdit()
        self.prob_less_value.setValidator(QtGui.QDoubleValidator(0.0, 1.0, 3))
        self.prob_less_value.setText("1.0")
        prob_range_layout.addWidget(self.prob_less_value)

        prediction_layout.addLayout(prob_range_layout)

        # Enable/disable probability range fields based on radio selection
        self.radio_pred_positive.toggled.connect(self._update_prob_range_enabled)
        self.radio_pred_negative.toggled.connect(self._update_prob_range_enabled)
        self.radio_pred_range.toggled.connect(self._update_prob_range_enabled)
        self._update_prob_range_enabled()

        prediction_layout.addSpacing(10)

        # Frame count range
        self.pred_min_frame_count, self.pred_max_frame_count = self._add_frame_range_ui_to_layout(
            prediction_layout
        )
        prediction_layout.addStretch()

        self.stacked_widget.addWidget(prediction_widget)

        # --- Timeline Annotation Search Panel ---
        self.stacked_widget.addWidget(self._build_timeline_annotation_search_panel())

        # Dialog buttons
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.validate_and_accept)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

        # Update view based on combo box
        self.method_combo.currentIndexChanged.connect(self.stacked_widget.setCurrentIndex)

        # Compute timeline annotation tags asynchronously
        self._start_gather_timeline_annotation_tags_worker(project)

    def _build_timeline_annotation_search_panel(self) -> QtWidgets.QWidget:
        """Build the stacked page for Timeline Annotation Search."""
        timeline_anno_widget = QtWidgets.QWidget()
        timeline_anno_layout = QtWidgets.QVBoxLayout(timeline_anno_widget)

        timeline_anno_tag_row = QtWidgets.QHBoxLayout()
        timeline_anno_tag_label = QtWidgets.QLabel("Annotation Tags:")
        self.timeline_anno_tags_edit = QtWidgets.QLineEdit()
        self.timeline_anno_tags_edit.setPlaceholderText("All tags (or e.g. #shake, #sick)")
        self.timeline_anno_tags_edit.setClearButtonEnabled(True)

        # Project tags are gathered asynchronously to avoid blocking dialog startup on disk I/O.
        self.timeline_anno_tag_combo = QtWidgets.QComboBox()
        self.timeline_anno_tag_combo.addItems(["Add Tag..."])
        self.timeline_anno_tag_combo.setEnabled(False)
        self.timeline_anno_tag_combo.setToolTip("Loading project annotation tags...")
        self.timeline_anno_tag_combo.currentIndexChanged.connect(
            self._on_timeline_tag_combo_changed
        )

        timeline_anno_tag_row.addWidget(timeline_anno_tag_label)
        timeline_anno_tag_row.addWidget(self.timeline_anno_tags_edit, stretch=1)
        timeline_anno_tag_row.addWidget(self.timeline_anno_tag_combo)
        timeline_anno_layout.addLayout(timeline_anno_tag_row)

        self.timeline_anno_match_group = QtWidgets.QButtonGroup(timeline_anno_widget)
        self.radio_anno_match_any = QtWidgets.QRadioButton("Match any listed tag")
        self.radio_anno_match_all = QtWidgets.QRadioButton("Match all listed tags")
        self.radio_anno_match_any.setChecked(True)
        self.timeline_anno_match_group.addButton(self.radio_anno_match_any, 0)
        self.timeline_anno_match_group.addButton(self.radio_anno_match_all, 1)

        match_mode_row = QtWidgets.QHBoxLayout()
        match_mode_row.addWidget(self.radio_anno_match_any)
        match_mode_row.addWidget(self.radio_anno_match_all)
        match_mode_row.addStretch()
        timeline_anno_layout.addLayout(match_mode_row)

        self.timeline_anno_min_frame_count, self.timeline_anno_max_frame_count = (
            self._add_frame_range_ui_to_layout(timeline_anno_layout)
        )
        timeline_anno_layout.addStretch()
        return timeline_anno_widget

    def _update_prob_range_enabled(self) -> None:
        """Enable probability range inputs only when the probability-range radio is selected."""
        enabled = self.radio_pred_range.isChecked()
        self.prob_greater_value.setEnabled(enabled)
        self.prob_less_value.setEnabled(enabled)

    def _on_timeline_tag_combo_changed(self, index: int) -> None:
        """Append a chosen project tag to ``timeline_anno_tags_edit`` and reset the picker."""
        if index <= 0:
            return
        selected_tag = self.timeline_anno_tag_combo.itemText(index).strip()
        with QtCore.QSignalBlocker(self.timeline_anno_tag_combo):
            self.timeline_anno_tag_combo.setCurrentIndex(0)
        if not selected_tag:
            return

        current_text = self.timeline_anno_tags_edit.text()
        existing_valid, _ = parse_search_tag_input(current_text)
        if selected_tag.lower() in existing_valid:
            return

        trimmed = current_text.strip()
        if not trimmed:
            self.timeline_anno_tags_edit.setText(selected_tag)
        elif trimmed[-1] in ",;":
            self.timeline_anno_tags_edit.setText(f"{trimmed} {selected_tag}")
        else:
            self.timeline_anno_tags_edit.setText(f"{trimmed}, {selected_tag}")

    def _add_frame_range_ui_to_layout(
        self, layout: QtWidgets.QVBoxLayout
    ) -> tuple[QtWidgets.QLineEdit, QtWidgets.QLineEdit]:
        """Add minimum and maximum frame-count line edits to ``layout``."""
        layout.addWidget(QtWidgets.QLabel("Limit results by frame count:"))
        frame_count_range_layout = QtWidgets.QHBoxLayout()
        min_frame_count_edit = QtWidgets.QLineEdit()
        min_frame_count_edit.setValidator(QtGui.QIntValidator(0, 100000))
        min_frame_count_edit.setPlaceholderText("1 (default)")
        frame_count_range_layout.addWidget(min_frame_count_edit)

        frame_count_range_layout.addWidget(QtWidgets.QLabel("≤ frame count ≤"))

        max_frame_count_edit = QtWidgets.QLineEdit()
        max_frame_count_edit.setValidator(QtGui.QIntValidator(0, 100000))
        max_frame_count_edit.setPlaceholderText("∞ (default)")
        frame_count_range_layout.addWidget(max_frame_count_edit)

        layout.addLayout(frame_count_range_layout)

        return min_frame_count_edit, max_frame_count_edit

    def _min_max_frames_valid(
        self,
        min_frames_edit: QtWidgets.QLineEdit,
        max_frames_edit: QtWidgets.QLineEdit,
    ) -> bool:
        """Validate the minimum and maximum frame count inputs.

        Args:
            min_frames_edit (QtWidgets.QLineEdit): The line edit for minimum frames.
            max_frames_edit (QtWidgets.QLineEdit): The line edit for maximum frames.

        Returns:
            bool: True if valid, False otherwise.
        """
        try:
            min_frames = self._text_to_maybe_int(min_frames_edit.text())
            max_frames = self._text_to_maybe_int(max_frames_edit.text())

            min_frames = min_frames if min_frames is not None else 1
            max_frames = max_frames if max_frames is not None else float("inf")
        except ValueError:
            MessageDialog.warning(
                self,
                title="Invalid Input",
                message="Please enter valid integers for frame count.",
            )
            return False

        if min_frames < 1 or max_frames < 1:
            MessageDialog.warning(
                self,
                title="Invalid Frame Count",
                message="Frame counts must be positive integers.",
            )
            return False

        if min_frames > max_frames:
            MessageDialog.warning(
                self,
                title="Invalid Frame Range",
                message="Minimum frame count cannot be greater than maximum frame count.",
            )
            return False

        return True

    def validate_and_accept(self) -> None:
        """Validate user input and accept the dialog if all checks pass."""
        match self.method_combo.currentIndex():
            case _SearchMethod.PREDICTION:
                if self.radio_pred_range.isChecked():
                    # if radio_pred_range is selected, check probability values
                    try:
                        min_prob = self._text_to_maybe_float(self.prob_greater_value.text())
                        max_prob = self._text_to_maybe_float(self.prob_less_value.text())
                        if min_prob is None and max_prob is None:
                            MessageDialog.warning(
                                self,
                                title="Invalid Input",
                                message="Please enter at least one probability value for the range.",
                            )
                            return

                        min_prob = min_prob if min_prob is not None else 0.0
                        max_prob = max_prob if max_prob is not None else 1.0
                    except ValueError:
                        MessageDialog.warning(
                            self,
                            title="Invalid Input",
                            message="Please enter valid numbers for probability range.",
                        )
                        return

                    if not (0.0 <= min_prob <= 1.0 and 0.0 <= max_prob <= 1.0):
                        MessageDialog.warning(
                            self,
                            title="Out of Range",
                            message="Probability values must be between 0.0 and 1.0.",
                        )
                        return

                    if min_prob > max_prob:
                        MessageDialog.warning(
                            self,
                            title="Invalid Range",
                            message="Minimum probability cannot be greater than maximum probability.",
                        )
                        return

                # check frame range values
                if not self._min_max_frames_valid(
                    self.pred_min_frame_count,
                    self.pred_max_frame_count,
                ):
                    return

            case _SearchMethod.TIMELINE_ANNOTATION:
                _, invalid_tokens = parse_search_tag_input(self.timeline_anno_tags_edit.text())
                if invalid_tokens:
                    bad_display = ", ".join(f"'{tok}'" for tok in invalid_tokens)
                    MessageDialog.warning(
                        self,
                        title="Invalid Annotation Tag",
                        message=(
                            f"Invalid tag(s): {bad_display}. Each tag must be 1 to "
                            f"{MAX_TAG_LEN} characters using letters, numbers, hyphens, "
                            "or underscores."
                        ),
                    )
                    return

                # check frame range values
                if not self._min_max_frames_valid(
                    self.timeline_anno_min_frame_count,
                    self.timeline_anno_max_frame_count,
                ):
                    return

        # all checks passed
        self.accept()

    def _start_gather_timeline_annotation_tags_worker(self, project: Project) -> None:
        """Launch a background thread to populate project timeline annotation tags."""
        thread = GatherTimelineAnnotationTagsThread(project)
        self._tag_gather_thread = thread
        thread.tags_ready.connect(self._on_timeline_tags_gathered)
        thread.scan_failed.connect(self._on_timeline_tags_scan_failed)
        self._tag_thread_connected = True
        thread.start_tracked()

    def _on_timeline_tags_scan_failed(self) -> None:
        """Surface a scan failure in the tag picker tooltip instead of claiming zero tags."""
        self.timeline_anno_tag_combo.setEnabled(False)
        self.timeline_anno_tag_combo.setToolTip(
            "Could not scan project timeline annotation tags; enter tags manually"
        )
        self._stop_gather_timeline_annotation_tags_worker()

    def _on_timeline_tags_gathered(self, tags: list[str]) -> None:
        """Populate the project tag picker once background tag discovery completes."""
        with QtCore.QSignalBlocker(self.timeline_anno_tag_combo):
            if tags:
                self.timeline_anno_tag_combo.addItems(tags)
                self.timeline_anno_tag_combo.setEnabled(True)
                self.timeline_anno_tag_combo.setToolTip(
                    "Select a project tag or #hashtag to add it to the search"
                )
            else:
                self.timeline_anno_tag_combo.setEnabled(False)
                self.timeline_anno_tag_combo.setToolTip(
                    "No timeline annotation tags found in this project"
                )
        self._stop_gather_timeline_annotation_tags_worker()

    def _stop_gather_timeline_annotation_tags_worker(self) -> None:
        """Cancel and detach any active tag-gathering thread without blocking UI teardown."""
        thread = self._tag_gather_thread
        self._tag_gather_thread = None
        if thread is not None:
            thread.cancel()
            if self._tag_thread_connected:
                thread.tags_ready.disconnect(self._on_timeline_tags_gathered)
                thread.scan_failed.disconnect(self._on_timeline_tags_scan_failed)
                self._tag_thread_connected = False

    def done(self, result: int) -> None:
        """Ensure background tag discovery stops cleanly when the dialog finishes.

        Args:
            result: Standard ``QDialog`` result code.
        """
        self._stop_gather_timeline_annotation_tags_worker()
        super().done(result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Ensure background tag discovery stops cleanly when the dialog window closes.

        Args:
            event: Qt close event.
        """
        self._stop_gather_timeline_annotation_tags_worker()
        super().closeEvent(event)

    def _text_to_maybe_float(self, text: str) -> float | None:
        """Convert text to float, returning None if empty.

        Args:
            text (str): The text to convert.

        Returns:
            float | None: The converted float or None if the text is empty.

        Raises:
            ValueError: If the text cannot be converted to a float.
        """
        text = text.strip()
        return float(text) if text else None

    def _text_to_maybe_int(self, text: str) -> int | None:
        """Convert text to int, returning None if empty.

        Args:
            text (str): The text to convert.

        Returns:
            int | None: The converted int or None if the text is empty.

        Raises:
            ValueError: If the text cannot be converted to an int.
        """
        text = text.strip()
        return int(text) if text else None

    @property
    def behavior_search_query(self) -> BehaviorSearchQuery:
        """Return a BehaviorSearchQuery based on the current dialog values."""
        match self.method_combo.currentIndex():
            case _SearchMethod.LABEL:
                radio_id = self.label_radio_group.checkedId()
                behavior_label = (
                    self.behavior_combo.currentText()
                    if self.behavior_combo.currentIndex() != 0
                    else None
                )

                return LabelBehaviorSearchQuery(
                    behavior_label=behavior_label,
                    positive=radio_id in (0, 1),
                    negative=radio_id in (0, 2),
                )

            case _SearchMethod.PREDICTION:
                behavior_label = (
                    self.prediction_behavior_combo.currentText()
                    if self.prediction_behavior_combo.currentIndex() != 0
                    else None
                )
                min_frames = self._text_to_maybe_int(self.pred_min_frame_count.text())
                max_frames = self._text_to_maybe_int(self.pred_max_frame_count.text())

                if self.radio_pred_positive.isChecked():
                    return PredictionBehaviorSearchQuery(
                        search_kind=PredictionSearchKind.POSITIVE_PREDICTION,
                        behavior_label=behavior_label,
                        min_contiguous_frames=min_frames,
                        max_contiguous_frames=max_frames,
                    )
                elif self.radio_pred_negative.isChecked():
                    return PredictionBehaviorSearchQuery(
                        search_kind=PredictionSearchKind.NEGATIVE_PREDICTION,
                        behavior_label=behavior_label,
                        min_contiguous_frames=min_frames,
                        max_contiguous_frames=max_frames,
                    )
                else:
                    prob_greater_value = self._text_to_maybe_float(self.prob_greater_value.text())
                    prob_less_value = self._text_to_maybe_float(self.prob_less_value.text())

                    return PredictionBehaviorSearchQuery(
                        search_kind=PredictionSearchKind.PROBABILITY_RANGE,
                        behavior_label=behavior_label,
                        prob_greater_value=prob_greater_value,
                        prob_less_value=prob_less_value,
                        min_contiguous_frames=min_frames,
                        max_contiguous_frames=max_frames,
                    )

            case _SearchMethod.TIMELINE_ANNOTATION:
                valid_tags, _ = parse_search_tag_input(self.timeline_anno_tags_edit.text())
                min_frames = self._text_to_maybe_int(self.timeline_anno_min_frame_count.text())
                max_frames = self._text_to_maybe_int(self.timeline_anno_max_frame_count.text())

                if not valid_tags:
                    return TimelineAnnotationSearchQuery(
                        tag=None,
                        min_contiguous_frames=min_frames,
                        max_contiguous_frames=max_frames,
                    )
                if len(valid_tags) == 1:
                    return TimelineAnnotationSearchQuery(
                        tag=valid_tags[0],
                        min_contiguous_frames=min_frames,
                        max_contiguous_frames=max_frames,
                    )
                return TimelineAnnotationSearchQuery(
                    tags=valid_tags,
                    match_all=self.radio_anno_match_all.isChecked(),
                    min_contiguous_frames=min_frames,
                    max_contiguous_frames=max_frames,
                )

            case _:
                raise ValueError("Unknown search method selected.")
