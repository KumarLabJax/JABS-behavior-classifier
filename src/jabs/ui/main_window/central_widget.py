import html
import logging
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog
from shapely.geometry import Point

import jabs.feature_extraction
from jabs.behavior_search import (
    CustomBoutListSearchQuery,
    LabelBehaviorSearchQuery,
    SearchHit,
    TimelineAnnotationSearchQuery,
)
from jabs.classifier import (
    Classifier,
    ClassifierFeatureVersionError,
    MultiClassClassifier,
    UnsupportedClassifierError,
    factories,
)
from jabs.core.constants import ALL_BEHAVIORS_EDIT_MARKER, MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import (
    ClassifierMode,
    ClassifierType,
    PredictionType,
)
from jabs.core.pose_protocol import PoseLike
from jabs.io.annotations import (
    AnnotationStoreError,
    LabelStoreBusy,
    PoseConflictError,
    ProjectMigratedError,
)
from jabs.io.labels import EditResult, LabelDocument, LabelFormatError
from jabs.io.pose_estimation import PoseOpenError
from jabs.project import Project, TimelineAnnotations, TrackLabels, VideoLabels
from jabs.project.timeline_annotations import prune_removed_description_hashtags
from jabs.video_export import LabelMarkerOverlay

from ..behavior_timeline import (
    BehaviorTimelineWidget,
    binary_predictions_to_lut_indices,
)
from ..classification_thread import ClassifyThread
from ..dialogs import AnnotationEditDialog, AnnotationInfoDialog, TrainingReportDialog
from ..dialogs.annotation_edit_dialog import collect_local_annotation_tags, merge_unique_tags
from ..dialogs.behavior_search_dialog import GatherTimelineAnnotationTagsThread
from ..dialogs.message_dialog import MessageDialog
from ..dialogs.progress_dialog import create_cancelable_progress_dialog
from ..exceptions import ThreadTerminatedError
from ..main_control_widget import MainControlWidget
from ..player_widget import PlayerWidget
from ..save_or_report import report_save_error, report_unusable_labels, save_or_report
from ..search_bar_widget import SearchBarWidget
from ..training_thread import TrainingThread
from . import central_widget_mode

logger = logging.getLogger(__name__)

_CLICK_THRESHOLD = 20
_DEBOUNCE_SEARCH_DELAY_MS = 100
# how often the open video's label file is checked for changes another program saved
_LABEL_POLL_MS = 3000
# what an identity without labels for a behavior counts as in the label summary
_NO_LABEL_COUNTS = {"unfragmented_frame_counts": (0, 0), "unfragmented_bout_counts": (0, 0)}

# Why a label marker cannot be exported, shown as the tooltip on the disabled checkbox
# in the export options dialog. The two prediction cases need different things from the
# user: one video has never been classified, the other was classified against a behavior
# list the project no longer has.
_NO_LABELS_REASON = "No labels available to draw for this video"
_NO_PREDICTIONS_REASON = "No predictions for this video: classify it first"
_STALE_PREDICTIONS_REASON = (
    "These predictions were generated for a different behavior list: classify this video again"
)


@dataclass(frozen=True)
class ExportLabelMarkers:
    """The label markers a video export can draw for the loaded video.

    Gathered once and then asked for the overlay the user chose: the caption burned
    into the frames names whichever markers were chosen, so the overlay cannot be built
    until the choice is made, while gathering the values again to build it would repeat
    work proportional to the length of the video.

    Attributes:
        manual_labels: Per-identity manual label arrays, or ``None`` when there are
            none to draw.
        predicted_labels: Per-identity prediction arrays, or ``None`` when there are
            none to draw.
        labels_unavailable: Why the manual labels cannot be drawn, or ``None`` when they
            can. UI copy for the disabled checkbox's tooltip.
        predictions_unavailable: The same, for the predictions.
        color_lut: The multi-class color table both sources index, or ``None`` in a
            binary project, where it doubles as the discriminator between the two.
        behavior: Name of the behavior a binary project's markers are for.
        class_names: A multi-class project's class names, in color table order from
            index 1 on.
        postprocessed: Whether the predictions are the post-processed ones.
    """

    manual_labels: list[np.ndarray] | None = None
    predicted_labels: list[np.ndarray] | None = None
    labels_unavailable: str | None = None
    predictions_unavailable: str | None = None
    color_lut: npt.NDArray[np.uint8] | None = None
    behavior: str = ""
    class_names: tuple[str, ...] = ()
    postprocessed: bool = False

    def overlay(self, *, labels: bool, predictions: bool) -> LabelMarkerOverlay | None:
        """Build the overlay for the markers the user chose.

        Args:
            labels: Whether to draw the manual labels.
            predictions: Whether to draw the predictions.

        Returns:
            The overlay, or ``None`` when neither of the chosen sources has anything to
            draw. An unavailable source is left out whether or not it was chosen.
        """
        manual_labels = self.manual_labels if labels else None
        predicted_labels = self.predicted_labels if predictions else None
        # An empty list means a pose file with no identities, which draws nothing: the
        # overlay itself refuses one, so it must not get that far.
        if not manual_labels and not predicted_labels:
            return None

        if self.color_lut is not None:
            return LabelMarkerOverlay.for_multiclass(
                color_lut=self.color_lut,
                class_names=self.class_names,
                manual_labels=manual_labels,
                predicted_labels=predicted_labels,
                postprocessed=self.postprocessed,
            )

        return LabelMarkerOverlay.for_binary(
            behavior=self.behavior,
            manual_labels=manual_labels,
            predicted_labels=predicted_labels,
            postprocessed=self.postprocessed,
        )


def _close_pose(pose: PoseLike | None) -> None:
    """Close a pose the widget has stopped using; None is ignored."""
    if pose is not None:
        pose.close()


class CentralWidget(QtWidgets.QWidget):
    """QT Widget implementing our main window contents"""

    export_training_status_change = QtCore.Signal(bool)
    status_message = QtCore.Signal(str, int)  # message, timeout (ms)
    search_hit_loaded = QtCore.Signal(SearchHit)
    bbox_overlay_supported = QtCore.Signal(bool)

    # Emitted whenever the classify button's enabled state changes, so the video
    # list's "Classify Video" context-menu action can track classifier readiness.
    classify_availability_changed = QtCore.Signal(bool)

    # Requests that the video list select (and thus load) the given video, used to
    # auto-switch to a single video after it is classified from the context menu.
    request_video_selection = QtCore.Signal(str)

    # Emitted when a run may have written to the feature cache, so the project's
    # cache status can be rebuilt off the main thread.
    feature_cache_changed = QtCore.Signal()

    # Emitted whenever manual labels are saved via the main labeling controls.
    labels_modified = QtCore.Signal()

    # Emitted when a companion window (such as BALE) pushes saved labels via
    # sync_external_video_labels without triggering labels_modified.
    external_labels_synced = QtCore.Signal(str)

    # Emitted when the open video's labels are loaded again, because another program saved
    # them. BALE takes labels_modified for the user's own edits, which review its bouts.
    outside_labels_loaded = QtCore.Signal(str)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # behavior search bar
        self._search_bar_widget = SearchBarWidget(self)
        self._search_bar_widget.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self._search_bar_widget.current_search_hit_changed.connect(
            self._on_search_hit_changed_later
        )
        self._search_bar_widget.search_results_changed.connect(
            lambda _: self._update_timeline_search_results()
        )
        self._debounce_search_hit_timer = QtCore.QTimer(self)
        self._debounce_search_hit_timer.setSingleShot(True)
        self._debounce_search_hit_timer.setInterval(_DEBOUNCE_SEARCH_DELAY_MS)
        self._debounce_search_hit_timer.timeout.connect(self._on_search_hit_changed)

        # checks the open video's label file for changes another program saved, such as
        # an agent's proposals; polled because file notifications miss other machines'
        # writes on a network file system, and stop when a file is replaced
        self._label_poll_timer = QtCore.QTimer(self)
        self._label_poll_timer.setInterval(_LABEL_POLL_MS)
        self._label_poll_timer.timeout.connect(self._poll_label_file)
        self._label_poll_timer.start()
        # videos whose labels changed to another pose's while open, until opened again
        self._poll_refused_videos: set[str] = set()

        # timeline widgets
        self._jabs_timeline = BehaviorTimelineWidget(self)
        self._jabs_timeline.identity_selected.connect(self._select_identity_by_index)
        self._jabs_timeline.frame_seek_requested.connect(self.seek_to_frame_only)
        self._jabs_timeline.annotation_clicked.connect(self._on_timeline_annotation_clicked)

        # video player
        self._player_widget = PlayerWidget(self)
        self._player_widget.update_frame_number.connect(self._on_frame_changed)
        self._player_widget.update_frame_number.connect(self._jabs_timeline.set_current_frame)
        self._player_widget.pixmap_clicked.connect(self._on_pixmap_clicked)
        self._player_widget.id_label_clicked.connect(self._on_id_label_clicked)
        self._curr_frame_index = 0

        self._loaded_video = None
        self._project: Project | None = None
        self._project_annotation_tags: list[str] = []
        self._project_tags_gather_thread: GatherTimelineAnnotationTagsThread | None = None
        self._project_tags_thread_connected: bool = False
        self._labels: VideoLabels | None = None
        self._last_edited_range: tuple[int, str, int, int] | None = None
        self._last_edit_seq: int = 0
        self._prediction_list = None
        self._probability_list = None
        self._pose_est: PoseLike | None = None
        self._label_overlay_mode = PlayerWidget.LabelOverlayMode.NONE
        # whether the player widget currently has label overlay values, so an overlay
        # that is already empty is not cleared again every time labels or predictions
        # change while it is switched off
        self._label_overlay_populated = False
        self._suppress_label_track_update = False
        self._prediction_type = PredictionType.RAW

        #  classifier
        self._classifier = Classifier(n_jobs=-1)
        # whether the open video's labels have changes that could not be saved
        self._labels_unsaved = False
        self._can_retry_save = False
        self._loading_video = False
        self._training_thread: TrainingThread | None = None
        self._classify_thread: ClassifyThread | None = None
        # videos targeted by the in-flight classification run (None == all videos),
        # used to decide how the completion handler updates the display
        self._classification_targets: list[str] | None = None
        # videos the in-flight training run may compute features for (None == not
        # known, so every video's cache status is invalidated when it finishes)
        self._training_cache_targets: list[str] | None = None
        self._training_report_markdown: str | None = None
        self._training_report_dialog: TrainingReportDialog | None = None
        self._training_cv_warning: str | None = None

        # information about current predictions
        self._predictions = {}
        self._probabilities = {}
        self._predictions_postprocessed = {}
        self._multiclass_class_names: list[str] | None = None

        self._selection_start = None
        self._selection_end = None

        # options
        self._frame_jump = 10
        self._window_size = jabs.feature_extraction.DEFAULT_WINDOW_SIZE

        # main controls
        self._controls = MainControlWidget()
        self._controls.identity_changed.connect(self._on_identity_changed)
        self._controls.label_behavior_clicked.connect(self._label_behavior)
        self._controls.label_not_behavior_clicked.connect(self._label_not_behavior)
        self._controls.clear_label_clicked.connect(self._clear_behavior_label)
        self._controls.start_selection.connect(self._start_selection)
        self._controls.train_clicked.connect(self._train_button_clicked)
        self._controls.classify_clicked.connect(self._classify_button_clicked)
        self._controls.classifier_changed.connect(self._classifier_changed)
        self._controls.behavior_changed.connect(self._on_behavior_changed)
        self._controls.kfold_changed.connect(self.set_train_button_enabled_state)
        self._controls.window_size_changed.connect(self._on_window_size_changed)
        self._controls.new_window_sizes.connect(self._save_window_sizes)
        self._controls.use_balance_labels_changed.connect(self._on_use_balance_labels_changed)
        self._controls.use_symmetric_changed.connect(self._on_use_symmetric_changed)
        self._controls.timeline_annotation_button_clicked.connect(
            self._on_timeline_annotation_button_clicked
        )

        # main grid layout
        layout = QtWidgets.QGridLayout()
        layout.addWidget(self._player_widget, 0, 0)
        layout.addWidget(self._controls, 0, 1, 2, 1)
        layout.addWidget(self._jabs_timeline, 1, 0)

        # set row stretch to allow player to expand vertically but not other rows
        layout.setRowStretch(0, 1)  # Player row expands
        layout.setRowStretch(1, 0)  # Label overview

        # container for the grid layout
        grid_container = QtWidgets.QWidget()
        grid_container.setLayout(layout)

        # main vertical layout to hold the search bar and grid container
        main_vbox = QtWidgets.QVBoxLayout()
        main_vbox.setContentsMargins(0, 0, 0, 0)
        main_vbox.setSpacing(0)
        main_vbox.addWidget(self._search_bar_widget)
        main_vbox.addWidget(grid_container, 1)

        self.setLayout(main_vbox)

        # progress bar dialog used when running the training or classify threads
        self._progress_dialog = None

        self._counts = None
        # project-wide counts for the reserved "None" background track, used to
        # source the negative-class row of the label summary in multi-class mode
        self._none_counts = None
        # behaviors whose saved classifier was already reported as unusable, so
        # the warning is shown once per project rather than on every behavior change
        self._unsupported_classifier_warned: set[str] = set()
        self._bouts_behavior = 0
        self._bouts_not_behavior = 0

        # set focus policy of all children widgets, needed to keep controls
        # from grabbing focus on Windows (which breaks arrow key video nav)
        for child in self.findChildren(QtWidgets.QWidget):
            child.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

    def update_behavior_search_query(self, search_query) -> None:
        """Update the search query for the search bar widget"""
        self._search_bar_widget.update_search(search_query)

    def search_timeline_annotation_tag(self, tag: str) -> None:
        """Run a project-wide timeline annotation search for a single tag.

        Args:
            tag: Tag name (with or without leading ``#``) to search for.
        """
        cleaned = tag.strip().lstrip("#")
        if not cleaned:
            return
        query = TimelineAnnotationSearchQuery(
            tags=(cleaned,),
            match_all=False,
        )
        self.update_behavior_search_query(query)

    def _on_timeline_annotation_clicked(self, annotation_data: dict[str, Any]) -> None:
        """Open the shared ``AnnotationInfoDialog`` when a timeline mark is clicked."""
        dialog = AnnotationInfoDialog(annotation_data, self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    @property
    def loaded_video(self) -> Path | None:
        """get the currently loaded video path"""
        return self._loaded_video

    @property
    def labels(self) -> VideoLabels | None:
        """Return the ``VideoLabels`` loaded for the current video, or ``None``.

        Returns:
            Active ``VideoLabels`` instance, or ``None`` when no video is loaded.
        """
        return self._labels

    @property
    def pose_est(self) -> PoseLike | None:
        """Return the active ``PoseLike`` instance for the current video, or ``None``.

        Returns:
            Loaded ``PoseLike`` object, or ``None`` when no pose file is active.
        """
        return self._pose_est

    @property
    def last_edited_range(self) -> tuple[int, str, int, int] | None:
        """Return ``(identity, behavior, start_frame, end_frame)`` of the latest manual edit.

        Returns:
            Tuple ``(identity, behavior, start_frame, end_frame)`` for the latest label
            mutation, or ``None`` if no manual edit has occurred for the current video.
        """
        return self._last_edited_range

    @property
    def last_edit_seq(self) -> int:
        """Return a monotonic counter incremented on every manual label edit."""
        return self._last_edit_seq

    def _record_last_edit(self, identity: int, behavior: str, start: int, end: int) -> None:
        """Record the most recent manual label edit and advance its monotonic version."""
        self._last_edited_range = (int(identity), str(behavior), int(start), int(end))
        self._last_edit_seq += 1

    @property
    def overlay_annotations_enabled(self) -> bool:
        """get the annotation overlay enabled status from player widget."""
        return self._player_widget.overlay_annotations_enabled

    @overlay_annotations_enabled.setter
    def overlay_annotations_enabled(self, enabled: bool) -> None:
        """Set the annotation overlay enabled status on the player widget."""
        self._player_widget.overlay_annotations_enabled = enabled

    @property
    def keep_crop_on_video_change(self) -> bool:
        """Return whether zoomed/cropped viewports persist across video changes."""
        return self._player_widget.keep_crop_on_video_change

    @keep_crop_on_video_change.setter
    def keep_crop_on_video_change(self, enabled: bool) -> None:
        """Set whether zoomed/cropped viewports persist across video changes."""
        self._player_widget.keep_crop_on_video_change = enabled

    @property
    def prediction_type(self) -> PredictionType:
        """get the current prediction type being shown"""
        return self._prediction_type

    @prediction_type.setter
    def prediction_type(self, prediction_type: PredictionType) -> None:
        """set the current prediction type being shown

        Args:
            prediction_type (PredictionType): the new prediction type to show
        """
        if prediction_type != self._prediction_type:
            self._prediction_type = prediction_type
            # update the timeline widget to show the right predictions
            self._set_prediction_vis()

    @property
    def behavior(self) -> str:
        """get the currently selected behavior"""
        return self._controls.current_behavior

    @property
    def classifier(self) -> Classifier | MultiClassClassifier:
        """Return the classifier for the current behavior or multi-class project."""
        return self._classifier

    @property
    def classifier_type(self) -> ClassifierType:
        """get the current classifier type"""
        return self._classifier.classifier_type

    @property
    def window_size(self) -> int:
        """get current window size"""
        return self._window_size

    @property
    def uses_balance(self) -> bool:
        """return true if the controls widget is set to use balanced labels, false otherwise"""
        return self._controls.use_balance_labels

    @property
    def uses_symmetric(self) -> bool:
        """return true if the controls widget is set to use symmetric behavior, false otherwise"""
        return self._controls.use_symmetric

    @property
    def all_kfold(self) -> bool:
        """return true if all kfold is selected in the controls widget, false otherwise"""
        return self._controls.all_kfold

    @property
    def classify_button_enabled(self) -> bool:
        """return true if the classify button is currently enabled, false otherwise"""
        return self._controls.classify_button_enabled

    @property
    def behaviors(self) -> list[str]:
        """return the behaviors from the controls widget"""
        return self._controls.behaviors

    @property
    def search_results_changed(self) -> QtCore.Signal:
        """Signal emitted when search results change."""
        return self._search_bar_widget.search_results_changed

    def _update_timeline_search_results(self) -> None:
        """Update the timeline with search results."""
        search_results = self._search_bar_widget.search_results
        behavior_search_query = self._search_bar_widget.behavior_search_query
        video_name = self._loaded_video.name if self._loaded_video else None
        if not self._loaded_video or not video_name:
            self._jabs_timeline.set_search_results(None, [])
        else:
            # Filter search results for the currently loaded video
            filtered_results = [hit for hit in search_results if hit.file == video_name]
            self._jabs_timeline.set_search_results(behavior_search_query, filtered_results)

    @property
    def label_overlay_mode(self) -> PlayerWidget.LabelOverlayMode:
        """return the current label overlay mode of the player widget"""
        return self._label_overlay_mode

    @label_overlay_mode.setter
    def label_overlay_mode(self, mode: PlayerWidget.LabelOverlayMode) -> None:
        """set the label overlay mode of the player widget

        If the mode is changed, update the player widget with the current labels, the
        current predictions, or both, based on the mode.

        Args:
            mode (PlayerWidget.LabelOverlayMode): The new label overlay mode to set.
        """
        if mode != self._label_overlay_mode:
            self._label_overlay_mode = mode
            self._refresh_label_overlay()

    @property
    def id_overlay_mode(self) -> PlayerWidget.IdentityOverlayMode:
        """return the current identity overlay mode of the player widget"""
        return self._player_widget.id_overlay_mode

    @id_overlay_mode.setter
    def id_overlay_mode(self, mode: PlayerWidget.IdentityOverlayMode) -> None:
        """set the identity overlay mode of the player widget

        Args:
            mode (PlayerWidget.IdentityOverlayMode): The new identity overlay mode to set.
        """
        self._player_widget.id_overlay_mode = mode

    def get_open_dialogs(self) -> list[tuple[str, QtWidgets.QWidget]]:
        """Get a list of open dialogs managed by this widget.

        Returns:
            List of (title, widget) tuples for all visible dialogs.
        """
        dialogs = []

        if self._training_report_dialog is not None and self._training_report_dialog.isVisible():
            dialogs.append(
                (self._training_report_dialog.windowTitle(), self._training_report_dialog)
            )

        return dialogs

    def set_project(self, project: Project) -> None:
        """set the currently opened project"""
        self._stop_project_annotation_tags_worker()
        self._project = project
        self._project_annotation_tags = []

        # This will get set when the first video in the project is loaded, but
        # we need to set it to None so that we don't try to cache the current
        # labels when we do so (the current labels belong to the previous project)
        self._labels = None
        self._labels_unsaved = False
        self._last_edited_range = None
        self._loaded_video = None

        # Unload the previous project's video as a failed load_video does. When none of
        # the new project's videos is usable, no video is loaded to replace it, and its
        # pose and enabled select button would let the label keys act on gone labels.
        previous_pose = self._pose_est
        self._pose_est = None
        self._set_identities([])
        self._player_widget.reset()
        self._update_select_button_state()
        # the player no longer draws it: release its file (and any temporary conversion)
        _close_pose(previous_pose)

        # The reserved "None"-track counts are behavior-independent, so they are
        # cached across behavior changes and only invalidated when the project
        # changes (they belong to the previous project here).
        self._none_counts = None
        self._unsupported_classifier_warned = set()

        # Don't emit here: update_project_settings emits behavior_changed once; a second
        # emit would load (and warn about) the saved classifier twice.
        self._controls.set_classifier_mode(project.settings_manager.classifier_mode, emit=False)
        self._controls.update_project_settings(project.settings)
        self._search_bar_widget.update_project(project)
        self._update_timeline_search_results()
        self._jabs_timeline.set_timeline_annotations(
            self._labels.timeline_annotations if self._labels is not None else None
        )
        self._start_project_annotation_tags_worker(project)

    @staticmethod
    def _frame_count_mismatch_message(
        video_name: str, video_frame_count: int, pose_frame_count: int
    ) -> str | None:
        """Build a warning message when video and pose frame counts differ.

        The project-load frame-count check is deferred, so it runs here when a
        video is opened. Labels and features are indexed to pose frames while the
        player displays video frames, so a mismatch means the displayed frame may
        not line up with labels for this video.

        Args:
            video_name: Name of the video being opened.
            video_frame_count: Frame count reported by the video player.
            pose_frame_count: Frame count from the pose file.

        Returns:
            A user-facing warning message, or None when the counts match.
        """
        if video_frame_count == pose_frame_count:
            return None
        return (
            f"{video_name} has {video_frame_count} video frames but its pose file "
            f"has {pose_frame_count}. Labels are indexed to pose frames, so the "
            f"displayed frame may not align with labels for this video."
        )

    def load_video(self, path: Path) -> None:
        """load a new video file into self._player_widget

        Args:
            path: path to video file

        Returns:
            None
        """
        self.keep_unsaved_labels()
        previous_video = self._loaded_video
        previous_pose = self._pose_est

        self._suppress_label_track_update = True
        self._search_bar_widget.video_frame_position_changed(path.name, 0)
        if self._labels is not None:
            self._start_selection(False)
            self._controls.select_button_set_checked(False)

        self._loading_video = True
        try:
            self._loaded_video = path

            # open poses and any labels that might exist for this video
            self._poll_refused_videos.discard(path.name)
            self._pose_est = self._project.load_pose_est(path)
            self._labels = self._project.video_manager.load_video_labels(path, self._pose_est)
            self._labels_unsaved = False

            # if no saved labels exist, initialize a new VideoLabels object
            if self._labels is None:
                self._labels = VideoLabels(
                    path.name, self._pose_est.num_frames, editor=self._project.editor
                )

            self._player_widget.load_video(path, self._pose_est, self._labels)

            # Frame-count check deferred from project load: warn (do not block)
            # if the video and its pose file disagree on frame count, since labels
            # and features are pose-indexed but the player shows video frames. The
            # dialog is scheduled on the next event-loop turn so it does not pause
            # the rest of load_video; the video finishes loading, then the warning
            # appears over it.
            mismatch_message = self._frame_count_mismatch_message(
                path.name, self._player_widget.num_frames, self._pose_est.num_frames
            )
            if mismatch_message is not None:
                QtCore.QTimer.singleShot(
                    0,
                    lambda: MessageDialog.warning(
                        self, "Video / pose frame count mismatch", mismatch_message
                    ),
                )

            # load saved predictions for this video
            (
                self._predictions,
                self._probabilities,
                self._predictions_postprocessed,
                self._multiclass_class_names,
            ) = central_widget_mode.load_video_predictions(
                self._project.prediction_manager,
                self._project.settings_manager.classifier_mode,
                path.name,
                self.behavior,
            )

            # update ui components with properties of new video
            display_identities = [
                self._pose_est.identity_index_to_display(i) for i in self._pose_est.identities
            ]
            self._set_identities(display_identities)
            self._player_widget.set_active_identity(self._controls.current_identity_index)

            self._jabs_timeline.pose = self._pose_est
            self._jabs_timeline.framerate = self._player_widget.stream_fps
            self._jabs_timeline.set_classifier_mode(
                self._project.settings_manager.classifier_mode,
                self._controls.behaviors,
            )
            self._suppress_label_track_update = False
            self._set_label_track()
            self._jabs_timeline.set_timeline_annotations(
                self._labels.timeline_annotations if self._labels is not None else None
            )
            self._update_label_button_color()
            self._update_select_button_state()
            self._update_timeline_search_results()
            self._update_label_counts()

            # the bbox overlay needs a pose file with bounding boxes
            self.bbox_overlay_supported.emit(bool(self._pose_est.has_bounding_boxes))

            if previous_video is not None:
                self._project.session_tracker.video_closed(previous_video)
            self._project.session_tracker.video_opened(path)
            self._last_edited_range = None

        except (OSError, PoseOpenError, PoseConflictError, LabelFormatError) as e:
            # error loading
            failed_pose = self._pose_est
            self._labels = None
            self._labels_unsaved = False
            self._last_edited_range = None
            self._loaded_video = None
            self._pose_est = None
            self._set_identities([])
            self._player_widget.reset()
            self._jabs_timeline.set_timeline_annotations(
                self._labels.timeline_annotations if self._labels is not None else None
            )
            self._update_select_button_state()
            # the player has let go of both: the previous pose, and the new one if it opened
            _close_pose(previous_pose)
            if failed_pose is not previous_pose:
                _close_pose(failed_pose)
            raise e
        finally:
            self._loading_video = False

        # The player and timeline now hold the new pose, so the previous one is
        # referenced nowhere: close it now rather than when it is collected, so its
        # converted file is released at once (Windows cannot delete an open file).
        if previous_pose is not self._pose_est:
            _close_pose(previous_pose)

    def keyPressEvent(self, event) -> None:
        """handle key press events"""

        def begin_select_mode() -> None:
            if (
                not self._controls.select_button_is_checked
                and self._controls.select_button_enabled
            ):
                self._controls.toggle_select_button()
                self._start_selection(True)

        key = event.key()
        shift_pressed = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        alt_pressed = event.modifiers() & Qt.KeyboardModifier.AltModifier

        match key:
            case QtCore.Qt.Key.Key_Left:
                self._player_widget.previous_frame()
            case QtCore.Qt.Key.Key_Right:
                self._player_widget.next_frame()
            case QtCore.Qt.Key.Key_Up:
                if shift_pressed:
                    self._increment_identity_index()
                else:
                    self._player_widget.next_frame(self._frame_jump)
            case QtCore.Qt.Key.Key_Down:
                if shift_pressed:
                    self._decrement_identity_index()
                else:
                    self._player_widget.previous_frame(self._frame_jump)
            case QtCore.Qt.Key.Key_Space:
                if alt_pressed:
                    self._play_current_bout(True)
                elif shift_pressed:
                    self._play_current_bout()
                else:
                    self._player_widget.toggle_play()
            case QtCore.Qt.Key.Key_Z:
                if self._controls.select_button_is_checked:
                    self._label_behavior()
                else:
                    begin_select_mode()
            case QtCore.Qt.Key.Key_X:
                if self._controls.select_button_is_checked:
                    self._clear_behavior_label()
                else:
                    begin_select_mode()
            case QtCore.Qt.Key.Key_C:
                if self._controls.select_button_is_checked:
                    self._label_not_behavior()
                else:
                    begin_select_mode()
            case QtCore.Qt.Key.Key_Escape:
                if self._controls.select_button_is_checked:
                    self._controls.select_button_set_checked(False)
                    self._start_selection(False)
            case QtCore.Qt.Key.Key_Question:
                self._player_widget.show_closest()
            case QtCore.Qt.Key.Key_NumberSign:
                mods = event.modifiers()
                has_ctrl_only = bool(mods & Qt.KeyboardModifier.ControlModifier) and not bool(
                    mods & Qt.KeyboardModifier.AltModifier
                )
                if (
                    not (mods & Qt.KeyboardModifier.MetaModifier)
                    and not has_ctrl_only
                    and self._controls.timeline_annotation_button_enabled
                ):
                    self._on_timeline_annotation_button_clicked()
            case (
                QtCore.Qt.Key.Key_0
                | QtCore.Qt.Key.Key_1
                | QtCore.Qt.Key.Key_2
                | QtCore.Qt.Key.Key_3
                | QtCore.Qt.Key.Key_4
                | QtCore.Qt.Key.Key_5
                | QtCore.Qt.Key.Key_6
                | QtCore.Qt.Key.Key_7
                | QtCore.Qt.Key.Key_8
                | QtCore.Qt.Key.Key_9
            ):
                if not (
                    event.modifiers()
                    & (
                        Qt.KeyboardModifier.ControlModifier
                        | Qt.KeyboardModifier.AltModifier
                        | Qt.KeyboardModifier.MetaModifier
                    )
                ):
                    self._select_identity_by_index(int(key) - int(QtCore.Qt.Key.Key_0))
            case _:
                pass

    def _select_identity_by_index(self, index: int) -> None:
        """Select the animal identity at positional index (0-based)."""
        if self._pose_est is None:
            return
        if 0 <= index < self._pose_est.num_identities:
            self._controls.set_identity_index(index)

    def show_track(self, show: bool) -> None:
        """set the show track property of the player widget"""
        self._player_widget.show_track(show)

    def overlay_pose(self, checked: bool) -> None:
        """set the overlay pose property of the player widget"""
        if checked:
            self._player_widget.pose_overlay_mode = PlayerWidget.PoseOverlayMode.ALL
        else:
            self._player_widget.pose_overlay_mode = PlayerWidget.PoseOverlayMode.NONE

    def overlay_landmarks(self, checked: bool) -> None:
        """set the overlay landmarks property of the player widget"""
        self._player_widget.overlay_landmarks(checked)

    def overlay_segmentation(self, checked: bool) -> None:
        """set the overlay segmentation property of the player widget"""
        self._player_widget.overlay_segmentation(checked)

    @property
    def segmentation_color_mode(self) -> PlayerWidget.SegmentationColorMode:
        """return how the player colors segmentation contours"""
        return self._player_widget.segmentation_color_mode

    @segmentation_color_mode.setter
    def segmentation_color_mode(self, mode: PlayerWidget.SegmentationColorMode) -> None:
        """set how the player colors segmentation contours

        Switching to prediction coloring pushes the current predictions to the player.

        Args:
            mode: The new segmentation color mode.
        """
        if mode != self._player_widget.segmentation_color_mode:
            self._player_widget.segmentation_color_mode = mode
            self._refresh_segmentation_predictions()

    def remove_behavior(self, behavior: str) -> None:
        """remove an archived behavior from the list of behaviors and the open video's labels"""
        if self._loaded_video is not None:
            # archiving changed the label file, and saving the labels in memory would undo that
            self.sync_external_video_labels(self._loaded_video.name)
        self._controls.remove_behavior(behavior)
        if self._timeline_behaviors_changed():
            self.update_classifier_mode_display()
        # a multi-class classifier needs enough labels for each behavior that is left
        self.set_train_button_enabled_state()

    def _timeline_behaviors_changed(self) -> bool:
        """Return whether a behavior was added or archived since the timeline was laid out.

        Only a multi-class timeline has rows for each behavior.
        """
        return (
            self._loaded_video is not None
            and self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
            and self._jabs_timeline.behavior_names != self._controls.behaviors
        )

    @property
    def controls(self) -> MainControlWidget:
        """return the controls widget"""
        return self._controls

    @property
    def timeline_view_mode(self) -> BehaviorTimelineWidget.ViewMode:
        """return the timeline view mode"""
        return self._jabs_timeline.view_mode

    @timeline_view_mode.setter
    def timeline_view_mode(self, view_mode: BehaviorTimelineWidget.ViewMode) -> None:
        """set the timeline view mode"""
        self._jabs_timeline.view_mode = view_mode
        self._update_select_button_state()

    @property
    def timeline_identity_mode(self) -> BehaviorTimelineWidget.IdentityMode:
        """return the timeline identity mode"""
        return self._jabs_timeline.identity_mode

    @timeline_identity_mode.setter
    def timeline_identity_mode(self, identity_mode: BehaviorTimelineWidget.IdentityMode) -> None:
        """set the timeline view mode"""
        self._jabs_timeline.identity_mode = identity_mode

    @property
    def mc_collapse_label_bar(self) -> bool:
        """Whether inactive identity label bars are collapsed in multiclass all-animals mode."""
        return self._jabs_timeline.collapse_inactive_label_bar

    @mc_collapse_label_bar.setter
    def mc_collapse_label_bar(self, value: bool) -> None:
        self._jabs_timeline.collapse_inactive_label_bar = value

    @property
    def mc_collapse_combined_bar(self) -> bool:
        """Whether inactive combined prediction bars are collapsed in multiclass all-animals mode."""
        return self._jabs_timeline.collapse_inactive_combined_bar

    @mc_collapse_combined_bar.setter
    def mc_collapse_combined_bar(self, value: bool) -> None:
        self._jabs_timeline.collapse_inactive_combined_bar = value

    @property
    def mc_collapse_per_class_bars(self) -> bool:
        """Whether inactive per-class prediction bars are collapsed in multiclass all-animals mode."""
        return self._jabs_timeline.collapse_inactive_per_class_bars

    @mc_collapse_per_class_bars.setter
    def mc_collapse_per_class_bars(self, value: bool) -> None:
        self._jabs_timeline.collapse_inactive_per_class_bars = value

    @property
    def mc_hide_per_class_rows(self) -> bool:
        """Whether per-class prediction rows are hidden for inactive identities."""
        return self._jabs_timeline.hide_inactive_per_class_widgets

    @mc_hide_per_class_rows.setter
    def mc_hide_per_class_rows(self, value: bool) -> None:
        self._jabs_timeline.hide_inactive_per_class_widgets = value

    def _on_behavior_changed(self) -> None:
        """make UI changes to reflect the currently selected behavior"""
        if self._project is None:
            return

        self._project.session_tracker.behavior_selected(self.behavior)

        # load up settings for new behavior
        self._update_controls_from_project_settings()
        self._load_cached_classifier()

        # get label/bout counts for the current project
        self._counts = self._project.counts(self.behavior, self._project.training_label_filter)
        self._update_label_counts()

        # Load saved predictions. Dispatching by mode rather than skipping the load in
        # multi-class mode: switching an already-open project from binary to
        # multi-class comes through here, and leaving the binary predictions in place
        # would have the timeline, the label overlay and the video export all read
        # 0/1 values as multi-class indices. The multi-class load returns nothing when
        # the video has no multi-class record, which is the honest answer.
        if self._loaded_video:
            (
                self._predictions,
                self._probabilities,
                self._predictions_postprocessed,
                self._multiclass_class_names,
            ) = central_widget_mode.load_video_predictions(
                self._project.prediction_manager,
                self._project.settings_manager.classifier_mode,
                self._loaded_video.name,
                self.behavior,
            )

        if self._timeline_behaviors_changed():
            self._rebuild_timeline()

        # display labels and predictions for new behavior
        self._set_label_track()
        self._update_label_button_color()
        self.set_train_button_enabled_state()

        try:
            self._project.settings_manager.save_project_file({"selected_behavior": self.behavior})
        except OSError as e:
            # it only sets which behavior is selected when the project is opened again
            logger.warning("Unable to save the selected behavior: %s", e)
            self.status_message.emit("Unable to save which behavior is selected", 5000)

    def _update_label_button_color(self) -> None:
        """Tint the Label Behavior button to match the selected behavior.

        In multi-class mode the button is tinted with the selected behavior's
        color from the timeline color map; in binary mode it keeps the default
        orange.
        """
        if (
            self._project is not None
            and self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        ):
            color = self._jabs_timeline.behavior_color_map.get(self.behavior)
            self._controls.set_behavior_button_color(color)
        else:
            self._controls.set_behavior_button_color(None)

    def _start_selection(self, pressed: bool) -> None:
        """Handle a click on "select" button.

        If button was previously "unchecked" then enter "select mode". If the button was in the checked state,
        clicking cancels the current selection. While selection is in progress, the labeling buttons become active.
        """
        if pressed:
            self._controls.enable_label_buttons()
            self._selection_start = self._player_widget.current_frame
            self._selection_end = None
            self._jabs_timeline.start_selection(self._selection_start)
        else:
            self._controls.disable_label_buttons()
            self._jabs_timeline.clear_selection()

    def select_all(self) -> None:
        """Select all frames in the current video for the current identity and behavior."""
        if not self._controls.select_button_is_checked and self._controls.select_button_enabled:
            self._controls.toggle_select_button()

        if self._controls.select_button_enabled:
            num_frames = self._player_widget.num_frames
            if num_frames > 0:
                self._controls.enable_label_buttons()
                self._selection_start = 0
                self._selection_end = num_frames - 1
                self._jabs_timeline.start_selection(self._selection_start, self._selection_end)

    def select_current_bout(self) -> None:
        """Select all frames in the current bout (contiguous labeled run at the current frame).

        Only activates when the current frame has a BEHAVIOR or NOT_BEHAVIOR label.
        """
        if (
            not self._controls.select_button_enabled
            or self._labels is None
            or self._pose_est is None
        ):
            return

        identity = self._controls.current_identity_index
        behavior = self._controls.current_behavior

        if identity == -1 or behavior == "":
            return

        labels = self._labels.get_track_labels(str(identity), behavior).get_labels()

        if labels is None or len(labels) == 0:
            return

        bout = self._get_bout_range(labels, self._player_widget.current_frame)
        if bout is None:
            return

        start, end = bout

        if not self._controls.select_button_is_checked:
            self._controls.toggle_select_button()

        self._controls.enable_label_buttons()
        self._selection_start = start
        self._selection_end = end
        self._jabs_timeline.start_selection(start, end)

    @staticmethod
    def _get_bout_range(labels: np.ndarray, current_frame: int) -> tuple[int, int] | None:
        """Return the (start, end) frame indices of the labeled bout at current_frame.

        Args:
            labels: Per-frame label array for a single identity/behavior track.
            current_frame: Index of the current frame.

        Returns:
            Inclusive (start, end) frame indices, or None if the current frame is
            not labeled BEHAVIOR or NOT_BEHAVIOR.
        """
        current_label = labels[current_frame]
        if current_label not in (
            TrackLabels.Label.BEHAVIOR.value,
            TrackLabels.Label.NOT_BEHAVIOR.value,
        ):
            return None

        start = current_frame
        while start > 0 and labels[start - 1] == current_label:
            start -= 1

        end = current_frame
        while end < len(labels) and labels[end] == current_label:
            end += 1
        end -= 1

        return start, end

    @property
    def _curr_selection_end(self) -> int:
        """Get the end of the current selection.

        If no selection end is set, return the current frame index.
        """
        return (
            self._selection_end
            if self._selection_end is not None
            else self._player_widget.current_frame
        )

    def _label_behavior(self) -> None:
        """Apply behavior label to currently selected range of frames."""
        start, end = sorted([self._selection_start, self._curr_selection_end])
        identity_index = self._controls.current_identity_index
        current_behavior = self._controls.current_behavior
        central_widget_mode.apply_behavior_label(
            self._labels,
            self._project.settings_manager.classifier_mode,
            str(identity_index),
            current_behavior,
            start,
            end,
        )
        self._project.session_tracker.label_created(
            self._loaded_video,
            identity_index,
            current_behavior,
            True,
            start,
            end,
        )
        self._record_last_edit(identity_index, current_behavior, start, end)
        self._label_button_common()

    def _label_not_behavior(self) -> None:
        """Apply not-behavior label (binary) or None label (multi-class) to selected frames."""
        start, end = sorted([self._selection_start, self._curr_selection_end])
        identity_index = self._controls.current_identity_index
        behavior_key, is_positive_label = central_widget_mode.apply_not_behavior_label(
            self._labels,
            self._project.settings_manager.classifier_mode,
            str(identity_index),
            self._controls.current_behavior,
            start,
            end,
        )
        self._project.session_tracker.label_created(
            self._loaded_video,
            identity_index,
            behavior_key,
            is_positive_label,
            start,
            end,
        )
        self._record_last_edit(identity_index, behavior_key, start, end)
        self._label_button_common()

    def _clear_behavior_label(self) -> None:
        """clear all behavior/not behavior labels from current selection"""
        start, end = sorted([self._selection_start, self._curr_selection_end])
        identity_index = self._controls.current_identity_index
        mode = self._project.settings_manager.classifier_mode
        cleared_behaviors = central_widget_mode.clear_behavior_label(
            self._labels,
            mode,
            str(identity_index),
            self._controls.current_behavior,
            start,
            end,
        )
        if mode == ClassifierMode.MULTICLASS:
            for behavior in cleared_behaviors:
                self._project.session_tracker.label_deleted(
                    self._loaded_video,
                    identity_index,
                    behavior,
                    start,
                    end,
                )
            self._record_last_edit(identity_index, ALL_BEHAVIORS_EDIT_MARKER, start, end)
        else:
            self._project.session_tracker.label_deleted(
                self._loaded_video,
                identity_index,
                self._controls.current_behavior,
                start,
                end,
            )
            self._record_last_edit(identity_index, self._controls.current_behavior, start, end)
        self._label_button_common()

    def _save_labels(self) -> None:
        """Save the open video's labels, and remember whether that worked.

        Raises:
            OSError: If they can't be written.
        """
        self._labels_unsaved = True
        self._can_retry_save = True
        try:
            saved = self._project.save_annotations(self._labels, self._pose_est)
        except (PoseConflictError, ProjectMigratedError, LabelFormatError):
            # trying again later would fail in the same way
            self._can_retry_save = False
            raise
        self._labels_unsaved = False
        if saved.merged:
            self._show_merged_labels(len(saved.conflicts))

    def _show_merged_labels(self, conflicts: int) -> None:
        """Show labels another program saved, after a save merged them with these."""
        self._show_changed_labels()
        message = "Merged labels saved by another program"
        if conflicts:
            message += f" ({conflicts} conflict(s); see jabs/label-conflicts)"
        self.status_message.emit(message, 5000)

    def save_unsaved_labels(self) -> None:
        """Save the open video's labels if the last attempt to save them failed.

        Raises:
            OSError: If they still can't be saved.
            AnnotationStoreError: If another program is saving them, or they were made
                against another pose file.
        """
        if self._labels_unsaved:
            self._save_labels()

    def keep_unsaved_labels(self) -> None:
        """Save the open video's unsaved labels before they are let go, or set them aside.

        Does nothing unless the last attempt to save them failed. If they still can't be
        saved, the user can try again, or have them written to ``jabs/label-conflicts/``.
        They are written there without asking if a format 1 save would replace labels another
        program saved. They are only lost if the user chooses to discard them.
        """
        if not self._labels_unsaved or self._labels is None or self._project is None:
            return
        name = self._labels.filename
        # the timer can save them while a question below is open
        while self._labels_unsaved:
            reason = ""
            try:
                self._project.check_not_migrated()
                if self._project.format_1_labels_replaced(self._labels):
                    reason = f", because another program changed the labels of {name}"
                else:
                    self._save_labels()
                    return
            except (OSError, AnnotationStoreError, LabelFormatError) as e:
                logger.warning("Labels of %s still not saved: %s", name, e)
                if not MessageDialog.confirm(
                    self,
                    title="Labels Not Saved",
                    message=f"Your last label changes in {name} still can't be saved. Try "
                    "again, or keep them in a separate file for review?",
                    details=str(e),
                    accept_text="Keep in a File",
                    reject_text="Try Again",
                ):
                    continue
                if not self._labels_unsaved:
                    return
            try:
                path = self._project.set_aside_labels(self._labels)
            except OSError as e:
                logger.error("Unable to set aside the labels of %s", name, exc_info=True)
                if not MessageDialog.confirm(
                    self,
                    title="Labels Not Saved",
                    message=f"Your last label changes in {name} can't be written to the "
                    "project folder. Check that it is still where it was opened. Try again, "
                    "or discard the changes?",
                    details=str(e),
                    accept_text="Discard Changes",
                    reject_text="Try Again",
                ):
                    continue
            else:
                MessageDialog.information(
                    self,
                    title="Labels Not Saved",
                    message=f"Your label changes were not saved to the project{reason}. They "
                    f"are in {path.name}, in the project's jabs/label-conflicts folder.",
                )
            self._labels_unsaved = False
            return

    @property
    def video_with_unsaved_labels(self) -> str | None:
        """Name of the open video if the last attempt to save its labels failed, else None."""
        if self._labels_unsaved and self._loaded_video is not None:
            return self._loaded_video.name
        return None

    @property
    def has_review_queue(self) -> bool:
        """Whether the search bar steps through a list of bouts sent from BALE."""
        return isinstance(self._search_bar_widget.behavior_search_query, CustomBoutListSearchQuery)

    @property
    def is_loading_video(self) -> bool:
        """Whether a video is being loaded, when the window can show parts of two videos."""
        return self._loading_video

    def _label_button_common(self) -> None:
        """common label button functionality

        functionality shared between _label_behavior(), _label_not_behavior(),
        and _clear_behavior_label(). To be called after the labels are changed
        for the current selection.

        Does not repaint the video frame. The only thing drawn on it that comes from
        the labels is the label overlay, which repaints itself when
        :meth:`_refresh_label_overlay` pushes the new values, and which has nothing to
        update while it is switched off. Callers that change something else the frame
        does show, such as a timeline annotation, repaint it themselves.
        """
        save_or_report(self, self._save_labels)
        self._controls.disable_label_buttons()
        self._jabs_timeline.clear_selection()
        self._update_label_counts()
        self.set_train_button_enabled_state()
        self._set_label_track()
        self.labels_modified.emit()

    def _set_identities(self, identities: list[str]) -> None:
        """populate the identity_selection combobox"""
        self._controls.set_identities(identities)

    def _on_identity_changed(self) -> None:
        """handle changing value of identity_selection"""
        self._player_widget.set_active_identity(self._controls.current_identity_index)
        self._update_label_counts()
        self._jabs_timeline.active_identity_index = self._controls.current_identity_index

    def _on_frame_changed(self, new_frame: int) -> None:
        """called when the video player widget emits its updateFrameNumber signal"""
        self._curr_frame_index = new_frame

        # if there is a pending "next" or "previous" search hit, we don't
        # update the search bar with the new frame
        if not self._debounce_search_hit_timer.isActive() and self._loaded_video is not None:
            self._search_bar_widget.video_frame_position_changed(
                self._loaded_video.name,
                new_frame,
            )

    def _set_label_track(self) -> None:
        """loads new set of labels in self.manual_labels when the selected behavior or identity is changed

        The label overlay is refreshed by the trailing :meth:`_set_prediction_vis` call,
        which pushes whichever of the labels and predictions the current overlay mode
        displays.
        """
        if self._suppress_label_track_update:
            return

        behavior = self._controls.current_behavior
        identity = self._controls.current_identity_index

        if identity != -1 and behavior != "" and self._labels is not None:
            mask_list = [
                self._pose_est.identity_mask(i) for i in range(self._pose_est.num_identities)
            ]
            mode = self._project.settings_manager.classifier_mode
            timeline_labels = central_widget_mode.build_timeline_label_arrays(
                self._labels,
                mode,
                self._pose_est.num_identities,
                current_behavior=behavior,
                behaviors=self._controls.behaviors,
            )
            self._jabs_timeline.set_labels(timeline_labels, mask_list)

        self._set_prediction_vis()

    def _get_label_list(self) -> list[TrackLabels]:
        """get a list of TrackLabels, one for each identity"""
        behavior = self._controls.current_behavior
        identity = self._controls.current_identity_index
        if identity != -1 and behavior != "" and self._labels is not None:
            return [
                self._labels.get_track_labels(str(i), behavior)
                for i in range(self._pose_est.num_identities)
            ]
        return []

    def _get_label_track(self) -> TrackLabels:
        """get the current label track for the currently selected identity and behavior"""
        return self._labels.get_track_labels(
            str(self._controls.current_identity_index), self._controls.current_behavior
        )

    def _set_classify_enabled(self, enabled: bool) -> None:
        """Set the classify button's enabled state and notify listeners.

        Centralizes updates to the classify button so the video list's
        "Classify Video" context-menu action can track classifier readiness via
        the ``classify_availability_changed`` signal.

        Args:
            enabled: True to enable classification, False to disable it.
        """
        self._controls.classify_button_enabled = enabled
        self.classify_availability_changed.emit(enabled)

    def _update_classifier_controls(self) -> None:
        """Called when settings related to a loaded classifier should be updated"""
        self._controls.set_classifier_selection(self._classifier.classifier_type)

        # does the classifier match the current settings?
        classifier_settings = self._classifier.project_settings
        if (
            classifier_settings is not None
            and classifier_settings.get("window_size", None) == self.window_size
            and classifier_settings.get("balance_labels", None)
            == self._controls.use_balance_labels
            and classifier_settings.get("symmetric_behavior", None) == self._controls.use_symmetric
        ):
            # if yes, we can enable the classify button
            self._set_classify_enabled(True)
        else:
            # if not, the classify button needs to be disabled until the
            # user retrains
            self._set_classify_enabled(False)

    def _train_button_clicked(self) -> None:
        """handle user click on "Train" button"""
        # make sure video playback is stopped
        self._player_widget.stop()

        # training reads the label files, so they must have the last changes
        if not save_or_report(self, self.save_unsaved_labels):
            return
        self._ensure_classifier_for_mode()

        window_size = self._feature_window_size()
        try:
            if not self._confirm_training_features(window_size):
                return
        except (LabelFormatError, OSError) as e:
            logger.error("Unable to read the labels to train on", exc_info=e)
            MessageDialog.error(
                self,
                title="Unable to Train",
                message="A video's label file can't be read. Repair it or put back an earlier "
                "version, and train again.",
                details=str(e),
            )
            return

        # reset training report
        self._training_report_markdown = None
        self._training_cv_warning = None

        # setup training thread
        self._training_thread = TrainingThread(
            self._classifier,
            self._project,
            self._controls.current_behavior,
            np.inf if self._controls.all_kfold else self._controls.kfold_value,
            parent=self,
        )
        self._training_thread.training_complete.connect(self._training_thread_complete)
        self._training_thread.error_callback.connect(self._training_thread_error_callback)
        self._training_thread.update_progress.connect(self._update_training_progress)
        self._training_thread.current_status.connect(self._update_training_status)
        self._training_thread.training_report.connect(self._on_training_report)
        self._training_thread.cv_warning.connect(self._on_cv_warning)

        # setup progress dialog
        # use one task for reading features from each video, one each for cross
        # validation iterations, plus three final phases (train, save, report).
        total_steps = self._project.video_manager.num_videos + 3
        if self._controls.all_kfold:
            if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
                behavior_names = [MULTICLASS_NONE_BEHAVIOR, *self._controls.behaviors]
                counts_by_behavior = {
                    name: self._included_counts(
                        self._project.counts(name, self._project.training_label_filter)
                    )
                    for name in behavior_names
                }
                total_steps += MultiClassClassifier.count_label_threshold(
                    counts_by_behavior=counts_by_behavior,
                    behavior_names=behavior_names,
                    cv_grouping_strategy=self._project.settings_manager.cv_grouping_strategy,
                    cv_grouping_regex=self._project.settings_manager.cv_grouping_regex,
                )
            else:
                project_counts = self._included_counts(
                    self._project.counts(
                        self._controls.current_behavior, self._project.training_label_filter
                    )
                )
                total_steps += self._classifier.count_label_threshold(
                    project_counts,
                    cv_grouping_strategy=self._project.settings_manager.cv_grouping_strategy,
                    cv_grouping_regex=self._project.settings_manager.cv_grouping_regex,
                )
        else:
            total_steps += self._controls.kfold_value

        self._progress_dialog = create_cancelable_progress_dialog(self, "Training", total_steps)
        self._progress_dialog.show()
        self._progress_dialog.canceled.connect(self._training_thread.request_termination)

        # start training thread
        self._training_thread.start()

    def _confirm_training_features(self, window_size: int) -> bool:
        """Check the feature cache for the videos training will read, and warn if needed.

        Training only reads features for labeled identities, so only those need to
        be cached to avoid computing features mid-run. Working out which identities
        those are means reading every annotation file, so it is only done when the
        cheaper whole-video check finds something missing: when every identity of
        every video is cached, no subset of them can be missing.

        Records the videos this run may compute features for, so only their cache
        status is invalidated when it finishes.

        Args:
            window_size: Window size the run will extract features for.

        Returns:
            True if training should go ahead.
        """
        cm_units = self._feature_cm_units()
        if not self._project.videos_missing_window_features(window_size, cm_units=cm_units):
            self._training_cache_targets = []
            return True

        labeled_identities = self._project.labeled_identities(self._training_behaviors())
        missing = self._project.videos_missing_window_features(
            window_size, identities=labeled_identities, cm_units=cm_units
        )
        if not self._confirm_on_demand_features(missing, window_size, "training"):
            return False

        self._training_cache_targets = list(labeled_identities)
        return True

    def _training_behaviors(self) -> list[str]:
        """Behaviors whose labels the next training run will use.

        Multi-class training trains on every behavior plus the reserved "None"
        class; binary training uses only the current behavior.
        """
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            return [MULTICLASS_NONE_BEHAVIOR, *self._controls.behaviors]
        return [self._controls.current_behavior]

    def _feature_op_settings(self) -> dict:
        """Feature-extraction settings the next run will use.

        Binary mode uses the current behavior's settings. Multi-class mode shares
        one bundle across behaviors, taken from the classifier when it has one and
        from the project defaults otherwise, mirroring what the training and
        classify strategies do.
        """
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            settings = None
            if isinstance(self._classifier, MultiClassClassifier):
                settings = self._classifier.project_settings
            return settings or self._project.get_project_defaults()
        return self._project.settings_manager.get_behavior(self._controls.current_behavior)

    def _feature_window_size(self) -> int:
        """Window size that feature extraction will use for the current mode.

        Read from the window size control in binary mode, which is kept in sync
        with the behavior's setting; multi-class mode takes it from the shared
        settings bundle.
        """
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            return int(
                self._feature_op_settings().get(
                    "window_size", jabs.feature_extraction.DEFAULT_WINDOW_SIZE
                )
            )
        return self._window_size

    def _feature_cm_units(self) -> bool:
        """Whether the next run will ask for features in cm units.

        ``IdentityFeatures`` treats the setting as a plain flag (the stored value is
        a ``ProjectDistanceUnit``, whose ``PIXEL`` member is 0), so the same
        truthiness test is used here.
        """
        return bool(self._feature_op_settings().get("cm_units", False))

    def _confirm_on_demand_features(
        self, videos_missing_features: list[str], window_size: int, action: str
    ) -> bool:
        """Warn that features are not cached and let the user cancel.

        Args:
            videos_missing_features: Videos whose features for ``window_size``
                are not cached and would be computed during the run.
            window_size: Window size the features are needed for.
            action: What is about to run, used in the prompt ("training" or
                "classification").

        Returns:
            True to go ahead: either everything needed is already cached, or the
            user chose to continue anyway.
        """
        if not videos_missing_features:
            return True

        count = len(videos_missing_features)
        videos = "video" if count == 1 else "videos"
        return MessageDialog.confirm(
            self,
            title="Features Not Cached",
            message=(
                f"Cached features for window size <b>{window_size}</b> were not found for "
                f"<b>{count} {videos}</b>. JABS will compute them during {action}, which "
                "can take several minutes per video.<br><br>"
                "Features can be computed ahead of time with the <b>jabs-init</b> command "
                f"line tool: <tt>jabs-init -w {window_size} &lt;project directory&gt;</tt>"
                f"<br>See <tt>jabs-init --help</tt> for more options."
                f"<br><br>Continue with {action}?"
            ),
            details="Videos needing feature computation:\n" + "\n".join(videos_missing_features),
        )

    def _ensure_classifier_for_mode(self) -> None:
        """Ensure the active classifier instance matches the current classifier mode."""
        mode = self._project.settings_manager.classifier_mode
        selected_type = self._controls.classifier_type

        if mode == ClassifierMode.MULTICLASS:
            behavior_names = self._controls.behaviors
            if not behavior_names:
                return
            if (
                not isinstance(self._classifier, MultiClassClassifier)
                # a rename keeps the classifier's order, which can differ from the project's
                or sorted(self._classifier.behavior_names) != sorted(behavior_names)
            ):
                self._classifier = MultiClassClassifier(
                    behavior_names,
                    classifier_type=selected_type,
                    n_jobs=-1,
                )
            elif self._classifier.classifier_type != selected_type:
                self._classifier.set_classifier(selected_type)
            return

        if isinstance(self._classifier, MultiClassClassifier):
            self._classifier = Classifier(selected_type, n_jobs=-1)
        elif self._classifier.classifier_type != selected_type:
            self._classifier.set_classifier(selected_type)

    def _on_training_report(self, markdown_content: str) -> None:
        """Save the training report markdown for display after training completes.

        Args:
            markdown_content: Markdown-formatted training report
        """
        self._training_report_markdown = markdown_content

    def _on_cv_warning(self, message: str) -> None:
        """Save a cross-validation warning for display after training completes.

        Held until the run finishes rather than shown immediately: the training
        thread is still working, and a modal dialog over the progress dialog would
        interrupt it.

        Args:
            message: Why cross-validation could not run.
        """
        self._training_cv_warning = message

    def _training_thread_complete(self, elapsed_ms) -> None:
        """enable classify button once the training is complete

        Args:
            elapsed_ms (int): time taken to train in milliseconds
        """
        self._cleanup_training_thread()
        self._cleanup_progress_dialog()
        self.status_message.emit(
            f"Training Complete. Elapsed time: {elapsed_ms / 1000:.1f}s", 20000
        )
        self._set_classify_enabled(True)

        # Warn before the report opens: the report's cross-validation section is
        # empty in this case, and this says why.
        if self._training_cv_warning:
            MessageDialog.warning(
                self,
                "Cross Validation Skipped",
                "The classifier was trained, but cross-validation did not run.",
                details=self._training_cv_warning,
            )
            self._training_cv_warning = None

        # Labeled videos left out because their pose is unusable or doesn't fit the
        # labels; computed now, since collecting features is what finds them.
        skipped = self._project.skipped_training_notice(self._training_behaviors())
        if skipped is not None:
            MessageDialog.warning(
                self,
                "Labeled Videos Not Trained On",
                message=skipped.message,
                details=skipped.details,
            )

        # Display training report if available
        if self._training_report_markdown:
            # Check if any JABS window has focus (main window or any child)
            jabs_app_has_focus = QApplication.activeWindow() is not None

            # If any JABS window has focus and a dialog exists, close it and create new one
            # This is the only reliable way to switch focus on macOS to ensure the dialog is
            # brought to the front
            if jabs_app_has_focus and self._training_report_dialog is not None:
                # Save the old position and size before closing
                old_geometry = self._training_report_dialog.geometry()
                self._training_report_dialog.close()
                self._training_report_dialog = None

                # Create new dialog
                self._training_report_dialog = TrainingReportDialog(
                    self._training_report_markdown,
                    title=f"Training Report: {self._controls.current_behavior}",
                    parent=None,
                )
                self._training_report_dialog.finished.connect(
                    lambda: setattr(self, "_training_report_dialog", None)
                )
                self._training_report_dialog.show()
                self._training_report_dialog.setGeometry(old_geometry)
                QtCore.QCoreApplication.processEvents()
                self._training_report_dialog.raise_()
                self._training_report_dialog.activateWindow()
                self._training_report_dialog.repaint()
                QtCore.QCoreApplication.processEvents()

            elif self._training_report_dialog is not None:
                # JABS doesn't have focus - just update existing dialog quietly
                self._training_report_dialog.update_content(
                    self._training_report_markdown,
                    title=f"Training Report: {self._controls.current_behavior}",
                )

            else:
                # No existing dialog - create new one
                self._training_report_dialog = TrainingReportDialog(
                    self._training_report_markdown,
                    title=f"Training Report: {self._controls.current_behavior}",
                    parent=None,
                )
                # Connect to cleanup when dialog is closed
                self._training_report_dialog.finished.connect(
                    lambda: setattr(self, "_training_report_dialog", None)
                )

                # Show the dialog
                self._training_report_dialog.show()

            self._training_report_markdown = None  # Clear after displaying

    def _training_thread_error_callback(self, error: Exception) -> None:
        """handle an error in the training thread"""
        self._cleanup_training_thread()
        self._cleanup_progress_dialog()

        if isinstance(error, ThreadTerminatedError):
            self.status_message.emit("Training Canceled", 3000)
            # cross-validation trains this same classifier, which may now hold a fold's
            # model, so go back to the saved one
            self._load_cached_classifier()
        else:
            self._log_exception(error)
            self.status_message.emit("Training Failed", 3000)
            MessageDialog.error(
                self,
                message=f"An exception occurred during training:\n{error}",
                details="".join(traceback.format_exception(error)),
            )
            # matching settings would make a cross-validation fold's model usable
            self._reset_classifier()
            self._set_classify_enabled(False)

    def _classify_thread_error_callback(self, error: Exception) -> None:
        """handle an error in the classification thread"""
        self._cleanup_classify_thread()
        self._cleanup_progress_dialog()

        if isinstance(error, ThreadTerminatedError):
            self.status_message.emit("Classification Canceled", 3000)
        else:
            self._log_exception(error)
            self.status_message.emit("Classification Failed", 3000)
            MessageDialog.error(
                self,
                message=f"An exception occurred during classification:\n{error}",
                details="".join(traceback.format_exception(error)),
            )

    @staticmethod
    def _log_exception(e: Exception) -> None:
        """Log a formatted traceback for the given exception.

        The exception details are also shown to the user in a dialog; this records the
        full stack trace for debugging.

        Args:
            e (Exception): The exception instance to log.
        """
        logger.error("background worker thread failed", exc_info=e)

    def _cleanup_progress_dialog(self) -> None:
        """clean up the progress dialog"""
        if self._progress_dialog:
            self._progress_dialog.close()
            self._progress_dialog.deleteLater()
            self._progress_dialog = None

    def _cleanup_training_thread(self) -> None:
        """clean up the training thread"""
        if self._training_thread:
            self._training_thread.deleteLater()
            self._training_thread = None
        # Training caches any features it had to compute, including on a canceled
        # or failed run, so the status of the videos it read is out of date. Only
        # those are dropped; the signal then rebuilds the whole status in the
        # background, so the next train/classify check does not scan on this thread.
        self._project.invalidate_feature_cache_status(self._training_cache_targets)
        self._training_cache_targets = None
        self.feature_cache_changed.emit()

    def _cleanup_classify_thread(self) -> None:
        """clean up the classification thread

        Owns the end of the run's lifecycle, including clearing the target list:
        this runs on the completion, cancel and failure paths, so leaving the
        targets set would keep stale state on the widget after a canceled run.
        """
        if self._classify_thread:
            self._classify_thread.deleteLater()
            self._classify_thread = None
        # Same as _cleanup_training_thread, for the videos this run classified
        # (``None`` means every video was targeted, so every status is dropped).
        self._project.invalidate_feature_cache_status(self._classification_targets)
        self._classification_targets = None
        self.feature_cache_changed.emit()

    def _update_training_status(self, message: str) -> None:
        """Update both the status bar and the modal training progress dialog."""
        self.status_message.emit(message, 0)
        if self._progress_dialog is not None:
            self._progress_dialog.set_status(message)

    def _update_training_progress(self, step: int) -> None:
        """update progress bar with the number of completed tasks"""
        if self._progress_dialog is None:
            return
        if step > self._progress_dialog.maximum():
            self._progress_dialog.setMaximum(step)
        self._progress_dialog.setValue(step)

    def _classify_button_clicked(self) -> None:
        """handle user click on "Classify" button (classifies every video)"""
        self._start_classification(None)

    def classify_single_video(self, video_name: str) -> None:
        """Classify a single video, e.g. from the video list context menu.

        Runs the same classification pipeline as the "Classify" button, but
        restricted to ``video_name``. If no trained classifier is ready for the
        current behavior, a warning is shown and nothing runs.

        Args:
            video_name: The video filename to classify.
        """
        if not self._controls.classify_button_enabled:
            MessageDialog.warning(
                self,
                message="Train a classifier for this behavior before classifying a video.",
            )
            return
        self._start_classification([video_name])

    def _start_classification(self, videos: list[str] | None) -> None:
        """Launch the classification thread for the given videos.

        Args:
            videos: Video filenames to classify, or ``None`` to classify every
                video in the project.
        """
        # ignore the request if a classification run is already in progress
        if self._classify_thread is not None:
            return

        # make sure video playback is stopped
        self._player_widget.stop()
        self._ensure_classifier_for_mode()

        # every identity of every target video is classified, so all of them need
        # cached features to avoid computing features during the run
        window_size = self._feature_window_size()
        if not self._confirm_on_demand_features(
            self._project.videos_missing_window_features(
                window_size, videos=videos, cm_units=self._feature_cm_units()
            ),
            window_size,
            "classification",
        ):
            return

        self._classification_targets = videos
        current_video = self._loaded_video.name if self._loaded_video else ""
        total_videos = (
            len(videos) if videos is not None else self._project.video_manager.num_videos
        )

        # setup classification thread
        self._classify_thread = ClassifyThread(
            self._classifier,
            self._project,
            self._controls.current_behavior,
            current_video,
            videos=videos,
            parent=self,
        )
        self._classify_thread.classification_complete.connect(self._classify_thread_complete)
        self._classify_thread.error_callback.connect(self._classify_thread_error_callback)
        self._classify_thread.update_progress.connect(self._update_classify_progress)
        self._classify_thread.current_status.connect(lambda m: self.status_message.emit(m, 0))
        self._progress_dialog = create_cancelable_progress_dialog(self, "Predicting", total_videos)
        self._progress_dialog.show()
        self._progress_dialog.canceled.connect(self._classify_thread.request_termination)

        # start classification thread
        self._classify_thread.start()

    def _classify_thread_complete(self, output: dict, elapsed_ms: int) -> None:
        """update the gui when the classification is complete"""
        # read before the cleanup below, which clears the targets
        targets = self._classification_targets
        loaded_video = self._loaded_video.name if self._loaded_video else None

        self._cleanup_progress_dialog()
        self._cleanup_classify_thread()
        self.status_message.emit(
            f"Classification Complete. Elapsed time: {elapsed_ms / 1000:.1f}s", 20000
        )

        # if the classified set includes the currently loaded video (or we
        # classified every video), refresh the display with the new predictions
        if targets is None or (loaded_video is not None and loaded_video in targets):
            self._predictions = output["predictions"]
            self._probabilities = output["probabilities"]
            self._predictions_postprocessed = output["predictions_postprocessed"]
            if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
                self._multiclass_class_names = output.get("class_names")
            self._set_prediction_vis()
        elif len(targets) == 1:
            # a single, non-loaded video was classified from the context menu;
            # switch to it so its freshly-saved predictions are displayed
            self.request_video_selection.emit(targets[0])

    def _update_classify_progress(self, step: int) -> None:
        """update progress bar with the number of completed tasks"""
        if self._progress_dialog is None:
            return
        self._progress_dialog.setValue(step)

    def _build_multiclass_overlay_labels(self) -> list[np.ndarray]:
        """Build per-identity LUT-index arrays for the multiclass prediction overlay.

        Maps prediction class indices from ``self._predictions`` to LUT indices: -1 (no
        pose) -> 0, and each class to its place in the project's list, from 1. Every frame
        is 0 if the predictions were made for other behaviors.

        Returns:
            List of arrays, one per identity, with LUT indices for each frame.
        """
        n_frames = self._player_widget.num_frames
        order = central_widget_mode.saved_class_order(
            self._multiclass_class_names, self._controls.behaviors
        )
        if order is None:
            return [np.zeros(n_frames, dtype=np.int16)] * self._pose_est.num_identities
        # indexed by the saved class index plus one, so that -1 comes first
        lut_indices = np.zeros(len(order) + 1, dtype=np.int16)
        lut_indices[np.asarray(order) + 1] = np.arange(1, len(order) + 1)
        overlay_labels = []
        for i in range(self._pose_est.num_identities):
            arr = self._predictions.get(i)
            if arr is None:
                arr = np.full(n_frames, -1, dtype=np.int16)
            # a class index outside the saved classes (bad saved predictions) draws as 0
            idx = np.asarray(arr, dtype=np.int64) + 1
            in_range = (idx >= 0) & (idx < len(lut_indices))
            overlay_labels.append(np.where(in_range, lut_indices[np.where(in_range, idx, 0)], 0))
        return overlay_labels

    def _manual_overlay_labels(self, multiclass: bool) -> list[np.ndarray] | None:
        """Build the per-identity manual label arrays for the label overlay.

        Args:
            multiclass: True if the project is in multi-class mode, in which case the
                values are LUT indices covering every behavior rather than the selected
                behavior's binary label values.

        Returns:
            One array per identity, or None if there are no labels to display.
        """
        if self._labels is None or self._pose_est is None:
            return None

        if multiclass:
            behaviors = self._controls.behaviors
            return [
                self._labels.build_multiclass_label_array(str(i), behaviors)
                for i in range(self._pose_est.num_identities)
            ]

        # empty when no behavior or identity is selected yet, which the overlay treats
        # the same as having no labels at all
        return [labels.get_labels() for labels in self._get_label_list()] or None

    def _prediction_overlay_labels(self, multiclass: bool) -> list[np.ndarray] | None:
        """Build the per-identity prediction arrays for the label overlay.

        Args:
            multiclass: True if the project is in multi-class mode, in which case the
                values are LUT indices rather than binary prediction values.

        Returns:
            One array per identity, or None if there are no predictions to display.
        """
        if self._pose_est is None:
            return None

        if multiclass:
            return self._build_multiclass_overlay_labels() or None

        return self._prediction_list or None

    def _refresh_label_overlay(self) -> None:
        """Push whatever the current label overlay mode displays to the player widget.

        The overlay draws a marker for the manual label, one for the prediction, or one of
        each side by side, depending on the mode. In multi-class mode both are LUT indices
        into the timeline's color table, so the overlay is left empty when that table is
        not available.
        """
        modes = PlayerWidget.LabelOverlayMode

        if self._label_overlay_mode == modes.NONE:
            self._clear_label_overlay()
            return

        multiclass = (
            self._project is not None
            and self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        )
        color_lut = self._jabs_timeline.multiclass_color_lut if multiclass else None
        if multiclass and color_lut is None:
            # a multi-class label value is an index into the color table: without the
            # table there is nothing to color the markers with
            self._clear_label_overlay()
            return

        show_labels = self._label_overlay_mode in (modes.LABEL, modes.BOTH)
        show_predictions = self._label_overlay_mode in (modes.PREDICTION, modes.BOTH)
        manual_labels = self._manual_overlay_labels(multiclass) if show_labels else None
        predicted_labels = (
            self._prediction_overlay_labels(multiclass) if show_predictions else None
        )

        if manual_labels is None and predicted_labels is None:
            self._clear_label_overlay()
            return

        self._player_widget.set_label_color_lut(color_lut)
        self._player_widget.set_labels(manual_labels, predicted_labels)
        self._label_overlay_populated = True

    def _clear_label_overlay(self) -> None:
        """Remove any values the label overlay is drawing.

        Does nothing if the overlay has nothing to draw already, so that labeling with
        the overlay switched off does not reload the displayed frame at all.
        """
        if not self._label_overlay_populated:
            return

        self._player_widget.set_label_color_lut(None)
        self._player_widget.set_labels(None, None)
        self._label_overlay_populated = False

    def _set_prediction_vis(self) -> None:
        """update data being displayed by the prediction visualization widget

        Also refreshes the label overlay, which shares the predictions with the timeline.
        """
        if self._project is None or self._loaded_video is None:
            return

        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            predictions_rows, probabilities_rows = self._get_multiclass_prediction_rows()
            self._jabs_timeline.set_predictions(predictions_rows, probabilities_rows)
        else:
            self._prediction_list, self._probability_list = self._get_prediction_list()
            self._jabs_timeline.set_predictions(
                [[binary_predictions_to_lut_indices(p)] for p in self._prediction_list],
                [[prob] for prob in self._probability_list],
            )

        self._refresh_label_overlay()
        self._refresh_segmentation_predictions()

    def _refresh_segmentation_predictions(self) -> None:
        """Push the predictions the segmentation overlay colors contours by to the player.

        Uses the same per-identity values, colors, and raw/post-processed choice as the
        label overlay's prediction marker. Only pushed while the contours are colored by
        prediction, so the multi-class arrays are not rebuilt for nothing.
        """
        if (
            self._player_widget.segmentation_color_mode
            != PlayerWidget.SegmentationColorMode.PREDICTION
        ):
            self._player_widget.set_segmentation_predictions(None)
            return

        multiclass = (
            self._project is not None
            and self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        )
        color_lut = self._jabs_timeline.multiclass_color_lut if multiclass else None
        if multiclass and color_lut is None:
            # multi-class values are LUT indices: without the table there is nothing to
            # color by, so every contour is drawn as having no prediction
            self._player_widget.set_segmentation_predictions(None)
            return

        self._player_widget.set_segmentation_predictions(
            self._prediction_overlay_labels(multiclass), color_lut
        )

    @property
    def _showing_postprocessed_predictions(self) -> bool:
        """Whether the displayed binary predictions are the post-processed ones.

        The user asking for post-processed predictions is not enough on its own:
        they also have to exist for every identity, which the matching keys check.
        Without them the display falls back to the raw predictions.
        """
        return (
            self.prediction_type == PredictionType.POSTPROCESSED
            and self._predictions_postprocessed.keys() == self._predictions.keys()
        )

    def export_label_markers(self) -> ExportLabelMarkers:
        """Gather the label markers the video export can draw for the loaded video.

        Mirrors what "View > Label Overlay" paints in the player - the same
        per-identity values, colors, and raw/post-processed choice - so an exported
        video matches the live view, whether or not the overlay is currently switched
        on.

        Gathered in one pass, including the reasons a source cannot be drawn, so that
        the options dialog's tooltips and the overlay it goes on to build come from the
        same look at the project. The reasons are UI copy from here rather than
        inferred by the caller, so that they cannot disagree with the decision they
        explain.

        Returns:
            What each marker source can draw, or why it cannot.
            :meth:`ExportLabelMarkers.overlay` then builds the overlay for whichever
            markers the user chose.
        """
        manual_labels, labels_unavailable = self._export_manual_labels()
        predicted_labels, predictions_unavailable = self._export_predicted_labels()
        color_lut = self._multiclass_export_lut
        return ExportLabelMarkers(
            manual_labels=manual_labels,
            predicted_labels=predicted_labels,
            labels_unavailable=labels_unavailable,
            predictions_unavailable=predictions_unavailable,
            color_lut=color_lut,
            behavior=self.behavior,
            class_names=(MULTICLASS_NONE_BEHAVIOR, *self._controls.behaviors),
            # The player draws raw predictions in multi-class mode: the post-processed
            # view is binary-only. The export says the same.
            postprocessed=color_lut is None and self._showing_postprocessed_predictions,
        )

    @property
    def _multiclass_export_lut(self) -> npt.NDArray[np.uint8] | None:
        """The multi-class color table the export would draw with, or None in binary mode.

        Doubles as the multi-class discriminator for the export: every multi-class
        source is an index into this table, so without it there is nothing to draw and
        both sources report themselves unavailable.
        """
        if self._project is None:
            return None
        if self._project.settings_manager.classifier_mode != ClassifierMode.MULTICLASS:
            return None
        return self._jabs_timeline.multiclass_color_lut

    def _export_manual_labels(self) -> tuple[list[np.ndarray] | None, str | None]:
        """The manual label arrays the export would draw, or why there are none.

        Returns:
            ``(labels, unavailable_reason)``, exactly one of which is set.
        """
        if self._project is None or self._loaded_video is None or self._pose_est is None:
            return None, _NO_LABELS_REASON

        multiclass = self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        if multiclass and self._multiclass_export_lut is None:
            return None, _NO_LABELS_REASON

        # Offered whatever the video's labels say, including none at all: unlike a
        # prediction record, labels are always there to be drawn, and an export of a
        # partly labeled video is a legitimate thing to want. An empty list is still
        # nothing to draw, though - that is a pose file with no identities in it.
        labels = self._manual_overlay_labels(multiclass)
        if not labels:
            return None, _NO_LABELS_REASON

        return labels, None

    def _export_predicted_labels(self) -> tuple[list[np.ndarray] | None, str | None]:
        """The prediction arrays the export would draw, or why there are none.

        Returns:
            ``(predictions, unavailable_reason)``, exactly one of which is set.
        """
        if self._project is None or self._loaded_video is None or self._pose_est is None:
            return None, _NO_PREDICTIONS_REASON
        if not self._predictions:
            return None, _NO_PREDICTIONS_REASON

        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            if self._multiclass_export_lut is None:
                return None, _NO_PREDICTIONS_REASON

            order = central_widget_mode.saved_class_order(
                self._multiclass_class_names, self._controls.behaviors
            )
            if order is None:
                # The color table and the legend are built from the project's current
                # behavior list. If the project has gained or lost a behavior since the
                # video was classified, some classes in the saved prediction record have
                # no entry there. The timeline falls back to empty rows; refusing here is
                # the same answer for a file that outlives the session. Re-classifying
                # the video writes a record that matches and makes the export available
                # again.
                return None, _STALE_PREDICTIONS_REASON

            multiclass_predictions = self._build_multiclass_overlay_labels()
            if not multiclass_predictions:
                return None, _NO_PREDICTIONS_REASON
            return multiclass_predictions, None

        predictions, _ = self._get_prediction_list()
        if not predictions:
            # a pose file with no identities in it: nothing to draw a marker beside
            return None, _NO_PREDICTIONS_REASON
        return predictions, None

    def _get_prediction_list(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """get the prediction and probability list for each identity in the current video"""
        prediction_list = []
        probability_list = []

        predictions = (
            self._predictions_postprocessed
            if self._showing_postprocessed_predictions
            else self._predictions
        )

        for i in range(self._pose_est.num_identities):
            # if there are no predictions we will pass an array of no-predictions and zero probabilities to
            # the timeline widget
            if not predictions:
                prediction_list.append(
                    np.full(
                        self._player_widget.num_frames,
                        TrackLabels.Label.NONE.value,
                        dtype=np.byte,
                    )
                )
                probability_list.append(np.zeros(self._player_widget.num_frames, dtype=np.float64))
                continue

            prediction_list.append(predictions[i])
            probability_list.append(self._probabilities[i])
        return prediction_list, probability_list

    @staticmethod
    def _decompose_multiclass_prediction_rows(
        predicted_class: np.ndarray,
        probabilities: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Convert multiclass predictions into per-class binary-style row arrays."""
        if predicted_class.ndim != 1:
            raise ValueError("predicted_class must be 1-D")
        if probabilities.ndim != 2:
            raise ValueError("probabilities must be 2-D")
        if predicted_class.shape[0] != probabilities.shape[0]:
            raise ValueError("predicted_class/probabilities frame length mismatch")

        n_frames, n_classes = probabilities.shape
        per_class_predictions: list[np.ndarray] = []
        per_class_probabilities: list[np.ndarray] = []

        for class_idx in range(n_classes):
            row = np.ones(n_frames, dtype=np.int16)  # not this class
            row[predicted_class == -1] = 0  # no pose / no prediction
            row[predicted_class == class_idx] = 2  # this class predicted
            per_class_predictions.append(row)
            per_class_probabilities.append(probabilities[:, class_idx].astype(np.float32))

        return per_class_predictions, per_class_probabilities

    def _get_multiclass_prediction_rows(
        self,
    ) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
        """Build per-identity per-class prediction/probability rows for timeline rendering."""
        prediction_rows: list[list[np.ndarray]] = []
        probability_rows: list[list[np.ndarray]] = []
        expected_classes = 1 + len(self._controls.behaviors)
        expected_frames = self._player_widget.num_frames
        order = central_widget_mode.saved_class_order(
            self._multiclass_class_names, self._controls.behaviors
        )

        def append_empty_rows() -> None:
            empty_pred = np.zeros(expected_frames, dtype=np.int16)
            empty_prob = np.zeros(expected_frames, dtype=np.float32)
            prediction_rows.append([empty_pred.copy() for _ in range(expected_classes)])
            probability_rows.append([empty_prob.copy() for _ in range(expected_classes)])

        for i in range(self._pose_est.num_identities):
            identity_predictions = self._predictions.get(i)
            identity_probabilities = self._probabilities.get(i)

            if order is None or identity_predictions is None or identity_probabilities is None:
                append_empty_rows()
                continue

            predicted_arr = np.asarray(identity_predictions)
            probabilities_arr = np.asarray(identity_probabilities)
            if (
                predicted_arr.shape[0] != expected_frames
                or probabilities_arr.shape[0] != expected_frames
            ):
                append_empty_rows()
                continue

            try:
                per_class_preds, per_class_probs = self._decompose_multiclass_prediction_rows(
                    predicted_arr,
                    probabilities_arr,
                )
            except ValueError:
                append_empty_rows()
                continue

            if len(per_class_preds) != expected_classes:
                append_empty_rows()
                continue
            prediction_rows.append([per_class_preds[index] for index in order])
            probability_rows.append([per_class_probs[index] for index in order])

        return prediction_rows, probability_rows

    def update_classifier_mode_display(self) -> None:
        """Rebuild the timeline layout and refresh labels to reflect the current classifier mode.

        Rebuilds the stacked timeline's per-identity widget structure and re-renders
        all label bars.  Has no effect if no video is currently loaded.
        """
        if self._project is None or self._loaded_video is None:
            return
        if self._labels is not None:
            # the open labels were loaded in the old mode, which decides what they accept
            self._labels.document.exclusive = (
                self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
            )
        self._rebuild_timeline()
        self._set_label_track()
        self._update_label_button_color()

    def _rebuild_timeline(self) -> None:
        """Lay out the timeline for the current mode and behaviors.

        That replaces its rows, so set again what they show about the open video apart from
        its labels and predictions, which the caller sets.
        """
        self._jabs_timeline.set_classifier_mode(
            self._project.settings_manager.classifier_mode,
            self._controls.behaviors,
        )
        if self._controls.current_identity_index != -1:
            # it is -1 when the video has no animals
            self._jabs_timeline.active_identity_index = self._controls.current_identity_index
        self._jabs_timeline.set_current_frame(self._player_widget.current_frame)
        self._update_timeline_search_results()
        if self._controls.select_button_is_checked:
            self._jabs_timeline.start_selection(self._selection_start, self._selection_end)

    def refresh_search_after_mode_change(self) -> None:
        """Run the current search again if the classifier mode changed what it matches."""
        self._search_bar_widget.refresh_after_mode_change()

    def _included_counts(self, counts: dict | None) -> dict:
        """Return a counts dict restricted to the videos training uses.

        Excluded videos, and videos whose pose file is unusable, are held out of
        the training set, so their labels must not count toward the
        train-button enablement thresholds.

        Args:
            counts: Per-video label/bout counts keyed by video filename, or
                ``None`` if counts have not been computed yet.

        Returns:
            A new dict containing only the entries for non-excluded videos. An
            empty dict is returned when ``counts`` is ``None`` or empty (which
            naturally fails the train-button threshold).
        """
        if not counts:
            return {}
        return {
            video: identities
            for video, identities in counts.items()
            if self._project.is_trainable(video)
        }

    def set_train_button_enabled_state(self) -> None:
        """set the enabled property of the train button

        Sets enabled state of the train button to True or False depending on
        whether the labeling meets some threshold set by the classifier module

        NOTE: must be called after _update_label_counts() so that it has the
        correct counts for the current video

        Returns:
            None
        """
        # kfold slider is enabled before a project is loaded and moving it will trigger this function
        # in that case we don't want to do anything
        if self._project is None:
            return

        # "All k-fold" cross-validates over every group, so it needs at least one
        # valid split even though the (disabled) slider may still read zero.
        min_groups = 1 if self._controls.all_kfold else self._controls.kfold_value

        # Videos excluded from training are not part of the training set, so they
        # must not count toward the label thresholds that enable the train button.
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            behavior_names = [MULTICLASS_NONE_BEHAVIOR, *self._controls.behaviors]
            counts_by_behavior = {
                name: self._included_counts(
                    self._project.counts(name, self._project.training_label_filter)
                )
                for name in behavior_names
            }
            threshold_met = MultiClassClassifier.label_threshold_met(
                counts_by_behavior=counts_by_behavior,
                behavior_names=behavior_names,
                min_groups=min_groups,
                cv_grouping_strategy=self._project.settings_manager.cv_grouping_strategy,
                cv_grouping_regex=self._project.settings_manager.cv_grouping_regex,
            )
        else:
            threshold_met = Classifier.label_threshold_met(
                self._included_counts(self._counts),
                min_groups,
                self._project.settings_manager.cv_grouping_strategy,
                cv_grouping_regex=self._project.settings_manager.cv_grouping_regex,
            )

        if threshold_met:
            self._controls.train_button_enabled = True
            self.export_training_status_change.emit(True)
        else:
            self._controls.train_button_enabled = False
            self.export_training_status_change.emit(False)

    def _update_label_counts(self) -> None:
        """update the widget with the labeled frame / bout counts

        Returns:
            None
        """
        if self._loaded_video is None:
            return

        multiclass = self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS

        # update counts for the current video
        self._counts[self._loaded_video.name] = self._project.load_counts(
            self._loaded_video.name, self.behavior, self._project.training_label_filter
        )

        # In multi-class mode the negative class shown in the label summary is
        # the reserved "None" background track (explicit negatives are stored
        # there), not the selected behavior's NOT_BEHAVIOR labels. Load and
        # refresh those counts in parallel with the behavior counts.
        if multiclass:
            if self._none_counts is None:
                self._none_counts = self._project.counts(
                    MULTICLASS_NONE_BEHAVIOR, self._project.training_label_filter
                )
            self._none_counts[self._loaded_video.name] = self._project.load_counts(
                self._loaded_video.name,
                MULTICLASS_NONE_BEHAVIOR,
                self._project.training_label_filter,
            )

        current_identity = self._controls.current_identity_index

        label_behavior_current = 0
        label_not_behavior_current = 0
        label_behavior_project = 0
        label_not_behavior_project = 0
        bout_behavior_current = 0
        bout_not_behavior_current = 0
        bout_behavior_project = 0
        bout_not_behavior_project = 0

        for video, video_counts in self._counts.items():
            none_video_counts = self._none_counts.get(video, {}) if multiclass else {}
            # an animal can have None labels and none for the selected behavior
            for identity in video_counts.keys() | none_video_counts.keys():
                counts = video_counts.get(identity, _NO_LABEL_COUNTS)
                behavior_frames = counts["unfragmented_frame_counts"][0]
                behavior_bouts = counts["unfragmented_bout_counts"][0]

                if multiclass:
                    # negative class = BEHAVIOR labels on the "None" track
                    none_counts = none_video_counts.get(identity)
                    negative_frames = (
                        none_counts["unfragmented_frame_counts"][0] if none_counts else 0
                    )
                    negative_bouts = (
                        none_counts["unfragmented_bout_counts"][0] if none_counts else 0
                    )
                else:
                    # negative class = NOT_BEHAVIOR labels on the selected behavior
                    negative_frames = counts["unfragmented_frame_counts"][1]
                    negative_bouts = counts["unfragmented_bout_counts"][1]

                label_behavior_project += behavior_frames
                label_not_behavior_project += negative_frames
                bout_behavior_project += behavior_bouts
                bout_not_behavior_project += negative_bouts

                if video == self._loaded_video.name and identity == current_identity:
                    label_behavior_current = behavior_frames
                    label_not_behavior_current = negative_frames
                    bout_behavior_current = behavior_bouts
                    bout_not_behavior_current = negative_bouts

        # retitle the summary rows: behavior name / "None" in multi-class mode,
        # the standard "Behavior" / "Not Behavior" otherwise
        if multiclass:
            self._controls.set_label_summary_class_labels(self.behavior, MULTICLASS_NONE_BEHAVIOR)
        else:
            self._controls.set_label_summary_class_labels("Behavior", "Not Behavior")

        self._controls.set_frame_counts(
            label_behavior_current,
            label_not_behavior_current,
            label_behavior_project,
            label_not_behavior_project,
            bout_behavior_current,
            bout_not_behavior_current,
            bout_behavior_project,
            bout_not_behavior_project,
        )

        self._bouts_behavior = bout_behavior_project
        self._bouts_not_behavior = bout_not_behavior_project

    def _classifier_changed(self) -> None:
        """handle classifier selection change"""
        if self._classifier.classifier_type != self._controls.classifier_type:
            # changing classifier type, disable until retrained
            self._set_classify_enabled(False)
            self._classifier.set_classifier(self._controls.classifier_type)

    def _on_pixmap_clicked(self, event: dict[str, int]) -> None:
        """handle event where user clicked on the video

        if user clicks on one of the mice, make that one active
        """
        clicked_identity = None
        # a frame outside the pose data has no hulls to click on; without this check a
        # frame past the end raises IndexError and -1 wraps around to the last frame
        if self._pose_est is not None and 0 <= self._curr_frame_index < self._pose_est.num_frames:
            pt = Point(event["x"], event["y"])
            for i, ident in enumerate(self._pose_est.identities):
                c_hulls = self._pose_est.get_identity_convex_hulls(ident)
                curr_c_hull = c_hulls[self._curr_frame_index]

                # if the click is in a convex hull, set that identity as active
                if curr_c_hull is not None and curr_c_hull.contains(pt):
                    clicked_identity = i
                    break

            # if the click was not on a convex hull, check to see if it was close to one
            # with few keypoints, sometimes the convex hull is thin and easy to miss when clicking on the mouse
            min_distance = float("inf")
            closest_identity = None
            for i, ident in enumerate(self._pose_est.identities):
                c_hulls = self._pose_est.get_identity_convex_hulls(ident)
                curr_c_hull = c_hulls[self._curr_frame_index]

                # if the click is in a convex hull, set that identity as active
                if curr_c_hull is not None and curr_c_hull.distance(pt) < min_distance:
                    closest_identity = i
                    min_distance = curr_c_hull.distance(pt)

            if clicked_identity is None and min_distance < _CLICK_THRESHOLD:
                clicked_identity = closest_identity

        if clicked_identity is not None:
            self._controls.set_identity_index(clicked_identity)

    def _on_id_label_clicked(self, id_clicked: int) -> None:
        """handle event where use clicked a floating identity label"""
        if self._pose_est is not None and id_clicked < self._pose_est.num_identities:
            self._controls.set_identity_index(id_clicked)

    def _on_window_size_changed(self, new_size: int) -> None:
        """handle window feature size change"""
        if new_size is not None and new_size != self._window_size:
            self._window_size = new_size
            self.update_behavior_settings("window_size", new_size)
            self._update_classifier_controls()

    def _save_window_sizes(self, window_sizes: list[int]) -> None:
        """save the window sizes to the project settings"""
        settings_manager = self._project.settings_manager
        if not save_or_report(
            self, lambda: settings_manager.save_project_file({"window_sizes": window_sizes})
        ):
            # list the sizes the project still has
            self._controls.set_window_sizes(settings_manager.project_settings["window_sizes"])

    def update_behavior_settings(self, key: str, val: Any) -> None:
        """propagates an updated setting to the project"""
        # early exit if no behavior selected
        if self.behavior == "":
            return

        saved = save_or_report(
            self,
            lambda: self._project.settings_manager.save_behavior(self.behavior, {key: val}),
        )
        if not saved:
            # show the value the project still has, without saving that one too
            with QtCore.QSignalBlocker(self._controls):
                self._update_controls_from_project_settings()

    def _on_use_balance_labels_changed(self) -> None:
        if self.behavior == "":
            # don't do anything if behavior is not set, this means we're
            # the project isn't fully loaded and we just reset the
            # checkbox
            return

        self.update_behavior_settings("balance_labels", self._controls.use_balance_labels)
        self._update_classifier_controls()

    def _on_use_symmetric_changed(self) -> None:
        if self.behavior == "":
            # Copy behavior of use_balance_labels_changed
            return

        self.update_behavior_settings("symmetric_behavior", self._controls.use_symmetric)
        self._update_classifier_controls()

    def _update_controls_from_project_settings(self) -> None:
        if self._project is None or self.behavior is None:
            return

        settings_manager = self._project.settings_manager
        # a stored value that JABS can't use, such as a null window size, reads as the default
        settings = settings_manager.behavior_settings(self.behavior)
        shown = {
            "window_size": settings.window_size,
            "balance_labels": settings.balance_labels,
            "symmetric_behavior": settings.symmetric_behavior,
        }
        stored = settings_manager.get_behavior(self.behavior)
        if any(stored.get(key) != value for key, value in shown.items()):
            # training uses the stored values, so store the ones that are shown
            save_or_report(self, lambda: settings_manager.save_behavior(self.behavior, shown))
        self._window_size = settings.window_size
        self._controls.set_window_size(settings.window_size)
        self._controls.use_balance_labels = settings.balance_labels
        self._controls.use_symmetric = settings.symmetric_behavior

    def _load_cached_classifier(self) -> None:
        self._ensure_classifier_for_mode()
        classifier_loaded = False
        try:
            classifier_loaded = self._project.load_classifier(
                self._classifier, self.behavior, on_outdated=self._warn_outdated_classifier
            )
        except UnsupportedClassifierError as e:
            logger.warning(
                "saved classifier is not supported, it will need to be retrained: %s", e
            )
            self._reset_classifier()
            self._warn_unsupported_classifier(e)
        except ClassifierFeatureVersionError as e:
            # Project.load_classifier already logged it
            self._reset_classifier()
            self._warn_stale_classifier(e)
        except Exception as e:
            # an unreadable saved classifier is expected (e.g. a pickle from an older JABS
            # whose modules have moved), so log it without a traceback and tell the user
            logger.warning("failed to load classifier, it will need to be retrained: %s", e)
            self._reset_classifier()
            self._warn_unloadable_classifier()

        if classifier_loaded:
            self._update_classifier_controls()
        else:
            # don't keep the previous behavior's model, which matching settings would
            # make usable again
            self._reset_classifier()
            self._set_classify_enabled(False)

    def _reset_classifier(self) -> None:
        """Replace the active classifier with an untrained one of the selected type.

        Used after a failed load so a previous behavior's trained model can't be
        used to classify the current behavior.
        """
        self._classifier = Classifier(self._controls.classifier_type, n_jobs=-1)
        self._ensure_classifier_for_mode()

    def _claim_saved_classifier_warning(self) -> str | None:
        """Claim the one warning allowed per saved classifier, and name that classifier.

        Returns:
            The HTML subject naming the saved classifier, or None when a warning
            about it was already shown for this project.
        """
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            key = "multi-class classifier"
            subject = "The saved multi-class classifier"
        else:
            key = self.behavior
            subject = f"The saved classifier for <b>{html.escape(self.behavior)}</b>"
        if key in self._unsupported_classifier_warned:
            return None
        self._unsupported_classifier_warned.add(key)
        return subject

    def _warn_stale_classifier(self, error: ClassifierFeatureVersionError) -> None:
        """Tell the user the saved classifier was trained on other features and must be retrained.

        Shown at most once per behavior per project, deferred like
        :meth:`_warn_unsupported_classifier`.

        Args:
            error: The error raised while loading the saved classifier.
        """
        subject = self._claim_saved_classifier_warning()
        if subject is None:
            return
        message = (
            f"{subject} was trained with features from an earlier version of JABS, "
            f"so it could not be loaded. You will need to retrain it before you can "
            f"classify.<br><br>{html.escape(str(error))}"
        )
        QtCore.QTimer.singleShot(
            0, self, lambda: MessageDialog.warning(self, "Retrain Classifier", message)
        )

    def _warn_unloadable_classifier(self) -> None:
        """Tell the user the saved classifier could not be read and must be retrained.

        Shown at most once per behavior per project, deferred like
        :meth:`_warn_unsupported_classifier`. The error itself is only logged: it names
        internals (such as a missing module) that mean nothing to the user.
        """
        subject = self._claim_saved_classifier_warning()
        if subject is None:
            return
        message = (
            f"{subject} could not be loaded. You will need to retrain it before you can classify."
        )
        QtCore.QTimer.singleShot(
            0, self, lambda: MessageDialog.warning(self, "Retrain Classifier", message)
        )

    def _warn_outdated_classifier(self) -> None:
        """Tell the user an older saved classifier was loaded in place of the newest one.

        Shown at most once per behavior per project, deferred like
        :meth:`_warn_unsupported_classifier`.
        """
        subject = self._claim_saved_classifier_warning()
        if subject is None:
            return
        message = (
            f"{subject} could not be loaded, so an older saved version of it is used "
            "instead. Its predictions may differ from the newest version's. Retrain the "
            "classifier to replace both."
        )
        QtCore.QTimer.singleShot(
            0, self, lambda: MessageDialog.warning(self, "Older Classifier Loaded", message)
        )

    def _warn_unsupported_classifier(self, error: UnsupportedClassifierError) -> None:
        """Tell the user the saved classifier can't be used and must be retrained.

        Shown at most once per behavior per project. The dialog is deferred to the
        next event-loop turn so it doesn't interrupt project or behavior loading.

        Args:
            error: The error raised while loading the saved classifier.
        """
        subject = self._claim_saved_classifier_warning()
        if subject is None:
            return

        saved_type = f" ({html.escape(error.classifier_name)})" if error.classifier_name else ""
        # the error names an optional type by its package or by its display name
        extra_classifier_names = {
            *factories.OPTIONAL_CLASSIFIER_PACKAGES.values(),
            *(t.value for t in factories.OPTIONAL_CLASSIFIER_PACKAGES),
        }
        if error.classifier_name in extra_classifier_names:
            advice = (
                "To use the saved classifier, install JABS with the <b>extra-classifiers</b> "
                "extra (see Optional Extras in the user guide). If it is already installed, "
                "its package could not be loaded; the log has the details."
            )
        else:
            advice = (
                "To use the saved classifier, open the project with a JABS installation "
                "that supports it."
            )
        message = (
            f"{subject} uses a classifier type{saved_type} that is not available in "
            f"this JABS installation, so it could not be loaded."
            f"<br><br><b>{html.escape(self._classifier.classifier_name)}</b> has been selected "
            f"instead. You will need to train a new classifier before you can classify."
            f"<br><br>{advice}"
        )
        QtCore.QTimer.singleShot(
            0, self, lambda: MessageDialog.warning(self, "Unsupported Classifier", message)
        )

    def _on_search_hit_changed_later(self, _: SearchHit | None) -> None:
        """Update the search hit after a short delay to allow UI updates to complete."""
        self._debounce_search_hit_timer.start()

    def _on_search_hit_changed(self) -> None:
        """Handle updates when the current search hit changes."""
        search_hit = self._search_bar_widget.current_search_hit
        if search_hit is not None and self._project is not None:
            # an unusable video's annotations can still match a search, but it has no
            # pose to load
            if not self._project.is_usable(search_hit.file):
                MessageDialog.warning(
                    self,
                    title="Unusable Pose File",
                    message=f"{search_hit.file} cannot be opened because its pose file is "
                    "unusable.",
                    details=self._project.unusable_videos[search_hit.file],
                )
                return

            # load the video and seek to frame for the search hit
            video_to_load = self._project.video_manager.video_path(search_hit.file)
            if video_to_load != self._loaded_video:
                try:
                    self.load_video(video_to_load)
                except PoseOpenError as e:
                    logger.error("Unable to open the pose file for %s", search_hit.file)
                    MessageDialog.error(
                        self,
                        title="Unable to Open Pose File",
                        message=f"Unable to open the pose file for {search_hit.file}.",
                        details=e.reason,
                    )
                    return
                except (PoseConflictError, LabelFormatError) as e:
                    report_unusable_labels(self, search_hit.file, e)
                    return
            # the player ignores seeks while playing, so stop first or the jump to the
            # hit is lost
            if self._player_widget.is_playing_or_pending:
                self._player_widget.stop()
            self._player_widget.seek_to_frame(search_hit.start_frame)

            # set the current identity based on the search hit
            selected_id = search_hit.identity
            if selected_id is not None:
                try:
                    selected_id = int(selected_id)
                except ValueError:
                    selected_id = None

            num_identities = self._pose_est.num_identities
            if selected_id is not None and selected_id < num_identities:
                self._controls.set_identity_index(selected_id)

            # update the behavior in the controls to match the search hit
            behavior = search_hit.behavior
            if behavior == MULTICLASS_NONE_BEHAVIOR:
                # a negative label in a multi-class project: "None" can't be selected, so
                # select the behavior that was searched for
                query = self._search_bar_widget.behavior_search_query
                if isinstance(query, LabelBehaviorSearchQuery) and query.behavior_label:
                    behavior = query.behavior_label
            if behavior is not None:
                self._controls.set_behavior(behavior)

            self.search_hit_loaded.emit(search_hit)

    def _increment_identity_index(self) -> None:
        """Increment the identity selection index, rolling over if necessary."""
        if self._pose_est is None:
            return

        num_identities = self._pose_est.num_identities
        if num_identities == 0:
            return

        current_index = self._controls.current_identity_index
        next_index = (current_index + 1) % num_identities
        self._controls.set_identity_index(next_index)

    def _decrement_identity_index(self) -> None:
        """Decrement the identity selection index, rolling over if necessary."""
        if self._pose_est is None:
            return

        num_identities = self._pose_est.num_identities
        if num_identities == 0:
            return

        current_index = self._controls.current_identity_index
        prev_index = (current_index - 1) % num_identities
        self._controls.set_identity_index(prev_index)

    def _update_select_button_state(self) -> None:
        """Update the state of the select button based on multiple factors.

        Considers if a video is loaded, if the video has identities to
        label, and if the current view mode is appropriate for selection
        (i.e. is the label timeline being displayed).
        """

        def disable_select_button() -> None:
            """Disable the select button and uncheck it."""
            self._start_selection(False)
            self._controls.select_button_enabled = False
            self._controls.select_button_set_checked(False)
            self._jabs_timeline.clear_selection()

        # disable select frames button if no video is loaded, there are
        # no identities to label, or the current view mode is predictions
        # only (which does not allow selection of frames)
        if (
            self._loaded_video is None
            or (self._pose_est is not None and self._pose_est.num_identities == 0)
            or self._jabs_timeline.view_mode == self._jabs_timeline.view_mode.PREDICTIONS
        ):
            disable_select_button()
        else:
            self._controls.select_button_enabled = True

        self._controls.timeline_annotation_button_enabled = (
            self._loaded_video is not None
            and self._labels is not None
            and self._pose_est is not None
        )

    def _play_current_bout(self, use_predictions: bool = False) -> None:
        """Play the current bout: contiguous frames with the same label as the current frame.

        Args:
            use_predictions (bool): If True, use prediction labels instead of manual labels.
        """
        if self._labels is None or self._pose_est is None:
            return

        # stop if we are currently playing
        self._player_widget.stop()

        current_frame = self._player_widget.current_frame
        identity = self._controls.current_identity_index
        behavior = self._controls.current_behavior

        if identity == -1 or behavior == "":
            return

        if use_predictions:
            if not self._prediction_list or identity >= len(self._prediction_list):
                return
            labels = self._prediction_list[identity]
        else:
            track_labels = self._labels.get_track_labels(str(identity), behavior)
            labels = track_labels.get_labels()

        if labels is None or len(labels) == 0:
            return

        bout = self._get_bout_range(labels, current_frame)
        if bout is None:
            return

        self._player_widget.play_range(*bout)

    def _start_project_annotation_tags_worker(self, project: Project) -> None:
        """Launch one background scan to cache timeline annotation tags for ``project``."""
        self._stop_project_annotation_tags_worker()
        thread = GatherTimelineAnnotationTagsThread(project)
        thread.tags_ready.connect(self._on_project_annotation_tags_ready)
        thread.scan_failed.connect(self._on_project_annotation_tags_scan_failed)
        self._project_tags_gather_thread = thread
        self._project_tags_thread_connected = True
        thread.start_tracked()

    def _stop_project_annotation_tags_worker(self, *, wait_ms: int = 0) -> None:
        """Cancel any active project tag scan and drop the reference to it.

        Args:
            wait_ms: How long to wait for the scan to exit before terminating it. With 0 it is
                left to finish the file it is reading.
        """
        thread = self._project_tags_gather_thread
        if thread is None:
            return
        thread.cancel()
        if wait_ms > 0 and not thread.wait(wait_ms):
            logger.warning(
                "Project tag scan did not stop within %d ms; terminating thread", wait_ms
            )
            thread.terminate()
            if not thread.wait(500):
                logger.error("Project tag scan thread could not be stopped")
        if self._project_tags_thread_connected:
            with suppress(RuntimeError, TypeError):
                thread.tags_ready.disconnect(self._on_project_annotation_tags_ready)
                thread.scan_failed.disconnect(self._on_project_annotation_tags_scan_failed)
            self._project_tags_thread_connected = False
        self._project_tags_gather_thread = None

    def _on_project_annotation_tags_ready(self, tags: list[str]) -> None:
        """Merge cached project tags if the emitting worker is still the active scan."""
        if self.sender() is not self._project_tags_gather_thread:
            return
        self._project_annotation_tags = merge_unique_tags(self._project_annotation_tags, tags)
        self._stop_project_annotation_tags_worker()

    def _on_project_annotation_tags_scan_failed(self) -> None:
        """Clear the reference to the failed worker."""
        if self.sender() is not self._project_tags_gather_thread:
            return
        self._stop_project_annotation_tags_worker()

    def _record_annotation_tags(self, annotation: TimelineAnnotations.Annotation) -> None:
        """Merge tags and inline ``#hashtags`` from an added or edited annotation into cache."""
        new_tags = [annotation.tag, *annotation.hashtags]
        self._project_annotation_tags = merge_unique_tags(self._project_annotation_tags, new_tags)

    def stop_background_workers(self) -> None:
        """Stop the label timer, and cancel and wait for any tag-gathering thread.

        A closed window still exists until Qt deletes it. Its timer would go on saving and
        loading labels, and could show a dialog.
        """
        self._label_poll_timer.stop()
        self._stop_project_annotation_tags_worker(wait_ms=2000)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Stop background workers when the central widget closes.

        Args:
            event: Qt close event delivered to the widget.
        """
        self.stop_background_workers()
        super().closeEvent(event)

    def available_annotation_tags(self) -> list[str]:
        """Return sorted unique annotation tags from the project cache and active video.

        Returns:
            Case-insensitively sorted list of unique valid tag names combining
            cached project-wide tags and the currently loaded video's annotations.
        """
        local_tags = (
            collect_local_annotation_tags(self._labels.timeline_annotations)
            if self._labels is not None
            else []
        )
        return merge_unique_tags(self._project_annotation_tags, local_tags)

    def _on_timeline_annotation_button_clicked(self) -> None:
        """Handle the event when the button to create a new timeline annotation is clicked.

        Uses the active frame selection when ``Select Frames`` is active; otherwise
        defaults to a single-frame annotation at the current frame.

        Note: start, end, tag value, and identity uniquely identify an annotation. If one already exists
        with the same values, do not create a duplicate and show a warning message instead.
        """
        if self._loaded_video is None or self._labels is None or self._pose_est is None:
            return

        current_identity_idx = self._controls.current_identity_index
        has_valid_identity = (
            self._pose_est.num_identities > 0
            and 0 <= current_identity_idx < self._pose_est.num_identities
        )
        identity_index = current_identity_idx if has_valid_identity else None
        display_identity = (
            self._pose_est.identity_index_to_display(identity_index)
            if identity_index is not None
            else None
        )
        if self._controls.select_button_is_checked and self._selection_start is not None:
            start, end = sorted([self._selection_start, self._curr_selection_end])
        else:
            start = end = self._player_widget.current_frame
        if self._project.label_format != 1:
            # format 2 has no frames past the pose's, though the video can be longer
            last_frame = self._labels.num_frames - 1
            if start > last_frame:
                MessageDialog.warning(
                    self,
                    title="No Pose Data",
                    message=f"The pose file ends at frame {last_frame}, so an annotation that "
                    "starts after it can't be saved.",
                )
                return
            end = min(end, last_frame)

        dialog = AnnotationEditDialog(
            start,
            end,
            identity_index=identity_index,
            display_identity=display_identity,
            available_tags=self.available_annotation_tags(),
            parent=self,
        )
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            result = dialog.get_annotation() if accepted else None
        finally:
            dialog.deleteLater()

        if result is not None:
            # result keys: tag, color, description, identity_scoped
            tag = result["tag"]
            selected_identity = (
                identity_index
                if (result["identity_scoped"] and identity_index is not None)
                else None
            )
            selected_display_identity = (
                self._pose_est.identity_index_to_display(selected_identity)
                if selected_identity is not None
                else None
            )

            # Duplicate check: look for an interval with the same (start, end, tag, identity_index)
            if self._labels.timeline_annotations.annotation_exists(
                start=start, end=end, tag=tag, identity_index=selected_identity
            ):
                if selected_identity is None:
                    message = f"A video-level annotation with tag '{tag}' already exists at frames {start}-{end}."
                else:
                    message = f"An annotation with tag '{tag}' for this identity already exists at frames {start}-{end}."
                MessageDialog.warning(self, title="Duplicate annotation", message=message)
                return

            # No duplicate found; create and insert the annotation
            annotation = TimelineAnnotations.Annotation(
                tag=tag,
                color=result["color"],
                description=result["description"],
                identity_index=selected_identity,
                display_identity=selected_display_identity,
                start=start,
                end=end,
            )
            take_back = self._labels.annotations_restorer()
            self._labels.add_annotation(annotation)
            self._save_annotation_change(take_back)
            self._record_annotation_tags(annotation)
            if self._controls.select_button_is_checked:
                self._start_selection(False)
            self._jabs_timeline.set_timeline_annotations(
                self._labels.timeline_annotations if self._labels is not None else None
            )
            self._player_widget.update()

    def _save_annotation_change(self, take_back: Callable[[], None]) -> None:
        """Save a timeline annotation just added or edited, or take the change back.

        Args:
            take_back: Puts the annotations back as they were before the change.

        Raises:
            Exception: Whatever stopped the save, after telling the user.
        """
        unsaved = self._labels_unsaved
        try:
            self._save_labels()
        except Exception as e:
            self._labels_unsaved = unsaved
            take_back()
            if isinstance(e, OSError):
                report_save_error(self, e)
            elif isinstance(e, AnnotationStoreError | LabelFormatError):
                MessageDialog.error(
                    self,
                    title="Annotation Not Saved",
                    message="The annotation was not saved, and is as it was before.",
                    details=str(e),
                )
            raise

    def on_annotation_edited(self, key: dict, updated: dict) -> None:
        """Handle the event when an existing annotation is edited.

        Args:
            key (dict): Original annotation key with start, end, tag, identity, and
                optional ``id``.
            updated (dict): Updated annotation details from the dialog.

        This is an external API called by the AnnotationEditDialog when an annotation is edited and not a signal
        handler only used internally in CentralWidget.

        Preserves any existing ``id`` and ``extras`` metadata on the interval.
        When editing a legacy (no-ID) annotation, start, end, tag, and identity uniquely
        identify the annotation and duplicate keys are rejected with a warning.
        """
        start = key["start"]
        end = key["end"]
        tag = key["tag"]
        old_identity = key["identity"]
        raw_key_id = key.get("id")
        annotation_id = raw_key_id if isinstance(raw_key_id, str) and raw_key_id.strip() else None

        if annotation_id is not None:
            existing = self._labels.timeline_annotations.find_by_id(annotation_id)
        else:
            existing = self._labels.timeline_annotations.find_matching_intervals(
                start=start, end=end, tag=tag, identity_index=old_identity, legacy_only=True
            )

        existing_data = (existing[0].data or {}) if existing else {}
        preserved_id = existing_data.get("id") or annotation_id
        preserved_extras = prune_removed_description_hashtags(
            existing_data.get("extras"),
            existing_data.get("description"),
            updated["description"],
        )

        # Determine the new identity based on scope toggle
        new_tag = updated["tag"]
        new_identity = old_identity if updated["identity_scoped"] else None
        display_identity = (
            self._pose_est.identity_index_to_display(new_identity)
            if new_identity is not None
            else None
        )
        new_data = TimelineAnnotations.Annotation(
            start=start,
            end=end,
            tag=new_tag,
            color=updated["color"],
            description=updated["description"],
            identity_index=new_identity,
            display_identity=display_identity,
            id=preserved_id,
            extras=preserved_extras,
        )

        # Block edits that collide with legacy (no-ID) entries (or any key when editing a
        # legacy entry), while allowing distinct identified entries to share a key.
        tag_same = new_tag.lower() == tag.lower() if isinstance(tag, str) else new_tag == tag
        key_changed = not (tag_same and new_identity == old_identity)
        has_collision = False
        if key_changed:
            if preserved_id is None:
                has_collision = self._labels.timeline_annotations.annotation_exists(
                    start=start, end=end, tag=new_tag, identity_index=new_identity
                )
            else:
                has_collision = bool(
                    self._labels.timeline_annotations.find_matching_intervals(
                        start=start,
                        end=end,
                        tag=new_tag,
                        identity_index=new_identity,
                        legacy_only=True,
                    )
                )
        if has_collision:
            message = f"An annotation with tag '{new_tag}' for this identity already exists at frames {start}-{end}."
            MessageDialog.warning(self, title="Duplicate annotation", message=message)
            return

        take_back = self._labels.annotations_restorer()
        if preserved_id is not None:
            self._labels.timeline_annotations.remove_annotation_by_id(preserved_id)
        else:
            self._labels.timeline_annotations.remove_annotation_by_key(
                start=start,
                end=end,
                tag=tag,
                identity_index=old_identity,
                legacy_only=True,
            )
        self._labels.timeline_annotations.add_annotation(new_data)

        # make sure the changes are saved before updating session caches or UI
        self._save_annotation_change(take_back)
        self._record_annotation_tags(new_data)

        # refresh timeline and video player to show updated annotation
        self._jabs_timeline.set_timeline_annotations(
            self._labels.timeline_annotations if self._labels is not None else None
        )
        self._player_widget.update()

    def on_annotation_deleted(self, payload: dict) -> None:
        """Handle the event when an existing annotation is deleted.

        Args:
            payload (dict): Payload from the deleted annotation, containing
                ``id`` (when present) or ``(start, end, tag, identity_index)``.

        This is an external API called by the AnnotationEditDialog when an annotation is deleted and not a signal
        handler only used internally in CentralWidget.
        """
        raw_id = payload.get("id")
        annotation_id = raw_id if isinstance(raw_id, str) and raw_id.strip() else None
        if annotation_id is not None:
            self._labels.timeline_annotations.remove_annotation_by_id(annotation_id)
        else:
            start = payload.get("start")
            end = payload.get("end")
            tag = payload.get("tag")
            identity = payload.get("identity_index")

            if None in (start, end, tag):
                raise RuntimeWarning("Invalid annotation delete payload")

            self._labels.timeline_annotations.remove_annotation_by_key(
                start=start, end=end, tag=tag, identity_index=identity, legacy_only=True
            )

        # make sure the changes are saved
        save_or_report(self, self._save_labels)

        # refresh timeline and video player to show updated annotation
        self._jabs_timeline.set_timeline_annotations(
            self._labels.timeline_annotations if self._labels is not None else None
        )
        self._player_widget.update()

    def _save_and_refresh_annotations(self) -> None:
        """Persist annotation changes and update UI widgets."""
        save_or_report(self, self._save_labels)
        self._jabs_timeline.set_timeline_annotations(
            self._labels.timeline_annotations if self._labels is not None else None
        )
        self._player_widget.update()

    # ========== BALE (Bout & Label Explorer) Navigation & Sync Helpers ==========

    def seek_to_bout(
        self,
        video_name: str,
        identity: int,
        start_frame: int,
        end_frame: int | None = None,
        behavior: str | None = None,
        *,
        select_span: bool = True,
    ) -> bool:
        """Load ``video_name``, activate ``identity``, seek to ``start_frame``, and highlight the bout.

        Args:
            video_name: Project video filename (basename) to display.
            identity: Zero-based animal identity index.
            start_frame: Inclusive first frame of the bout.
            end_frame: Optional inclusive last frame of the bout for timeline selection.
            behavior: Optional behavior name to activate in the controls.
            select_span: When True and ``end_frame`` is provided, highlight ``[start_frame, end_frame]``
                on the timeline so the user can edit or relabel immediately.

        Returns:
            True if the video was opened (or already loaded) and sought, False on early return or error.
        """
        if self._project is None:
            return False

        if self._player_widget.is_playing_or_pending:
            self._player_widget.stop()

        video_basename = Path(video_name).name
        if not self._project.is_usable(video_basename):
            MessageDialog.warning(
                self,
                title="Unusable Pose File",
                message=f"{video_basename} cannot be opened because its pose file is unusable.",
                details=self._project.unusable_videos.get(video_basename, ""),
            )
            return False

        video_to_load = self._project.video_manager.video_path(video_basename)
        if video_to_load != self._loaded_video:
            try:
                self.load_video(video_to_load)
            except PoseOpenError as e:
                logger.error("Unable to open the pose file for %s", video_basename, exc_info=True)
                MessageDialog.error(
                    self,
                    title="Unable to Open Pose File",
                    message=f"Unable to open the pose file for {video_basename}.",
                    details=e.reason,
                )
                return False
            except (PoseConflictError, LabelFormatError) as e:
                report_unusable_labels(self, video_basename, e)
                return False
            except OSError as e:
                logger.error("Unable to load video %s: %s", video_basename, e, exc_info=True)
                MessageDialog.error(
                    self,
                    title="Unable to Load Video",
                    message=f"Unable to load {video_basename}: {e}",
                )
                return False

        if (
            behavior is not None
            and behavior != MULTICLASS_NONE_BEHAVIOR
            and behavior in self.behaviors
            and behavior != self.behavior
        ):
            self._controls.set_behavior(behavior)

        if self._pose_est is not None:
            ident_idx = int(identity)
            if 0 <= ident_idx < self._pose_est.num_identities:
                self._controls.set_identity_index(ident_idx)
                self._player_widget.set_active_identity(ident_idx)

        num_frames = self._player_widget.num_frames
        clamped_start = (
            max(0, min(int(start_frame), num_frames - 1))
            if num_frames > 0
            else max(0, int(start_frame))
        )
        self._player_widget.seek_to_frame(clamped_start)

        if select_span and end_frame is not None and self._controls.select_button_enabled:
            clamped_end = (
                max(clamped_start, min(int(end_frame), num_frames - 1))
                if num_frames > 0
                else max(clamped_start, int(end_frame))
            )
            if not self._controls.select_button_is_checked:
                self._controls.toggle_select_button()
            self._controls.enable_label_buttons()
            self._selection_start = clamped_start
            self._selection_end = clamped_end
            self._jabs_timeline.start_selection(clamped_start, clamped_end)

        hit_end = int(end_frame) if end_frame is not None else clamped_start
        self.search_hit_loaded.emit(
            SearchHit(
                file=video_basename,
                identity=str(int(identity)),
                behavior=behavior if behavior != MULTICLASS_NONE_BEHAVIOR else self.behavior,
                start_frame=clamped_start,
                end_frame=max(clamped_start, hit_end),
            )
        )
        return True

    def play_bout_clip(
        self,
        video_name: str,
        identity: int,
        start_frame: int,
        end_frame: int,
        behavior: str | None = None,
        context_frames: int = 10,
    ) -> bool:
        """Toggle bounded clip playback around ``[start_frame, end_frame]`` in the main player.

        If playback is currently active (or queued), stops it; otherwise seeks to the
        bout and plays ``[start_frame - context_frames, end_frame + context_frames]``.

        Args:
            video_name: Project video filename to play.
            identity: Zero-based animal identity index.
            start_frame: Inclusive first frame of the bout.
            end_frame: Inclusive last frame of the bout.
            behavior: Optional behavior name to activate.
            context_frames: Number of context frames to include before and after the bout.

        Returns:
            True if bounded clip playback started, False when stopping playback, if seeking failed,
            or when the video does not contain a playable frame range.
        """
        if self._project is None:
            return False

        if self._player_widget.is_playing_or_pending:
            self._player_widget.stop()
            return False

        if not self.seek_to_bout(
            video_name,
            identity,
            start_frame,
            end_frame,
            behavior=behavior,
            select_span=True,
        ):
            return False
        num_frames = self._player_widget.num_frames
        if num_frames <= 1:
            return False
        play_start = max(0, int(start_frame) - max(0, int(context_frames)))
        play_end = min(num_frames - 1, int(end_frame) + max(0, int(context_frames)))
        if play_end > play_start:
            self._player_widget.play_range(play_start, play_end)
            return True
        return False

    def seek_to_frame_only(self, frame_idx: int) -> None:
        """Seek the main video player to ``frame_idx`` without changing timeline selection.

        Args:
            frame_idx: Zero-based frame index to display.
        """
        num_frames = self._player_widget.num_frames
        if num_frames <= 0:
            return
        clamped = max(0, min(int(frame_idx), num_frames - 1))
        if self._player_widget.is_playing_or_pending:
            self._player_widget.stop()
            # Frames the player thread queued before it stopped are still waiting in the
            # event loop, and each one moves the slider. Seek after they have been
            # delivered so the last of them doesn't override the seek.
            QtCore.QTimer.singleShot(0, lambda: self._player_widget.seek_to_frame(clamped))
            return
        self._player_widget.seek_to_frame(clamped)

    def sync_external_video_labels(
        self, video_name: str, updated_labels: VideoLabels | None = None
    ) -> None:
        """Refresh timeline, cached counts, and Train-button state after an external label edit.

        Called by BALE after writing an annotation JSON update to disk so the main JABS
        window reflects the change immediately without reloading the video stream.

        Args:
            video_name: Project video filename whose annotations changed on disk.
            updated_labels: Optional preloaded :class:`VideoLabels` instance for ``video_name``.
        """
        if self._project is None:
            return
        target_name = Path(video_name).name
        multiclass = self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS

        if self._loaded_video is not None and self._loaded_video.name == target_name:
            if self._labels_unsaved:
                # these labels were saved without this window's changes: save or set aside
                # those, and read what is stored then
                self.keep_unsaved_labels()
                updated_labels = None
            if self._pose_est is not None:
                try:
                    if updated_labels is None:
                        updated_labels = self._project.video_manager.load_video_labels(
                            self._loaded_video, self._pose_est
                        )
                    # the manager and BALE open a pose file that was replaced again
                    pose_hash = None if updated_labels is None else updated_labels.document.pose
                    fits = pose_hash is None or pose_hash == self._pose_est.data_hash
                except PoseConflictError:
                    fits = False
                if not fits:
                    # the labels shown stay, but the rest of JABS uses the ones saved now
                    if target_name not in self._poll_refused_videos:
                        self._refuse_labels_of_another_pose(target_name)
                    self._update_label_counts()
                    self.set_train_button_enabled_state()
                    self.external_labels_synced.emit(target_name)
                    return
                self._poll_refused_videos.discard(target_name)
                if updated_labels is None:
                    updated_labels = VideoLabels(
                        self._loaded_video.name,
                        self._pose_est.num_frames,
                        editor=self._project.editor,
                    )
            if updated_labels is not None:
                self._labels = updated_labels
            self._labels_unsaved = False
            self._start_selection(False)
            self._controls.select_button_set_checked(False)
            self._update_label_counts()
            self._set_label_track()
            self._player_widget.set_timeline_annotations(
                self._labels.timeline_annotations if self._labels is not None else None
            )
            self._jabs_timeline.set_timeline_annotations(
                self._labels.timeline_annotations if self._labels is not None else None
            )
            self._player_widget.update()
        else:
            if self._counts is not None:
                self._counts[target_name] = self._project.load_counts(
                    target_name, self.behavior, self._project.training_label_filter
                )
            if multiclass and self._none_counts is not None:
                self._none_counts[target_name] = self._project.load_counts(
                    target_name, MULTICLASS_NONE_BEHAVIOR, self._project.training_label_filter
                )
            if self._loaded_video is not None:
                self._update_label_counts()

        self.set_train_button_enabled_state()
        self.external_labels_synced.emit(target_name)

    def refresh_label_counts(self) -> None:
        """Count the project's labels again, such as after the training label filter changed."""
        if self._project is None:
            return
        self._counts = self._project.counts(self.behavior, self._project.training_label_filter)
        if self._project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
            self._none_counts = self._project.counts(
                MULTICLASS_NONE_BEHAVIOR, self._project.training_label_filter
            )
        if self._loaded_video is not None:
            self._update_label_counts()
        self.set_train_button_enabled_state()

    def change_open_labels(
        self, change: Callable[[LabelDocument], EditResult]
    ) -> EditResult | None:
        """Change the open video's labels as a whole, save them, and show them.

        For actions such as accepting AI proposals, which change many tracks at once.

        Args:
            change: Changes the document and returns what it did.

        Returns:
            What the change did, or None if no video is open or the labels were not saved.
        """
        if self._labels is None or self._project is None:
            return None
        document = self._labels.document
        result = change(document)
        # rebuild the timeline annotations from the changed document: the save copies them
        # back into it, which would bring back any that the change deleted
        self._labels.replace_document(
            document,
            None if self._pose_est is None else self._pose_est.identity_index_to_display,
        )
        saved = save_or_report(self, self._save_labels)
        # a failed save keeps the change in this window, so it is shown either way
        self._show_changed_labels()
        if not saved:
            return None
        self.labels_modified.emit()
        return result

    def _show_changed_labels(self) -> None:
        """Show the open video's labels again after they changed as a whole."""
        self._set_label_track()
        self._player_widget.set_timeline_annotations(self._labels.timeline_annotations)
        self._jabs_timeline.set_timeline_annotations(self._labels.timeline_annotations)
        self._update_label_counts()
        self.set_train_button_enabled_state()
        self._player_widget.update()

    def _retry_unsaved_labels(self) -> None:
        """Try again to save labels another program's lock kept from being saved.

        Runs on a timer in the GUI's thread, so it doesn't wait for the lock, and says nothing
        if it is still held: the user was told when the save first failed. A save that failed
        for good, such as of labels made against another pose file, is not tried again.
        """
        if not self._can_retry_save:
            return
        try:
            self._project.save_annotations(self._labels, self._pose_est, lock_timeout=0)
        except (LabelStoreBusy, OSError) as e:
            logger.debug("Labels of %s still not saved: %s", self._labels.filename, e)
            return
        except (AnnotationStoreError, LabelFormatError) as e:
            logger.warning("Labels of %s can't be saved: %s", self._labels.filename, e)
            self._can_retry_save = False
            return
        self._labels_unsaved = False
        self._show_changed_labels()
        self.labels_modified.emit()
        self.status_message.emit(f"Saved your labels of {self._labels.filename}", 5000)

    def _poll_label_file(self) -> None:
        """Load the open video's labels again if another program saved them.

        Saves them instead if the last attempt to save this window's changes failed.
        """
        project, labels, video = self._project, self._labels, self._loaded_video
        if (
            project is None
            or labels is None
            or video is None
            or self._pose_est is None
            or self._loading_video
            or project.label_format != 2
            or video.name in self._poll_refused_videos
        ):
            return
        if self._labels_unsaved:
            self._retry_unsaved_labels()
            return
        try:
            if project.annotation_store.label_version(video.name) == labels.version:
                return
            document = project.load_label_document(video.name)
        except (OSError, LabelFormatError):
            logger.warning("Unable to check the labels of %s", video.name, exc_info=True)
            return
        if document is None:
            return
        if document.pose is not None and document.pose != self._pose_est.data_hash:
            self._refuse_labels_of_another_pose(video.name)
            return
        labels.replace_document(document, self._pose_est.identity_index_to_display)
        self._show_changed_labels()
        # the Bout Visualizer and BALE show these labels too
        self.external_labels_synced.emit(video.name)
        self.outside_labels_loaded.emit(video.name)
        self.status_message.emit(f"Loaded labels another program saved for {video.name}", 5000)

    def _refuse_labels_of_another_pose(self, video: str) -> None:
        """Say that the open video's stored labels are for a pose file that isn't loaded.

        ``update-pose`` may have replaced both. The new labels are never shown on the old pose.
        """
        self._poll_refused_videos.add(video)
        MessageDialog.warning(
            self,
            "Labels Changed",
            message=f"The labels of {video} were saved for a different pose file. "
            "Open the video again to use them.",
        )

    def load_custom_search_queue(
        self, hits: list[SearchHit], description: str = "BALE Review Queue"
    ) -> None:
        """Load a pre-ranked list of ``SearchHit`` records into the behavior search bar.

        Args:
            hits: Ordered bout hits to step through with Previous / Next.
            description: Label shown in the search bar header.
        """
        query = CustomBoutListSearchQuery(
            hits=tuple(hits),
            description=description,
            preserve_rank_order=True,
        )
        self._search_bar_widget.update_search(query)
