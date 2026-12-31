import hashlib
import html
import logging
import os
import traceback
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QEvent, Qt

from jabs.core.constants import ORG_NAME
from jabs.core.utils.process_pool_manager import ProcessPoolManager
from jabs.io.annotations import PoseConflictError
from jabs.io.labels import AGENT_ENV_VAR, LabelFormatError
from jabs.io.pose_estimation import PoseOpenError
from jabs.version import version_str

from ..constants import (
    KEEP_CROP_ON_VIDEO_CHANGE_KEY,
    RECENT_PROJECTS_KEY,
    SESSION_TRACKING_ENABLED_KEY,
    WINDOW_SIZE_KEY,
)
from ..dialogs import MessageDialog
from ..dialogs.progress_dialog import create_progress_dialog
from ..feature_cache_scan_thread import FeatureCacheScanThread
from ..player_widget import PlayerWidget
from ..project_loader_thread import ProjectLoaderThread
from ..save_or_report import report_unusable_labels, save_or_report
from .central_widget import CentralWidget
from .constants import DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, RECENT_PROJECTS_MAX
from .labels_menu import LabelsMenu
from .menu_builder import MenuBuilder
from .menu_handlers import MenuHandlers
from .video_list_widget import VideoListDockWidget

if TYPE_CHECKING:
    from jabs.project import Project, VideoFeatureCacheStatus

logger = logging.getLogger(__name__)

# how often to check whether the dialog has closed that a question about the project waits for
_MODAL_RETRY_MS = 250

# How long to wait at shutdown for a running feature cache scan to stop on its own,
# so the thread is not destroyed mid-run. The scan is short; this is only a safety
# margin.
_FEATURE_CACHE_SCAN_SHUTDOWN_WAIT_MS = 2000

# How long to wait after forcing a scan thread that ignored the cooperative stop.
_FEATURE_CACHE_SCAN_TERMINATE_WAIT_MS = 1000

_IDENTITY_KEYS: frozenset[Qt.Key] = frozenset(
    {
        Qt.Key.Key_0,
        Qt.Key.Key_1,
        Qt.Key.Key_2,
        Qt.Key.Key_3,
        Qt.Key.Key_4,
        Qt.Key.Key_5,
        Qt.Key.Key_6,
        Qt.Key.Key_7,
        Qt.Key.Key_8,
        Qt.Key.Key_9,
    }
)
_IDENTITY_KEY_DISALLOWED_MODIFIERS: Qt.KeyboardModifier = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


class _Place(NamedTuple):
    """Where the user is in a project, to go back to after opening it again."""

    project: "Project"
    behavior: str
    video: str | None
    identity_index: int
    frame: int


class MainWindow(QtWidgets.QMainWindow):
    """Main application window for the JABS UI.

    Handles the setup and management of the main user interface, including menus, status bar,
    central widget, and dock widgets. Manages project loading, user actions, and feature toggles.

    Args:
        app_name (str): Short application name.
        app_name_long (str): Full application name.
        *args: Additional positional arguments for QMainWindow.
        **kwargs: Additional keyword arguments for QMainWindow.
    """

    # emitted with a project when a save finds that another program changed its settings
    _outside_settings_changed = QtCore.Signal(object)

    def __init__(
        self,
        app_name: str,
        app_name_long: str,
        process_pool: ProcessPoolManager | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._settings = QtCore.QSettings(ORG_NAME, app_name)

        self.setWindowTitle(f"{app_name_long} {version_str()}")
        self._central_widget = CentralWidget(self)
        self._central_widget.keep_crop_on_video_change = bool(
            self._settings.value(KEEP_CROP_ON_VIDEO_CHANGE_KEY, True, type=bool)
        )
        self._central_widget.status_message.connect(self.display_status_message)
        self._central_widget.search_hit_loaded.connect(self._search_hit_loaded)
        self.setCentralWidget(self._central_widget)
        self.setStatusBar(QtWidgets.QStatusBar(self))
        # who the labels made in this window are attributed to
        self._labeler_label = QtWidgets.QLabel(self)
        self.statusBar().addPermanentWidget(self._labeler_label)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setUnifiedTitleAndToolBarOnMac(True)

        self._app_name = app_name
        self._app_name_long = app_name_long
        self._project = None
        self._project_loader_thread = None
        # set while the project is opened again, until it goes back to the place's video
        self._return_to: _Place | None = None
        self._feature_cache_scan_thread: FeatureCacheScanThread | None = None
        # a refresh was requested while a scan was running; it starts when that
        # scan finishes, keeping at most one scan in flight
        self._feature_cache_scan_pending = False
        self._progress_dialog = None
        self._user_guide_window = None
        self._bale_dialog = None
        self.continuum_dialog = None
        self._previous_identity_overlay_mode = PlayerWidget.IdentityOverlayMode.FLOATING

        # Use the pre-created process pool (created before Qt to avoid fork+threads issues)
        self._process_pool = process_pool

        # Load window size from settings
        size = self._settings.value(WINDOW_SIZE_KEY, None, type=QtCore.QSize)
        if size and isinstance(size, QtCore.QSize):
            self.resize(size)
        else:
            self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)

        # Create menu handlers (must be before MenuBuilder)
        self.menu_handlers = MenuHandlers(self)

        # Build all menus using MenuBuilder
        self._menu_refs = MenuBuilder(self, app_name, app_name_long).build_menus()
        self._labels_menu = LabelsMenu(self)

        # Update recent projects menu
        self._update_recent_projects()

        # Connect central widget signals to behavior events
        self._central_widget.controls.behavior_changed.connect(self.behavior_changed_event)
        self._central_widget.controls.new_behavior_label.connect(self.behavior_label_add_event)
        # queued, because the save can be part of an update of the window, or in another thread
        self._outside_settings_changed.connect(
            self._offer_to_open_project_again, Qt.ConnectionType.QueuedConnection
        )

        # Setup dock widgets
        self._setup_dock_widgets()

        # Connect central widget signals for menu state updates
        self._central_widget.export_training_status_change.connect(
            self._menu_refs.export_training.setEnabled
        )
        self._central_widget.classify_availability_changed.connect(
            self._menu_refs.export_classifier.setEnabled
        )
        self._central_widget.search_results_changed.connect(self.video_list.show_search_results)
        # a training or classification run may have computed features; rebuild the
        # project's cache status in the background rather than on the next click
        self._central_widget.feature_cache_changed.connect(self.refresh_feature_cache_status)
        self._central_widget.bbox_overlay_supported.connect(
            self.menu_handlers.on_bbox_overlay_support_changed
        )
        # noinspection PyProtectedMember
        self._central_widget._player_widget.playing_changed.connect(self._on_playing_changed)

    def _setup_dock_widgets(self) -> None:
        """Setup playlist and other dock widgets."""
        # Playlist widget added to dock on left side of main window
        self.video_list = VideoListDockWidget(self)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.video_list)
        self.video_list.setFloating(False)
        self.video_list.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )

        # If the playlist visibility changes, make sure the view_playlists check mark is set correctly
        self.video_list.visibilityChanged.connect(self._menu_refs.view_playlist.setChecked)

        # Handle event where user selects a different video in the playlist
        self.video_list.selectionChanged.connect(self._video_list_selection)

        # Only the labels of videos used for training count toward having enough to train
        self.video_list.exclusion_changed.connect(
            self._central_widget.set_train_button_enabled_state
        )

        # Classify a single video from the video list context menu, and keep the
        # menu action's availability in sync with the classifier's readiness
        self.video_list.classify_video_requested.connect(
            self._central_widget.classify_single_video
        )
        self._central_widget.classify_availability_changed.connect(
            self.video_list.set_classify_available
        )
        # After a single video is classified, switch to it so its predictions show
        self._central_widget.request_video_selection.connect(self.video_list.select_video)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """override keyPressEvent so we can pass some key press events on to the centralWidget"""
        key = event.key()

        # pass along some of the key press events to the central widget
        if key in [
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Down,
            Qt.Key.Key_Up,
            Qt.Key.Key_Space,
            Qt.Key.Key_Z,
            Qt.Key.Key_X,
            Qt.Key.Key_C,
            Qt.Key.Key_Escape,
            Qt.Key.Key_Question,
            Qt.Key.Key_Shift,
        ]:
            self.centralWidget().keyPressEvent(event)
            return

        if key in _IDENTITY_KEYS and not (event.modifiers() & _IDENTITY_KEY_DISALLOWED_MODIFIERS):
            self.centralWidget().keyPressEvent(event)
            return

        if key == Qt.Key.Key_NumberSign:
            mods = event.modifiers()
            has_ctrl_only = bool(mods & Qt.KeyboardModifier.ControlModifier) and not bool(
                mods & Qt.KeyboardModifier.AltModifier
            )
            if not (mods & Qt.KeyboardModifier.MetaModifier) and not has_ctrl_only:
                self.centralWidget().keyPressEvent(event)
                return

        match key:
            case Qt.Key.Key_T:
                self._menu_refs.show_track.trigger()
            case Qt.Key.Key_P:
                self._menu_refs.overlay_pose.trigger()
            case Qt.Key.Key_L:
                self._menu_refs.overlay_landmark.trigger()
            case Qt.Key.Key_Comma:
                self.video_list.select_previous_video()
            case Qt.Key.Key_Period:
                self.video_list.select_next_video()
            case Qt.Key.Key_I if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
                self._toggle_identity_overlay_minimalist()
            case _:
                # anything else pass on to the super class keyPressEvent
                super().keyPressEvent(event)

    def eventFilter(self, source: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """filter events emitted by progress dialog

        The main purpose of this is to prevent the progress dialog from closing if the user presses the escape key.
        """
        if source == self._progress_dialog and (
            event.type() == QtCore.QEvent.Type.Close
            or (
                event.type() == QtCore.QEvent.Type.KeyPress
                and isinstance(event, QtGui.QKeyEvent)
                and event.key() == Qt.Key.Key_Escape
            )
        ):
            event.accept()
            return True
        return super().eventFilter(source, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Handle the resize event of the main window.

        This method saves the current size of the main window to the settings so the size can be restored next time
        the application is run.
        """
        super().resizeEvent(event)
        self._settings.setValue(WINDOW_SIZE_KEY, self.size())

    def open_project(self, project_path: str) -> None:
        """open a new project directory"""
        self._central_widget.keep_unsaved_labels()
        # Note: Process pool warming happens on startup and is shared across all projects
        # No need to interrupt or restart warming when opening projects
        self._progress_dialog = create_progress_dialog(self, "Loading Project...", 0)
        # loading has several steps, and the dialog would close at the end of the first
        self._progress_dialog.setAutoReset(False)
        self._progress_dialog.setAutoClose(False)
        self._progress_dialog.show()

        # Clear the current project reference (no need to shut down executor - it's shared)
        if self._bale_dialog is not None and shiboken6.isValid(self._bale_dialog):
            self._bale_dialog.close()
            self._bale_dialog.deleteLater()
        self._bale_dialog = None
        if self.continuum_dialog is not None and shiboken6.isValid(self.continuum_dialog):
            self.continuum_dialog.close()
            self.continuum_dialog.deleteLater()
        self.continuum_dialog = None
        self._project = None

        session_tracking_enabled = bool(
            self._settings.value(SESSION_TRACKING_ENABLED_KEY, False, type=bool)
        )
        self._project_loader_thread = ProjectLoaderThread(
            project_path,
            process_pool=self._process_pool,
            parent=self,
            session_tracking_enabled=session_tracking_enabled,
        )
        self._project_loader_thread.project_loaded.connect(self._project_loaded_callback)
        self._project_loader_thread.load_error.connect(self._project_load_error_callback)
        self._project_loader_thread.conversion_progress.connect(self._pose_conversion_progress)
        self._project_loader_thread.label_count_progress.connect(self._label_count_progress)
        self._project_loader_thread.start()

    def changeEvent(self, event: QEvent) -> None:
        """Handle change events for the main window.

        If a project is open, minimizing the window will pause the session tracker
        """
        if event.type() == QEvent.Type.WindowStateChange and self._project:
            old_state = event.oldState()
            new_state = self.windowState()

            was_minimized = bool(old_state & Qt.WindowState.WindowMinimized)
            is_minimized = bool(new_state & Qt.WindowState.WindowMinimized)

            if not was_minimized and is_minimized:
                # just entered minimized state
                self._project.session_tracker.pause_session()
            elif was_minimized and not is_minimized:
                self._project.session_tracker.resume_session()

        super().changeEvent(event)

    def behavior_changed_event(self, new_behavior: str) -> None:
        """menu items to change when a new behavior is selected."""
        # skip if no behavior assigned (only should occur during new project)
        if new_behavior is None or new_behavior == "":
            return

        # Populate settings based project data
        behavior_metadata = self._project.settings_manager.get_behavior(new_behavior)
        self._menu_refs.enable_cm_units.setChecked(behavior_metadata.get("cm_units", False))
        self._menu_refs.enable_window_features.setChecked(behavior_metadata.get("window", False))
        self._menu_refs.enable_fft_features.setChecked(behavior_metadata.get("fft", False))
        self._menu_refs.enable_social_features.setChecked(behavior_metadata.get("social", False))
        self._menu_refs.enable_segmentation_features.setChecked(
            behavior_metadata.get("segmentation", False)
        )
        static_settings = behavior_metadata.get("static_objects", {})
        for static_object, menu_item in self._menu_refs.enable_landmark_features.items():
            menu_item.setChecked(static_settings.get(static_object, False))

    def behavior_label_add_event(self, behaviors: list[str]) -> None:
        """handle project updates required when user adds new behavior labels"""
        settings_manager = self._project.settings_manager
        # check for new behaviors
        for behavior in behaviors:
            if behavior in settings_manager.behavior_names:
                continue
            # save new behavior with default settings
            if not save_or_report(self, partial(settings_manager.save_behavior, behavior, {})):
                self._central_widget.controls.discard_new_behavior(behavior)

    def display_status_message(self, message: str, duration: int = 3000) -> None:
        """display a message in the main window status bar

        Args:
            message: message to display
            duration: duration of the message in milliseconds. Use 0 to
                display the message until clear_status_bar() is called

        Returns:
            None
        """
        if duration < 0:
            raise ValueError("duration must be >= 0")
        self.statusBar().showMessage(message, duration)

    def clear_status_bar(self) -> None:
        """clear the status bar message

        Returns:
            None
        """
        self.statusBar().clearMessage()

    def _on_playing_changed(self, playing: bool) -> None:
        """Enable or disable the export-frame action based on playback state.

        Only fires on true play↔pause transitions (not during video loading), so it is
        safe to enable the action whenever playing is False and a video is loaded.
        """
        # noinspection PyProtectedMember
        can_export = not playing and self._central_widget._player_widget.num_frames > 0
        self._menu_refs.export_frame.setEnabled(can_export)
        self._menu_refs.export_overlay_video.setEnabled(can_export)

    def _pose_conversion_progress(self, completed: int, total: int) -> None:
        """Show progress converting legacy pose files while the project loads.

        Args:
            completed: Legacy pose files converted so far.
            total: Legacy pose files to convert.
        """
        self._show_load_progress("Converting pose files", completed, total)

    def _label_count_progress(self, completed: int, total: int) -> None:
        """Show progress counting labels while the project loads.

        Args:
            completed: Videos whose labels are counted so far.
            total: Videos in the project.
        """
        self._show_load_progress("Counting labels", completed, total)

    def _show_load_progress(self, step: str, completed: int, total: int) -> None:
        """Show how far a step of loading the project is, if its dialog is open."""
        if self._progress_dialog is None:
            return
        self._progress_dialog.setLabelText(f"{step} ({completed} of {total})...")
        self._progress_dialog.setMaximum(total)
        self._progress_dialog.setValue(completed)

    def _video_list_selection(self, filename: str) -> None:
        """handle a click on a new video in the list loaded into the main window dock"""
        if not self._project.is_usable(filename):
            # the list disables unusable videos, but say why if one is requested anyway
            MessageDialog.warning(
                self,
                title="Unusable Pose File",
                message=f"{filename} cannot be opened because its pose file is unusable.",
                details=self._project.unusable_videos[filename],
            )
            return
        try:
            place, self._return_to = self._return_to, None
            self._central_widget.load_video(self._project.video_manager.video_path(filename))
            if place is not None and place.video == filename:
                controls = self._central_widget.controls
                if 0 <= place.identity_index < controls.identity_selection.count():
                    controls.set_identity_index(place.identity_index)
                # noinspection PyProtectedMember
                self._central_widget._player_widget.seek_to_frame(place.frame)
            self._menu_refs.export_frame.setEnabled(True)
            self._menu_refs.export_overlay_video.setEnabled(True)
        except PoseOpenError as e:
            logger.error("Unable to open the pose file for %s", filename, exc_info=True)
            self._menu_refs.export_frame.setEnabled(False)
            self._menu_refs.export_overlay_video.setEnabled(False)
            MessageDialog.error(
                self,
                title="Unable to Open Pose File",
                message=f"Unable to open the pose file for {filename}.",
                details=e.reason,
            )
        except (PoseConflictError, LabelFormatError) as e:
            self._menu_refs.export_frame.setEnabled(False)
            self._menu_refs.export_overlay_video.setEnabled(False)
            report_unusable_labels(self, filename, e)
        except OSError as e:
            self._menu_refs.export_frame.setEnabled(False)
            self._menu_refs.export_overlay_video.setEnabled(False)
            self.display_status_message(f"Unable to load video: {e}")
            self._project_load_error_callback(e)

    def _project_loaded_callback(self) -> None:
        """Callback function to be called when the project is loaded."""
        place, self._return_to = self._return_to, None
        self._project = self._project_loader_thread.project
        self._project_loader_thread = None
        self._ask_about_outside_changes()

        # The central_widget updates main_control_widget
        self._central_widget.set_project(self._project)
        # Here, because set_project enables them if it stops a playing video, and opening the
        # first video, which the video list starts, does too.
        self._menu_refs.export_frame.setEnabled(False)
        self._menu_refs.export_overlay_video.setEnabled(False)
        self.video_list.set_project(self._project)
        if place is not None:
            if place.video in self._project.video_manager.videos and self._project.is_usable(
                place.video
            ):
                # opening the video goes on from here, in _video_list_selection
                self._return_to = place
                self.video_list.select_video(place.video)
            # it does nothing if the project no longer has the behavior
            self._central_widget.controls.set_behavior(place.behavior)

        # Update which controls should be available
        self._menu_refs.archive_behavior.setEnabled(True)
        self._menu_refs.prune_action.setEnabled(True)
        self._menu_refs.settings_action.setEnabled(True)
        self.update_feature_availability_menus()
        self._menu_refs.clear_cache.setEnabled(True)
        self._menu_refs.clear_feature_cache.setEnabled(True)
        self._menu_refs.behavior_search.setEnabled(True)
        self._menu_refs.bale.setEnabled(True)
        self._menu_refs.bout_continuum.setEnabled(True)
        self._menu_refs.postprocessing_settings.setEnabled(True)

        # update the recent project menu
        self._add_recent_project(self._project.project_paths.project_dir)

        # find out which videos already have cached features, without blocking
        self.refresh_feature_cache_status()

        # it ignores being closed, and would stay on top of the messages shown next
        self._progress_dialog.hide()
        self._progress_dialog.deleteLater()
        self._progress_dialog = None

        # tell the user once which videos are left out of training and why
        notice = self._project.unusable_videos_notice()
        if notice is not None:
            MessageDialog.warning(
                self, "Unusable Videos", message=notice.message, details=notice.details
            )
        # known by now: showing the first behavior counted every video's labels
        notice = self._project.mismatched_labels_notice()
        if notice is not None:
            MessageDialog.warning(
                self, "Labels Not Used", message=notice.message, details=notice.details
            )
        notice = self._project.unsupported_behaviors_notice()
        if notice is not None:
            MessageDialog.warning(
                self, "Behavior Names Not Supported", notice.message, details=notice.details
            )
        self._show_labeler()
        self._offer_label_migration()

    def _show_labeler(self) -> None:
        """Show who labels are attributed to, and warn if an agent launched JABS."""
        if self._project is None:
            self._labeler_label.clear()
            return
        if self._project.label_format == 1:
            self._labeler_label.setText(
                f"Labeling as {self._project.editor.user} (not recorded: label format 1)"
            )
        else:
            self._labeler_label.setText(f"Labeling as {self._project.editor.user}")
        if os.environ.get(AGENT_ENV_VAR):
            MessageDialog.warning(
                self,
                "Agent Environment",
                message=(
                    f"{AGENT_ENV_VAR} is set, but labels made in this window are a person's: "
                    f"they are attributed to {self._project.editor.user}, not to an agent."
                ),
            )

    def _offer_label_migration(self) -> None:
        """Offer once per project to migrate label format 1 to format 2, then open it again."""
        project = self._project
        if project is None or project.read_only or project.label_format != 1:
            return
        project_dir = project.project_paths.project_dir.resolve()
        key = "label_migration_offered/" + hashlib.sha256(str(project_dir).encode()).hexdigest()
        if self._settings.value(key, False, type=bool):
            return
        self._settings.setValue(key, True)
        if not MessageDialog.confirm(
            self,
            title="Record Who Made Each Label?",
            message=(
                "This project keeps its labels in label format 1, which cannot record who made "
                "each label or tell a person's labels from an AI assistant's. Migrate it to "
                "label format 2?"
            ),
            details=(
                "The migration is one way: earlier versions of JABS will no longer open the "
                "project. The format 1 files are moved into jabs/archive, not deleted. Existing "
                "labels are marked as legacy, since who made them is unknown. You can also "
                "migrate later with `jabs-cli labels migrate`."
            ),
            accept_text="Migrate",
            reject_text="Not Now",
        ):
            return
        self._labels_menu.migrate_and_reopen()

    def update_feature_availability_menus(self) -> None:
        """Enable the feature menu items the project's videos can support.

        Reads the capabilities the project's FeatureManager derives from its
        current videos, so it must be re-run whenever those can change: when a
        project is loaded, and after videos are removed from one.
        """
        self._menu_refs.enable_cm_units.setEnabled(self._project.feature_manager.is_cm_unit)
        self._menu_refs.enable_social_features.setEnabled(
            self._project.feature_manager.can_use_social_features
        )
        self._menu_refs.enable_segmentation_features.setEnabled(
            self._project.feature_manager.can_use_segmentation_features
        )
        available_objects = self._project.feature_manager.static_objects
        for static_object, menu_item in self._menu_refs.enable_landmark_features.items():
            menu_item.setEnabled(static_object in available_objects)

    def refresh_feature_cache_status(self) -> None:
        """Scan the current project's feature cache in a background thread.

        The results are stored on the project, where the video info dialog and
        the train/classify warnings read them. Safe to call whenever the cache may
        have changed; results for a project that is no longer open are discarded.

        Only one scan is ever in flight. When one is already running, it is asked
        to stop and a replacement is queued for when it does, so repeated calls
        (project open, clearing the cache, each finished training or
        classification run) never pile up concurrent passes over the feature
        directory, and shutdown always has a single thread to wait on.
        """
        if self._project is None:
            return
        if self._feature_cache_scan_thread is not None:
            logger.debug("Feature cache scan already running; queueing a rescan")
            self._feature_cache_scan_pending = True
            self._feature_cache_scan_thread.request_termination()
            return
        self._start_feature_cache_scan()

    def _stop_feature_cache_scan(self) -> None:
        """Make sure no feature cache scan is running before the window is destroyed.

        A QThread destroyed while still running aborts the process, and the scan
        thread is a child of this window, so it has to be finished by the time the
        window goes away.

        The cooperative stop is checked between videos, which cannot interrupt a
        filesystem call that is not responding. Rather than block the quit
        indefinitely on a wedged mount, an unresponsive scan is forced: it only
        reads cache metadata, so terminating it cannot corrupt project data, and a
        failed cache scan costs nothing but the status it would have produced.
        """
        thread = self._feature_cache_scan_thread
        if thread is None:
            return

        thread.request_termination()
        if thread.wait(_FEATURE_CACHE_SCAN_SHUTDOWN_WAIT_MS):
            return

        logger.warning(
            "Feature cache scan did not stop within %d ms (unresponsive storage?); "
            "terminating the thread",
            _FEATURE_CACHE_SCAN_SHUTDOWN_WAIT_MS,
        )
        thread.terminate()
        if not thread.wait(_FEATURE_CACHE_SCAN_TERMINATE_WAIT_MS):
            # Nothing further can be done from here; log it so the cause of a
            # noisy exit is on the record.
            logger.error("Feature cache scan thread could not be stopped before shutdown")

    def _start_feature_cache_scan(self) -> None:
        """Start a feature cache scan thread for the current project."""
        # parented to this window so it stays alive while running, and deleted
        # once it finishes
        thread = FeatureCacheScanThread(self._project, parent=self)
        thread.scan_complete.connect(self._feature_cache_scan_complete)
        thread.finished.connect(lambda t=thread: self._feature_cache_scan_finished(t))
        self._feature_cache_scan_thread = thread
        thread.start()

    def _feature_cache_scan_complete(
        self, project: "Project", statuses: "dict[str, VideoFeatureCacheStatus]"
    ) -> None:
        """Store feature cache scan results on the project.

        Results replace the project's whole status, so only the most recent scan
        may be applied: an earlier scan still finishing (for example one started
        at project open, now superseded by one started after a training run) would
        otherwise write back what the cache looked like before those features were
        computed.

        Args:
            project: The project that was scanned. Results for a project that is
                no longer open are discarded.
            statuses: Per-video feature cache status keyed by video filename.
        """
        if project is not self._project:
            logger.debug("Discarding feature cache scan results for a closed project")
            return
        if self.sender() is not self._feature_cache_scan_thread:
            logger.debug("Discarding feature cache scan results from a superseded scan")
            return
        project.set_feature_cache_status(statuses)

    def _feature_cache_scan_finished(self, thread: FeatureCacheScanThread) -> None:
        """Release a finished feature cache scan thread, starting any queued rescan.

        Args:
            thread: The thread that finished. Only clears the tracked reference
                if it is still the current scan, since a newer scan may have
                started in the meantime.
        """
        if self._feature_cache_scan_thread is thread:
            self._feature_cache_scan_thread = None
        thread.deleteLater()

        # a refresh requested while this scan was running (its results are stale
        # or were discarded when it was asked to stop) runs now
        if self._feature_cache_scan_pending and self._project is not None:
            self._feature_cache_scan_pending = False
            self._start_feature_cache_scan()

    def _project_load_error_callback(self, error: Exception) -> None:
        """Callback function to be called when the project fails to load."""
        if self._return_to is not None:
            # the window still shows the project that was to be opened again
            self._project, self._return_to = self._return_to.project, None
            self._ask_about_outside_changes()
        self._project_loader_thread.deleteLater()
        self._project_loader_thread = None
        # it ignores being closed, and would stay on top of the messages shown next
        self._progress_dialog.hide()
        self._progress_dialog.deleteLater()
        self._progress_dialog = None
        MessageDialog.error(
            self,
            title="Error loading project",
            message=str(error),
            details="".join(traceback.format_exception(error)),
        )

    def _update_recent_projects(self) -> None:
        """update the contents of the Recent Projects menu"""
        self._menu_refs.open_recent_menu.clear()
        recent_projects = self._settings.value(RECENT_PROJECTS_KEY, [], type=list)

        # add menu action for each of the recent projects
        for project_path in recent_projects:
            action = self._menu_refs.open_recent_menu.addAction(project_path)
            # Use lambda to pass project_path explicitly instead of using sender()
            action.triggered.connect(
                lambda checked=False, path=project_path: self.open_project(path)
            )

    def _add_recent_project(self, project_path: Path) -> None:
        """add a project to the recent projects list"""
        # project path in the _project_loaded_callback is a Path object, Qt needs a string to add to the menu
        path_str = str(project_path.absolute())

        recent_projects = self._settings.value(RECENT_PROJECTS_KEY, [], type=list)

        # remove the project if it already exists in the list since we're going to add it to the front of the list
        # this keeps the list sorted with the most recent project at the top
        if path_str in recent_projects:
            recent_projects.remove(path_str)

        # add the project to the front of the list and truncate the list to the max size
        recent_projects.insert(0, path_str)
        recent_projects = recent_projects[:RECENT_PROJECTS_MAX]

        # persist updated recent projects list
        self._settings.setValue(RECENT_PROJECTS_KEY, recent_projects)
        self._settings.sync()

        # update the menu
        self._update_recent_projects()

    def _search_hit_loaded(self, search_hit) -> None:
        """Update the selected video in the video list when a search hit is loaded."""
        if search_hit is not None:
            self.video_list.select_video(search_hit.file, suppress_event=True)

    def _toggle_identity_overlay_minimalist(self) -> None:
        checked = self._identity_overlay_minimal.isChecked()

        if checked:
            self._central_widget.id_overlay_mode = self._previous_identity_overlay_mode
            match self._previous_identity_overlay_mode:
                case PlayerWidget.IdentityOverlayMode.CENTROID:
                    self._identity_overlay_centroid.setChecked(True)
                case PlayerWidget.IdentityOverlayMode.FLOATING:
                    self._identity_overlay_floating.setChecked(True)
                case PlayerWidget.IdentityOverlayMode.MINIMAL:
                    self._identity_overlay_minimal.setChecked(True)
                case PlayerWidget.IdentityOverlayMode.BBOX:
                    self._identity_overlay_bbox.setChecked(True)
                case _:
                    # default to floating if previous_mode is not recognized
                    self._central_widget.id_overlay_mode = (
                        PlayerWidget.IdentityOverlayMode.FLOATING
                    )
                    self._identity_overlay_floating.setChecked(True)
        else:
            self._previous_identity_overlay_mode = self._central_widget.id_overlay_mode
            self._central_widget.id_overlay_mode = PlayerWidget.IdentityOverlayMode.MINIMAL
            self._identity_overlay_minimal.setChecked(True)

    def quit_application(self) -> None:
        """Quit JABS, running the shutdown cleanup first.

        Wired to the Quit menu action. ``QCoreApplication.quit()`` on its own
        leaves the event loop without delivering a close event, which skips
        :meth:`closeEvent` and therefore the background-thread and process-pool
        shutdown it performs; a worker thread still running when the interpreter
        tears down aborts the process. ``close()`` delivers the event
        synchronously, so the cleanup has finished by the time we quit.

        The explicit quit matters: closing this window is only enough to end the
        application when no other top-level window is open, and JABS creates some
        without a parent (for example the training report).

        A declined close means the application is not quitting after all, so the
        quit is conditional on it: quitting anyway would leave the event loop
        without the cleanup, which is the failure this method exists to avoid.
        Nothing declines the close today, but the guard keeps that true if a
        confirmation prompt is ever added to :meth:`closeEvent`.
        """
        if not self.close():
            logger.debug("Quit cancelled: the main window declined to close")
            return
        QtWidgets.QApplication.quit()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Handle the close event for the main window.

        Ensures proper cleanup of the process pool before the application exits.
        The pre-initialized process pool is shut down in a non-blocking manner. A
        feature cache scan still in flight is stopped first, so its thread is not
        destroyed mid-run (see :meth:`_stop_feature_cache_scan`).

        The cleanup only runs once the close is actually accepted: tearing down the
        pool and the scan thread for a window that stays open would leave the
        application running without them.
        """
        super().closeEvent(event)
        if not event.isAccepted():
            logger.debug("[MainWindow] closeEvent declined; leaving background work running")
            return

        # Close companion BALE and Bout-Visualizer windows if open
        if self._bale_dialog is not None and shiboken6.isValid(self._bale_dialog):
            self._bale_dialog.close()
            self._bale_dialog.deleteLater()
        self._bale_dialog = None
        if self.continuum_dialog is not None and shiboken6.isValid(self.continuum_dialog):
            self.continuum_dialog.close()
            self.continuum_dialog.deleteLater()
        self.continuum_dialog = None

        if self._project is not None:
            # the save below can find another program's changes, and must not ask to open the
            # project again in a window that is gone
            self._project.settings_manager.on_outside_change = None
        self._central_widget.keep_unsaved_labels()

        # drop any queued rescan first so the finished thread does not start one
        self._feature_cache_scan_pending = False
        self._stop_feature_cache_scan()
        self._central_widget.stop_background_workers()
        from ..dialogs.behavior_search_dialog import GatherTimelineAnnotationTagsThread

        GatherTimelineAnnotationTagsThread.drain_all_threads()
        logger.debug("[MainWindow] closeEvent: shutting down process pool")
        self._process_pool.shutdown(wait=False, cancel_futures=True)

    def on_project_settings_changed(self) -> None:
        """Slot called when project settings are changed via ProjectSettingsDialog.

        Called when settings are changed, in case any UI updates are needed.
        """
        # changing the settings can affect training thresholds, so the train button state needs to be updated
        self._central_widget.set_train_button_enabled_state()
        mode = self._project.settings_manager.classifier_mode
        # without a new mode, that would only load the saved classifier again, and select its
        # type over one the user chose to train next
        if self._central_widget.controls.classifier_mode != mode:
            # Rebuild the timeline layout before updating the controls mode.
            # controls.set_classifier_mode emits behavior_changed → _on_behavior_changed →
            # _set_prediction_vis, which validates against the stacked timeline layout.
            # The layout must match the new mode before that signal fires.
            self._central_widget.update_classifier_mode_display()
            # classifier mode change is reflected immediately on the labeling buttons
            self._central_widget.controls.set_classifier_mode(mode)
        self.menu_handlers.update_mc_layout_actions_enabled_state()
        # last, because reading the project's files can fail, and the rest of the window has
        # to show the new mode even then
        self._central_widget.refresh_search_after_mode_change()

    def _ask_about_outside_changes(self) -> None:
        """Ask to open the project again the next time a save finds another program's changes."""
        self._project.settings_manager.on_outside_change = partial(
            self._outside_settings_changed.emit, self._project
        )

    def _offer_to_open_project_again(self, project: "Project") -> None:
        """Ask once whether to open the project again, because another program changed it.

        Args:
            project: Project whose settings changed.
        """
        if project is not self._project or project.settings_manager.on_outside_change is None:
            return
        if (
            QtWidgets.QApplication.activeModalWidget() is not None
            or self._central_widget.is_loading_video
        ):
            # a dialog or training is using the project, or a video is partly loaded
            QtCore.QTimer.singleShot(
                _MODAL_RETRY_MS, self, partial(self._offer_to_open_project_again, project)
            )
            return
        project.settings_manager.on_outside_change = None
        if MessageDialog.confirm(
            self,
            title="Project Changed",
            message=self._open_again_question(),
            accept_text="Open Again",
            reject_text="Not Now",
        ):
            self._open_project_again()

    def _open_again_question(self) -> str:
        """Return the question to open the project again, with what the user would lose."""
        paragraphs = [
            "Another program changed this project, and this window doesn't show its changes. "
            "If it renamed or removed a behavior, labels you add to it here are saved under "
            "its old name, and changes to its settings may not be saved.",
            "Open the project again to see the changes. If the other program is still "
            "running, let it finish first. You can also open the project again later, from "
            "the File menu.",
        ]
        closing = [
            name
            for name, dialog in (
                ("BALE", self._bale_dialog),
                ("the Bout Visualizer", self.continuum_dialog),
            )
            if dialog is not None and shiboken6.isValid(dialog) and dialog.isVisible()
        ]
        if closing:
            paragraphs.append(
                f"This closes {' and '.join(closing)}. Anything there that isn't saved is lost."
            )
        if self._central_widget.has_review_queue:
            paragraphs.append("This clears the BALE review queue from the search bar.")
        if (video := self._central_widget.video_with_unsaved_labels) is not None:
            paragraphs.append(
                f"Your last label changes in {html.escape(video)} could not be saved. Opening "
                "the project again tries to save them first, or keeps them in a file in "
                "jabs/label-conflicts."
            )
        return "<br><br>".join(paragraphs)

    def _open_project_again(self) -> None:
        """Open the current project again, and go back to where the user is in it."""
        central_widget = self._central_widget
        central_widget.keep_unsaved_labels()
        # noinspection PyProtectedMember
        video = central_widget._loaded_video
        self._return_to = _Place(
            project=self._project,
            behavior=central_widget.behavior,
            video=video.name if video is not None else None,
            identity_index=central_widget.controls.current_identity_index,
            frame=central_widget._player_widget.current_frame,
        )
        self.open_project(str(self._project.project_paths.project_dir))

    def on_app_settings_changed(self) -> None:
        """Slot called when application settings are changed via JabsSettingsDialog.

        Called when settings are saved, in case any UI updates are needed.
        """
        self._central_widget.keep_crop_on_video_change = bool(
            self._settings.value(KEEP_CROP_ON_VIDEO_CHANGE_KEY, True, type=bool)
        )
        if self._project is not None:
            # check to see if the session tracking setting has changed
            session_tracking_enabled = bool(
                self._settings.value(SESSION_TRACKING_ENABLED_KEY, False, type=bool)
            )
            if self._project.session_tracker.enabled != session_tracking_enabled:
                if session_tracking_enabled:
                    # if a project is already loaded and user is enabling session tracking,
                    # they need to open the project again to enable session tracking.
                    MessageDialog.warning(
                        self,
                        "Session Tracking Enabled",
                        "Session Tracking Enabled: Please reopen the project to start tracking for the current project.",
                    )
                else:
                    # if session tracking was just disabled, we stop logging new events
                    # unlike starting session tracking, we can just disable it on the fly
                    self._project.session_tracker.enabled = False
