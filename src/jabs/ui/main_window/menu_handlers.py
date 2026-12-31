# noinspection PyProtectedMember
"""Menu action handlers for MainWindow.

This module contains all the callback methods for menu actions, extracted from
MainWindow to improve code organization and maintainability.
"""

import contextlib
import logging
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

import shiboken6
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QProgressDialog

from jabs.classifier import MultiClassClassifier
from jabs.core.constants import FINAL_TRAIN_SEED
from jabs.core.enums import ClassifierMode, PredictionType
from jabs.core.utils import to_safe_name
from jabs.io.annotations import AnnotationStoreError
from jabs.io.labels import LabelFormatError
from jabs.overlay_drawing import pose_has_landmarks
from jabs.utils import check_for_update

from ..behavior_timeline import BehaviorTimelineWidget
from ..dialogs import (
    AboutDialog,
    ArchiveBehaviorDialog,
    BehaviorSearchDialog,
    LicenseAgreementDialog,
    MessageDialog,
    ProjectPruningDialog,
    UpdateCheckDialog,
    UserGuideDialog,
    VideoExportOptionsDialog,
)
from ..dialogs.progress_dialog import create_progress_dialog
from ..export_training_thread import ExportTrainingDataThread
from ..player_widget import PlayerWidget
from ..save_or_report import report_damaged_labels, report_label_store_error, save_or_report
from ..settings_dialog import (
    JabsSettingsDialog,
    PostprocessingSettingsDialog,
    ProjectSettingsDialog,
)
from ..util import send_file_to_recycle_bin
from ..video_export_thread import VideoExportThread
from .constants import USE_NATIVE_FILE_DIALOG

if TYPE_CHECKING:
    from .main_window import MainWindow

logger = logging.getLogger(__name__)

# Keep the existing key so users retain the last-used directory across the rename.
_SETTINGS_EXPORT_FRAME_DIR = "ui/save_frame_last_dir"
# Remembers whether the "also save overlay copy" checkbox was last checked.
_SETTINGS_EXPORT_OVERLAY = "ui/save_frame_overlay_copy"
_SETTINGS_EXPORT_VIDEO_DIR = "ui/export_overlay_video_last_dir"
_SETTINGS_EXPORT_VIDEO_SEGMENTATION = "ui/export_overlay_video_segmentation"
_SETTINGS_EXPORT_VIDEO_POSE = "ui/export_overlay_video_pose"
_SETTINGS_EXPORT_VIDEO_PREDICTIONS = "ui/export_overlay_video_predictions"
_SETTINGS_EXPORT_VIDEO_LABELS = "ui/export_overlay_video_labels"
_SETTINGS_EXPORT_VIDEO_LANDMARKS = "ui/export_overlay_video_landmarks"


class UpdateCheckThread(QtCore.QThread):
    """Background thread for checking PyPI for updates.

    Prevents the UI from freezing during network requests.
    """

    # Signal emitted when check completes: (has_update, latest_version, current_version)
    check_complete = QtCore.Signal(bool, object, str)  # object allows None or str

    def run(self) -> None:
        """Execute the update check in background thread."""
        has_update, latest, current = check_for_update()
        self.check_complete.emit(has_update, latest, current)


class MenuHandlers:
    """Handles menu action callbacks for MainWindow.

    This class contains all the menu callback methods, keeping them organized
    separately from the main window initialization and setup code.

    Note: This class intentionally accesses protected members of MainWindow
    as it serves as a helper/companion class for menu handling.
    """

    def __init__(self, main_window: "MainWindow"):
        """Initialize menu handlers.

        Args:
            main_window: The MainWindow instance that owns these handlers
        """
        self.window = main_window
        self._export_thread: ExportTrainingDataThread | None = None
        self._video_export_thread: VideoExportThread | None = None
        self._export_progress_dialog: QProgressDialog | None = None
        self._bale_bv_linked_pair: tuple[object, object] | None = None

    # ========== File Menu Handlers ==========

    def show_project_open_dialog(self) -> None:
        """Show file dialog to select and open a project directory."""
        if USE_NATIVE_FILE_DIALOG:
            project_path = QtWidgets.QFileDialog.getExistingDirectory(
                self.window, "Select Project Directory"
            )
        else:
            project_path = QtWidgets.QFileDialog.getExistingDirectory(
                self.window,
                "Select Project Directory",
                options=QtWidgets.QFileDialog.Option.DontUseNativeDialog,
            )

        if project_path:
            self.window.open_project(project_path)

    def export_frame(self) -> None:
        """Export the current video frame as a PNG image.

        Opens a file-save dialog pre-populated with a suggested filename derived from
        the current video name and frame number.  The dialog includes a checkbox to also
        save a second copy, suffixed ``-overlay.png``, with the pose and (when available)
        segmentation overlays drawn at native resolution.  The last-used directory and the
        checkbox state are persisted in QSettings and restored on the next invocation.  If
        the user cancels, no action is taken.
        """
        # noinspection PyProtectedMember
        player = self.window._central_widget._player_widget
        frame_number = player.current_frame
        video_path = player.current_video_path
        if video_path is not None:
            suggested_name = f"{video_path.stem}_frame{frame_number:06d}.png"
        else:
            suggested_name = f"frame{frame_number:06d}.png"

        # A checkbox is added to the dialog below, which native OS dialogs cannot host,
        # so Qt's own (non-native) save dialog is used here regardless of the global
        # native-dialog preference.
        dialog = QtWidgets.QFileDialog(self.window, "Export Frame")
        dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("PNG Images (*.png)")
        dialog.setDefaultSuffix("png")
        last_dir = self.window._settings.value(_SETTINGS_EXPORT_FRAME_DIR, "", type=str)
        if last_dir and Path(last_dir).is_dir():
            dialog.setDirectory(last_dir)
        dialog.selectFile(suggested_name)

        overlay_checkbox = QtWidgets.QCheckBox(
            "Also save a copy with pose/segmentation overlay (…-overlay.png)"
        )
        overlay_checkbox.setChecked(
            self.window._settings.value(_SETTINGS_EXPORT_OVERLAY, False, type=bool)
        )
        layout = dialog.layout()
        if isinstance(layout, QtWidgets.QGridLayout):
            layout.addWidget(overlay_checkbox, layout.rowCount(), 0, 1, layout.columnCount())

        if dialog.exec() != QtWidgets.QFileDialog.DialogCode.Accepted:
            return  # user cancelled
        selected_files = dialog.selectedFiles()
        if not selected_files:
            return
        save_path = selected_files[0]
        save_overlay = overlay_checkbox.isChecked()

        if not save_path.lower().endswith(".png"):
            save_path += ".png"

        pixmap = player.get_raw_frame(frame_number)
        if pixmap is None:
            MessageDialog.warning(self.window, message="No frame available to export.")
            return
        if not pixmap.save(save_path, "PNG"):
            MessageDialog.error(self.window, message=f"Failed to export frame to:\n{save_path}")
            return

        overlay_saved = False
        if save_overlay:
            overlay_path = str(Path(save_path).with_name(f"{Path(save_path).stem}-overlay.png"))
            # Landmarks follow the on-screen toggle, so the copy shows what the user sees.
            overlay_pixmap = player.get_overlay_frame(
                frame_number,
                draw_landmarks=self.window._menu_refs.overlay_landmark.isChecked(),
            )
            if overlay_pixmap is None:
                MessageDialog.warning(self.window, message="No overlay frame available to export.")
            elif not overlay_pixmap.save(overlay_path, "PNG"):
                MessageDialog.error(
                    self.window,
                    message=f"Failed to export overlay frame to:\n{overlay_path}",
                )
            else:
                overlay_saved = True

        self.window._settings.setValue(_SETTINGS_EXPORT_FRAME_DIR, str(Path(save_path).parent))
        self.window._settings.setValue(_SETTINGS_EXPORT_OVERLAY, save_overlay)
        status = f"Frame exported: {save_path}"
        if overlay_saved:
            status += " (+ overlay copy)"
        self.window.display_status_message(status, 5000)

    def export_overlay_video(self) -> None:
        """Export a copy of the current video with the JABS overlays drawn on every frame.

        Asks which overlays to include first, then where to write the video: the
        overlay choices decide what is rendered, and rendering a full-length video is
        slow enough that they are worth settling before a filename is typed. Overlays
        the loaded video cannot provide are disabled in the options dialog with the
        reason as their tooltip. The export itself runs in a background thread with a
        cancelable progress dialog. The chosen overlays and directory are remembered
        in QSettings.
        """
        # noinspection PyProtectedMember
        central_widget = self.window._central_widget
        player = central_widget._player_widget
        video_path = player.current_video_path
        pose_est = player.pose_est
        if video_path is None or pose_est is None:
            MessageDialog.warning(self.window, message="No video loaded to export.")
            return

        # segmentation is a capability of the pose file, present only when it holds the data
        segmentation_unavailable = None
        if not pose_est.has_segmentation:
            segmentation_unavailable = (
                "No segmentation data available: this pose file was generated without it"
            )

        # Gathered up front so each checkbox can say whether there is anything to draw,
        # and why not when there is not. Gathering is proportional to the length of the
        # video, so it is done once and the chosen overlay is built from it below.
        label_markers = central_widget.export_label_markers()

        settings = self.window._settings
        options = VideoExportOptionsDialog(
            self.window,
            draw_pose=settings.value(_SETTINGS_EXPORT_VIDEO_POSE, True, type=bool),
            draw_segmentation=settings.value(_SETTINGS_EXPORT_VIDEO_SEGMENTATION, True, type=bool),
            draw_labels=settings.value(_SETTINGS_EXPORT_VIDEO_LABELS, False, type=bool),
            draw_predictions=settings.value(_SETTINGS_EXPORT_VIDEO_PREDICTIONS, False, type=bool),
            segmentation_unavailable=segmentation_unavailable,
            labels_unavailable=label_markers.labels_unavailable,
            predictions_unavailable=label_markers.predictions_unavailable,
            draw_landmarks=settings.value(_SETTINGS_EXPORT_VIDEO_LANDMARKS, False, type=bool),
            landmarks_unavailable=(
                None
                if pose_has_landmarks(pose_est)
                else "This pose file has no arena landmarks (corners, lixit or food hopper)"
            ),
            offer_landmarks=True,
        )
        if options.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return  # user cancelled

        draw_pose = options.draw_pose
        draw_segmentation = options.draw_segmentation
        # Built after the dialog rather than before it: the caption burned into the
        # frames names whichever markers were chosen, so it cannot be built until they
        # have been.
        label_overlay = label_markers.overlay(
            labels=options.draw_labels, predictions=options.draw_predictions
        )

        # Only persist a choice the user could actually make: an unavailable overlay
        # is forced off, and saving that would lose the preference for the next video.
        settings.setValue(_SETTINGS_EXPORT_VIDEO_POSE, draw_pose)
        if options.segmentation_enabled:
            settings.setValue(_SETTINGS_EXPORT_VIDEO_SEGMENTATION, draw_segmentation)
        if options.landmarks_enabled:
            settings.setValue(_SETTINGS_EXPORT_VIDEO_LANDMARKS, options.draw_landmarks)
        if options.labels_enabled:
            settings.setValue(_SETTINGS_EXPORT_VIDEO_LABELS, options.draw_labels)
        if options.predictions_enabled:
            settings.setValue(_SETTINGS_EXPORT_VIDEO_PREDICTIONS, options.draw_predictions)

        last_dir = settings.value(_SETTINGS_EXPORT_VIDEO_DIR, "", type=str)
        suggested_name = f"{video_path.stem}_overlay.mp4"
        start_path = (
            str(Path(last_dir) / suggested_name)
            if last_dir and Path(last_dir).is_dir()
            else suggested_name
        )
        dialog_options = (
            QtWidgets.QFileDialog.Option(0)
            if USE_NATIVE_FILE_DIALOG
            else QtWidgets.QFileDialog.Option.DontUseNativeDialog
        )
        selected_file, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window,
            "Export Video with Overlays",
            start_path,
            "MP4 Video (*.mp4)",
            options=dialog_options,
        )
        if not selected_file:
            return  # user cancelled

        output_path = Path(selected_file)
        if output_path.suffix.lower() != ".mp4":
            # Append rather than with_suffix(): with_suffix replaces whatever follows
            # the last dot, so "session_2024.09.01" would silently become
            # "session_2024.09.mp4". Never rewrite the name the user typed.
            output_path = output_path.with_name(output_path.name + ".mp4")

        settings.setValue(_SETTINGS_EXPORT_VIDEO_DIR, str(output_path.parent))

        self._video_export_thread = VideoExportThread(
            video_path,
            output_path,
            pose_est,
            draw_segmentation,
            parent=self.window,
            draw_pose=draw_pose,
            draw_landmarks=options.draw_landmarks,
            label_overlay=label_overlay,
        )
        # A plain QProgressDialog rather than the cancelable dialog used for training
        # and classification: those must not be dismissable because they mutate project
        # state, whereas cancelling an export just stops writing one file. This one
        # auto-closes at 100% and treats the window close button as cancel, which is
        # what a user expects from an export.
        progress = QtWidgets.QProgressDialog(
            f"Exporting {output_path.name}", "Cancel", 0, player.num_frames, self.window
        )
        progress.setWindowTitle("Export Video")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)  # show immediately
        progress.setValue(0)

        def cleanup() -> None:
            # Dialog and status only. The thread deletes itself from its own
            # `finished` signal below: these callbacks run while `run()` is still
            # on the stack, and destroying a QThread that has not finished aborts.
            # close() rather than hide(): unlike CustomProgressDialog, QProgressDialog
            # honours it. Harmless if the dialog already auto-closed at 100%.
            progress.close()
            progress.deleteLater()

        def on_complete(frames_written: int) -> None:
            cleanup()
            self.window.display_status_message(
                f"Exported {frames_written:,} frames to {output_path}", 5000
            )

        def on_cancelled() -> None:
            cleanup()
            self.window.display_status_message("Video export cancelled", 5000)

        def on_error(error: Exception) -> None:
            cleanup()
            MessageDialog.error(
                self.window,
                title="Video Export Failed",
                message=f"Unable to export the overlay video to:\n{output_path}",
                details=f"{type(error).__name__}: {error}",
            )

        def release_thread() -> None:
            """Drop our reference once the thread has actually finished."""
            self._video_export_thread = None

        self._video_export_thread.finished.connect(self._video_export_thread.deleteLater)
        self._video_export_thread.finished.connect(release_thread)
        self._video_export_thread.update_progress.connect(progress.setValue)
        self._video_export_thread.export_complete.connect(on_complete)
        self._video_export_thread.export_cancelled.connect(on_cancelled)
        self._video_export_thread.error_callback.connect(on_error)
        progress.canceled.connect(self._video_export_thread.request_termination)
        progress.show()
        self._video_export_thread.start()

    def export_training_data(self) -> None:
        """Export training data for the current classifier in a background thread."""
        if not self.window._central_widget.classify_button_enabled:
            MessageDialog.warning(
                self.window,
                "Unable to export training data",
                "Classifier has not been trained, or classifier parameters "
                "have changed.\n\n"
                "You must train the classifier before export.",
            )
            return

        # the export reads the label files, so they must have the last changes
        central_widget = self.window._central_widget
        if not save_or_report(self.window, central_widget.save_unsaved_labels):
            return
        classifier_mode = self.window._project.settings_manager.classifier_mode
        self._export_thread = ExportTrainingDataThread(
            project=self.window._project,
            capabilities=self.window._project.feature_manager.capabilities,
            classifier_type=self.window._central_widget.classifier_type,
            classifier_mode=classifier_mode,
            behavior=(
                self.window._central_widget.behavior
                if classifier_mode == ClassifierMode.BINARY
                else None
            ),
            training_seed=FINAL_TRAIN_SEED,
            parent=self.window,
        )
        self._export_thread.export_complete.connect(self._on_export_complete)
        self._export_thread.error_callback.connect(self._on_export_error)
        self._export_thread.current_status.connect(
            lambda m: self.window.display_status_message(m, 0)
        )
        self._export_thread.finished.connect(self._cleanup_export_thread)

        self._export_progress_dialog = create_progress_dialog(
            self.window, "Exporting training data...", 0
        )
        self._export_progress_dialog.show()

        self._export_thread.start()

    def export_classifier(self) -> None:
        """Save a copy of the trained classifier to a file the user chooses."""
        central_widget = self.window._central_widget
        if not central_widget.classify_button_enabled:
            MessageDialog.warning(
                self.window,
                "Unable to export classifier",
                "Classifier has not been trained, or classifier parameters "
                "have changed.\n\n"
                "You must train the classifier before export.",
            )
            return

        classifier = central_widget.classifier
        name = (
            "multiclass"
            if isinstance(classifier, MultiClassClassifier)
            else to_safe_name(classifier.behavior_name)
        )
        selected_file, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window,
            "Export Classifier",
            str(self.window._project.dir / f"{name}_classifier.h5"),
            "JABS Classifier (*.h5)",
            options=(
                QtWidgets.QFileDialog.Option(0)
                if USE_NATIVE_FILE_DIALOG
                else QtWidgets.QFileDialog.Option.DontUseNativeDialog
            ),
        )
        if not selected_file:
            return  # user cancelled

        out_path = Path(selected_file)
        if out_path.suffix.lower() != ".h5":
            # append, because with_suffix() would drop whatever follows the last dot
            out_path = out_path.with_name(out_path.name + ".h5")
            # the dialog checked for an existing file under the name without .h5
            if out_path.exists() and not MessageDialog.confirm(
                self.window,
                "Replace File?",
                f"{out_path.name} already exists. Do you want to replace it?",
            ):
                return
        try:
            classifier.save(out_path)
        except Exception as error:
            MessageDialog.error(
                self.window,
                "Export Failed",
                f"Unable to export classifier:\n{error}",
                details="".join(traceback.format_exception(error)),
            )
            return
        self.window.display_status_message(f"Classifier exported: {out_path}", 5000)

    def _on_export_complete(self, out_path: Path) -> None:
        """Handle successful export completion."""
        self._cleanup_export_progress_dialog()
        self.window.display_status_message(f"Training data exported: {out_path}", 5000)

    def _on_export_error(self, error: Exception) -> None:
        """Handle export failure."""
        self._cleanup_export_progress_dialog()
        MessageDialog.error(
            self.window,
            "Export Failed",
            f"Unable to export training data:\n{error}",
            details="".join(traceback.format_exception(error)),
        )

    def _cleanup_export_thread(self) -> None:
        """Clean up the export thread after it finishes."""
        if self._export_thread:
            self._export_thread.deleteLater()
            self._export_thread = None

    def _cleanup_export_progress_dialog(self) -> None:
        """Close and destroy the export progress dialog."""
        if self._export_progress_dialog:
            self._export_progress_dialog.close()
            self._export_progress_dialog.deleteLater()
            self._export_progress_dialog = None

    def open_archive_behavior_dialog(self) -> None:
        """Open dialog to archive a behavior and its labels."""
        archive_dialog = ArchiveBehaviorDialog(
            self.window._central_widget.behaviors, self._save_labels_to_archive, self.window
        )
        archive_dialog.behavior_archived.connect(self.archive_behavior_callback)
        archive_dialog.exec()

    def _save_labels_to_archive(self) -> bool:
        """Save label changes that could not be saved earlier, before archiving a behavior.

        The archive is made from the label files, so it would not have them.

        Returns:
            False if they still can't be saved, or if another session migrated the project's
            labels, which the user is told.
        """
        try:
            self.window._project.check_not_migrated()
            self.window._central_widget.save_unsaved_labels()
        except OSError as e:
            logger.error("Unable to save labels before archiving a behavior", exc_info=e)
            MessageDialog.error(
                self.window,
                title="Unable to Archive",
                message="The behavior was not archived, because the open video has label changes "
                "that could not be saved. Check that the project folder is still where it was "
                "opened, and try again.",
                details=str(e),
            )
            return False
        except AnnotationStoreError as e:
            report_label_store_error(self.window, e)
            return False
        except LabelFormatError as e:
            report_damaged_labels(self.window, e)
            return False
        return True

    def archive_behavior_callback(self, behavior: str) -> None:
        """Handle behavior archive completion.

        Args:
            behavior: Name of the archived behavior
        """
        try:
            self.window._project.archive_behavior(behavior, busy_timeout=0)
        except (AnnotationStoreError, LabelFormatError, OSError) as e:
            logger.error("Unable to archive %s", behavior, exc_info=e)
            MessageDialog.error(
                self.window,
                title="Unable to Archive",
                message=f"{behavior} was not archived completely, and is still in the project. "
                "Some of its labels may already have moved to the project's jabs/archive "
                "folder. Open Archive Behavior again to finish.",
                details=str(e),
            )
            return
        self.window._central_widget.remove_behavior(behavior)

    def show_project_pruning_dialog(self) -> None:
        """Open dialog to prune videos without labels from the project."""
        # a video whose only labels are not saved yet would look unlabeled
        central_widget = self.window._central_widget
        if not save_or_report(self.window, central_widget.save_unsaved_labels):
            return
        prune_dialog = ProjectPruningDialog(self.window._project, parent=self.window)
        if prune_dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            # Get the videos to delete from the dialog
            videos_to_prune = prune_dialog.videos_to_prune

            # Don't let the user remove all videos from the project
            if len(videos_to_prune) == len(self.window._project.video_manager.videos):
                MessageDialog.error(
                    self.window,
                    "All Videos Selected",
                    "ERROR: This action would remove all videos from the project.",
                )
                return

            # Create a Set of all files to delete
            files_to_delete = {video.video_path for video in videos_to_prune}
            files_to_delete.update(video.pose_path for video in videos_to_prune)
            files_to_delete.update(video.annotation_path for video in videos_to_prune)

            if files_to_delete:
                self.move_files_to_recycle_bin_with_delete_fallback(files_to_delete)

                # Remove videos from the project video manager
                for video in videos_to_prune:
                    self.window._project.video_manager.remove_video(video.video_path.name)

                # The removed videos may have been the ones holding the project's
                # feature support back (an older pose version, a missing static
                # object, no cm scale), so recompute what the remaining videos
                # support and re-apply it to the menus.
                self.window._project.refresh_feature_manager()
                self.window.update_feature_availability_menus()

                # Force the video list to update its contents
                self.window.video_list.set_project(self.window._project)

                self.window.display_status_message(
                    f"Removed {len(videos_to_prune)} unlabeled video(s) and associated file(s)",
                    duration=5000,
                )

    def clear_cache(self) -> None:
        """Clear the project's pose cache after user confirmation."""
        result = MessageDialog.confirm(
            self.window,
            title="Clear Pose Cache",
            message="Are you sure you want to clear the project pose cache?",
        )
        if result:
            self.window._project.clear_cache()
            # need to reload the current video to force the pose file to reload; the
            # video list's selection handler reports a pose file that fails to open
            loaded_video = self.window._central_widget.loaded_video
            if loaded_video:
                self.window._video_list_selection(loaded_video.name)
            self.window.display_status_message("Pose cache cleared", duration=3000)

    def clear_feature_cache(self) -> None:
        """Clear the project's feature cache after user confirmation."""
        from jabs.core.enums import CacheFormat

        project = self.window._project
        hint = ""
        if project.cache_format == CacheFormat.HDF5:
            hint = (
                "\n\nThis project is configured to use HDF5 feature cache. "
                "To switch to the faster Parquet format, update Cache Format "
                "in Project Settings before clearing."
            )
        result = MessageDialog.confirm(
            self.window,
            title="Clear Feature Cache",
            message=f"Are you sure you want to delete all cached feature files?{hint}",
        )
        if result:
            # clear_feature_cache() discards the project's stored cache status;
            # rescan so it reflects the now-empty cache
            project.clear_feature_cache()
            self.window.refresh_feature_cache_status()
            self.window.display_status_message("Feature cache cleared", duration=3000)

    # ========== App Menu Handlers ==========

    def show_about_dialog(self) -> None:
        """Show the About dialog."""
        about_dialog = AboutDialog(
            f"{self.window._app_name_long} ({self.window._app_name})",
            self.window,
        )
        about_dialog.user_guide_page_requested.connect(self.open_user_guide)
        about_dialog.exec()

    def open_project_settings_dialog(self) -> None:
        """Open the project settings dialog."""
        settings_dialog = ProjectSettingsDialog(
            self.window._project.settings_manager, self.window._project, self.window
        )
        settings_dialog.settings_changed.connect(self.window.on_project_settings_changed)
        settings_dialog.exec()

    def open_app_settings_dialog(self) -> None:
        """Open the application settings dialog.

        Unlike project settings, these persist across projects and pertain to the behavior of the application itself.
        """
        settings_dialog = JabsSettingsDialog(self.window)
        settings_dialog.settings_changed.connect(self.window.on_app_settings_changed)
        settings_dialog.exec()

    def open_user_guide(self, page: str | None = None) -> None:
        """Show the user guide document in a separate window.

        Args:
            page: Path of a page within the user guide to show, e.g.
                ``"optional-extras.md"``. If None, a new window opens at the overview
                and an existing window keeps its current page.
        """
        if self.window._user_guide_window is None:
            # a new window loads its first page once shown, so it must be told which
            self.window._user_guide_window = UserGuideDialog(
                f"{self.window._app_name_long} ({self.window._app_name})",
                parent=None,
                initial_page=page or "overview.md",
            )
        elif page is not None:
            self.window._user_guide_window.show_page(page)
        self.window._user_guide_window.show()
        self.window._user_guide_window.raise_()
        self.window._user_guide_window.activateWindow()

    def check_for_updates(self) -> None:
        """Check PyPI for a newer version of JABS.

        Runs the check in a background thread to avoid blocking the UI.
        """
        progress = QtWidgets.QProgressDialog(
            "Checking for updates...",
            "",  # No cancel button (empty string hides it)
            0,
            0,  # Indeterminate progress
            self.window,
        )
        progress.setWindowTitle("Update Check")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)  # Show immediately
        progress.setValue(0)
        progress.setCancelButton(None)  # Explicitly remove cancel button

        # Create and start background thread
        update_thread = UpdateCheckThread()

        def on_check_complete(has_update: bool, latest: str | None, current: str) -> None:
            """Handle update check completion."""
            progress.close()

            dialog = UpdateCheckDialog(
                current_version=current,
                latest_version=latest,
                has_update=has_update,
                parent=self.window,
            )
            dialog.exec()

            # Clean up thread
            update_thread.deleteLater()

        update_thread.check_complete.connect(on_check_complete)
        update_thread.finished.connect(lambda: progress.close())
        update_thread.start()

    def show_license_dialog(self) -> None:
        """View the license agreement (JABS→View License Agreement menu action)."""
        dialog = LicenseAgreementDialog(self.window, view_only=True)
        dialog.exec_()

    # ========== Tool Menu Handlers ==========

    def open_postprocessing_dialog(self) -> None:
        """Open the postprocessing settings dialog."""
        behavior = self.window._central_widget.behavior
        settings_dialog = PostprocessingSettingsDialog(
            self.window._project.settings_manager, behavior=behavior, parent=self.window
        )
        settings_dialog.exec()

    # ========== View Menu Handlers ==========

    def set_video_list_visibility(self, checked: bool) -> None:
        """Toggle video playlist visibility.

        Args:
            checked: Whether playlist should be visible
        """
        # Note: if user closes playlist with the X, we get called with checked=False
        # So we'll hide the playlist, which is redundant but harmless
        self.window.video_list.setVisible(checked)

    def set_animal_track_visibility(self, checked: bool) -> None:
        """Toggle track overlay visibility.

        Args:
            checked: Whether track overlay should be visible
        """
        self.window._central_widget.show_track(checked)

    def set_pose_overlay_visibility(self, checked: bool) -> None:
        """Toggle pose overlay visibility.

        Args:
            checked: Whether pose overlay should be visible
        """
        self.window._central_widget.overlay_pose(checked)

    def set_landmark_overlay_visibility(self, checked: bool) -> None:
        """Toggle landmark overlay visibility.

        Args:
            checked: Whether landmark overlay should be visible
        """
        self.window._central_widget.overlay_landmarks(checked)

    def set_segmentation_overlay_visibility(self, checked: bool) -> None:
        """Toggle segmentation overlay visibility.

        Args:
            checked: Whether segmentation overlay should be visible
        """
        self.window._central_widget.overlay_segmentation(checked)

    def show_behavior_search_dialog(self) -> None:
        """Open the behavior search dialog."""
        search_dialog = BehaviorSearchDialog(
            self.window._project,
            self.window,
        )
        if search_dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            search_query = search_dialog.behavior_search_query
            self.window._central_widget.update_behavior_search_query(search_query)

    def open_bale_dialog(self) -> None:
        """Open BALE (Bout & Label Explorer) in a non-modal companion window."""
        if self.window._project is None:
            return
        from ..bale.dialog import BaleDialog

        existing = getattr(self.window, "_bale_dialog", None)
        if existing is not None:
            if not shiboken6.isValid(existing):
                existing = None
                self.window._bale_dialog = None
            else:
                same_proj = existing.project is self.window._project
                is_closing = existing.is_closing
                if same_proj and not is_closing:
                    existing.show()
                    if existing.isMinimized():
                        existing.showNormal()
                    existing.raise_()
                    existing.activateWindow()
                    return
                if not is_closing:
                    existing.close()
                    existing.deleteLater()
                self.window._bale_dialog = None

        dialog = BaleDialog(
            self.window._project,
            central_widget=self.window._central_widget,
            parent=None,
        )

        def _clear_bale_dialog_ref(_obj: object = None, dlg: object = dialog) -> None:
            if getattr(self.window, "_bale_dialog", None) is dlg:
                self.window._bale_dialog = None

        dialog.destroyed.connect(_clear_bale_dialog_ref)
        self.window._bale_dialog = dialog
        self._wire_bale_continuum_link()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def open_bout_continuum_dialog(self) -> None:
        """Open Bout Continuum in a non-modal companion window."""
        if self.window._project is None:
            return
        from ..continuum.dialog import BoutContinuumDialog

        existing = self.window.continuum_dialog
        if existing is not None and shiboken6.isValid(existing):
            if existing.project is self.window._project and not existing.is_closing:
                existing.show()
                if existing.isMinimized():
                    existing.showNormal()
                existing.raise_()
                existing.activateWindow()
                return
            if not existing.is_closing:
                existing.close()
                existing.deleteLater()
            self.window.continuum_dialog = None

        cw_beh = getattr(self.window._central_widget, "behavior", None)
        initial_behavior = cw_beh if isinstance(cw_beh, str) and cw_beh.strip() else None
        dialog = BoutContinuumDialog(
            self.window._project,
            central_widget=self.window._central_widget,
            initial_behavior=initial_behavior,
            parent=None,
        )

        def _clear_continuum_ref(_obj: object = None, dlg: object = dialog) -> None:
            if self.window.continuum_dialog is dlg:
                self.window.continuum_dialog = None

        dialog.destroyed.connect(_clear_continuum_ref)
        self.window.continuum_dialog = dialog
        self._wire_bale_continuum_link()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _wire_bale_continuum_link(self) -> None:
        """Connect open BALE and Bout-Visualizer windows for bidirectional bout selection."""
        bale = getattr(self.window, "_bale_dialog", None)
        bv = getattr(self.window, "continuum_dialog", None)
        if bale is None or bv is None:
            return
        if not (shiboken6.isValid(bale) and shiboken6.isValid(bv)):
            return
        if bale.is_closing or bv.is_closing:
            return
        if bale.project is not bv.project:
            return
        if self._bale_bv_linked_pair == (bale, bv):
            return
        prev_pair = getattr(self, "_bale_bv_linked_pair", None)
        if prev_pair is not None:
            prev_bale, prev_bv = prev_pair
            if shiboken6.isValid(prev_bv):
                for sig, slot in (
                    (prev_bv.bout_focus_changed, self._on_bv_bout_focus_changed),
                    (prev_bv.show_in_bale_requested, self._on_bv_show_in_bale_requested),
                ):
                    with contextlib.suppress(RuntimeError, TypeError):
                        sig.disconnect(slot)
            if shiboken6.isValid(prev_bale):
                with contextlib.suppress(RuntimeError, TypeError):
                    prev_bale.bout_focus_changed.disconnect(self._on_bale_bout_focus_changed)

        for sig, slot in (
            (bv.bout_focus_changed, self._on_bv_bout_focus_changed),
            (bv.show_in_bale_requested, self._on_bv_show_in_bale_requested),
            (bale.bout_focus_changed, self._on_bale_bout_focus_changed),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                sig.connect(slot)
        self._bale_bv_linked_pair = (bale, bv)

    def _on_bv_bout_focus_changed(
        self, video: str, identity: int, start_frame: int, end_frame: int
    ) -> None:
        """Highlight the corresponding row in open BALE without stealing focus."""
        bale = getattr(self.window, "_bale_dialog", None)
        if bale is not None and shiboken6.isValid(bale) and not bale.is_closing:
            bale.select_bout_by_location(
                video, identity, start_frame, end_frame, bring_to_front=False
            )

    def _on_bv_show_in_bale_requested(
        self, video: str, identity: int, start_frame: int, end_frame: int
    ) -> None:
        """Open or raise BALE and jump directly to the requested bout."""
        self.open_bale_dialog()
        bale = getattr(self.window, "_bale_dialog", None)
        bv = getattr(self.window, "continuum_dialog", None)
        if bale is None or not shiboken6.isValid(bale) or bale.is_closing:
            return
        found = bale.select_bout_by_location(
            video, identity, start_frame, end_frame, bring_to_front=True
        )
        if not found and bv is not None and shiboken6.isValid(bv) and not bv.is_closing:
            bv.controls_bar.set_status_text(
                "Bout not in BALE's active view (switch BALE to All Classes or clear BALE filters)"
            )

    def _on_bale_bout_focus_changed(
        self, video: str, identity: int, start_frame: int, end_frame: int
    ) -> None:
        """Highlight or jump to a BALE-selected bout inside open Bout-Visualizer."""
        bv = getattr(self.window, "continuum_dialog", None)
        if bv is not None and shiboken6.isValid(bv) and not bv.is_closing:
            bv.focus_bout_by_location(video, identity, start_frame, end_frame)

    def on_timeline_view_mode_changed(self) -> None:
        """Handle timeline view mode change (Labels, Predictions, or Both)."""
        if self.window._menu_refs.timeline_labels_preds.isChecked():
            mode = BehaviorTimelineWidget.ViewMode.LABELS_AND_PREDICTIONS
        elif self.window._menu_refs.timeline_labels.isChecked():
            mode = BehaviorTimelineWidget.ViewMode.LABELS
        else:
            mode = BehaviorTimelineWidget.ViewMode.PREDICTIONS

        self.window._central_widget.timeline_view_mode = mode

    def on_timeline_identity_mode_changed(self) -> None:
        """Handle timeline identity mode change (All Animals or Selected Animal)."""
        if self.window._menu_refs.timeline_all_animals.isChecked():
            mode = BehaviorTimelineWidget.IdentityMode.ALL
        else:
            mode = BehaviorTimelineWidget.IdentityMode.ACTIVE

        self.window._central_widget.timeline_identity_mode = mode
        self.update_mc_layout_actions_enabled_state()

    def on_timeline_prediction_type_changed(self) -> None:
        """Handle change to the prediction type shown in the timeline (raw vs. postprocessed)."""
        if self.window._menu_refs.timeline_raw_predictions.isChecked():
            mode = PredictionType.RAW
        else:
            mode = PredictionType.POSTPROCESSED
        self.window._central_widget.prediction_type = mode

    def on_mc_collapse_label_bar_changed(self) -> None:
        """Handle toggling the 'Collapse Inactive Label Bars' multiclass layout option."""
        self.window._central_widget.mc_collapse_label_bar = (
            self.window._menu_refs.mc_collapse_label_bar.isChecked()
        )

    def on_mc_collapse_combined_bar_changed(self) -> None:
        """Handle toggling the 'Collapse Inactive Combined Bars' multiclass layout option."""
        self.window._central_widget.mc_collapse_combined_bar = (
            self.window._menu_refs.mc_collapse_combined_bar.isChecked()
        )

    def on_mc_collapse_per_class_bars_changed(self) -> None:
        """Handle toggling the 'Collapse Inactive Per-class Bars' multiclass layout option."""
        self.window._central_widget.mc_collapse_per_class_bars = (
            self.window._menu_refs.mc_collapse_per_class_bars.isChecked()
        )

    def on_mc_hide_per_class_rows_changed(self) -> None:
        """Handle toggling the 'Hide Inactive Per-class Rows' multiclass layout option."""
        self.window._central_widget.mc_hide_per_class_rows = (
            self.window._menu_refs.mc_hide_per_class_rows.isChecked()
        )

    def update_mc_layout_actions_enabled_state(self) -> None:
        """Enable or disable the multi-class layout menu actions based on the current mode.

        The four actions are only meaningful when both multiclass classifier mode and
        all-animals identity mode are active simultaneously.
        """
        refs = self.window._menu_refs
        project = self.window._central_widget._project
        is_multiclass = (
            project is not None
            and project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS
        )
        is_all_animals = refs.timeline_all_animals.isChecked()
        enabled = is_multiclass and is_all_animals
        refs.mc_collapse_label_bar.setEnabled(enabled)
        refs.mc_collapse_combined_bar.setEnabled(enabled)
        refs.mc_collapse_per_class_bars.setEnabled(enabled)
        refs.mc_hide_per_class_rows.setEnabled(enabled)

    def on_label_overlay_mode_changed(self) -> None:
        """Handle label overlay mode change (None, Labels, Predictions, or both)."""
        refs = self.window._menu_refs
        if refs.label_overlay_none.isChecked():
            mode = PlayerWidget.LabelOverlayMode.NONE
        elif refs.label_overlay_labels.isChecked():
            mode = PlayerWidget.LabelOverlayMode.LABEL
        elif refs.label_overlay_preds.isChecked():
            mode = PlayerWidget.LabelOverlayMode.PREDICTION
        else:
            mode = PlayerWidget.LabelOverlayMode.BOTH
        self.window._central_widget.label_overlay_mode = mode

    # ========== Features Menu Handlers ==========

    def set_use_cm_units(self, checked: bool) -> None:
        """Toggle between CM and pixel units.

        Args:
            checked: Whether to use CM units
        """
        self._save_behavior_setting("cm_units", checked)

    def set_social_features_enabled(self, checked: bool) -> None:
        """Toggle social features.

        Args:
            checked: Whether social features are enabled
        """
        self._save_behavior_setting("social", checked)

    def set_window_features_enabled(self, checked: bool) -> None:
        """Toggle window features.

        Args:
            checked: Whether window features are enabled
        """
        self._save_behavior_setting("window", checked)

    def set_fft_features_enabled(self, checked: bool) -> None:
        """Toggle FFT/signal features.

        Args:
            checked: Whether FFT features are enabled
        """
        self._save_behavior_setting("fft", checked)

    def set_segmentation_features_enabled(self, checked: bool) -> None:
        """Toggle segmentation features.

        Args:
            checked: Whether segmentation features are enabled
        """
        self._save_behavior_setting("segmentation", checked)

    def set_static_object_features_enabled(self, checked: bool, landmark_name: str) -> None:
        """Toggle static object (landmark) features.

        Args:
            checked: Whether the feature is enabled
            landmark_name: The name of the landmark feature (e.g., 'corner', 'wall')
        """
        behavior = self.window._central_widget.behavior
        # Get all current static object settings, update just this one, then save all back
        # This is necessary because save_behavior replaces the entire "static_objects" dict
        all_object_settings = self.window._project.settings_manager.get_behavior(behavior).get(
            "static_objects", {}
        )
        self._save_behavior_setting(
            "static_objects", {**all_object_settings, landmark_name: checked}
        )

    def _save_behavior_setting(self, setting: str, value: bool | dict[str, bool]) -> None:
        """Save one of the selected behavior's settings, and tell the user if it can't be.

        Args:
            setting: Name of the setting.
            value: Its new value.
        """
        behavior = self.window._central_widget.behavior
        settings_manager = self.window._project.settings_manager
        if not save_or_report(
            self.window,
            lambda: settings_manager.save_behavior(behavior, {setting: value}),
        ):
            # check the menu items for the values the project still has
            self.window.behavior_changed_event(behavior)

    # ========== Window Menu Handlers ==========

    def toggle_zoom(self) -> None:
        """Toggle between normal and maximized window state."""
        if self.window.isMaximized():
            self.window.showNormal()
        else:
            self.window.showMaximized()

    def bring_all_windows_to_front(self) -> None:
        """Bring all JABS windows to the front."""
        for widget in QtWidgets.QApplication.topLevelWidgets():
            if widget.isVisible() and not widget.isMinimized():
                widget.raise_()
                widget.activateWindow()

    def update_window_menu(self) -> None:
        """Update the Window menu with the current list of open windows."""
        # Remove all dynamic window items (everything after the separator)
        actions = self.window._menu_refs.window_menu.actions()
        separator_found = False
        items_to_remove = []

        for action in actions:
            if separator_found:
                items_to_remove.append(action)
            elif action.isSeparator():
                separator_found = True

        for action in items_to_remove:
            self.window._menu_refs.window_menu.removeAction(action)

        # Add Main Window
        main_window_action = QAction("Main Window", self.window)
        main_window_action.setCheckable(True)
        main_window_action.setChecked(self.window.isActiveWindow())
        main_window_action.triggered.connect(lambda: self.activate_window(self.window))
        self.window._menu_refs.window_menu.addAction(main_window_action)

        # Add User Guide window if open
        if (
            self.window._user_guide_window is not None
            and self.window._user_guide_window.isVisible()
        ):
            guide_action = QAction(self.window._user_guide_window.windowTitle(), self.window)
            guide_action.setCheckable(True)
            guide_action.setChecked(self.window._user_guide_window.isActiveWindow())
            guide_action.triggered.connect(
                lambda: self.activate_window(self.window._user_guide_window)
            )
            self.window._menu_refs.window_menu.addAction(guide_action)

        # Add BALE (Bout & Label Explorer) window if open
        bale_win = getattr(self.window, "_bale_dialog", None)
        if bale_win is not None and not getattr(bale_win, "_is_closing", False):
            try:
                bale_visible = bale_win.isVisible()
            except RuntimeError:
                bale_visible = False
            if bale_visible:
                bale_action = QAction(bale_win.windowTitle(), self.window)
                bale_action.setCheckable(True)
                bale_action.setChecked(bale_win.isActiveWindow())
                bale_action.triggered.connect(lambda checked, w=bale_win: self.activate_window(w))
                self.window._menu_refs.window_menu.addAction(bale_action)

        continuum_win = self.window.continuum_dialog
        if (
            continuum_win is not None
            and shiboken6.isValid(continuum_win)
            and not continuum_win.is_closing
            and continuum_win.isVisible()
        ):
            continuum_action = QAction(continuum_win.windowTitle(), self.window)
            continuum_action.setCheckable(True)
            continuum_action.setChecked(continuum_win.isActiveWindow())
            continuum_action.triggered.connect(
                lambda checked, w=continuum_win: self.activate_window(w)
            )
            self.window._menu_refs.window_menu.addAction(continuum_action)

        # Add any open dialogs from the central widget
        for title, dialog in self.window._central_widget.get_open_dialogs():
            dialog_action = QAction(title, self.window)
            dialog_action.setCheckable(True)
            dialog_action.setChecked(dialog.isActiveWindow())
            dialog_action.triggered.connect(lambda checked, w=dialog: self.activate_window(w))
            self.window._menu_refs.window_menu.addAction(dialog_action)

    def activate_window(self, window: QtWidgets.QWidget) -> None:
        """Activate and bring a window to the front.

        Args:
            window: The window to activate
        """
        if window.isMinimized():
            window.showNormal()
        window.raise_()
        window.activateWindow()

    # ========== Other Handlers ==========

    def handle_select_all(self) -> None:
        """Handle Ctrl+A / Cmd+A keyboard shortcut."""
        self.window._central_widget.select_all()

    def handle_select_current_bout(self) -> None:
        """Handle Ctrl+Shift+A / Cmd+Shift+A keyboard shortcut."""
        self.window._central_widget.select_current_bout()

    def on_bbox_overlay_support_changed(self, supported: bool) -> None:
        """Enable/disable the bounding box overlay menu item based on whether the current pose supports it.

        Args:
            supported: Whether bounding box overlay is supported
        """
        self.window._menu_refs.identity_overlay_bbox.setEnabled(supported)
        if (
            not supported
            and self.window._central_widget.id_overlay_mode
            == PlayerWidget.IdentityOverlayMode.BBOX
        ):
            # If the user had bbox overlay selected but the new video doesn't support it, switch to floating
            self.window._central_widget.id_overlay_mode = PlayerWidget.IdentityOverlayMode.FLOATING
            self.window._menu_refs.identity_overlay_floating.setChecked(True)

    # ========== Helper Methods ==========

    def move_files_to_recycle_bin_with_delete_fallback(self, files: set[Path]) -> None:
        """Move files to recycle bin, with fallback to permanent deletion if recycling fails.

        Args:
            files: Set of file paths to delete
        """
        for file in files:
            try:
                send_file_to_recycle_bin(file)
            except Exception as e:
                # If we can't send to recycle bin, ask user if they want to permanently delete
                reply_ok = MessageDialog.confirm(
                    self.window,
                    title="Unable to Move to Recycle Bin",
                    message=f"Unable to move {file.name} to recycle bin.\n\n"
                    f"Error: {e}\n\n"
                    "Would you like to permanently delete this file instead?",
                )
                if reply_ok:
                    file.unlink()
