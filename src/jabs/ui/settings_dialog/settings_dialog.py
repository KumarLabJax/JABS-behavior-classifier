from typing import Any

from PySide6 import QtCore
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QLabel,
    QLayout,
    QProgressDialog,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from jabs.core.constants import (
    APP_NAME,
    CLASSIFIER_MODE_KEY,
    EVALUATE_POSTPROCESSING_IN_CV_KEY,
    ORG_NAME,
    POSTPROCESSING_KEY,
)
from jabs.core.enums import ClassifierMode
from jabs.core.types import ProjectSettingsError
from jabs.project import Project
from jabs.project.settings_manager import SettingsManager
from jabs.ui.dialogs.message_dialog import MessageDialog
from jabs.ui.save_or_report import save_or_report

from .cache_format_settings_group import CacheFormatSettingsGroup
from .classifier_mode_settings_group import ClassifierModeSettingsGroup
from .cross_validation_settings_group import CrossValidationSettingsGroup
from .postprocessing_group import (
    DurationStageSettingsGroup,
    InterpolationStageSettingsGroup,
    PostprocessingEvaluationSettingsGroup,
    StitchingStageSettingsGroup,
)
from .session_tracking_group import SessionTrackingSettingsGroup
from .video_player_group import VideoPlayerSettingsGroup


class _OverlapCheckThread(QThread):
    """Background thread that scans for conflicting behavior annotations."""

    check_complete = Signal(list)
    check_failed = Signal(Exception)

    def __init__(self, project: Project) -> None:
        super().__init__()
        self._project = project

    def run(self) -> None:
        """Run the overlap check and emit the result."""
        try:
            self.check_complete.emit(self._project.get_overlapping_behavior_label_videos())
        except Exception as error:
            self.check_failed.emit(error)


class BaseSettingsDialog(QDialog):
    """Base dialog for editing settings.

    Subclasses should override `_create_settings_groups()` to add their settings groups.

    Args:
        settings_manager (SettingsManager): Settings manager used to load and save settings.
        title (str): Window title.
        parent (QWidget | None, optional): Parent widget for this dialog.
    """

    settings_changed = Signal()

    def __init__(
        self,
        settings_manager: SettingsManager | None,
        title: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._settings_manager = settings_manager

        # Allow resizing and show scrollbars if content overflows
        self.setSizeGripEnabled(True)

        # Scrollable page to host settings sections
        page = QWidget(self)
        page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        page_layout = QVBoxLayout(page)
        page_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        page_layout.setContentsMargins(16, 0, 16, 0)
        page_layout.setSpacing(10)

        # Track all settings groups
        self._settings_groups: list = []

        # Optionally add a header widget above the first settings group
        header_widget = self._create_header_widget(page)
        if header_widget is not None:
            page_layout.addWidget(header_widget)

        # Let subclasses populate self._settings_groups, and add them to the layout
        self._create_settings_groups(page)
        self._add_groups_to_layout(page_layout)

        # Load current settings into groups
        self._load_settings()

        page_layout.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidget(page)
        page.adjustSize()
        scroll.setWidgetResizable(False)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        scroll.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)

        # Keep references for width syncing
        self._scroll = scroll
        self._page = page

        # Initial width sync
        self._sync_page_width()

        # Buttons
        btn_box = QDialogButtonBox(self)
        btn_save = btn_box.addButton("Save", QDialogButtonBox.ButtonRole.AcceptRole)
        btn_close = btn_box.addButton("Close", QDialogButtonBox.ButtonRole.RejectRole)
        btn_save.clicked.connect(self._on_save)
        btn_close.clicked.connect(self.reject)

        # Main layout
        main = QVBoxLayout(self)
        main.addWidget(scroll, 1)
        main.addWidget(btn_box)

        self.setLayout(main)

        # Size to content initially
        self.adjustSize()

    def _create_settings_groups(self, parent: QWidget) -> None:
        """Create and add settings groups to the page.

        Subclasses must override this method and append created groups to `self._settings_groups`.
        """
        raise NotImplementedError

    def _create_header_widget(self, parent: QWidget) -> QWidget | None:
        """Subclasses can override to add a widget above the first settings group.

        Args:
            parent (QWidget): Parent widget for the header.

        Returns:
            QWidget | None: The header widget, or None for no header.
        """
        return None

    def _sync_page_width(self) -> None:
        """Ensure the inner page matches the scroll viewport width exactly."""
        try:
            vp = self._scroll.viewport()
            if vp is not None:
                w = vp.width()
                # Set fixed width to match viewport; this allows content to reflow when window resizes
                # or when scrollbar appears/disappears
                self._page.setFixedWidth(w)
                self._page.updateGeometry()
        except Exception:
            pass

    def showEvent(self, event: QShowEvent) -> None:
        """Handle the show event.

        Ensures the settings page width is synchronized with the viewport when the dialog is first shown.

        Args:
            event (QShowEvent): The Qt show event.
        """
        super().showEvent(event)
        self._sync_page_width()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Handle the resize event.

        Ensures the settings page width matches the viewport width when the dialog is resized.

        Args:
            event (QResizeEvent): The Qt resize event.
        """
        super().resizeEvent(event)
        self._sync_page_width()

    def sizeHint(self) -> QtCore.QSize:
        """Provide a size hint for the dialog based on its content.

        Returns:
            QSize: The recommended size for the dialog.
        """
        base_hint = super().sizeHint()
        target_width = max(base_hint.width(), 720)
        target_height = max(base_hint.height(), 560)
        return QtCore.QSize(target_width, target_height)

    def _load_settings(self) -> None:
        """Load current settings from the project into all settings groups.

        Raises:
            RuntimeError: If the settings manager is not set. If derived classes don't
              use a settings manager, they should override this method.
        """
        if self._settings_manager is None:
            raise RuntimeError("Settings manager is not set for this dialog.")

        current_settings = self._stored_settings()
        for group in self._settings_groups:
            group.set_values(current_settings)
        # A stored value that JABS can't use is shown as its default. It is left out here,
        # so that saving replaces it with the default.
        self._loaded_values = {
            key: value
            for key, value in self._group_values().items()
            if current_settings.get(key, value) == value
        }

    def _stored_settings(self) -> dict:
        """Return the project's settings section as it is stored."""
        return self._settings_manager.project_settings.get("settings", {})

    def _group_values(self) -> dict:
        """Return the values all settings groups show."""
        values: dict = {}
        for group in self._settings_groups:
            values.update(group.get_values())
        return values

    def _validate_all_groups(self) -> bool:
        """Validate every settings group, warning on the first invalid one.

        Returns:
            True if all groups validated successfully; False if a group reported an
            error (a warning dialog has been shown and saving should abort).
        """
        for group in self._settings_groups:
            error = group.validate()
            if error:
                MessageDialog.warning(self, message=error)
                return False
        return True

    def _on_save(self) -> None:
        """Save the settings the user changed to the project and close the dialog.

        Only those are saved, so that this doesn't undo a change another program made to
        any other setting while the dialog was open.

        Raises:
            RuntimeError: If the settings manager is not set. If derived classes don't
              use a settings manager, they should override this method.
        """
        if self._settings_manager is None:
            raise RuntimeError("Settings manager is not set for this dialog.")
        if not self._validate_all_groups():
            return
        # Collect settings from all groups
        all_settings = self._group_values()

        # Save to project if there are any settings
        if all_settings:
            edited = {
                key: value
                for key, value in all_settings.items()
                if key not in self._loaded_values or value != self._loaded_values[key]
            }
            settings = {"settings": {**self._stored_settings(), **edited}}
            try:
                if not save_or_report(
                    self, lambda: self._settings_manager.save_project_file(settings)
                ):
                    return
            except ProjectSettingsError as e:
                MessageDialog.warning(
                    self,
                    message=(
                        "The settings were not saved, because another program changed the "
                        f"project and they no longer fit together: {e}. Open the project "
                        "again to see its changes, then change the settings."
                    ),
                )
                return
            self.settings_changed.emit()

        self.accept()

    def _add_groups_to_layout(self, layout: QVBoxLayout) -> None:
        """Add all settings groups to the layout."""
        for idx, group in enumerate(self._settings_groups):
            layout.addWidget(group)
            layout.setAlignment(group, Qt.AlignmentFlag.AlignTop)
            # Add spacing after each group except the last
            if idx < len(self._settings_groups) - 1:
                layout.addSpacing(24)


class ProjectSettingsDialog(BaseSettingsDialog):
    """Dialog for changing *project* settings (previously `SettingsDialog`)."""

    def __init__(
        self,
        settings_manager: SettingsManager,
        project: Project,
        parent: QWidget | None = None,
    ) -> None:
        self._project = project
        self._overlap_check_thread: _OverlapCheckThread | None = None
        super().__init__(
            settings_manager=settings_manager, title="Project Settings", parent=parent
        )

    def _create_settings_groups(self, parent: QWidget) -> None:
        """Add dialog specific settings groups, these will be added to the main layout by the base class.

        Args:
            parent (QWidget): Parent widget for the settings groups.
        """
        mode_group = ClassifierModeSettingsGroup(parent)
        self._settings_groups.append(mode_group)
        cv_videos = [
            (video, self._settings_manager.is_video_excluded(video))
            for video in self._project.video_manager.videos
        ]
        cv_group = CrossValidationSettingsGroup(videos=cv_videos, parent=parent)
        self._settings_groups.append(cv_group)
        cache_format_group = CacheFormatSettingsGroup(parent)
        self._settings_groups.append(cache_format_group)

    def _on_save(self) -> None:
        """Save settings, with mode-change warnings when the classifier mode changes.

        - Binary -> Multi-class: validates labels are mutually exclusive, then
          warns that Not Behavior labels will be inactive but preserved.
        - Multi-class -> Binary: warns that None labels will be inactive but preserved.
        - No mode change: saves immediately.
        """
        if not self._validate_all_groups():
            return

        all_new_settings: dict = {}
        for group in self._settings_groups:
            all_new_settings.update(group.get_values())

        new_mode = all_new_settings.get(CLASSIFIER_MODE_KEY)
        current_mode = self._settings_manager.classifier_mode

        if new_mode == ClassifierMode.MULTICLASS and current_mode != ClassifierMode.MULTICLASS:
            self._run_overlap_check()
        elif new_mode == ClassifierMode.BINARY and current_mode != ClassifierMode.BINARY:
            self._warn_and_save(ClassifierMode.BINARY)
        else:
            super()._on_save()

    def _run_overlap_check(self) -> None:
        """Validate mutual exclusivity in a background thread, then warn and save."""
        progress = QProgressDialog(
            "Validating labels are mutually exclusive for multi-class...", None, 0, 0, self
        )
        progress.setWindowTitle("Validating Settings")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setCancelButton(None)

        thread = _OverlapCheckThread(self._project)
        self._overlap_check_thread = thread
        current_mode = self._settings_manager.classifier_mode

        def _restore_mode() -> None:
            for group in self._settings_groups:
                if isinstance(group, ClassifierModeSettingsGroup):
                    group.set_values({CLASSIFIER_MODE_KEY: current_mode})

        def _on_check_complete(conflicting: list[str]) -> None:
            progress.close()
            if conflicting:
                MessageDialog.warning(
                    self,
                    message=(
                        "Cannot switch to multi-class mode. One or more videos have "
                        "frames labeled with multiple behaviors simultaneously. "
                        "Resolve overlapping labels before switching modes. "
                        "See Details below for a complete list of videos."
                    ),
                    details="\n".join(conflicting),
                )
                _restore_mode()
            else:
                self._warn_and_save(ClassifierMode.MULTICLASS)

        def _on_check_failed(error: Exception) -> None:
            progress.close()
            _restore_mode()
            MessageDialog.error(
                self,
                title="Validation Error",
                message=(
                    "Unable to validate labels before switching to multi-class mode. "
                    "The classifier mode was not changed."
                ),
                details=f"{type(error).__name__}: {error}",
            )

        thread.check_complete.connect(_on_check_complete)
        thread.check_failed.connect(_on_check_failed)
        thread.finished.connect(progress.close)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: setattr(self, "_overlap_check_thread", None))
        thread.start()

    def _warn_and_save(self, new_mode: ClassifierMode) -> None:
        """Inform the user that inactive labels are preserved, then save."""
        if new_mode == ClassifierMode.MULTICLASS:
            message = (
                "Not Behavior labels will not be used in multi-class mode. "
                "They will be preserved and restored if you switch back to binary mode. "
                "Continue?"
            )
        else:
            message = (
                "None labels will not be used in binary mode. "
                "They will be preserved and restored if you switch back to multi-class mode. "
                "Continue?"
            )

        if not MessageDialog.confirm(self, message=message):
            current_mode = self._settings_manager.classifier_mode
            for group in self._settings_groups:
                if isinstance(group, ClassifierModeSettingsGroup):
                    group.set_values({CLASSIFIER_MODE_KEY: current_mode})
            return

        BaseSettingsDialog._on_save(self)


class PostprocessingSettingsDialog(BaseSettingsDialog):
    """Dialog for changing *post-processing* settings."""

    def __init__(
        self, settings_manager: SettingsManager, behavior: str, parent: QWidget | None = None
    ) -> None:
        self._behavior = behavior  # needs to be set before calling super().__init__() because _load_settings() uses it
        super().__init__(
            settings_manager=settings_manager,
            title=f"{behavior} Postprocessing Settings",
            parent=parent,
        )

    def _create_settings_groups(self, parent: QWidget) -> None:
        """Create the settings groups for the dialog.

        The stage groups are tracked separately from ``self._settings_groups``
        because their order defines the order stages are applied, and they are
        saved as an ordered list rather than merged into a flat settings dict.
        """
        self._stage_groups: list = [
            InterpolationStageSettingsGroup(parent),
            StitchingStageSettingsGroup(parent),
            DurationStageSettingsGroup(parent),
        ]
        self._settings_groups.extend(self._stage_groups)

        self._evaluation_group = PostprocessingEvaluationSettingsGroup(parent)
        self._settings_groups.append(self._evaluation_group)

    def _create_header_widget(self, parent: QWidget) -> QWidget | None:
        """Create a header widget for the dialog."""
        header_text = QLabel(self)
        header_text.setTextFormat(Qt.TextFormat.RichText)
        header_text.setWordWrap(True)
        header_text.setText(
            f"""
            <h4>Postprocessing Settings for Behavior: {self._behavior}</h4>

            <p>Prediction postprocessing modifies the raw behavior predictions made by the model to
            smooth predictions and and reduce noise. These settings allow you to configure which filters
            to apply.</p>
            
            <p><strong>Note:</strong> Postprocessing settings are behavior-specific. If enabled, filters
            are applied in the order they are listed below.</p>
            <br/>
            """
        )
        return header_text

    def _load_settings(self) -> None:
        """Unlike the ProjectSettingsDialog, load postprocessing settings from the behavior-specific settings."""
        # load the settings for the currently selected behavior
        behavior_settings = self._settings_manager.get_behavior(self._behavior)
        settings = behavior_settings.get(POSTPROCESSING_KEY, [])

        all_settings = {}

        for stage in settings:
            all_settings[stage["stage_name"]] = stage

        all_settings[EVALUATE_POSTPROCESSING_IN_CV_KEY] = behavior_settings.get(
            EVALUATE_POSTPROCESSING_IN_CV_KEY, False
        )

        # we pass all settings to each group and each will pick out the settings relevant
        # to it based on stage_name
        for group in self._settings_groups:
            group.set_values(all_settings)
        # A stored value that is shown differently, because JABS can't use it as it is, is
        # left out here, so that saving replaces it with the one shown.
        self._loaded_values = {
            key: value
            for key, value in self._behavior_values().items()
            if self._is_shown_as_stored(key, value, behavior_settings)
        }

    @staticmethod
    def _is_shown_as_stored(key: str, shown: Any, stored: dict) -> bool:
        """Return whether the dialog shows a setting as the behavior stores it.

        Args:
            key: Name of the setting.
            shown: Value the dialog shows.
            stored: The behavior's stored settings.

        Returns:
            True if they are the same, or if the behavior doesn't store the setting. A
            stage it doesn't store is shown as disabled, which is the same too.
        """
        if key not in stored:
            return True
        if key == POSTPROCESSING_KEY:
            names = [stage["stage_name"] for stage in stored[key]]
            shown = [stage for stage in shown if stage["stage_name"] in names]
        return stored[key] == shown

    def _behavior_values(self) -> dict:
        """Return the settings the dialog shows, as a behavior stores them."""
        # Order matters, since it determines the order stages are applied.
        # To preserve order they are saved as a list of dicts, each dict representing a stage with its
        # config so that order will be maintained even though the project.json file is sorted by key.
        ordered_stages = [group.get_values() for group in self._stage_groups]
        return {POSTPROCESSING_KEY: ordered_stages, **self._evaluation_group.get_values()}

    def _on_save(self) -> None:
        """Save the postprocessing settings the user changed.

        Only those are saved, so that this doesn't undo a change another program made to
        the others while the dialog was open.
        """
        if not self._validate_all_groups():
            return

        behavior_settings = {
            key: value
            for key, value in self._behavior_values().items()
            if key not in self._loaded_values or value != self._loaded_values[key]
        }

        # save the postprocessing settings for the current behavior
        if behavior_settings and not save_or_report(
            self,
            lambda: self._settings_manager.save_behavior(self._behavior, behavior_settings),
        ):
            return

        self.accept()


class JabsSettingsDialog(BaseSettingsDialog):
    """Dialog for changing *JABS application* settings."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self._settings = QtCore.QSettings(ORG_NAME, APP_NAME)
        super().__init__(settings_manager=None, title="JABS Settings", parent=parent)

    def _create_settings_groups(self, parent: QWidget) -> None:
        """Create the settings groups for the dialog.

        Args:
            parent (QWidget): Parent widget for the settings groups.
        """
        session_tracking_settings = SessionTrackingSettingsGroup(parent)
        self._settings_groups.append(session_tracking_settings)
        video_player_settings = VideoPlayerSettingsGroup(parent)
        self._settings_groups.append(video_player_settings)

    def _load_settings(self) -> None:
        """Load current settings from QSettings into all settings groups."""
        current_settings = {}
        for key in self._settings.allKeys():
            current_settings[key] = self._settings.value(key)
        for group in self._settings_groups:
            group.set_values(current_settings)

    def _on_save(self) -> None:
        """Save settings from all groups to QSettings and close dialog."""
        all_settings = {}
        for group in self._settings_groups:
            all_settings.update(group.get_values())
        if all_settings:
            for key, value in all_settings.items():
                self._settings.setValue(key, value)
            self.settings_changed.emit()
        self.accept()
