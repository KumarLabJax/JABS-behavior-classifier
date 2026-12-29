# noinspection PyProtectedMember
"""Menu builder for MainWindow.

This module handles the creation and configuration of all menus in the main window.

Note: This module intentionally accesses protected members of MainWindow
as it serves as a helper/companion class for menu handling.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6 import QtGui, QtWidgets

from jabs.feature_extraction.landmark_features import LandmarkFeatureGroup

from ..player_widget import PlayerWidget

if TYPE_CHECKING:
    from .main_window import MainWindow


@dataclass
class MenuReferences:
    """Container for menu and action references needed by MainWindow."""

    # Menus
    app_menu: QtWidgets.QMenu
    file_menu: QtWidgets.QMenu
    tool_menu: QtWidgets.QMenu
    view_menu: QtWidgets.QMenu
    feature_menu: QtWidgets.QMenu
    window_menu: QtWidgets.QMenu
    open_recent_menu: QtWidgets.QMenu

    # App menu actions
    settings_action: QtGui.QAction

    # File menu actions
    clear_cache: QtGui.QAction
    clear_feature_cache: QtGui.QAction
    export_frame: QtGui.QAction
    export_overlay_video: QtGui.QAction
    export_training: QtGui.QAction
    export_classifier: QtGui.QAction
    archive_behavior: QtGui.QAction
    prune_action: QtGui.QAction

    # Tool menu actions
    behavior_search: QtGui.QAction
    bale: QtGui.QAction
    bout_continuum: QtGui.QAction
    postprocessing_settings: QtGui.QAction

    # View menu actions
    view_playlist: QtGui.QAction
    show_track: QtGui.QAction
    overlay_pose: QtGui.QAction
    overlay_landmark: QtGui.QAction
    overlay_segmentation: QtGui.QAction
    segmentation_color_identity: QtGui.QAction
    segmentation_color_prediction: QtGui.QAction

    # Timeline actions
    timeline_labels_preds: QtGui.QAction
    timeline_labels: QtGui.QAction
    timeline_preds: QtGui.QAction
    timeline_all_animals: QtGui.QAction
    timeline_selected_animal: QtGui.QAction
    timeline_raw_predictions: QtGui.QAction
    timeline_postprocessed_predictions: QtGui.QAction

    # Multi-class layout actions (enabled only in multiclass + all-animals mode)
    mc_collapse_label_bar: QtGui.QAction
    mc_collapse_combined_bar: QtGui.QAction
    mc_collapse_per_class_bars: QtGui.QAction
    mc_hide_per_class_rows: QtGui.QAction

    # Label overlay actions
    label_overlay_none: QtGui.QAction
    label_overlay_labels: QtGui.QAction
    label_overlay_preds: QtGui.QAction
    label_overlay_both: QtGui.QAction

    # Identity overlay actions
    identity_overlay_centroid: QtGui.QAction
    identity_overlay_floating: QtGui.QAction
    identity_overlay_minimal: QtGui.QAction
    identity_overlay_bbox: QtGui.QAction

    # Feature menu actions
    enable_cm_units: QtGui.QAction
    enable_window_features: QtGui.QAction
    enable_fft_features: QtGui.QAction
    enable_social_features: QtGui.QAction
    enable_landmark_features: dict[str, QtGui.QAction]
    enable_segmentation_features: QtGui.QAction


class MenuBuilder:
    """Builds and configures all menus for the MainWindow."""

    def __init__(self, main_window: "MainWindow", app_name: str, app_name_long: str):
        """Initialize the menu builder.

        Args:
            main_window: The MainWindow instance
            app_name: Short application name
            app_name_long: Full application name
        """
        self.main_window = main_window
        self.app_name = app_name
        self.app_name_long = app_name_long
        self._central_widget = main_window._central_widget
        self._settings = main_window._settings
        self.handlers = main_window.menu_handlers  # Reference to MenuHandlers instance

    def build_menus(self) -> MenuReferences:
        """Create all menus and return references to menus and actions.

        Returns:
            MenuReferences object containing all menu and action references
        """
        menu_bar = self.main_window.menuBar()

        app_menu = menu_bar.addMenu(self.app_name)
        file_menu = menu_bar.addMenu("File")
        tool_menu = menu_bar.addMenu("Tools")
        view_menu = menu_bar.addMenu("View")
        feature_menu = menu_bar.addMenu("Features")
        window_menu = menu_bar.addMenu("Window")

        # Build each menu
        app_actions = self._build_app_menu(app_menu)
        file_actions = self._build_file_menu(file_menu)
        tool_actions = self._build_tool_menu(tool_menu)
        view_actions = self._build_view_menu(view_menu)
        feature_actions = self._build_feature_menu(feature_menu)
        self._build_window_menu(window_menu)

        self._add_global_shortcuts()

        return MenuReferences(
            app_menu=app_menu,
            file_menu=file_menu,
            tool_menu=tool_menu,
            view_menu=view_menu,
            feature_menu=feature_menu,
            window_menu=window_menu,
            **app_actions,
            **file_actions,
            **tool_actions,
            **view_actions,
            **feature_actions,
        )

    def _build_app_menu(self, menu: QtWidgets.QMenu) -> dict:
        """Build the application menu (About, User Guide, Quit, etc.).

        Args:
            menu: The application menu to populate
        """
        # About action
        about_action = QtGui.QAction(f" &About {self.app_name}", self.main_window)
        about_action.setStatusTip("About this application")
        about_action.triggered.connect(self.handlers.show_about_dialog)
        menu.addAction(about_action)

        # JABS APP settings actions
        settings_action = QtGui.QAction(" JABS Preferences", self.main_window)
        settings_action.setStatusTip("Open JABS App Preferences Dialog")
        settings_action.triggered.connect(self.handlers.open_app_settings_dialog)
        menu.addAction(settings_action)

        # Project settings action
        settings_action = QtGui.QAction(" &Project Settings", self.main_window)
        settings_action.setStatusTip("Open Project Settings")
        settings_action.triggered.connect(self.handlers.open_project_settings_dialog)
        settings_action.setEnabled(False)  # Disabled by default, enabled when project is loaded
        menu.addAction(settings_action)

        # User guide action
        user_guide_action = QtGui.QAction(" &User Guide", self.main_window)
        user_guide_action.setStatusTip("Open User Guide")
        user_guide_action.setShortcut(QtGui.QKeySequence("Ctrl+U"))
        user_guide_action.triggered.connect(lambda: self.handlers.open_user_guide())
        menu.addAction(user_guide_action)

        # Check for updates action
        check_updates_action = QtGui.QAction("Check for Updates", self.main_window)
        check_updates_action.setStatusTip("Check PyPI for a newer version of JABS")
        check_updates_action.triggered.connect(self.handlers.check_for_updates)
        menu.addAction(check_updates_action)

        # License action
        license_action = QtGui.QAction("View License Agreement", self.main_window)
        license_action.setStatusTip("View License Agreement")
        license_action.triggered.connect(self.handlers.show_license_dialog)
        menu.addAction(license_action)

        # Quit action. Routed through MainWindow.quit_application() rather than
        # QCoreApplication.quit(): quit() leaves the event loop without delivering
        # a close event, so the shutdown cleanup in MainWindow.closeEvent would be
        # skipped (see that method).
        exit_action = QtGui.QAction(f" &Quit {self.app_name}", self.main_window)
        exit_action.setShortcut(QtGui.QKeySequence("Ctrl+Q"))
        exit_action.setStatusTip("Exit application")
        exit_action.triggered.connect(self.main_window.quit_application)
        menu.addAction(exit_action)

        return {
            "settings_action": settings_action,
        }

    def _build_file_menu(self, menu: QtWidgets.QMenu) -> dict:
        """Build the File menu.

        Args:
            menu: The file menu to populate

        Returns:
            Dictionary of file menu action references
        """
        # Open project action
        open_action = QtGui.QAction("&Open Project", self.main_window)
        open_action.setShortcut(QtGui.QKeySequence("Ctrl+O"))
        open_action.setStatusTip("Open Project")
        open_action.triggered.connect(self.handlers.show_project_open_dialog)
        menu.addAction(open_action)

        # Open recent submenu
        open_recent_menu = QtWidgets.QMenu("Open Recent", self.main_window)
        menu.addMenu(open_recent_menu)

        menu.addSeparator()

        # Export frame action
        export_frame = QtGui.QAction("Export Frame…", self.main_window)
        export_frame.setShortcut(QtGui.QKeySequence("Ctrl+E"))
        export_frame.setStatusTip("Export the current video frame as a PNG image")
        export_frame.setEnabled(False)
        export_frame.triggered.connect(self.handlers.export_frame)
        menu.addAction(export_frame)

        # Export overlay video action
        export_overlay_video = QtGui.QAction("Export Video with Overlays…", self.main_window)
        export_overlay_video.setStatusTip(
            "Export a copy of the current video with the pose, segmentation, label "
            "and prediction overlays drawn on every frame"
        )
        export_overlay_video.setEnabled(False)
        export_overlay_video.triggered.connect(self.handlers.export_overlay_video)
        menu.addAction(export_overlay_video)

        menu.addSeparator()

        # Export training data action
        export_training = QtGui.QAction("Export Training Data", self.main_window)
        export_training.setShortcut(QtGui.QKeySequence("Ctrl+T"))
        export_training.setStatusTip("Export training data for this classifier")
        export_training.setEnabled(False)
        export_training.triggered.connect(self.handlers.export_training_data)
        menu.addAction(export_training)

        # Export classifier action
        export_classifier = QtGui.QAction("Export Classifier…", self.main_window)
        export_classifier.setStatusTip(
            "Export the trained classifier to a file that can be used on another computer"
        )
        export_classifier.setEnabled(False)
        export_classifier.triggered.connect(self.handlers.export_classifier)
        menu.addAction(export_classifier)

        # Archive behavior action
        archive_behavior = QtGui.QAction("Archive Behavior", self.main_window)
        archive_behavior.setStatusTip("Open Archive Behavior Dialog")
        archive_behavior.setEnabled(False)
        archive_behavior.triggered.connect(self.handlers.open_archive_behavior_dialog)
        menu.addAction(archive_behavior)

        # Prune project action
        prune_action = QtGui.QAction("Prune Project", self.main_window)
        prune_action.setStatusTip("Remove videos with no labels")
        prune_action.setEnabled(False)
        prune_action.triggered.connect(self.handlers.show_project_pruning_dialog)
        menu.addAction(prune_action)

        menu.addSeparator()

        # Clear pose cache action (was "Clear Project Cache" in the app menu)
        clear_cache = QtGui.QAction("Clear Pose Cache", self.main_window)
        clear_cache.setStatusTip("Clear the pose estimation cache for this project")
        clear_cache.setEnabled(False)
        clear_cache.triggered.connect(self.handlers.clear_cache)
        menu.addAction(clear_cache)

        # Clear feature cache action
        clear_feature_cache = QtGui.QAction("Clear Feature Cache\u2026", self.main_window)
        clear_feature_cache.setStatusTip("Delete all cached feature files for this project")
        clear_feature_cache.setEnabled(False)
        clear_feature_cache.triggered.connect(self.handlers.clear_feature_cache)
        menu.addAction(clear_feature_cache)

        return {
            "open_recent_menu": open_recent_menu,
            "export_frame": export_frame,
            "export_overlay_video": export_overlay_video,
            "export_training": export_training,
            "export_classifier": export_classifier,
            "archive_behavior": archive_behavior,
            "prune_action": prune_action,
            "clear_cache": clear_cache,
            "clear_feature_cache": clear_feature_cache,
        }

    def _build_tool_menu(self, menu: QtWidgets.QMenu) -> dict:
        """Build the Tool menu.

        Args:
            menu: The tool menu to populate

        Returns:
            Dictionary of tool menu action references
        """
        # Behavior search action
        behavior_search = QtGui.QAction("Search Behaviors", self.main_window)
        behavior_search.setShortcut(QtGui.QKeySequence.StandardKey.Find)
        behavior_search.setStatusTip("Search for behaviors")
        behavior_search.setEnabled(False)
        behavior_search.triggered.connect(self.handlers.show_behavior_search_dialog)
        menu.addAction(behavior_search)

        # BALE (Bout & Label Explorer) action
        bale = QtGui.QAction("&BALE (Bout && Label Explorer)\u2026", self.main_window)
        bale.setShortcut(QtGui.QKeySequence("Ctrl+Shift+B"))
        bale.setStatusTip(
            "Open BALE (Bout & Label Explorer) to audit labels, inspect predictions, "
            "cluster bout sub-types, and screen whole videos"
        )
        bale.setEnabled(False)
        bale.triggered.connect(self.handlers.open_bale_dialog)
        menu.addAction(bale)

        # Bout-Visualizer (BV) visual comparison action
        bout_continuum = QtGui.QAction("Bout-&Visualizer (BV)\u2026", self.main_window)
        bout_continuum.setShortcut(QtGui.QKeySequence("Ctrl+Shift+K"))
        bout_continuum.setStatusTip(
            "Open Bout-Visualizer (BV) to compare egocentrically aligned bouts side by side"
        )
        bout_continuum.setEnabled(False)
        bout_continuum.triggered.connect(self.handlers.open_bout_continuum_dialog)
        menu.addAction(bout_continuum)

        # Postprocessing Dialog action
        postprocessing_action = QtGui.QAction("Prediction Postprocessing", self.main_window)
        postprocessing_action.setStatusTip("Open Postprocessing Settings Dialog")
        postprocessing_action.setEnabled(False)
        postprocessing_action.triggered.connect(self.handlers.open_postprocessing_dialog)
        menu.addAction(postprocessing_action)

        return {
            "behavior_search": behavior_search,
            "bale": bale,
            "bout_continuum": bout_continuum,
            "postprocessing_settings": postprocessing_action,
        }

    def _build_view_menu(self, menu: QtWidgets.QMenu) -> dict:
        """Build the View menu.

        Args:
            menu: The view menu to populate

        Returns:
            Dictionary of view menu action references
        """
        # View playlist action
        view_playlist = QtGui.QAction("View Playlist", self.main_window)
        view_playlist.setCheckable(True)
        view_playlist.triggered.connect(self.handlers.set_video_list_visibility)
        menu.addAction(view_playlist)

        # build submenus
        timeline_actions = self._build_timeline_submenu(menu)
        label_overlay_actions = self._build_label_overlay_submenu(menu)
        identity_overlay_actions = self._build_identity_overlay_submenu(menu)

        # Overlay annotations action
        overlay_annotations = QtGui.QAction("Overlay Annotations", self.main_window)
        overlay_annotations.setCheckable(True)
        overlay_annotations.setChecked(self._central_widget.overlay_annotations_enabled)
        overlay_annotations.triggered.connect(
            lambda checked: setattr(self._central_widget, "overlay_annotations_enabled", checked)
        )
        menu.addAction(overlay_annotations)

        # Show track action
        show_track = QtGui.QAction("Show Track", self.main_window)
        show_track.setCheckable(True)
        show_track.triggered.connect(self.handlers.set_animal_track_visibility)
        menu.addAction(show_track)

        # Overlay pose action
        overlay_pose = QtGui.QAction("Overlay Pose", self.main_window)
        overlay_pose.setCheckable(True)
        overlay_pose.triggered.connect(self.handlers.set_pose_overlay_visibility)
        menu.addAction(overlay_pose)

        # Overlay landmarks action
        overlay_landmark = QtGui.QAction("Overlay Landmarks", self.main_window)
        overlay_landmark.setCheckable(True)
        overlay_landmark.triggered.connect(self.handlers.set_landmark_overlay_visibility)
        menu.addAction(overlay_landmark)

        segmentation_actions = self._build_segmentation_submenu(menu)

        return {
            "view_playlist": view_playlist,
            "show_track": show_track,
            "overlay_pose": overlay_pose,
            "overlay_landmark": overlay_landmark,
            **segmentation_actions,
            **timeline_actions,
            **label_overlay_actions,
            **identity_overlay_actions,
        }

    def _build_timeline_submenu(self, parent_menu: QtWidgets.QMenu) -> dict:
        """Build the Timeline submenu.

        Args:
            parent_menu: The parent menu to which the timeline submenu will be added

        Returns:
            Dictionary of timeline action references
        """
        timeline_menu = QtWidgets.QMenu("Timeline", self.main_window)
        parent_menu.addMenu(timeline_menu)

        # First group: Labels & Predictions, Labels, Predictions
        timeline_group = QtGui.QActionGroup(self.main_window)
        timeline_group.setExclusive(True)

        timeline_labels_preds = QtGui.QAction(
            "Labels && Predictions", self.main_window, checkable=True
        )
        timeline_labels = QtGui.QAction("Labels", self.main_window, checkable=True)
        timeline_preds = QtGui.QAction("Predictions", self.main_window, checkable=True)

        timeline_group.addAction(timeline_labels_preds)
        timeline_group.addAction(timeline_labels)
        timeline_group.addAction(timeline_preds)

        timeline_menu.addAction(timeline_labels_preds)
        timeline_menu.addAction(timeline_labels)
        timeline_menu.addAction(timeline_preds)

        timeline_labels_preds.triggered.connect(self.handlers.on_timeline_view_mode_changed)
        timeline_labels.triggered.connect(self.handlers.on_timeline_view_mode_changed)
        timeline_preds.triggered.connect(self.handlers.on_timeline_view_mode_changed)

        timeline_menu.addSeparator()

        # Second group: All Animals, Selected Animals
        animal_group = QtGui.QActionGroup(self.main_window)
        animal_group.setExclusive(True)

        timeline_all_animals = QtGui.QAction("All Animals", self.main_window, checkable=True)
        timeline_selected_animal = QtGui.QAction(
            "Selected Animal", self.main_window, checkable=True
        )

        animal_group.addAction(timeline_all_animals)
        animal_group.addAction(timeline_selected_animal)
        timeline_menu.addAction(timeline_all_animals)
        timeline_menu.addAction(timeline_selected_animal)

        timeline_all_animals.triggered.connect(self.handlers.on_timeline_identity_mode_changed)
        timeline_selected_animal.triggered.connect(self.handlers.on_timeline_identity_mode_changed)

        timeline_menu.addSeparator()

        # Third group: choice to view raw predictions or post-processed predictions
        predictions_group = QtGui.QActionGroup(self.main_window)
        predictions_group.setExclusive(True)

        timeline_raw_predictions = QtGui.QAction(
            "Raw Predictions", self.main_window, checkable=True
        )
        timeline_postprocessed_predictions = QtGui.QAction(
            "Postprocessed Predictions", self.main_window, checkable=True
        )

        predictions_group.addAction(timeline_raw_predictions)
        predictions_group.addAction(timeline_postprocessed_predictions)
        timeline_menu.addAction(timeline_raw_predictions)
        timeline_menu.addAction(timeline_postprocessed_predictions)

        timeline_raw_predictions.triggered.connect(
            self.handlers.on_timeline_prediction_type_changed
        )
        timeline_postprocessed_predictions.triggered.connect(
            self.handlers.on_timeline_prediction_type_changed
        )

        timeline_menu.addSeparator()

        # Fourth group: multi-class layout options (only active in multiclass + all-animals mode)
        mc_collapse_label_bar = QtGui.QAction(
            "Collapse Inactive Label Bars", self.main_window, checkable=True
        )
        mc_collapse_combined_bar = QtGui.QAction(
            "Collapse Inactive Combined Prediction Bars", self.main_window, checkable=True
        )
        mc_collapse_per_class_bars = QtGui.QAction(
            "Collapse Inactive Per-class Predictions", self.main_window, checkable=True
        )
        mc_hide_per_class_rows = QtGui.QAction(
            "Hide Inactive Per-class Rows", self.main_window, checkable=True
        )

        timeline_menu.addAction(mc_collapse_label_bar)
        timeline_menu.addAction(mc_collapse_combined_bar)
        timeline_menu.addAction(mc_collapse_per_class_bars)
        timeline_menu.addAction(mc_hide_per_class_rows)

        mc_collapse_label_bar.triggered.connect(self.handlers.on_mc_collapse_label_bar_changed)
        mc_collapse_combined_bar.triggered.connect(
            self.handlers.on_mc_collapse_combined_bar_changed
        )
        mc_collapse_per_class_bars.triggered.connect(
            self.handlers.on_mc_collapse_per_class_bars_changed
        )
        mc_hide_per_class_rows.triggered.connect(self.handlers.on_mc_hide_per_class_rows_changed)

        # Set defaults
        timeline_labels_preds.setChecked(True)
        timeline_selected_animal.setChecked(True)
        timeline_raw_predictions.setChecked(True)
        mc_collapse_per_class_bars.setChecked(True)

        # Disabled until multiclass + all-animals mode is active
        mc_collapse_label_bar.setEnabled(False)
        mc_collapse_combined_bar.setEnabled(False)
        mc_collapse_per_class_bars.setEnabled(False)
        mc_hide_per_class_rows.setEnabled(False)

        return {
            "timeline_labels_preds": timeline_labels_preds,
            "timeline_labels": timeline_labels,
            "timeline_preds": timeline_preds,
            "timeline_all_animals": timeline_all_animals,
            "timeline_selected_animal": timeline_selected_animal,
            "timeline_raw_predictions": timeline_raw_predictions,
            "timeline_postprocessed_predictions": timeline_postprocessed_predictions,
            "mc_collapse_label_bar": mc_collapse_label_bar,
            "mc_collapse_combined_bar": mc_collapse_combined_bar,
            "mc_collapse_per_class_bars": mc_collapse_per_class_bars,
            "mc_hide_per_class_rows": mc_hide_per_class_rows,
        }

    def _build_label_overlay_submenu(self, parent_menu: QtWidgets.QMenu) -> dict:
        """Build the Label Overlay submenu.

        Args:
            parent_menu: The parent menu to which the label overlay submenu will be added

        Returns:
            Dictionary of label overlay action references
        """
        label_overlay_menu = QtWidgets.QMenu("Label Overlay", self.main_window)
        parent_menu.addMenu(label_overlay_menu)

        label_overlay_group = QtGui.QActionGroup(self.main_window)
        label_overlay_group.setExclusive(True)

        label_overlay_none = QtGui.QAction(
            "No Overlay", self.main_window, checkable=True, checked=True
        )
        label_overlay_labels = QtGui.QAction("Labels", self.main_window, checkable=True)
        label_overlay_preds = QtGui.QAction("Predictions", self.main_window, checkable=True)
        label_overlay_both = QtGui.QAction(
            "Labels and Predictions", self.main_window, checkable=True
        )

        label_overlay_group.addAction(label_overlay_none)
        label_overlay_group.addAction(label_overlay_labels)
        label_overlay_group.addAction(label_overlay_preds)
        label_overlay_group.addAction(label_overlay_both)

        label_overlay_menu.addAction(label_overlay_none)
        label_overlay_menu.addAction(label_overlay_labels)
        label_overlay_menu.addAction(label_overlay_preds)
        label_overlay_menu.addAction(label_overlay_both)

        label_overlay_none.triggered.connect(self.handlers.on_label_overlay_mode_changed)
        label_overlay_labels.triggered.connect(self.handlers.on_label_overlay_mode_changed)
        label_overlay_preds.triggered.connect(self.handlers.on_label_overlay_mode_changed)
        label_overlay_both.triggered.connect(self.handlers.on_label_overlay_mode_changed)

        return {
            "label_overlay_none": label_overlay_none,
            "label_overlay_labels": label_overlay_labels,
            "label_overlay_preds": label_overlay_preds,
            "label_overlay_both": label_overlay_both,
        }

    def _build_segmentation_submenu(self, parent_menu: QtWidgets.QMenu) -> dict:
        """Build the Segmentation submenu.

        Holds the toggle for the segmentation overlay and the choice of how its contours
        are colored.

        Args:
            parent_menu: The parent menu to which the segmentation submenu will be added

        Returns:
            Dictionary of segmentation action references
        """
        segmentation_menu = QtWidgets.QMenu("Segmentation", self.main_window)
        parent_menu.addMenu(segmentation_menu)

        overlay_segmentation = QtGui.QAction("Show Segmentation", self.main_window)
        overlay_segmentation.setCheckable(True)
        overlay_segmentation.triggered.connect(self.handlers.set_segmentation_overlay_visibility)
        segmentation_menu.addAction(overlay_segmentation)

        segmentation_menu.addSeparator()

        color_group = QtGui.QActionGroup(self.main_window)
        color_group.setExclusive(True)

        color_identity = QtGui.QAction("Color by Identity", self.main_window, checkable=True)
        color_identity.setStatusTip("Draw the selected animal in red and all others in blue")
        color_prediction = QtGui.QAction("Color by Prediction", self.main_window, checkable=True)
        color_prediction.setStatusTip(
            "Color each animal by its prediction: orange behavior, blue not behavior, "
            "white no prediction"
        )

        color_group.addAction(color_identity)
        color_group.addAction(color_prediction)
        segmentation_menu.addAction(color_identity)
        segmentation_menu.addAction(color_prediction)

        if (
            self._central_widget.segmentation_color_mode
            == PlayerWidget.SegmentationColorMode.PREDICTION
        ):
            color_prediction.setChecked(True)
        else:
            color_identity.setChecked(True)

        color_identity.triggered.connect(
            lambda: setattr(
                self._central_widget,
                "segmentation_color_mode",
                PlayerWidget.SegmentationColorMode.IDENTITY,
            )
        )
        color_prediction.triggered.connect(
            lambda: setattr(
                self._central_widget,
                "segmentation_color_mode",
                PlayerWidget.SegmentationColorMode.PREDICTION,
            )
        )

        return {
            "overlay_segmentation": overlay_segmentation,
            "segmentation_color_identity": color_identity,
            "segmentation_color_prediction": color_prediction,
        }

    def _build_identity_overlay_submenu(self, parent_menu: QtWidgets.QMenu) -> dict:
        """Build the Identity Overlay submenu.

        Args:
            parent_menu: The parent menu to which the identity overlay submenu will be added

        Returns:
            Dictionary of identity overlay action references
        """
        identity_overlay_menu = QtWidgets.QMenu("Identity Overlay", self.main_window)
        parent_menu.addMenu(identity_overlay_menu)

        identity_overlay_group = QtGui.QActionGroup(self.main_window)
        identity_overlay_group.setExclusive(True)

        identity_overlay_centroid = QtGui.QAction("Centroid", self.main_window, checkable=True)
        identity_overlay_floating = QtGui.QAction("Floating", self.main_window, checkable=True)
        identity_overlay_minimal = QtGui.QAction("Minimalist", self.main_window, checkable=True)
        identity_overlay_bbox = QtGui.QAction("Bounding Box", self.main_window, checkable=True)

        identity_overlay_group.addAction(identity_overlay_centroid)
        identity_overlay_group.addAction(identity_overlay_floating)
        identity_overlay_group.addAction(identity_overlay_minimal)
        identity_overlay_group.addAction(identity_overlay_bbox)

        identity_overlay_menu.addAction(identity_overlay_centroid)
        identity_overlay_menu.addAction(identity_overlay_floating)
        identity_overlay_menu.addAction(identity_overlay_minimal)
        identity_overlay_menu.addAction(identity_overlay_bbox)

        # Set checked state based on current mode
        match self._central_widget.id_overlay_mode:
            case PlayerWidget.IdentityOverlayMode.CENTROID:
                identity_overlay_centroid.setChecked(True)
            case PlayerWidget.IdentityOverlayMode.FLOATING:
                identity_overlay_floating.setChecked(True)
            case PlayerWidget.IdentityOverlayMode.BBOX:
                identity_overlay_bbox.setChecked(True)
            case _:
                identity_overlay_minimal.setChecked(True)

        # Connect actions
        identity_overlay_centroid.triggered.connect(
            lambda: setattr(
                self._central_widget, "id_overlay_mode", PlayerWidget.IdentityOverlayMode.CENTROID
            )
        )
        identity_overlay_floating.triggered.connect(
            lambda: setattr(
                self._central_widget, "id_overlay_mode", PlayerWidget.IdentityOverlayMode.FLOATING
            )
        )
        identity_overlay_minimal.triggered.connect(
            lambda: setattr(
                self._central_widget, "id_overlay_mode", PlayerWidget.IdentityOverlayMode.MINIMAL
            )
        )
        identity_overlay_bbox.triggered.connect(
            lambda: setattr(
                self._central_widget, "id_overlay_mode", PlayerWidget.IdentityOverlayMode.BBOX
            )
        )

        return {
            "identity_overlay_centroid": identity_overlay_centroid,
            "identity_overlay_floating": identity_overlay_floating,
            "identity_overlay_minimal": identity_overlay_minimal,
            "identity_overlay_bbox": identity_overlay_bbox,
        }

    def _build_feature_menu(self, menu: QtWidgets.QMenu) -> dict:
        """Build the Features menu.

        Args:
            menu: The feature menu to populate

        Returns:
            Dictionary of feature menu action references
        """
        # CM Units
        enable_cm_units = QtGui.QAction("CM Units", self.main_window)
        enable_cm_units.setCheckable(True)
        enable_cm_units.triggered.connect(self.handlers.set_use_cm_units)
        menu.addAction(enable_cm_units)

        # Window features
        enable_window_features = QtGui.QAction("Enable Window Features", self.main_window)
        enable_window_features.setCheckable(True)
        enable_window_features.triggered.connect(self.handlers.set_window_features_enabled)
        menu.addAction(enable_window_features)

        # Signal features
        enable_fft_features = QtGui.QAction("Enable Signal Features", self.main_window)
        enable_fft_features.setCheckable(True)
        enable_fft_features.triggered.connect(self.handlers.set_fft_features_enabled)
        menu.addAction(enable_fft_features)

        # Social features
        enable_social_features = QtGui.QAction("Enable Social Features", self.main_window)
        enable_social_features.setCheckable(True)
        enable_social_features.triggered.connect(self.handlers.set_social_features_enabled)
        menu.addAction(enable_social_features)

        # Landmark features (static objects)
        enable_landmark_features = {}
        for landmark_name in LandmarkFeatureGroup.feature_map:
            landmark_action = QtGui.QAction(
                f"Enable {landmark_name.capitalize()} Features", self.main_window
            )
            landmark_action.setCheckable(True)
            # Use lambda to pass landmark_name explicitly instead of using sender()
            landmark_action.triggered.connect(
                lambda checked,
                name=landmark_name: self.handlers.set_static_object_features_enabled(checked, name)
            )
            menu.addAction(landmark_action)
            enable_landmark_features[landmark_name] = landmark_action

        # Segmentation features
        enable_segmentation_features = QtGui.QAction(
            "Enable Segmentation Features", self.main_window
        )
        enable_segmentation_features.setCheckable(True)
        enable_segmentation_features.triggered.connect(
            self.handlers.set_segmentation_features_enabled
        )
        menu.addAction(enable_segmentation_features)

        return {
            "enable_cm_units": enable_cm_units,
            "enable_window_features": enable_window_features,
            "enable_fft_features": enable_fft_features,
            "enable_social_features": enable_social_features,
            "enable_landmark_features": enable_landmark_features,
            "enable_segmentation_features": enable_segmentation_features,
        }

    def _build_window_menu(self, menu: QtWidgets.QMenu) -> None:
        """Build the Window menu.

        Args:
            menu: The window menu to populate
        """
        # Minimize action
        minimize_action = QtGui.QAction("Minimize", self.main_window)
        minimize_action.setShortcut(QtGui.QKeySequence("Ctrl+M"))
        minimize_action.triggered.connect(self.main_window.showMinimized)
        menu.addAction(minimize_action)

        # Zoom action
        zoom_action = QtGui.QAction("Zoom", self.main_window)
        zoom_action.triggered.connect(self.handlers.toggle_zoom)
        menu.addAction(zoom_action)

        # Bring All to Front action
        bring_all_to_front_action = QtGui.QAction("Bring All to Front", self.main_window)
        bring_all_to_front_action.triggered.connect(self.handlers.bring_all_windows_to_front)
        menu.addAction(bring_all_to_front_action)

        menu.addSeparator()

        # Dynamic window list updated when menu is shown
        menu.aboutToShow.connect(self.handlers.update_window_menu)

    def _add_global_shortcuts(self) -> None:
        """Add global shortcuts that aren't in menus."""
        # Select all action
        select_all_action = QtGui.QAction(self.main_window)
        select_all_action.setShortcut(QtGui.QKeySequence.StandardKey.SelectAll)
        select_all_action.triggered.connect(self.handlers.handle_select_all)
        self.main_window.addAction(select_all_action)

        select_bout_action = QtGui.QAction(self.main_window)
        select_bout_action.setShortcut(QtGui.QKeySequence("Ctrl+Shift+A"))
        select_bout_action.triggered.connect(self.handlers.handle_select_current_bout)
        self.main_window.addAction(select_bout_action)
