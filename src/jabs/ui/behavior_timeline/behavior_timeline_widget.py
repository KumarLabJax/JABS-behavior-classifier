from __future__ import annotations

import time
from contextlib import suppress
from enum import IntEnum

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QEvent, QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from jabs.behavior_search import (
    BehaviorSearchQuery,
    LabelBehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    SearchHit,
    TimelineAnnotationSearchQuery,
)
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.core.pose_protocol import PoseLike
from jabs.project.timeline_annotations import TimelineAnnotations

from ..colors import (
    BACKGROUND_COLOR,
    NOT_BEHAVIOR_COLOR,
    build_multiclass_color_lut,
    make_behavior_color_map,
)
from .frame_ruler_widget import FrameRulerWidget
from .track_widgets import LabelTrackWidget, PredictionTrackWidget
from .track_widgets.annotation_marks import extract_annotation_marks
from .track_widgets.label_detail_bar import LabelDetailBar
from .track_widgets.label_overview_bar import LabelOverviewBar
from .track_widgets.per_class_prediction_track_widget import (
    PerClassPredictionTrackWidget,
)
from .video_annotation_strip import VideoAnnotationStripWidget

# Timeline bars that map a double-click to a frame to seek to.
_SEEK_BARS = (LabelOverviewBar, LabelDetailBar)


class _BehaviorLegendWidget(QWidget):
    """Horizontal strip showing a color swatch and name for each behavior class.

    Displayed above the per-identity timeline rows in multi-class mode to help
    readers identify which color corresponds to which behavior.  Always includes a
    "None" entry (blue) as the first item, matching the None prediction row.

    Args:
        behavior_names: Ordered list of behavior names to display.
        color_map: Mapping from behavior name to ``QColor``.
        *args: Additional positional arguments for QWidget.
        **kwargs: Additional keyword arguments for QWidget.
    """

    _SWATCH_SIZE = 14

    def __init__(
        self,
        behavior_names: list[str],
        color_map: dict[str, QColor],
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)
        # "None" / background class always comes first
        entries: list[tuple[str, QColor]] = [("None", NOT_BEHAVIOR_COLOR)] + [
            (name, color_map[name]) for name in behavior_names
        ]
        for name, color in entries:
            swatch = QLabel()
            swatch.setFixedSize(self._SWATCH_SIZE, self._SWATCH_SIZE)
            swatch.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #666;")
            layout.addWidget(swatch)
            layout.addWidget(QLabel(name))
        layout.addStretch()


class _IdentitySelectorWidget(QWidget):
    """Horizontal strip underneath the ethogram for selecting the active animal (`[0, 1, 2, ...]`).

    Displays a clickable monochrome pill button for each identity in the pose
    file so users can switch animals with a single click or via number keys
    ``0, 1, 2, 3, ...`` without introducing colored squares that could be
    confused with behavior class swatches.
    """

    identity_selected = Signal(int)

    def __init__(
        self,
        identity_display_names: list[str],
        active_identity: int | None = 0,
        *args: object,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._display_names: list[str] = list(identity_display_names)
        self._active_identity: int | None = active_identity
        self._buttons: dict[int, QPushButton] = {}

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        title_label = QLabel("Animal:")
        title_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(title_label)

        for idx, _display_name in enumerate(self._display_names):
            btn = QPushButton()
            btn.setFlat(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(
                lambda checked=False, ident_idx=idx: self.identity_selected.emit(ident_idx)
            )
            self._buttons[idx] = btn
            layout.addWidget(btn)

        layout.addStretch()
        self.set_active_identity(active_identity)

    @staticmethod
    def _format_animal_label(idx: int, display_name: str) -> str:
        """Return a readable animal label matching JABS identity indexing."""
        if display_name == str(idx):
            return f"Animal {display_name}"
        return display_name

    def set_active_identity(self, active_identity: int | None) -> None:
        """Update which animal button is highlighted as active (monochrome pill)."""
        self._active_identity = active_identity
        for idx, display_name in enumerate(self._display_names):
            is_active = idx == active_identity
            btn = self._buttons.get(idx)
            if btn is not None:
                hotkey = str(idx) if idx < 10 else None
                key_suffix = f" [{hotkey}]" if hotkey is not None else ""
                prefix = "* " if is_active else ""
                label_text = self._format_animal_label(idx, display_name)
                btn.setText(f"{prefix}{label_text}{key_suffix}")
                btn.setToolTip(
                    f"Click or press [{hotkey}] to select {label_text}"
                    if hotkey is not None
                    else f"Click to select {label_text}"
                )
                if is_active:
                    btn.setStyleSheet(
                        "QPushButton { padding: 1px 6px; border: 1.5px solid #888888; "
                        "border-radius: 3px; font-weight: bold; }"
                    )
                else:
                    btn.setStyleSheet("QPushButton { padding: 1px 6px; font-weight: normal; }")


class BehaviorTimelineWidget(QWidget):
    """A widget that manages and displays multiple LabelTrackWidgets, one for each identity.

    This widget allows toggling between showing all identities or only the active one,
    manages selection transfer between identities, and forwards label and frame updates
    to its child widgets. It is designed for use in multi-identity labeling interfaces,
    such as behavioral video annotation tools.

    In multi-class mode (set via :meth:`set_classifier_mode`), each identity displays a
    multi-color combined label bar and one :class:`PredictionTrackWidget` per behavior
    class.  In binary mode the original single-behavior view is retained.

    Properties:
        num_identities (int): Number of identities to display.
        num_frames (int): Number of frames in the video.
        framerate (int): Framerate of the video.
        active_identity_index (int): Index of the currently active identity.
        show_only_active_identity (bool): Whether to display only the active identity.
    """

    class ViewMode(IntEnum):
        """Enum for view modes of the widget."""

        LABELS_AND_PREDICTIONS = 0
        LABELS = 1
        PREDICTIONS = 2

    class IdentityMode(IntEnum):
        """Enum for identity modes of the widget."""

        ALL = 0
        ACTIVE = 1

    identity_selected = Signal(int)
    frame_seek_requested = Signal(int)
    annotation_clicked = Signal(dict)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self._active_identity_index: int | None = None
        self._selection_starting_frame: int | None = None
        self._selection_ending_frame: int | None = None
        self._view_mode = self.ViewMode.LABELS_AND_PREDICTIONS
        self._identity_mode = self.IdentityMode.ACTIVE
        self._num_identities = 0
        self._num_frames = 0
        self._framerate = 0
        self._label_overview_widgets: list[LabelTrackWidget] = []
        self._combined_prediction_widgets: list[PredictionTrackWidget | None] = []
        self._prediction_overview_widgets: list[list[PredictionTrackWidget]] = []
        self._per_class_separators: list[QFrame | None] = []
        self._identity_frames: list[QFrame] = []
        self._widget_to_identity_index: dict[QObject, int] = {}
        # (frame, time.monotonic()) under a press that made another animal active
        self._switch_press: tuple[int, float] | None = None
        self._identity_selector_widget: _IdentitySelectorWidget | None = None
        self._timeline_annotations: TimelineAnnotations | None = None
        self._video_annotation_strip = VideoAnnotationStripWidget(self)
        self._video_annotation_strip.annotation_clicked.connect(self.annotation_clicked)
        self._video_annotation_strip.hide()
        self._frame_labels = FrameRulerWidget(self)
        self._frame_labels.frame_seek_requested.connect(self._on_seek_requested)
        self._pose: PoseLike | None = None

        self._classifier_mode: ClassifierMode = ClassifierMode.BINARY
        self._behavior_names: list[str] = []
        self._behavior_color_map: dict[str, QColor] = {}
        self._multiclass_color_lut: npt.NDArray[np.uint8] | None = None
        self._legend_widget: _BehaviorLegendWidget | None = None
        self._collapse_inactive_label_bar: bool = False
        self._collapse_inactive_combined_bar: bool = False
        self._collapse_inactive_per_class_bars: bool = True
        self._hide_inactive_per_class_widgets: bool = False

        self._layout: QVBoxLayout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        # handle palette changes
        app = QApplication.instance()
        if app and hasattr(app, "paletteChanged"):
            app.paletteChanged.connect(self._on_palette_changed)

    def _label_overview_widget_factory(self, parent) -> LabelTrackWidget:
        """Factory method to create a label overview widget."""
        widget = LabelTrackWidget(parent, compact=self._identity_mode == self.IdentityMode.ALL)
        widget.num_frames = self.num_frames
        widget.framerate = self.framerate
        widget.frame_seek_requested.connect(self._on_seek_requested)
        widget.annotation_clicked.connect(self.annotation_clicked)
        return widget

    def _prediction_overview_widget_factory(self, parent) -> PredictionTrackWidget:
        """Factory method to create a prediction overview widget."""
        widget = PredictionTrackWidget(
            parent, compact=self._identity_mode == self.IdentityMode.ALL
        )
        widget.num_frames = self.num_frames
        widget.framerate = self.framerate
        widget.frame_seek_requested.connect(self._on_seek_requested)
        return widget

    @property
    def view_mode(self) -> ViewMode:
        """Get the current view mode."""
        return self._view_mode

    @view_mode.setter
    def view_mode(self, value: ViewMode) -> None:
        """Set the view mode and update the layout accordingly."""
        if value != self._view_mode:
            self._view_mode = value
            self._update_widget_visibility()

    @property
    def identity_mode(self) -> IdentityMode:
        """Get the current identity mode."""
        return self._identity_mode

    @identity_mode.setter
    def identity_mode(self, value: IdentityMode) -> None:
        """Set the identity mode and update the layout accordingly."""
        if value != self._identity_mode:
            self._identity_mode = value
            self._update_widget_visibility()

    @property
    def collapse_inactive_label_bar(self) -> bool:
        """Whether the manual-label detail bar is collapsed for non-active identities.

        Only has a visual effect in multi-class + all-animals mode.
        """
        return self._collapse_inactive_label_bar

    @collapse_inactive_label_bar.setter
    def collapse_inactive_label_bar(self, value: bool) -> None:
        """Set whether non-active identity label bars are collapsed in all-animals mode."""
        if value != self._collapse_inactive_label_bar:
            self._collapse_inactive_label_bar = value
            self._update_widget_visibility()

    @property
    def collapse_inactive_combined_bar(self) -> bool:
        """Whether the combined argmax prediction bar is collapsed for non-active identities.

        Only has a visual effect in multi-class + all-animals mode.
        """
        return self._collapse_inactive_combined_bar

    @collapse_inactive_combined_bar.setter
    def collapse_inactive_combined_bar(self, value: bool) -> None:
        """Set whether non-active combined prediction bars are collapsed in all-animals mode."""
        if value != self._collapse_inactive_combined_bar:
            self._collapse_inactive_combined_bar = value
            self._update_widget_visibility()

    @property
    def collapse_inactive_per_class_bars(self) -> bool:
        """Whether per-class prediction detail bars are collapsed for non-active identities.

        Only has a visual effect in multi-class + all-animals mode.
        """
        return self._collapse_inactive_per_class_bars

    @collapse_inactive_per_class_bars.setter
    def collapse_inactive_per_class_bars(self, value: bool) -> None:
        """Set whether non-active per-class prediction bars are collapsed in all-animals mode."""
        if value != self._collapse_inactive_per_class_bars:
            self._collapse_inactive_per_class_bars = value
            self._update_widget_visibility()

    @property
    def hide_inactive_per_class_widgets(self) -> bool:
        """Whether per-class prediction rows are hidden entirely for non-active identities.

        When ``True``, non-active identities show no per-class bars at all (neither
        the overview strip nor the detail bar), leaving only the label and combined
        prediction rows visible.  Only has a visual effect in multi-class + all-animals
        mode.
        """
        return self._hide_inactive_per_class_widgets

    @hide_inactive_per_class_widgets.setter
    def hide_inactive_per_class_widgets(self, value: bool) -> None:
        """Set whether per-class rows are hidden for non-active identities."""
        if value != self._hide_inactive_per_class_widgets:
            self._hide_inactive_per_class_widgets = value
            self._update_widget_visibility()

    @property
    def pose(self) -> PoseLike | None:
        """Get the PoseLike object used by the label overview widgets."""
        return self._pose

    @pose.setter
    def pose(self, pose_est: PoseLike) -> None:
        """Set the PoseLike object used by the label overview widgets.

        Args:
            pose_est: PoseLike object to set.
        """
        self._pose = pose_est
        self._num_identities = pose_est.num_identities
        self._num_frames = pose_est.num_frames
        self._reset_layout()

    @property
    def multiclass_color_lut(self) -> npt.NDArray[np.uint8] | None:
        """Return the multiclass color LUT, or None when in binary mode."""
        return self._multiclass_color_lut

    @property
    def behavior_names(self) -> list[str]:
        """Return the behaviors the timeline is laid out for."""
        return list(self._behavior_names)

    @property
    def behavior_color_map(self) -> dict[str, QColor]:
        """Return a copy of the behavior→color map (empty in binary mode)."""
        return dict(self._behavior_color_map)

    def set_classifier_mode(self, mode: ClassifierMode, behavior_names: list[str]) -> None:
        """Set the classifier mode and rebuild the layout for multi-class or binary display.

        In multi-class mode, each identity gets one :class:`PredictionTrackWidget` per
        behavior class, a multi-color label bar, and a behavior legend widget is added
        above the identity rows.  In binary mode the original single-widget view is used.

        Args:
            mode: The classifier mode (``BINARY`` or ``MULTICLASS``).
            behavior_names: Ordered list of project behavior names. Must not include the
                reserved ``"None"`` behavior.
        """
        self._classifier_mode = mode
        self._behavior_names = list(behavior_names)
        if mode == ClassifierMode.MULTICLASS and behavior_names:
            self._behavior_color_map = make_behavior_color_map(behavior_names)
            self._multiclass_color_lut = build_multiclass_color_lut(
                behavior_names, self._behavior_color_map
            )
        else:
            self._behavior_color_map = {}
            self._multiclass_color_lut = None
        self._reset_layout()

    def _build_none_lut(self) -> npt.NDArray[np.uint8]:
        """Build a 3-entry binary color LUT for the None/background prediction row.

        Returns:
            RGBA array of shape ``(3, 4)`` where index 0 = no pose (gray),
            index 1 = not None class (gray), index 2 = None class predicted (blue).
        """
        return np.array(
            [
                BACKGROUND_COLOR.getRgb(),
                BACKGROUND_COLOR.getRgb(),
                NOT_BEHAVIOR_COLOR.getRgb(),
            ],
            dtype=np.uint8,
        )

    def _build_class_lut(self, behavior_name: str) -> npt.NDArray[np.uint8]:
        """Build a 3-entry binary color LUT for a single behavior class prediction row.

        Args:
            behavior_name: Name of the behavior class.

        Returns:
            RGBA array of shape ``(3, 4)`` where index 0 = no pose (gray),
            index 1 = not this class (gray), index 2 = this class (behavior color).
        """
        color = self._behavior_color_map[behavior_name]
        return np.array(
            [
                BACKGROUND_COLOR.getRgb(),
                BACKGROUND_COLOR.getRgb(),
                color.getRgb(),
            ],
            dtype=np.uint8,
        )

    def _reset_layout(self) -> None:
        """Recreate the layout and child widgets for all identities.

        Removes existing frames and overview widgets, then creates new frames,
        label overview widgets, and prediction overview widgets for each identity.
        Updates the internal lists and layout, and sets the active identity index.

        This method is called when the number of identities changes or when the
        classifier mode changes.
        """
        # Remove old widgets and frames
        self._clear_identity_click_targets()
        for frame in self._identity_frames:
            self._layout.removeWidget(frame)
            frame.setParent(None)
            frame.deleteLater()
        if self._legend_widget is not None:
            self._layout.removeWidget(self._legend_widget)
            self._legend_widget.setParent(None)
            self._legend_widget.deleteLater()
            self._legend_widget = None
        if self._identity_selector_widget is not None:
            self._layout.removeWidget(self._identity_selector_widget)
            self._identity_selector_widget.setParent(None)
            self._identity_selector_widget.deleteLater()
            self._identity_selector_widget = None
        self._layout.removeWidget(self._video_annotation_strip)
        self._layout.removeWidget(self._frame_labels)
        self._label_overview_widgets = []
        self._combined_prediction_widgets = []
        self._prediction_overview_widgets = []
        self._per_class_separators = []
        self._identity_frames = []
        identity_display_names: list[str] = []

        # Build the legend widget in multi-class mode
        if self._classifier_mode == ClassifierMode.MULTICLASS and self._behavior_names:
            self._legend_widget = _BehaviorLegendWidget(
                self._behavior_names, self._behavior_color_map, self
            )
            self._layout.addWidget(self._legend_widget)

        # Create new frames and widgets
        for identity_index in range(self._num_identities):
            if self._pose:
                identity_display_name = self._pose.identity_index_to_display(identity_index)
            else:
                identity_display_name = str(identity_index)
            identity_display_names.append(identity_display_name)

            frame = QFrame(self)
            frame.setFrameShape(QFrame.Shape.NoFrame)
            frame.setStyleSheet("QFrame {border: none; padding: 2px;}")
            vbox = QVBoxLayout(frame)
            vbox.setContentsMargins(0, 0, 0, 0)
            vbox.setSpacing(4)

            label_widget = self._label_overview_widget_factory(frame)
            label_widget.setVisible(False)

            if (
                self._classifier_mode == ClassifierMode.MULTICLASS
                and self._behavior_names
                and self._multiclass_color_lut is not None
            ):
                label_widget.set_color_lut(self._multiclass_color_lut)
                # Combined argmax prediction bar: uses the full multiclass color LUT
                combined_pw = self._prediction_overview_widget_factory(frame)
                combined_pw.set_color_lut(self._multiclass_color_lut)
                combined_pw.setVisible(False)
                # Per-class detail bars (collapsible): None row first, then behaviors.
                # Always compact; use PerClassPredictionTrackWidget so the detail bar
                # renders behavior color at probability-based alpha (no "not this class" gray).
                prediction_widgets: list[PredictionTrackWidget] = []
                none_pw = PerClassPredictionTrackWidget(frame, compact=True)
                none_pw.num_frames = self.num_frames
                none_pw.framerate = self.framerate
                none_pw.set_color_lut(self._build_none_lut())
                none_pw.setVisible(False)
                none_pw.frame_seek_requested.connect(self._on_seek_requested)
                prediction_widgets.append(none_pw)
                for behavior_name in self._behavior_names:
                    pw = PerClassPredictionTrackWidget(frame, compact=True)
                    pw.num_frames = self.num_frames
                    pw.framerate = self.framerate
                    pw.set_color_lut(self._build_class_lut(behavior_name))
                    pw.setVisible(False)
                    pw.frame_seek_requested.connect(self._on_seek_requested)
                    prediction_widgets.append(pw)
            else:
                combined_pw = None
                pw = self._prediction_overview_widget_factory(frame)
                pw.setVisible(False)
                prediction_widgets = [pw]

            header_row = QHBoxLayout()
            header_row.setContentsMargins(0, 0, 0, 0)
            header_label = _IdentitySelectorWidget._format_animal_label(
                identity_index, identity_display_name
            )
            header_btn = QPushButton(
                f"{header_label} [{identity_index}]:"
                if identity_index < 10
                else f"{header_label}:"
            )
            header_btn.setFlat(True)
            header_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            header_btn.setStyleSheet(
                "QPushButton { text-align: left; padding: 0px 2px; font-weight: bold; }"
            )
            header_btn.clicked.connect(
                lambda checked=False, ident_idx=identity_index: self.identity_selected.emit(
                    ident_idx
                )
            )
            header_row.addWidget(header_btn)
            header_row.addStretch()
            vbox.addLayout(header_row)
            vbox.addWidget(label_widget)
            if combined_pw is not None:
                vbox.addWidget(combined_pw)
            if prediction_widgets and combined_pw is not None:
                separator = QFrame(frame)
                separator.setFrameShape(QFrame.Shape.HLine)
                separator.setFrameShadow(QFrame.Shadow.Sunken)
                separator.setContentsMargins(0, 2, 0, 0)
                vbox.addWidget(separator)
            else:
                separator = None
            for pw in prediction_widgets:
                vbox.addWidget(pw)

            self._label_overview_widgets.append(label_widget)
            self._combined_prediction_widgets.append(combined_pw)
            self._prediction_overview_widgets.append(prediction_widgets)
            self._per_class_separators.append(separator)
            self._identity_frames.append(frame)
            self._register_identity_click_targets(frame, identity_index)
            self._layout.addWidget(frame)

        if self._num_identities > 0:
            self._active_identity_index = 0
        else:
            self._active_identity_index = None
        self._update_frame_border()

        self._video_annotation_strip.set_num_frames(self._num_frames)
        self._frame_labels.set_num_frames(self._num_frames)
        self._apply_timeline_annotations()
        self._layout.addWidget(self._frame_labels)
        if identity_display_names:
            self._identity_selector_widget = _IdentitySelectorWidget(
                identity_display_names,
                active_identity=self._active_identity_index,
                parent=self,
            )
            self._identity_selector_widget.identity_selected.connect(self.identity_selected)
            self._layout.addWidget(self._identity_selector_widget)
        self._update_widget_visibility()

    def _set_active_frame_border(self, active_index: int | None = None) -> None:
        """Update the visual border for the active identity frame.

        Highlights the QFrame corresponding to the active identity by applying a border style,
        and removes the border from all other frames. If `active_index` is not provided,
        uses the current active identity index.

        Args:
            active_index: Optional index of the frame to highlight. If None, uses the current active identity.
                If active_index does not match any identity, no border is applied. (we pass -1 to clear all
                borders)
        """
        accent_color = self._get_accent_color()
        active_index = self._active_identity_index if active_index is None else active_index
        for i, frame in enumerate(self._identity_frames):
            if i == active_index:
                frame.setStyleSheet(
                    f"QFrame > QWidget {{border: none;}} QFrame {{border: 2px solid {accent_color}; border-radius: 8px; padding: 2px;}}"
                )
            else:
                frame.setStyleSheet(
                    "QFrame > QWidget {border: none;} QFrame {border: 2px solid transparent; border-radius: 8px; padding: 2px;}"
                )

    @staticmethod
    def _get_accent_color() -> str:
        """Get the accent color from the application palette."""
        palette = QApplication.palette()
        return palette.color(palette.ColorRole.Accent).name()

    @property
    def num_frames(self) -> int:
        """Get the number of frames."""
        return self._num_frames

    @property
    def framerate(self) -> int:
        """Get the framerate."""
        return self._framerate

    @framerate.setter
    def framerate(self, value: int) -> None:
        """Set the framerate."""
        self._framerate = value

    @property
    def active_identity_index(self) -> int | None:
        """Get the index of the active identity."""
        return self._active_identity_index

    @active_identity_index.setter
    def active_identity_index(self, value: int | None) -> None:
        """Set the index of the currently active identity.

        In addition to setting the active identity index, this method also handles the case where
        the selection is active. It clears the selection on the old active widget and transfers it to
        the new active widget. The method also updates the frame border and visibility of the widgets
        depending on the current identity and view modes.
        """
        if value != self._active_identity_index:
            old_index = self._active_identity_index
            selection_frame = self._selection_starting_frame

            # Clear selection on old active widget if selection is active
            if (
                old_index is not None
                and selection_frame is not None
                and 0 <= old_index < len(self._label_overview_widgets)
            ):
                self._label_overview_widgets[old_index].clear_selection()

            self._active_identity_index = value

            # Transfer selection to new active widget if selection is active
            if (
                selection_frame is not None
                and self._active_identity_index is not None
                and 0 <= self._active_identity_index < len(self._label_overview_widgets)
            ):
                self._label_overview_widgets[self._active_identity_index].start_selection(
                    selection_frame,
                    self._selection_ending_frame,
                )

            # Set active state or frame border depending on display mode
            if self._identity_mode == self.IdentityMode.ALL:
                self._set_active_frame_border()
            if self._identity_selector_widget is not None:
                self._identity_selector_widget.set_active_identity(self._active_identity_index)

            self._update_widget_visibility()

    def _clear_identity_click_targets(self) -> None:
        """Remove installed click event filters before rebuilding identity frames."""
        for widget in self._widget_to_identity_index:
            with suppress(RuntimeError):
                widget.removeEventFilter(self)
        self._widget_to_identity_index = {}

    def _register_identity_click_targets(
        self,
        root_widget: QWidget,
        identity_index: int,
    ) -> None:
        """Install left-click event filter on an identity frame to catch row & track clicks.

        Child label and prediction track widgets do not consume mouse presses, so Qt
        propagates their clicks once to ``root_widget``; filtering only ``root_widget``
        prevents duplicate ``identity_selected`` emissions per click.
        """
        self._widget_to_identity_index[root_widget] = identity_index
        root_widget.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Emit ``identity_selected`` when left-clicking anywhere on an animal row in ALL mode.

        Ignored while a label selection is in progress so a click on another
        animal's row does not transfer the active selection to that animal.

        A left double-click that reaches the row, because no timeline bar under the second
        press handled it, seeks to the frame under the first press if that press made
        another animal active (see :meth:`_remember_switch_press`).
        """
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
            and self._identity_mode == self.IdentityMode.ALL
            and self._selection_starting_frame is None
        ):
            ident_idx = self._widget_to_identity_index.get(watched)
            if ident_idx is not None:
                if ident_idx != self._active_identity_index:
                    self._remember_switch_press(watched, event)
                self.identity_selected.emit(ident_idx)
        elif (
            event.type() == QEvent.Type.MouseButtonDblClick
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
        ):
            frame = self._take_switch_press_frame()
            if frame is not None:
                self._cancel_pending_annotation_clicks()
                self.frame_seek_requested.emit(frame)
        return super().eventFilter(watched, event)

    def _remember_switch_press(self, root: QObject, event: QMouseEvent) -> None:
        """Record the frame under a press that is about to make another animal active.

        Making an animal active can expand its bars, which moves different widgets under
        the cursor before the second press of a double-click arrives. That press can then
        land on a bar with a different frame mapping, so a double-click seeks to the frame
        the first press was aimed at instead.

        Args:
            root: The animal's row widget, which the press propagated to.
            event: The press, with its position in ``root``'s coordinates.
        """
        self._switch_press = None
        if not isinstance(root, QWidget):
            return
        position = event.position()
        bar = root.childAt(position.toPoint())
        while bar is not None and bar is not root and not isinstance(bar, _SEEK_BARS):
            bar = bar.parentWidget()
        if not isinstance(bar, _SEEK_BARS):
            return
        frame = bar.frame_at_x(bar.mapFrom(root, position).x())
        if frame is not None:
            self._switch_press = (frame, time.monotonic())

    def _take_switch_press_frame(self) -> int | None:
        """Return and clear the frame from :meth:`_remember_switch_press`.

        Returns:
            The recorded frame, or None if there is none or the press was longer ago than
            the double-click interval.
        """
        pressed, self._switch_press = self._switch_press, None
        if pressed is None:
            return None
        frame, pressed_at = pressed
        if time.monotonic() - pressed_at > QApplication.doubleClickInterval() / 1000:
            return None
        return frame

    def _cancel_pending_annotation_clicks(self) -> None:
        """Cancel any queued single-click annotation timers across animal label tracks."""
        for widget in self._label_overview_widgets:
            widget.cancel_pending_annotation_click()

    @Slot(int)
    def _on_seek_requested(self, frame: int) -> None:
        """Forward a double-click seek from a timeline bar or the frame ruler.

        If the double-click's first press made another animal active, the seek uses the
        frame under that press rather than ``frame`` (see :meth:`_remember_switch_press`).

        Args:
            frame: The frame the double-clicked widget mapped the click to.
        """
        pressed_frame = self._take_switch_press_frame()
        self._cancel_pending_annotation_clicks()
        self.frame_seek_requested.emit(frame if pressed_frame is None else pressed_frame)

    def _update_frame_border(self):
        """Update the frame border for the active identity."""
        if self._identity_mode == self.IdentityMode.ALL:
            self._set_active_frame_border()
        else:
            self._set_active_frame_border(-1)

    def _update_widget_visibility(self) -> None:
        """Rebuild the layout to show only the widgets appropriate for the current modes."""
        # Remove all widgets from the layout
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    widget.hide()

        # Legend goes first in multi-class mode
        if self._legend_widget is not None:
            self._layout.addWidget(self._legend_widget)
            self._legend_widget.show()

        # Add only the widgets needed for the current mode
        if self._identity_mode == self.IdentityMode.ALL:
            for i, frame in enumerate(self._identity_frames):
                self._layout.addWidget(frame)
                frame.show()
                self._set_widget_visibility(
                    self._label_overview_widgets[i],
                    self._combined_prediction_widgets[i],
                    self._prediction_overview_widgets[i],
                    self._per_class_separators[i],
                    is_active=(i == self._active_identity_index),
                )
                self._label_overview_widgets[i].compact = True
                if self._combined_prediction_widgets[i] is not None:
                    self._combined_prediction_widgets[i].compact = True  # type: ignore[union-attr]
                for pw in self._prediction_overview_widgets[i]:
                    pw.compact = True
        elif (
            self._identity_mode == self.IdentityMode.ACTIVE
            and self._active_identity_index is not None
        ):
            idx = self._active_identity_index
            frame = self._identity_frames[idx]
            self._layout.addWidget(frame)
            frame.show()
            self._set_widget_visibility(
                self._label_overview_widgets[idx],
                self._combined_prediction_widgets[idx],
                self._prediction_overview_widgets[idx],
                self._per_class_separators[idx],
                is_active=True,
            )
            self._label_overview_widgets[idx].compact = False
            if self._combined_prediction_widgets[idx] is not None:
                self._combined_prediction_widgets[idx].compact = False  # type: ignore[union-attr]
                # Multi-class per-class bars are always compact regardless of identity mode.
            else:
                # Binary mode: the single prediction bar lives in the per-class list.
                for pw in self._prediction_overview_widgets[idx]:
                    pw.compact = False

        # Add whole-video annotation strip (when present), FrameRulerWidget, and animal selector
        ref_bar = self._first_visible_detail_bar()
        self._video_annotation_strip.set_reference_bar(ref_bar)
        if self._video_annotation_strip.has_annotations() and self._num_frames > 0:
            self._layout.addWidget(self._video_annotation_strip)
            self._video_annotation_strip.show()
        else:
            self._video_annotation_strip.hide()
        self._layout.addWidget(self._frame_labels)
        self._frame_labels.show()
        self._frame_labels.set_reference_bar(ref_bar)
        if self._identity_selector_widget is not None:
            self._identity_selector_widget.set_active_identity(self._active_identity_index)
            self._layout.addWidget(self._identity_selector_widget)
            self._identity_selector_widget.show()
        self._update_frame_border()

    def _first_visible_detail_bar(self) -> QWidget | None:
        """Return the first detail bar shown in the current layout, if any."""
        for frame, label_widget, combined_widget, pred_widgets in zip(
            self._identity_frames,
            self._label_overview_widgets,
            self._combined_prediction_widgets,
            self._prediction_overview_widgets,
            strict=True,
        ):
            if not frame.isVisibleTo(self):
                continue
            for track_widget in (label_widget, combined_widget, *pred_widgets):
                if track_widget is not None and track_widget.detail_bar.isVisibleTo(self):
                    return track_widget.detail_bar
        return None

    def _set_widget_visibility(
        self,
        label_widget: LabelTrackWidget,
        combined_widget: PredictionTrackWidget | None,
        prediction_widgets: list[PredictionTrackWidget],
        separator: QFrame | None = None,
        is_active: bool = True,
    ) -> None:
        """Set the visibility of label and prediction widgets based on the current view mode.

        Shows or hides the provided widgets according to the selected view mode (labels
        only, predictions only, or both).  In multi-class + all-animals mode the combined
        prediction bar is always fully expanded while the per-class detail bars are
        optionally collapsed on non-active identities.

        Args:
            label_widget: The LabelTrackWidget to show or hide.
            combined_widget: The combined argmax PredictionTrackWidget, or ``None`` in
                binary mode.
            prediction_widgets: The per-class PredictionTrackWidgets to show or hide.
            separator: Optional horizontal line separating the combined bar from the
                per-class bars; shown whenever the per-class bars are shown.
            is_active: Whether this identity is the active one (used for layout compaction).
        """
        show_labels = self._view_mode in (
            self.ViewMode.LABELS_AND_PREDICTIONS,
            self.ViewMode.LABELS,
        )
        show_preds = self._view_mode in (
            self.ViewMode.LABELS_AND_PREDICTIONS,
            self.ViewMode.PREDICTIONS,
        )
        label_widget.setVisible(show_labels)
        if combined_widget is not None:
            combined_widget.setVisible(show_preds)

        # In multi-class + all-animals mode, per-class rows can be hidden entirely for
        # non-active identities, or selectively collapsed via the detail-bar flags.
        hide_per_class = (
            self._classifier_mode == ClassifierMode.MULTICLASS
            and self._identity_mode == self.IdentityMode.ALL
            and not is_active
            and self._hide_inactive_per_class_widgets
        )
        show_per_class = show_preds and not hide_per_class
        if separator is not None:
            separator.setVisible(show_per_class)
        for pw in prediction_widgets:
            pw.setVisible(show_per_class)

        # In multi-class + all-animals mode, optionally collapse detail bars on non-active
        # identities independently for each bar type.
        if (
            self._classifier_mode == ClassifierMode.MULTICLASS
            and self._identity_mode == self.IdentityMode.ALL
        ):
            label_widget.set_detail_bar_visible(is_active or not self._collapse_inactive_label_bar)
            if combined_widget is not None:
                combined_widget.set_detail_bar_visible(
                    is_active or not self._collapse_inactive_combined_bar
                )
            for pw in prediction_widgets:
                pw.set_detail_bar_visible(is_active or not self._collapse_inactive_per_class_bars)

    @Slot(int)
    def set_current_frame(self, current_frame: int) -> None:
        """Forward current frame to all LabelTrackWidgets and PredictionTrackWidgets."""
        for label_widget, combined_widget, pred_widgets in zip(
            self._label_overview_widgets,
            self._combined_prediction_widgets,
            self._prediction_overview_widgets,
            strict=True,
        ):
            label_widget.set_current_frame(current_frame)
            if combined_widget is not None:
                combined_widget.set_current_frame(current_frame)
            for pw in pred_widgets:
                pw.set_current_frame(current_frame)
        self._video_annotation_strip.set_current_frame(current_frame)
        self._frame_labels.set_current_frame(current_frame)

    def set_labels(
        self,
        labels_list: list[npt.NDArray[np.int16]],
        masks_list: list[np.ndarray],
    ) -> None:
        """Set labels for all LabelTrackWidgets.

        ``labels_list`` must contain pre-normalized LUT-index arrays.  Callers
        are responsible for converting raw ``TrackLabels`` or multi-class arrays
        before passing.

        Args:
            labels_list: List of class-index arrays, one per identity.
            masks_list: List of identity mask arrays, one per identity.
        """
        if len(labels_list) != self._num_identities:
            raise ValueError(
                f"Number of label arrays in labels_list ({len(labels_list)}) "
                f"does not match number of identities ({self._num_identities})."
            )
        if len(masks_list) != self._num_identities:
            raise ValueError(
                f"Number of mask arrays in masks_list ({len(masks_list)}) "
                f"does not match number of identities ({self._num_identities})."
            )

        for i, widget in enumerate(self._label_overview_widgets):
            labels = labels_list[i]
            mask = masks_list[i]

            # need to set the number of frames and framerate on the child widgets because they were zero when they
            # were created. Now that data has been loaded, they can be set to the correct values.
            widget.num_frames = self.num_frames
            widget.framerate = self.framerate

            widget.set_labels(labels, mask)

    def set_predictions(
        self,
        predictions_list: list[list[npt.NDArray[np.int16]]],
        probabilities_list: list[list[npt.NDArray[np.floating]]],
    ) -> None:
        """Set predictions for all PredictionTrackWidgets.

        In binary mode, each inner list contains exactly one array.  In multi-class mode,
        each inner list contains one array per behavior class, matching the number of
        PredictionTrackWidgets created by :meth:`set_classifier_mode`.

        Args:
            predictions_list: Nested list of class-index arrays, shape
                ``(n_identities, n_classes_per_identity)``, each element ``(n_frames,)``.
            probabilities_list: Nested list of per-frame confidence arrays, matching
                ``predictions_list`` in shape.
        """
        if len(predictions_list) != self._num_identities:
            raise ValueError(
                f"Number of prediction arrays ({len(predictions_list)}) "
                f"does not match number of identities ({self._num_identities})."
            )
        if len(probabilities_list) != self._num_identities:
            raise ValueError(
                f"Number of probability arrays ({len(probabilities_list)}) "
                f"does not match number of identities ({self._num_identities})."
            )
        for i, pred_widgets in enumerate(self._prediction_overview_widgets):
            n_expected = len(pred_widgets)
            if len(predictions_list[i]) != n_expected:
                raise ValueError(
                    f"Identity {i}: expected {n_expected} prediction arrays, "
                    f"got {len(predictions_list[i])}."
                )
            if len(probabilities_list[i]) != n_expected:
                raise ValueError(
                    f"Identity {i}: expected {n_expected} probability arrays, "
                    f"got {len(probabilities_list[i])}."
                )

        for i, pred_widgets in enumerate(self._prediction_overview_widgets):
            for j, widget in enumerate(pred_widgets):
                widget.num_frames = self.num_frames
                widget.framerate = self.framerate
                widget.set_labels(predictions_list[i][j], probabilities_list[i][j])

            combined_widget = self._combined_prediction_widgets[i]
            if combined_widget is not None:
                combined_pred, combined_prob = self._compute_combined_prediction(
                    predictions_list[i], probabilities_list[i]
                )
                combined_widget.num_frames = self.num_frames
                combined_widget.framerate = self.framerate
                combined_widget.set_labels(combined_pred, combined_prob)

    def set_search_results(
        self, behavior_search_query: BehaviorSearchQuery | None, search_results: list[SearchHit]
    ) -> None:
        """Set search results for timelines.

        Args:
            behavior_search_query: The BehaviorSearchQuery used to obtain the search results.
            search_results: List of SearchHit objects containing search results.
        """
        for i, label_overview_widget in enumerate(self._label_overview_widgets):
            curr_search_results: list[SearchHit] = []
            match behavior_search_query:
                case LabelBehaviorSearchQuery() | TimelineAnnotationSearchQuery():
                    for hit in search_results:
                        if hit.identity is None or hit.identity == str(i):
                            curr_search_results.append(hit)

            label_overview_widget.set_search_results(curr_search_results)

        for i, pred_widgets in enumerate(self._prediction_overview_widgets):
            curr_search_results = []
            match behavior_search_query:
                case PredictionBehaviorSearchQuery() | TimelineAnnotationSearchQuery():
                    for hit in search_results:
                        if hit.identity is None or hit.identity == str(i):
                            curr_search_results.append(hit)
            combined_widget = self._combined_prediction_widgets[i]
            if combined_widget is None:
                for pw in pred_widgets:
                    pw.set_search_results(curr_search_results)
                continue
            combined_widget.set_search_results(curr_search_results)
            # each of the other rows is for one class, so it only shows that class's hits,
            # and annotations, which have no behavior
            class_names = [MULTICLASS_NONE_BEHAVIOR, *self._behavior_names]
            for class_name, pw in zip(class_names, pred_widgets, strict=True):
                pw.set_search_results(
                    [hit for hit in curr_search_results if hit.behavior in (None, class_name)]
                )

    def start_selection(self, starting_frame: int, ending_frame: int | None = None) -> None:
        """Start a selection from the given frame(s) on the active identity's widget.

        Records the starting frame and initiates selection mode on the currently active identity.
        If `ending_frame` is provided, it sets the selection range to include that frame as well.
        If `ending_frame` is None, the selection continues to the current frame.

        Args:
            starting_frame: The frame index where the selection begins.
            ending_frame: Optional; the frame index where the selection ends. If None,
                selection continues to current frame.
        """
        if self._active_identity_index is not None:
            self._selection_starting_frame = starting_frame
            self._selection_ending_frame = ending_frame
            self._label_overview_widgets[self._active_identity_index].start_selection(
                starting_frame,
                ending_frame,
            )
            self._label_overview_widgets[self._active_identity_index].update()

    def clear_selection(self) -> None:
        """Clear the current selection on the active identity's widget.

        Exits selection mode and resets the selection starting frame.
        """
        if self._active_identity_index is not None:
            self._label_overview_widgets[self._active_identity_index].clear_selection()
            self._selection_starting_frame = None
            self._selection_ending_frame = None
            self._label_overview_widgets[self._active_identity_index].update_labels()

    def set_timeline_annotations(self, annotations: TimelineAnnotations | None) -> None:
        """Display per-animal and whole-video timeline annotations on the timeline.

        Args:
            annotations: Active video's ``TimelineAnnotations`` container, or ``None`` to clear.
        """
        was_strip_visible = self._video_annotation_strip.isVisibleTo(self)
        self._timeline_annotations = annotations
        self._apply_timeline_annotations()
        should_show_strip = self._video_annotation_strip.has_annotations() and self._num_frames > 0
        if was_strip_visible != should_show_strip:
            self._update_widget_visibility()

    def _apply_timeline_annotations(self) -> None:
        """Distribute normalized annotation marks to animal tracks and the whole-video strip."""
        for i, label_widget in enumerate(self._label_overview_widgets):
            label_widget.set_annotations(
                extract_annotation_marks(self._timeline_annotations, identity=i)
            )
        self._video_annotation_strip.set_annotations(
            extract_annotation_marks(self._timeline_annotations, identity=None)
        )

    def reset(self) -> None:
        """Reset all child widgets to their initial state.

        Clears all internal data and resets the state of label and prediction overview widgets.
        """
        self._timeline_annotations = None
        self._video_annotation_strip.reset()
        self._video_annotation_strip.hide()
        for widget in self._label_overview_widgets:
            widget.reset()
        for combined_widget in self._combined_prediction_widgets:
            if combined_widget is not None:
                combined_widget.reset()
        for pred_widgets in self._prediction_overview_widgets:
            for widget in pred_widgets:
                widget.reset()

    @staticmethod
    def _compute_combined_prediction(
        per_class_preds: list[npt.NDArray[np.int16]],
        per_class_probs: list[npt.NDArray[np.floating]],
    ) -> tuple[npt.NDArray[np.int16], npt.NDArray[np.floating]]:
        """Derive a combined argmax prediction array from per-class binary arrays.

        For each frame finds the class whose prediction == 2 (this class predicted)
        and maps it to the multiclass LUT index (class 0 → LUT index 1, class k → k+1).
        Frames where no class is predicted (no pose) remain at LUT index 0.

        Args:
            per_class_preds: Per-class binary arrays (0=no pose, 1=not this class, 2=this
                class), ordered as [None/background, behavior 0, behavior 1, ...].
            per_class_probs: Per-class probability arrays, same order.

        Returns:
            Tuple of (combined LUT-index array, combined probability array).
        """
        n_frames = per_class_preds[0].shape[0]
        combined_pred = np.zeros(n_frames, dtype=np.int16)
        combined_prob = np.zeros(n_frames, dtype=np.float32)
        for class_idx, (pred, prob) in enumerate(
            zip(per_class_preds, per_class_probs, strict=True)
        ):
            winner_mask = pred == 2
            combined_pred[winner_mask] = class_idx + 1
            combined_prob[winner_mask] = prob[winner_mask]
        return combined_pred, combined_prob

    def _on_palette_changed(self) -> None:
        """Handle required updates if app palette changes."""
        self._update_frame_border()
