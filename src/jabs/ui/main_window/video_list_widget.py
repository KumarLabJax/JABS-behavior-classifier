import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from jabs.behavior_search import SearchHit
from jabs.project import VideoFeatureCacheStatus
from jabs.ui.dialogs.message_dialog import MessageDialog
from jabs.ui.dialogs.video_info_dialog import VideoInfoDialog
from jabs.ui.save_settings import save_settings

logger = logging.getLogger(__name__)

# Item data role storing whether a video is excluded from training (bool).
# Kept separate from the displayed text so it survives text changes (e.g. search
# hit-count annotations) and drives the row's dimmed/italic styling.
_EXCLUDED_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1

# Item data role storing why a video's pose file is unusable (str), or None when it is
# usable. An unusable row is disabled, with the reason as its tooltip.
_UNUSABLE_ROLE = QtCore.Qt.ItemDataRole.UserRole + 2


@dataclass(frozen=True)
class VideoRow:
    """How one video is listed.

    Attributes:
        name: Video filename.
        excluded: Whether the video is excluded from training.
        unusable_reason: Why the video's pose file is unusable, or None when usable.
    """

    name: str
    excluded: bool
    unusable_reason: str | None

    @property
    def usable(self) -> bool:
        """Whether the video can be selected and loaded."""
        return self.unusable_reason is None

    @property
    def tooltip(self) -> str | None:
        """Tooltip for an unusable row, None for a usable one."""
        if self.unusable_reason is None:
            return None
        return f"Pose file unusable: {self.unusable_reason}"


def video_rows(
    videos: list[str], unusable: Mapping[str, str], is_excluded: Callable[[str], bool]
) -> list[VideoRow]:
    """Describe the rows of the video list.

    Args:
        videos: Video filenames, in project order.
        unusable: Videos whose pose file is unusable, mapped to the reason.
        is_excluded: Returns whether a video is excluded from training.

    Returns:
        One row per video, in the same order.
    """
    return [VideoRow(video, bool(is_excluded(video)), unusable.get(video)) for video in videos]


class _VideoListWidget(QtWidgets.QListWidget):
    """QListView that has been modified to not allow deselecting current selection without selecting a new row"""

    class HighlightTextDelegate(QtWidgets.QStyledItemDelegate):
        """Custom item delegate that highlights the background and text color for selected items.

        Changes the default highlighting of the selected item in the list, ensuring selected video name is
        clearly visible by drawing its text with the highlighted text color.
        """

        def paint(
            self,
            painter: QtGui.QPainter,
            option: QtWidgets.QStyleOptionViewItem,
            index: QtCore.QModelIndex,
        ):
            """Paints the row text with selection highlighting and exclusion styling.

            Selected rows fill the background with the highlight color and draw the
            text in the highlighted text color. Videos excluded from training are
            drawn dimmed (disabled text color) and italic, both when selected and
            unselected, so the state is always visible.

            Args:
                painter: The QPainter object used for drawing.
                option: The style options for the item.
                index: The model index of the item being painted.
            """
            excluded = bool(index.data(_EXCLUDED_ROLE))
            selected = bool(option.state & QtWidgets.QStyle.StateFlag.State_Selected)  # type: ignore[attr-defined]

            # default rendering handles the common (unselected, included) case
            if not selected and not excluded:
                super().paint(painter, option, index)
                return

            painter.save()
            if selected:
                painter.fillRect(  # type: ignore[attr-defined]
                    option.rect, option.palette.color(QtGui.QPalette.ColorRole.Highlight)
                )

            font = QtGui.QFont(option.font)  # type: ignore[attr-defined]
            if excluded:
                font.setItalic(True)
            painter.setFont(font)
            painter.setPen(self._text_pen_color(option.palette, selected, excluded))

            text = index.data(QtCore.Qt.ItemDataRole.DisplayRole)
            rect = option.rect.adjusted(4, 0, -4, 0)  # type: ignore[attr-defined]
            painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignVCenter, text)
            painter.restore()

        @staticmethod
        def _text_pen_color(
            palette: QtGui.QPalette, selected: bool, excluded: bool
        ) -> QtGui.QColor:
            """Choose the text color for a row given its selected/excluded state.

            Excluded rows use the palette's *disabled* color so they read as dimmed
            on both the normal and highlight backgrounds (preserving the visual cue
            even when the row is selected).

            Args:
                palette: The widget palette to source colors from.
                selected: Whether the row is selected (highlight background).
                excluded: Whether the video is excluded from training.

            Returns:
                The pen color to draw the row text with.
            """
            if selected:
                # dim the highlighted text for excluded rows; otherwise the
                # standard highlighted text color
                group = (
                    QtGui.QPalette.ColorGroup.Disabled
                    if excluded
                    else QtGui.QPalette.ColorGroup.Active
                )
                return palette.color(group, QtGui.QPalette.ColorRole.HighlightedText)
            # only excluded rows reach here while unselected; dim with disabled text
            return palette.color(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setSortingEnabled(True)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setItemDelegate(self.HighlightTextDelegate(self))

        # don't take focus otherwise up/down arrows will change video
        # when the user is intending to skip forward/back frames
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)

        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Override to prevent right-clicks from changing the selection.

        We use right mouse click to open a context menu, we don't want that to
        change the selection.
        """
        if event.button() == QtCore.Qt.MouseButton.RightButton:
            return

        # left clicks get the default event handler, which will change selection
        super().mousePressEvent(event)

    def selectionCommand(self, index, event=None):
        """Override to prevent deselection of the current row."""
        if self.selectedIndexes() and self.selectedIndexes()[0].row() == index.row():
            return QtCore.QItemSelectionModel.SelectionFlag.NoUpdate
        return super().selectionCommand(index, event)


class VideoListDockWidget(QtWidgets.QDockWidget):
    """dock for listing video files associated with the project.

    Uses a debounce timer to delay video loading when rapidly switching videos
    with , and . keys, preventing race conditions from out-of-order signal processing.
    """

    selectionChanged = QtCore.Signal(str)
    # Emitted when the user chooses "Classify Video" for a video (its filename).
    classify_video_requested = QtCore.Signal(str)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle("Project Videos")
        self._project = None
        self._suppress_selection_event = False
        self._pending_selection = None  # Track the pending video selection
        # whether a trained classifier is ready to classify a single video;
        # kept in sync by the main window and gates the context-menu action
        self._classify_available = False

        # Debounce timer to delay video loading when rapidly switching videos
        self._debounce_timer = QtCore.QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(150)  # 150ms delay
        self._debounce_timer.timeout.connect(self._emit_pending_selection)

        self._video_filter_box = QtWidgets.QLineEdit(self)
        self._video_filter_box.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self._video_filter_box.setClearButtonEnabled(True)
        self._video_filter_box.setPlaceholderText("Filter videos...")
        self._file_list = _VideoListWidget(self)

        container = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._video_filter_box)
        layout.addWidget(self._file_list)
        self.setWidget(container)

        self._file_list.currentItemChanged.connect(self._selection_changed)
        self._video_filter_box.textChanged.connect(self._filter_list)
        self._file_list.customContextMenuRequested.connect(self._show_context_menu)

    def _selection_changed(self, current, _):
        """Handle video selection change with debouncing.

        When rapidly switching videos, this cancels pending video loads and
        delays the selectionChanged signal emission to prevent race conditions.
        """
        if self._suppress_selection_event or not current:
            return
        if current.data(_UNUSABLE_ROLE) is not None:
            # an unusable video has no pose to load
            return

        # Store the pending selection.
        self._pending_selection = current.data(QtCore.Qt.ItemDataRole.UserRole)

        # Cancel any pending timer and start a new one
        # This ensures only the final video in a rapid sequence gets loaded
        self._debounce_timer.stop()
        self._debounce_timer.start()

    def _emit_pending_selection(self):
        """Emit the pending selection signal after the debounce timer expires."""
        if self._pending_selection is not None:
            self.selectionChanged.emit(self._pending_selection)
            self._pending_selection = None

    def _filter_list(self, text):
        """Filter the video list based on the text entered in the filter box."""
        text = text.strip().lower()
        current_item = self._file_list.currentItem()
        for i in range(self._file_list.count()):
            item = self._file_list.item(i)
            is_hidden = text not in item.text().lower()

            # if the current item is being filtered out, deselect it to
            # avoid Qt accessibility error messages in the console. A current
            # item that still matches the filter keeps its selection, so typing
            # in the filter box does not cost the user their place in the list.
            if is_hidden and item == current_item:
                # suppress selection event to avoid updating the UI -- the current
                # video will still be displayed in the player widget until the user selects a new one
                self._suppress_selection_event = True
                self._file_list.setCurrentItem(None)  # type: ignore
                self._suppress_selection_event = False

            item.setHidden(is_hidden)

    def _show_context_menu(self, pos: QtCore.QPoint) -> None:
        """Show a context menu for the item under the cursor.

        Args:
            pos: The position of the right-click in widget coordinates.
        """
        item = self._file_list.itemAt(pos)
        if item is None:
            return

        video_name = item.data(QtCore.Qt.ItemDataRole.UserRole)

        # create and show the context menu at the mouse position
        menu = QtWidgets.QMenu(self)
        get_info_action = menu.addAction("Get Info")
        copy_video_name_action = menu.addAction("Copy Video Name")
        menu.addSeparator()
        classify_action = menu.addAction("Classify Video")

        # only offer single-video classification when a trained classifier is ready,
        # and never for a video whose pose file is unusable
        classify_action.setEnabled(
            self._project is not None
            and self._classify_available
            and item.data(_UNUSABLE_ROLE) is None
        )
        exclude_action = menu.addAction("Exclude from Training")
        exclude_action.setCheckable(True)
        exclude_action.setChecked(bool(item.data(_EXCLUDED_ROLE)))
        exclude_action.setEnabled(self._project is not None)
        action = menu.exec(self._file_list.mapToGlobal(pos))

        if action == get_info_action:
            self._show_video_info(video_name)
        elif action == copy_video_name_action:
            QtWidgets.QApplication.clipboard().setText(video_name)
        elif action == classify_action:
            self.classify_video_requested.emit(video_name)
        elif action == exclude_action:
            self._set_video_excluded(item, video_name, exclude_action.isChecked())

    def _set_video_excluded(self, item, video_name: str, excluded: bool) -> None:
        """Persist a video's training-exclusion state and refresh its row styling.

        Args:
            item: The list item for the video.
            video_name: The video filename key used in the project.
            excluded: True to exclude the video from training, False to include it.
        """
        if self._project is None:
            return
        settings_manager = self._project.settings_manager
        if not save_settings(
            self, lambda: settings_manager.set_video_excluded(video_name, excluded)
        ):
            return
        item.setData(_EXCLUDED_ROLE, excluded)
        # repaint the row to reflect the new dimmed/italic styling
        self._file_list.viewport().update()

    def refresh_excluded(self) -> None:
        """Show which videos are excluded now, after another program changed it."""
        if self._project is None:
            return
        for i in range(self._file_list.count()):
            item = self._file_list.item(i)
            video_name = item.data(QtCore.Qt.ItemDataRole.UserRole)
            item.setData(
                _EXCLUDED_ROLE, self._project.settings_manager.is_video_excluded(video_name)
            )
        self._file_list.viewport().update()

    def _show_video_info(self, video_name: str) -> None:
        """Open the VideoInfoDialog for the given video.

        Args:
            video_name: The video filename key used in the project.
        """
        if self._project is None:
            return
        video_path = self._project.video_manager.video_path(video_name)
        identity_count = self._project.video_manager.get_video_identity_count(video_name)
        try:
            pose_path = self._project.video_manager.get_cached_pose_path(video_name)
        except ValueError:
            MessageDialog.error(self, "No pose file found for this video.")
            return
        dialog = VideoInfoDialog(
            video_path,
            pose_path,
            identity_count=identity_count,
            feature_cache_status=self._feature_cache_status(video_name),
            parent=self,
        )
        dialog.exec()

    def _feature_cache_status(self, video_name: str) -> VideoFeatureCacheStatus | None:
        """Return up-to-date feature cache status for one video.

        The project keeps the results of the background scan performed when it was
        opened, but those can be out of date by the time the user asks for a
        video's info (features may have been computed, or the cache cleared,
        since then). Re-scanning a single video only reads a few small metadata
        files, so it is done on demand to keep the displayed information accurate.

        Args:
            video_name: The video filename key used in the project.

        Returns:
            The video's cache status, or ``None`` if it could not be determined.
        """
        if self._project is None:
            return None
        try:
            return self._project.refresh_feature_cache_status(video_name)
        except OSError:
            logger.warning("Could not scan feature cache for %s", video_name, exc_info=True)
            return self._project.feature_cache_status.get(video_name)

    def set_classify_available(self, available: bool) -> None:
        """Set whether the "Classify Video" context-menu action is available.

        Args:
            available: True if a trained classifier is ready to classify a video.
        """
        self._classify_available = available

    def set_project(self, project):
        """Fill the list with the project's videos and select the first usable one."""
        self._suppress_selection_event = True
        self._project = project
        self._file_list.clear()
        self._suppress_selection_event = False
        self._video_filter_box.clear()

        rows = video_rows(
            self._project.video_manager.videos,
            self._project.unusable_videos,
            self._project.settings_manager.is_video_excluded,
        )
        for row in rows:
            item = QtWidgets.QListWidgetItem(row.name)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, row.name)
            item.setData(_EXCLUDED_ROLE, row.excluded)
            item.setData(_UNUSABLE_ROLE, row.unusable_reason)
            if not row.usable:
                item.setFlags(
                    item.flags()
                    & ~QtCore.Qt.ItemFlag.ItemIsEnabled
                    & ~QtCore.Qt.ItemFlag.ItemIsSelectable
                )
                item.setToolTip(row.tooltip)
            self._file_list.addItem(item)

        # select the first usable video; with none, nothing is loaded
        for i in range(self._file_list.count()):
            if self._is_selectable(self._file_list.item(i)):
                self._file_list.setCurrentRow(i)
                break

    @staticmethod
    def _is_selectable(item: QtWidgets.QListWidgetItem) -> bool:
        """Return whether a row can become the current video: visible and usable."""
        return not item.isHidden() and item.data(_UNUSABLE_ROLE) is None

    def select_video(self, key, suppress_event: bool = False):
        """
        Select the video in the list whose UserRole data matches `key`.

        If silence_event is True, suppress the selectionChanged signal.

        Args:
            key: The key to match against the UserRole data of the list items.
            suppress_event: If True, suppress the selectionChanged signal during selection.
        """
        self._suppress_selection_event = suppress_event
        try:
            for i in range(self._file_list.count()):
                item = self._file_list.item(i)
                if item.data(QtCore.Qt.ItemDataRole.UserRole) == key:
                    self._file_list.setCurrentItem(item)
                    break
        finally:
            self._suppress_selection_event = False

    def show_search_results(self, search_results: list[SearchHit]):
        """Update the video list with search results.

        This will cause a hit count indicator to appear to the
        right of each video in the list having at least one hit.

        Args:
            search_results: A list of SearchHit objects
        """
        count_map = {}
        for hit in search_results:
            count_map[hit.file] = count_map.get(hit.file, 0) + 1

        for i in range(self._file_list.count()):
            item = self._file_list.item(i)
            video = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if video in count_map:
                item.setText(f"{video} ({count_map[video]})")
            else:
                item.setText(video)

    def select_previous_video(self) -> None:
        """Select the previous visible video in the list, if possible.

        Skips over hidden and unusable items to find the last selectable item
        before the current selection.
        """
        count = self._file_list.count()
        if count == 0:
            return
        current_row = self._file_list.currentRow()
        # Search backwards for the previous visible item
        for i in range(current_row - 1, -1, -1):
            item = self._file_list.item(i)
            if self._is_selectable(item):
                self._file_list.setCurrentRow(i)
                break

    def select_next_video(self) -> None:
        """Select the next visible video in the list, if possible.

        Skips over hidden and unusable items to find the next selectable item
        after the current selection.
        """
        count = self._file_list.count()
        if count == 0:
            return
        current_row = self._file_list.currentRow()
        # Search forwards for the next visible item
        for i in range(current_row + 1, count):
            item = self._file_list.item(i)
            if self._is_selectable(item):
                self._file_list.setCurrentRow(i)
                break
