"""The Labels menu: who labels are attributed to, and AI proposals (ADR 0004).

- *Labeler Name…* sets the name labels made in JABS are attributed to. It is saved in a
  user file that ``jabs-cli`` reads too, so the GUI and the CLI agree.
- *Include Unconfirmed AI Labels in Training* chooses whether training, and the label
  counts that enable it, use AI labels no person has confirmed. It is off by default.
- *Accept AI Proposals in This Video* confirms every AI label in the open video: each
  becomes the labeler's label and keeps the agent's name.
- *Remove AI Proposals in This Video…* removes every unconfirmed AI label in it.
- *Migrate Labels to Format 2…* migrates a format 1 project.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6 import QtGui, QtWidgets

from jabs.io.labels import (
    TRAINING_FILTER,
    AgentPolicy,
    EditOp,
    Editor,
    EditResult,
    LabelDocument,
    LabelEdit,
    LabelFilter,
    TimelineAnnotation,
    read_labeler_name,
    resolve_editor_name,
    write_labeler_name,
)
from jabs.io.project import MigrationError, migrate_project

from ..dialogs import MessageDialog
from ..dialogs.progress_dialog import create_progress_dialog
from ..save_or_report import save_or_report

if TYPE_CHECKING:
    from .main_window import MainWindow

logger = logging.getLogger(__name__)

_AI_PROPOSALS = LabelFilter(agents=AgentPolicy.ONLY)


class LabelsMenu:
    """Builds the Labels menu and carries out its actions.

    Args:
        window: The main window.
    """

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        menu = window.menuBar().addMenu("Labels")
        self.labeler_name = self._action(menu, "Labeler Name\u2026", self._set_labeler_name)
        self.labeler_name.setEnabled(True)
        menu.addSeparator()
        self.include_ai = self._action(
            menu, "Include Unconfirmed AI Labels in Training", self._toggle_ai_labels
        )
        self.include_ai.setCheckable(True)
        menu.addSeparator()
        self.accept = self._action(menu, "Accept AI Proposals in This Video", self._accept)
        self.remove = self._action(menu, "Remove AI Proposals in This Video\u2026", self._remove)
        menu.addSeparator()
        self.migrate = self._action(menu, "Migrate Labels to Format 2\u2026", self._migrate)
        self.menu = menu
        menu.aboutToShow.connect(self.update_enabled)

    def _action(
        self, menu: QtWidgets.QMenu, text: str, slot: Callable[..., None]
    ) -> QtGui.QAction:
        """Add a disabled action."""
        action = QtGui.QAction(text, self._window)
        action.setEnabled(False)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def update_enabled(self) -> None:
        """Enable the actions that apply to the open project and video."""
        project = self._window._project
        format_2 = project is not None and not project.read_only and project.label_format == 2
        video_open = format_2 and self._window._central_widget.labels is not None
        self.include_ai.setEnabled(format_2)
        if project is not None:
            self.include_ai.setChecked(project.training_label_filter.accepts_everything)
        self.accept.setEnabled(video_open)
        self.remove.setEnabled(video_open)
        self.migrate.setEnabled(
            project is not None and not project.read_only and project.label_format == 1
        )

    def _set_labeler_name(self) -> None:
        """Ask for the labeler name, save it, and use it from now on."""
        current = read_labeler_name() or resolve_editor_name()
        name, ok = QtWidgets.QInputDialog.getText(
            self._window,
            "Labeler Name",
            "Name your labels are attributed to (leave empty to use your user name):",
            text=current,
        )
        if not ok:
            return
        name = name.strip()
        try:
            write_labeler_name(name or None)
            editor = Editor(name or resolve_editor_name())
        except (ValueError, OSError) as e:
            MessageDialog.error(self._window, "Labeler Name", message="Not saved.", details=str(e))
            return
        project = self._window._project
        if project is not None:
            project.editor = editor
            labels = self._window._central_widget.labels
            if labels is not None:
                labels.editor = editor
            self._window._show_labeler()

    def _toggle_ai_labels(self, checked: bool) -> None:
        """Include or leave out unconfirmed AI labels in training and its label counts."""
        project = self._window._project
        if project is None:
            return
        project.training_label_filter = LabelFilter() if checked else TRAINING_FILTER
        central = self._window._central_widget
        central.refresh_label_counts()
        # BALE's scores and the Bout Visualizer's come from models that use the filter
        central.labels_modified.emit()

    def _change_open_video(
        self, change: Callable[[LabelDocument], EditResult], description: str, annotations: int
    ) -> None:
        """Change the open video's labels, save them, and show the result.

        Args:
            change: Changes the labels.
            description: What the user chose, for the status bar.
            annotations: How many timeline annotations it changes.
        """
        central = self._window._central_widget
        result = central.change_open_labels(change)
        if result is None:
            return
        self._window.display_status_message(
            f"{description}: {result.frames_changed} frame(s) and {annotations} timeline "
            "annotation(s) changed",
            5000,
        )

    def _proposed_annotations(self) -> list[TimelineAnnotation]:
        """Return the open video's timeline annotations that no person has confirmed."""
        labels = self._window._central_widget.labels
        if labels is None:
            return []
        return labels.document.annotations(label_filter=_AI_PROPOSALS)

    def _accept(self) -> None:
        """Confirm every AI label and timeline annotation in the open video as the labeler's."""
        editor = self._window._project.editor
        annotations = self._proposed_annotations()

        def change(document: LabelDocument) -> EditResult:
            edits = [
                LabelEdit(EditOp.CONFIRM, run.behavior, run.identity, run.start, run.end)
                for run in document.runs()
                if run.editor.is_agent
            ]
            for annotation in annotations:
                document.confirm_annotation(annotation.id, editor)
            return document.apply(edits, editor) if edits else EditResult()

        self._change_open_video(change, "Accepted AI proposals", len(annotations))

    def _remove(self) -> None:
        """Remove the open video's unconfirmed AI labels and annotations, after asking."""
        annotations = len(self._proposed_annotations())
        if not MessageDialog.confirm(
            self._window,
            title="Remove AI Proposals",
            message="Remove every AI label and AI timeline annotation in this video that no "
            "person has confirmed?",
            details="The labels' frames are marked as cleared by you. The video has "
            f"{annotations} such timeline annotation(s), including notes JABS tools made, "
            "which are deleted without a record. What people made, and AI proposals someone "
            "confirmed, are kept.",
        ):
            return
        editor = self._window._project.editor
        self._change_open_video(
            lambda document: document.remove_where(_AI_PROPOSALS, editor),
            "Removed AI proposals",
            annotations,
        )

    def _migrate(self) -> None:
        """Migrate the open project to label format 2, after asking, and open it again."""
        project = self._window._project
        if project is None or project.label_format != 1:
            return
        if not MessageDialog.confirm(
            self._window,
            title="Migrate Labels",
            message="Migrate this project's labels to label format 2, which records who made "
            "each label?",
            details="Earlier versions of JABS will no longer open the project. The format 1 "
            "files are moved into jabs/archive, not deleted.",
            accept_text="Migrate",
            reject_text="Cancel",
        ):
            return
        self.migrate_and_reopen()

    def migrate_and_reopen(self) -> None:
        """Migrate the open project to label format 2, report it, and open it again."""
        project = self._window._project
        if project is None:
            return
        # the migration converts the label files, so they must have the last changes
        central = self._window._central_widget
        if not save_or_report(self._window, central.save_unsaved_labels):
            return
        # a progress dialog, as JABS shows for other long steps; an override cursor
        # crashed in Qt's cocoa plugin when set from this slot
        progress = create_progress_dialog(self._window, "Migrating labels\u2026", 0)
        progress.show()
        QtWidgets.QApplication.processEvents()

        def report(done: int, total: int) -> None:
            progress.setMaximum(total)
            progress.setValue(done)
            QtWidgets.QApplication.processEvents()

        try:
            result = migrate_project(project.project_paths, progress=report)
        except (MigrationError, OSError) as e:
            logger.error("Unable to migrate labels", exc_info=True)
            if not project.project_paths.labels_dir.exists():
                MessageDialog.error(
                    self._window, "Migration Failed", message="Not migrated.", details=str(e)
                )
                return
            # past the point of no return: this session can't save labels any more, and
            # opening the project finishes the migration
            MessageDialog.warning(
                self._window,
                "Migration Not Finished",
                message="The labels are converted, but the last steps of the migration failed. "
                "JABS opens the project again now, which finishes them.",
                details=str(e),
            )
            self._window.open_project(str(project.project_paths.project_dir))
            return
        finally:
            progress.close()
            progress.deleteLater()
        MessageDialog.information(
            self._window,
            "Labels Migrated",
            message=f"Migrated the labels of {len(result.reports)} video(s) to label format 2.",
            details="\n".join(result.messages()) or None,
        )
        self._window.open_project(str(project.project_paths.project_dir))
