from __future__ import annotations

import html
import logging
import unicodedata
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qt_material_icons import MaterialIcon

from jabs.project.timeline_annotations import extract_hashtags, is_valid_tag, iter_hashtag_spans
from jabs.ui.util import find_central_widget

from .annotation_edit_dialog import AnnotationEditDialog

if TYPE_CHECKING:
    from ..main_window.central_widget import CentralWidget

logger = logging.getLogger(__name__)

# Swatch size constant for color display
SWATCH_SIZE = 20


def _tag_link_html(tag: str, display_text: str) -> str:
    """Return an escaped HTML anchor linking ``display_text`` to a JABS tag search."""
    href = f"tag:{quote(tag, safe='')}"
    return f'<a href="{href}">{html.escape(display_text)}</a>'


def format_description_with_hashtag_links(description: object) -> str:
    """Render plain description text as HTML with valid inline ``#hashtags`` linked.

    Uses :func:`jabs.project.timeline_annotations.iter_hashtag_spans` as the single
    source of truth for token boundaries and validation; all surrounding prose is
    HTML-escaped. Non-string values (e.g. numbers from externally written JSON) are
    safely coerced to escaped plain text.

    Args:
        description: Optional free-text annotation description.

    Returns:
        HTML string safe for ``QLabel`` rich-text display.
    """
    if description is None or description == "":
        return ""
    if not isinstance(description, str):
        return html.escape(str(description))
    normalized = unicodedata.normalize("NFC", description)
    parts: list[str] = []
    cursor = 0
    for start, end, normalized_tag in iter_hashtag_spans(normalized):
        parts.append(html.escape(normalized[cursor:start]))
        parts.append(_tag_link_html(normalized_tag, normalized[start:end]))
        cursor = end
    parts.append(html.escape(normalized[cursor:]))
    return "".join(parts).replace("\n", "<br>")


def _collect_extra_tags(
    annotation_data: Mapping[str, Any],
    primary_tag: str,
    description_text: object,
) -> list[str]:
    """Return valid clickable tags from ``hashtags``/``extras`` not in header or description."""
    shown_tags = {primary_tag.lower()} if primary_tag else set()
    if isinstance(description_text, str):
        shown_tags.update(extract_hashtags(description_text))

    raw_sources: list[object] = []
    top_hashtags = annotation_data.get("hashtags")
    if isinstance(top_hashtags, list | tuple):
        raw_sources.extend(top_hashtags)
    extras = annotation_data.get("extras")
    if isinstance(extras, Mapping):
        extras_hashtags = extras.get("hashtags")
        if isinstance(extras_hashtags, list | tuple):
            raw_sources.extend(extras_hashtags)

    extra_tags: list[str] = []
    for raw_tag in raw_sources:
        if isinstance(raw_tag, str):
            cleaned = raw_tag.strip().lstrip("#").strip().lower()
            if (
                cleaned
                and is_valid_tag(cleaned)
                and cleaned not in shown_tags
                and cleaned not in extra_tags
            ):
                extra_tags.append(cleaned)
    return extra_tags


class AnnotationInfoDialog(QDialog):
    """Dialog to display detailed information about an annotation.

    Clicking the primary tag or any inline ``#hashtag`` launches a project-wide
    timeline annotation search for that tag.

    Args:
        annotation_data (dict): Dictionary containing annotation details.
        parent (QWidget | None): Parent widget for the dialog.
    """

    #: Emitted with the clicked tag name (without leading ``#``) when a tag link is activated.
    tag_search_requested = Signal(str)

    def __init__(self, annotation_data: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annotation Details")
        self.setMinimumWidth(400)
        layout = QVBoxLayout(self)

        primary_tag = str(annotation_data.get("tag") or "").strip()
        tag_html = f"<b>{_tag_link_html(primary_tag, primary_tag)}</b>" if primary_tag else ""
        tag_label = QLabel(tag_html)
        tag_label.setTextFormat(Qt.TextFormat.RichText)
        tag_label.setOpenExternalLinks(False)
        tag_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        tag_label.setStyleSheet("font-size: 16pt;")
        if primary_tag:
            tag_label.setToolTip(f"Click to search project for #{primary_tag}")
        tag_label.linkActivated.connect(self._on_tag_link_activated)
        layout.addWidget(tag_label)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.addRow("Start Frame:", QLabel(str(annotation_data.get("start", ""))))
        form.addRow("End Frame:", QLabel(str(annotation_data.get("end", ""))))

        if annotation_data.get("display_identity") is not None:
            form.addRow("Identity:", QLabel(str(annotation_data["display_identity"])))

        # color: show swatch with the annotation color
        color = annotation_data["color"]
        color_row_widget = QWidget()
        color_row_layout = QHBoxLayout(color_row_widget)
        color_row_layout.setContentsMargins(0, 0, 0, 0)
        color_swatch = QLabel()
        pixmap = QPixmap(SWATCH_SIZE, SWATCH_SIZE)
        pixmap.fill(QColor(color))
        color_swatch.setPixmap(pixmap)
        color_row_layout.addWidget(color_swatch)
        color_row_layout.addStretch(1)
        form.addRow("Color:", color_row_widget)

        # description (with clickable inline #hashtags)
        raw_description = annotation_data.get("description")
        description_label = QLabel(format_description_with_hashtag_links(raw_description))
        description_label.setTextFormat(Qt.TextFormat.RichText)
        description_label.setOpenExternalLinks(False)
        description_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        description_label.setWordWrap(True)
        description_label.linkActivated.connect(self._on_tag_link_activated)
        form.addRow("Description:", description_label)

        extra_tags = _collect_extra_tags(annotation_data, primary_tag, raw_description)
        if extra_tags:
            tags_html = " ".join(_tag_link_html(t, f"#{t}") for t in extra_tags)
            tags_label = QLabel(tags_html)
            tags_label.setTextFormat(Qt.TextFormat.RichText)
            tags_label.setOpenExternalLinks(False)
            tags_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            tags_label.setWordWrap(True)
            tags_label.linkActivated.connect(self._on_tag_link_activated)
            form.addRow("Tags:", tags_label)

        layout.addLayout(form)

        # buttons
        button_row = QHBoxLayout()
        button_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        edit_button = QToolButton()
        edit_button.setIcon(MaterialIcon("edit"))
        edit_button.setIconSize(QSize(24, 24))
        edit_button.setToolTip("Edit this annotation")
        edit_button.setStyleSheet("""
                QToolButton {
                    border-radius: 6px;
                    background-color: transparent;
                    padding: 4px;
                }
                QToolButton:hover {
                    background-color: rgba(0,0,0,0.1);
                }
            """)
        edit_button.clicked.connect(lambda: self._open_editor(annotation_data))

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.accept)
        close_button.setDefault(True)

        button_row.addWidget(edit_button)
        button_row.addStretch(1)
        button_row.addWidget(close_button)
        layout.addLayout(button_row)

    def _on_tag_link_activated(self, href: str) -> None:
        """Close the dialog and launch a timeline annotation search for the clicked tag."""
        if not href.startswith("tag:"):
            return
        tag = unquote(href[4:]).strip()
        if not tag:
            return
        central_widget: CentralWidget | None = find_central_widget(self)
        self.accept()
        self.tag_search_requested.emit(tag)
        if central_widget is not None:
            central_widget.search_timeline_annotation_tag(tag)

    def _open_editor(self, data: Mapping[str, Any]) -> None:
        """Open the AnnotationDialog in editable mode with prefilled fields.

        End this dialog's modal session first, then open the editor to avoid
        re-entrant modal warnings on macOS.
        """
        parent = self.parent()
        central_widget: CentralWidget | None = find_central_widget(self)

        if central_widget is None:
            raise RuntimeError("Error: Could not find central widget to handle annotation edit.")

        # capture the original key (plus stable ID when present) so central widget can
        # find/remove the exact interval and preserve ID/extras on edit
        original_key = {
            "id": data.get("id"),
            "start": int(data.get("start", 0)),
            "end": int(data.get("end", 0)),
            "tag": data.get("tag"),
            "identity": data.get("identity"),  # None means applies to whole video
        }
        identity_scoped = data.get("identity") is not None

        def _on_deleted(payload: dict) -> None:
            central_widget.on_annotation_deleted(payload)

        def launch_editor():
            dialog = AnnotationEditDialog(
                start=original_key["start"],
                end=original_key["end"],
                tag=original_key["tag"],
                color=data.get("color"),
                description=data.get("description"),
                identity_scoped=identity_scoped,
                identity_index=data.get("identity"),  # your existing param
                display_identity=data.get("display_identity"),
                annotation_id=original_key["id"],
                edit_mode=True,
                available_tags=central_widget.current_video_annotation_tags(),
                project=central_widget.project,
                parent=parent,
            )
            dialog.annotation_deleted.connect(_on_deleted)
            try:
                rc = dialog.exec()
                if rc == QDialog.DialogCode.Accepted:
                    updated = dialog.get_annotation()
                    if central_widget:
                        central_widget.on_annotation_edited(original_key, updated)
            except Exception:
                logger.exception("error during annotation edit flow")
            finally:
                dialog.deleteLater()

        # Close this dialog's modal session cleanly, then schedule the editor
        self.accept()
        QTimer.singleShot(0, launch_editor)
