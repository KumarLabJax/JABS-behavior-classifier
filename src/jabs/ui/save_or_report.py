"""Tell the user when something in the project can't be saved."""

import logging
from collections.abc import Callable

from PySide6.QtWidgets import QWidget

from jabs.io.annotations import AnnotationStoreError, LabelStoreBusy, PoseConflictError

from .dialogs import MessageDialog

logger = logging.getLogger(__name__)


def report_save_error(parent: QWidget, error: OSError) -> None:
    """Show that a change to the project could not be saved.

    That happens when the project folder was moved or its drive disconnected while the
    project was open.

    Args:
        parent: Widget to show the dialog over.
        error: The error the save raised.
    """
    logger.error("Unable to save a change to the project", exc_info=error)
    MessageDialog.error(
        parent,
        title="Unable to Save",
        message="The change was not saved, because the project's files could not be written. "
        "Check that the project folder is still where it was opened.",
        details=str(error),
    )


def save_or_report(parent: QWidget, save: Callable[[], None]) -> bool:
    """Save a change to the project, showing an error dialog if it can't be written.

    Args:
        parent: Widget to show the dialog over.
        save: Saves the change.

    Returns:
        True if the change was saved.
    """
    try:
        save()
    except OSError as e:
        report_save_error(parent, e)
        return False
    except AnnotationStoreError as e:
        report_label_store_error(parent, e)
        return False
    return True


def report_label_store_error(parent: QWidget, error: AnnotationStoreError) -> None:
    """Show that labels were not saved because of another program or another pose.

    Args:
        parent: Widget to show the dialog over.
        error: The error the save raised.
    """
    logger.warning("Labels not saved: %s", error)
    if isinstance(error, LabelStoreBusy):
        message = (
            "Labels not saved: another program is saving this video's labels. Your change "
            "is kept, and is saved with your next change."
        )
    elif isinstance(error, PoseConflictError):
        message = "Labels not saved: they were made against a different pose file."
    else:
        message = "Labels not saved."
    MessageDialog.error(parent, title="Labels Not Saved", message=message, details=str(error))
