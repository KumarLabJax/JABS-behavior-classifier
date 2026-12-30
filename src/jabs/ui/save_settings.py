"""Save project settings from the GUI, and tell the user when they can't be saved."""

import logging
from collections.abc import Callable

from PySide6.QtWidgets import QWidget

from .dialogs import MessageDialog

logger = logging.getLogger(__name__)


def save_settings(parent: QWidget, save: Callable[[], None]) -> bool:
    """Save project settings, showing an error dialog if the file can't be written.

    That happens when the project folder was moved or its drive disconnected while the
    project was open.

    Args:
        parent: Widget to show the dialog over.
        save: Saves the settings.

    Returns:
        True if the settings were saved.
    """
    try:
        save()
    except OSError as e:
        logger.error("Unable to save the project's settings", exc_info=True)
        MessageDialog.error(
            parent,
            title="Unable to Save Settings",
            message="The change was not saved, because the project's settings file could not "
            "be written. Check that the project folder is still where it was opened.",
            details=str(e),
        )
        return False
    return True
