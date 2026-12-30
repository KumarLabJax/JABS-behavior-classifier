"""Background thread that opens a pose file for jabs-viewer."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, SignalInstance

logger = logging.getLogger(__name__)


class PoseLoaderThread(QThread):
    """Opens a pose file off the GUI thread, so the viewer stays responsive.

    Opening a pose file can take several seconds: a legacy file is converted into
    the unified format first, which on a large file takes long enough to freeze the
    window if done on the GUI thread.

    Signals:
        pose_loaded: Emitted with the loader's result, normally the opened pose.
        load_error: Emitted with the exception if the file could not be opened.

    Args:
        pose_path: Pose file to open.
        loader: Function that opens a pose file, normally
            :func:`jabs.io.pose_estimation.open_pose_file`. It may return more than the
            pose, such as other slow lookups to keep off the GUI thread.
        parent: Optional parent object.
    """

    pose_loaded: SignalInstance = Signal(object)
    load_error: SignalInstance = Signal(Exception)

    def __init__(
        self,
        pose_path: Path,
        loader: Callable[[Path], object],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._pose_path = pose_path
        self._loader = loader

    @property
    def pose_path(self) -> Path:
        """The pose file this thread opens."""
        return self._pose_path

    def run(self) -> None:
        """Thread entry point: open the pose file and emit the result."""
        logger.info("Loading pose file %s", self._pose_path)
        try:
            result = self._loader(self._pose_path)
        except Exception as e:
            # reported to the user by the window, which owns the dialogs
            self.load_error.emit(e)
            return
        logger.info("Loaded pose file %s", self._pose_path)
        self.pose_loaded.emit(result)
