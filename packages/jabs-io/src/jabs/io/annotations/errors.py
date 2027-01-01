"""Errors a label store raises that are not disk failures.

All of them derive from :class:`AnnotationStoreError`, a ``RuntimeError``, because code that
reads or writes labels treats an ``OSError`` as a disk failure.

One whose arguments are not only its message needs a ``__reduce__``. Without it, raising it in a
worker process breaks the whole process pool.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from jabs.io.labels.errors import AnnotationStoreError

if TYPE_CHECKING:
    from jabs.io.labels import LabelDocument


class AnnotationConflict(AnnotationStoreError):
    """Raised when a save finds that someone else saved the video since it was loaded.

    Attributes:
        video: The video.
        current: The labels as they are stored now, or None if the video has none.
        version: The stored version now.
    """

    def __init__(self, video: str, current: LabelDocument | None, version: str) -> None:
        super().__init__(
            f"The labels of {video} were changed by someone else since they were loaded"
        )
        self.video = video
        self.current = current
        self.version = version

    def __reduce__(self) -> tuple[Any, ...]:
        """Return how to make this error again in another process."""
        return type(self), (self.video, self.current, self.version)


class LabelStoreBusy(AnnotationStoreError):
    """Raised when another writer holds a label file's lock for too long.

    The caller keeps the edit and tries again later. Nothing was saved, unless the writer lost its
    lock during the save; trying again is right then too, and finds out what is stored.

    Attributes:
        lock_path: The lock file.
        reclaim_path: A ``.reclaim`` file left by a writer that stopped while breaking a
            stale lock, which is never removed automatically, or None.
    """

    def __init__(self, lock_path: Path, reclaim_path: Path | None = None) -> None:
        message = f"Another program is saving {lock_path.name.removesuffix('.lock')}; try again"
        if reclaim_path is not None:
            message += (
                f". If no other program is using the project, delete {reclaim_path}, which "
                "a program left behind when it stopped"
            )
        super().__init__(message)
        self.lock_path = lock_path
        self.reclaim_path = reclaim_path

    def __reduce__(self) -> tuple[Any, ...]:
        """Return how to make this error again in another process."""
        return type(self), (self.lock_path, self.reclaim_path)


class PoseConflictError(AnnotationStoreError):
    """Raised when labels name a pose other than the one they would be saved or used with.

    Attributes:
        video: The video.
        labels_pose: The pose hash the labels name.
        pose: The pose hash of the pose in use.
    """

    def __init__(
        self, video: str, labels_pose: str | None, pose: str | None, message: str = ""
    ) -> None:
        super().__init__(
            message
            or f"The labels of {video} were made against a different pose ({labels_pose}) "
            f"than the one loaded ({pose})"
        )
        self.video = video
        self.labels_pose = labels_pose
        self.pose = pose

    def __reduce__(self) -> tuple[Any, ...]:
        """Return how to make this error again in another process."""
        return type(self), (self.video, self.labels_pose, self.pose, str(self))


class ProjectMigratedError(AnnotationStoreError):
    """Raised when a format 1 session tries to save after the project was migrated."""


class WrongLabelFormatError(AnnotationStoreError):
    """Raised when a store is asked for labels in a format the project does not use."""


__all__ = [
    "AnnotationConflict",
    "AnnotationStoreError",
    "LabelStoreBusy",
    "PoseConflictError",
    "ProjectMigratedError",
    "WrongLabelFormatError",
]
