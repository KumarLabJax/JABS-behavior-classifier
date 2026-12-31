"""Open a project's label store for its label format, without opening the project."""

from __future__ import annotations

from jabs.core.enums import ClassifierMode
from jabs.io.annotations import LocalAnnotationStore

from .label_format import label_format_status
from .paths import ProjectPaths
from .settings_file import load_project_settings


def open_label_store(paths: ProjectPaths) -> LocalAnnotationStore:
    """Return the store of a project's labels, in the label format ``project.json`` records.

    Nothing is written, and no pose file is opened. The store knows whether the project is
    multi-class, as ``project.json`` says now.

    Args:
        paths: The project's paths.

    Returns:
        The store: over ``jabs/annotations`` in label format 1, ``jabs/labels`` in format 2.

    Raises:
        UnsupportedLabelFormatError: If the labels are in a format this release cannot
            read, or a migration was interrupted after the new labels were moved in.
        ValueError: If ``project.json`` is not valid JSON.
        OSError: If ``project.json`` cannot be read.
    """
    settings = load_project_settings(paths.project_file)
    status = label_format_status(paths, settings)
    status.raise_if_unreadable()
    label_format = status.label_format
    return LocalAnnotationStore(
        paths.annotations_dir if label_format == 1 else paths.labels_dir,
        label_format=label_format,
        exclusive=settings.classifier_mode == ClassifierMode.MULTICLASS,
    )
