"""Find the videos of a project that have no labels, to remove them from it."""

import logging
from dataclasses import dataclass
from pathlib import Path

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.io.labels import LabelFormatError
from jabs.project.project import Project

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VideoPaths:
    """A dataclass to hold paths related to a video to be pruned."""

    video_path: Path
    pose_path: Path
    annotation_path: Path


def _is_labeled(project: Project, video: str, behavior: str | None) -> bool:
    """Return whether a video has labels, so that pruning must keep it.

    Asks the labels themselves and nothing else. The counts training uses don't answer this:
    they leave out unconfirmed AI labels, and are zero for a video whose pose file can't be
    opened or isn't the one the labels were made against.

    Args:
        project: The project.
        video: The video.
        behavior: Only labels for this behavior, or None for any label, including one for a
            behavior the project doesn't have, such as a misspelled one. Labels of the
            reserved None class only count in a multi-class project, which trains on them.
    """
    try:
        document = project.load_label_document(video)
    except (LabelFormatError, OSError) as e:
        logger.warning("Keeping %s, because its labels can't be read: %s", video, e)
        return True
    if document is None:
        return False
    behaviors = set(document.behaviors())
    # format 1 labels JABS can't use, because of their identity or behavior name, are labels too
    for by_identity in document.unconverted_labels.values():
        behaviors.update(*by_identity.values())
    if behavior is not None:
        return behavior in behaviors
    if project.settings_manager.classifier_mode != ClassifierMode.MULTICLASS:
        behaviors.discard(MULTICLASS_NONE_BEHAVIOR)
    return bool(behaviors)


def get_videos_to_prune(project: Project, behavior: str | None = None) -> list[VideoPaths]:
    """Generates a list of videos that can be removed from the project due to lack of labels.

    A video whose labels or pose file can't be used is never in it if it has labels.

    Args:
        project (Project): The JABS project to check.
        behavior (str | None): The behavior to check for labels. If None, a label for any
            behavior keeps a video.
    """
    return [
        VideoPaths(
            project.video_manager.video_path(video),
            project.video_manager.get_cached_pose_path(video),
            project.annotation_store.document_path(video),
        )
        for video in project.video_manager.videos
        if not _is_labeled(project, video, behavior)
    ]
