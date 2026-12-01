from dataclasses import dataclass
from pathlib import Path

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.project.project import Project, has_labels


@dataclass(frozen=True)
class VideoPaths:
    """A dataclass to hold paths related to a video to be pruned."""

    video_path: Path
    pose_path: Path
    annotation_path: Path


def get_videos_to_prune(project: Project, behavior: str | None = None) -> list[VideoPaths]:
    """Generates a list of videos that can be removed from the project due to lack of labels.

    Args:
        project (Project): The JABS project to check.
        behavior (str | None): The behavior to check for labels. If None, checks all behaviors.
    """
    behaviors_to_check = list(project.settings_manager.behavior_names)
    if project.settings_manager.classifier_mode == ClassifierMode.MULTICLASS:
        # the reserved None track is not a project behavior, but labels on it are training data
        behaviors_to_check.append(MULTICLASS_NONE_BEHAVIOR)

    videos_to_remove = []
    for video in project.video_manager.videos:
        video_path = project.video_manager.video_path(video)
        pose_path = project.video_manager.get_cached_pose_path(video)
        annotation_path = project.annotation_store.document_path(video)

        if behavior:
            video_is_labeled = has_labels(project.load_counts(video, behavior))
        else:
            # labels for any one behavior are enough to keep the video
            video_is_labeled = any(
                has_labels(project.load_counts(video, b)) for b in behaviors_to_check
            )

        # no labels for this video, so flag it for removal
        if not video_is_labeled:
            videos_to_remove.append(VideoPaths(video_path, pose_path, annotation_path))

    return videos_to_remove
