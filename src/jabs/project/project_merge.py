import logging
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from jabs.core.enums import MergeStrategy
from jabs.core.types import behavior_settings_problems
from jabs.core.utils import hash_file
from jabs.io.annotations import AnnotationStoreError, LabelStoreBusy, PoseConflictError
from jabs.io.annotations.edit import BUSY_TIMEOUT
from jabs.io.internal.pose_file import PoseFileError
from jabs.io.labels import (
    ABSENT,
    LabelDocument,
    invalid_v1_behaviors,
    invalid_v1_identities,
    v1_external_identities,
)
from jabs.io.pose_estimation import PoseOpenError, get_pose_path, open_pose_file

if TYPE_CHECKING:
    from jabs.core.pose_protocol import PoseLike

    from .project import Project
    from .video_labels import VideoLabels

logger = logging.getLogger(__name__)


def _report_progress(message: str) -> None:
    """Write one user-facing progress line for a merge.

    Progress goes to stdout rather than through the module logger because
    :func:`merge_projects` is reached only from ``jabs-cli merge``, which installs
    no logging handler. Python's handler of last resort emits WARNING and above,
    so a ``logger.info`` line is dropped before it reaches the user while the
    warnings and errors this module logs for failures still get through.

    Characters stdout can't encode (a video name, on a non-UTF-8 stdout) are
    escaped, because an exception here would end the merge partway through.

    Args:
        message: The line to show, without a trailing newline.
    """
    try:
        print(message)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding
        print(message.encode(encoding, errors="backslashreplace").decode(encoding))


def unique_behaviors(project1: "Project", project2: "Project") -> tuple[set[str], set[str]]:
    """Find behaviors that are unique to each project."""
    behaviors1 = set(project1.settings_manager.behavior_names)
    behaviors2 = set(project2.settings_manager.behavior_names)
    unique_to_project1 = behaviors1 - behaviors2
    unique_to_project2 = behaviors2 - behaviors1

    return unique_to_project1, unique_to_project2


def unique_videos(project1: "Project", project2: "Project") -> tuple[set[str], set[str]]:
    """Find videos that are unique to each project."""
    videos1 = set(project1.video_manager.videos)
    videos2 = set(project2.video_manager.videos)
    unique_to_project1 = videos1 - videos2
    unique_to_project2 = videos2 - videos1

    return unique_to_project1, unique_to_project2


def _is_same_pose(source_pose: "PoseLike", destination_pose: "PoseLike") -> bool:
    """Return whether labels made on one pose are on the same animals in the other.

    The files may differ. A pose file records when it was converted, so converting
    the same source again gives another file with the same pose.

    Args:
        source_pose: The source project's pose, open.
        destination_pose: The destination project's pose, open.
    """
    # identical files are the usual case, and need no more reading
    return (
        source_pose.hash == destination_pose.hash
        or source_pose.data_hash == destination_pose.data_hash
    )


def _identities_not_in_pose(labels: "VideoLabels", pose: "PoseLike") -> set[str]:
    """Return the labeled identities that a pose does not have, as the labels name them."""
    return {
        identity
        for identity, _, _ in labels.iter_identity_behavior_labels()
        if not (identity.isdecimal() and int(identity) < pose.num_identities)
    }


def _unusable_names(project: "Project", video: str) -> set[str]:
    """Return a format 1 video's label identities and behaviors that JABS can't use.

    Labels are read without them, so a merge would lose them.
    """
    if project.label_format != 1:
        return set()
    stored = project.annotation_store.load_document(video)
    if stored is None:
        return set()
    # repr, since what is wrong with a behavior name may not be visible
    behaviors = {repr(b) for b in invalid_v1_behaviors(stored.content)}
    return behaviors | set(invalid_v1_identities(stored.content))


def _merge_annotations_with_pose(
    destination: "Project",
    source: "Project",
    video: str,
    strategy: MergeStrategy,
    copied: bool,
) -> None:
    """Merge one usable video's annotations from ``source`` into ``destination``.

    Args:
        destination: The project to merge into.
        source: The project to merge from.
        video: The video filename.
        strategy: How conflicting labels are resolved.
        copied: Whether the video was copied into ``destination`` by this merge.

    Raises:
        PoseOpenError: If either project's pose file cannot be opened. Nothing has
            been saved for the video when this is raised.
        AnnotationStoreError: If another program is saving the labels.
        OSError: If the labels cannot be written.
        ValueError: If the labels cannot be merged.

    Note:
        Failures are reported through the module logger, the same way
        :func:`_merge_annotations_without_pose` reports them. The per-video progress
        lines go to stdout through :func:`_report_progress`, which documents why.
    """
    try:
        source_labels = source.video_manager.load_video_labels(video)
    except PoseConflictError as e:
        logger.warning("Skipping annotation merge for video %s: %s", video, e)
        return

    # if there are no labels for this video in the source project, skip it
    if source_labels is None:
        return

    source_pose = source.load_pose_est(source.video_manager.video_path(video))
    if copied:
        # This video was just copied from source -> destination during this merge run.
        # Destination's in-memory VideoManager inventory has not been refreshed yet,
        # so check_video_name-based load paths may fail.
        try:
            destination_pose = destination.load_pose_est(
                destination.video_manager.video_path(video)
            )
        except ValueError:
            destination_video_path = destination.project_paths.video_dir / Path(video).name
            destination_pose = open_pose_file(
                get_pose_path(destination_video_path, destination.project_paths.pose_dir),
                destination.project_paths.cache_dir,
            )
        destination_labels = None
    else:
        destination_pose = destination.load_pose_est(destination.video_manager.video_path(video))
        try:
            destination_labels = destination.video_manager.load_video_labels(video)
        except PoseConflictError as e:
            logger.warning("Skipping annotation merge for video %s: %s", video, e)
            return

    try:
        same_pose = _is_same_pose(source_pose, destination_pose)
    except (PoseFileError, OSError, LookupError, ValueError) as e:
        # comparing the poses reads the open files again
        logger.warning(
            "Cannot read the pose file of video %s, so its annotations are not merged: %s",
            video,
            e,
        )
        return
    if not same_pose:
        logger.warning("Pose hash mismatch for video %s. Skipping annotation merge.", video)
        return

    # labels are saved with each identity's mask, so one the pose lacks would end the merge
    unknown = _identities_not_in_pose(source_labels, destination_pose)
    unknown |= _unusable_names(source, video)
    if destination_labels is not None:
        unknown |= _identities_not_in_pose(destination_labels, destination_pose)
        unknown |= _unusable_names(destination, video)
    if unknown:
        logger.warning(
            "The labels of video %s name identities that its pose file does not have, or "
            "behaviors that JABS can't use (%s). Skipping annotation merge.",
            video,
            ", ".join(sorted(unknown)),
        )
        return

    # the masks cover the pose's frames, so labels over other frames would end it too
    for labels in (source_labels, destination_labels):
        if (
            labels is not None
            and any(labels.iter_identity_behavior_labels())
            and labels.num_frames != destination_pose.num_frames
        ):
            logger.warning(
                "The labels of video %s cover %s frames, but its pose file has %s. "
                "Skipping annotation merge.",
                video,
                labels.num_frames,
                destination_pose.num_frames,
            )
            return

    if destination_labels is None:
        # destination project does not have annotations for this video, so we can just copy the source annotations
        _report_progress(f"Adding annotations for video {video} to destination project...")
        _make_new(source_labels.document)
        destination.save_annotations(source_labels, destination_pose)
    else:
        # both projects have annotations for this video so need to merge source into destination
        _report_progress(
            f"Merging annotations for video {video} from source project into destination project..."
        )
        destination_labels.merge(source_labels, strategy)
        destination.save_annotations(destination_labels, destination_pose)


def _make_new(document: LabelDocument) -> None:
    """Forget which stored version a document was loaded from, to save it in another project.

    With the source's version, the save would look for that version in the destination, and
    merge the labels with none as if the destination had deleted them.
    """
    document.version = ABSENT
    document.base = None


def _unusable_reason(video: str, *projects: "Project") -> str | None:
    """Return why a video's pose file is unusable in any of the projects, or None."""
    for project in projects:
        if not project.is_usable(video):
            return project.unusable_videos[video]
    return None


def _merge_annotations_without_pose(
    destination: "Project",
    source: "Project",
    video: str,
    strategy: MergeStrategy,
    copied: bool,
) -> None:
    """Merge a video's annotation documents when its pose file cannot be opened.

    Annotations are JSON and do not need the pose: the documents are merged
    as :class:`VideoLabels` and saved without fragmenting the blocks by the
    identity mask (see :meth:`VideoLabels.as_dict`). External identities are
    carried over from the documents. Nothing is merged when the two pose files
    differ. Unlike for a usable video, that means the files' own hashes, because
    the poses in them cannot be compared.

    Args:
        destination: The project to merge into.
        source: The project to merge from.
        video: The video filename.
        strategy: How conflicting labels are resolved.
        copied: Whether the video was copied into ``destination`` by this
            merge, so it has no annotations there yet and is not yet in
            ``destination``'s video manager.
    """
    # imported here: video_labels imports track_labels, which imports this module
    from .video_labels import VideoLabels

    source_document = source.load_label_document(video)
    if source_document is None:
        return
    unknown = _unusable_names(source, video)
    if not copied:
        unknown |= _unusable_names(destination, video)
    if unknown:
        logger.warning(
            "The labels of video %s name identities that are not identity indexes, or "
            "behaviors that JABS can't use (%s). Skipping annotation merge.",
            video,
            ", ".join(sorted(unknown)),
        )
        return

    source_pose_path = source.video_manager.get_cached_pose_path(video)
    try:
        destination_pose_path = get_pose_path(
            destination.project_paths.video_dir / video, destination.project_paths.pose_dir
        )
        same_pose = hash_file(source_pose_path) == hash_file(destination_pose_path)
    except (OSError, ValueError) as e:
        # OSError: a pose file that cannot be read; ValueError: the destination
        # has no pose file for the video
        logger.warning(
            "Cannot read the pose file of video %s, so its annotations are not merged: %s",
            video,
            e,
        )
        return
    if not same_pose:
        logger.warning("Pose hash mismatch for video %s. Skipping annotation merge.", video)
        return

    destination_document = None if copied else destination.load_label_document(video)
    if (
        destination_document is not None
        and None not in (source_document.pose, destination_document.pose)
        and source_document.pose != destination_document.pose
    ):
        # the pose files are the same now, but each can have been replaced since labeling
        logger.warning(
            "The labels of video %s were made against different pose files in the two projects. "
            "Skipping annotation merge.",
            video,
        )
        return
    labels = VideoLabels.from_document(source_document, editor=destination.editor)
    if destination_document is None:
        _report_progress(f"Adding annotations for video {video} to destination project...")
    else:
        destination_labels = VideoLabels.from_document(
            destination_document, editor=destination.editor
        )
        # labels over different frames cannot be merged; timeline annotations alone can
        if (
            any(labels.iter_identity_behavior_labels())
            and labels.num_frames != destination_labels.num_frames
        ):
            logger.warning(
                "The labels of video %s cover %s frames in the source project, but %s in the "
                "destination project. Skipping annotation merge.",
                video,
                labels.num_frames,
                destination_labels.num_frames,
            )
            return
        _report_progress(
            f"Merging annotations for video {video} from source project into destination project..."
        )
        destination_labels.merge(labels, strategy)
        labels = destination_labels

    if destination.label_format != 1:
        merged = labels.document
        if destination_document is None:
            _make_new(merged)
        else:
            merged.version = destination_document.version
            merged.base = destination_document.base
        destination.save_label_document(merged, None)
        return
    document = labels.as_dict(
        None,
        project_metadata=destination.settings_manager.project_metadata,
        video_metadata=destination.settings_manager.video_metadata(video),
    )
    for project, copy_only in ((destination, copied), (source, False)):
        if copy_only or project.label_format != 1:
            continue
        stored = project.annotation_store.load_document(video)
        external = None if stored is None else v1_external_identities(stored.content)
        if external is not None:
            document["external_identities"] = external
            break
    document["labeler"] = destination.labeler
    destination.annotation_store.save_document(video, document)
    destination.settings_manager.update_version()


def merge_projects(
    destination: "Project", source: "Project", strategy: MergeStrategy
) -> dict[str, str]:
    """Merges the source project into the destination project using the specified strategy.

    This function copies unique videos and pose files from the source to the destination,
    adds behaviors unique to the source project to the destination project, and merges
    or adds annotations for each video from the source project into the destination project
    according to the given merge strategy. Annotations of a video whose pose
    file is unusable in either project, or cannot be opened, are merged without
    opening the pose (see :func:`_merge_annotations_without_pose`); a video whose
    pose file cannot be read at all is skipped with a warning.

    Args:
        destination (Project): The project to merge into (destination).
        source (Project): The project to merge from (source).
        strategy (MergeStrategy): The strategy to use when merging annotations.

    Returns:
        Why each video whose annotations could not be merged was not, by video. The others
        are merged. A video skipped with a warning, such as one whose pose files differ, is
        not in it.

    Raises:
        ValueError: If the source keeps its labels in format 2 and the destination in
            format 1, which cannot record who made each label: AI labels would become the
            labels of whoever ran the merge. Migrate the destination first.
    """
    if source.label_format > destination.label_format:
        raise ValueError(
            "The source project's labels record who made them (label format "
            f"{source.label_format}), but the destination's (format {destination.label_format}) "
            "cannot. Migrate the destination project with `jabs-cli labels migrate` first."
        )
    behaviors_unique_to_destination, behaviors_unique_to_source = unique_behaviors(
        destination, source
    )
    videos_unique_to_destination, videos_unique_to_source = unique_videos(destination, source)

    # copy videos and poses that are unique to the source project into the destination project
    for video in videos_unique_to_source:
        _report_progress(
            f"Copying unique video {video} from source project to destination project..."
        )
        # Copy video file
        source_video_path = source.video_manager.video_path(video)
        destination_video_path = destination.project_paths.video_dir / source_video_path.name
        shutil.copy2(source_video_path, destination_video_path)

        # copy pose file
        source_pose_path = source.video_manager.get_cached_pose_path(video)
        destination_pose_path = destination.project_paths.pose_dir / source_pose_path.name
        shutil.copy2(source_pose_path, destination_pose_path)

    # add behaviors that are unique to the source project to the destination project
    for behavior in behaviors_unique_to_source:
        _report_progress(
            f"Adding unique behavior {behavior} from source project to destination project..."
        )
        # saving a value JABS cannot use is refused, which would end the merge part way
        settings = {}
        for key, value in source.settings_manager.settings.behaviors[behavior].items():
            if problems := behavior_settings_problems({key: value}):
                logger.warning(
                    "Leaving out a setting of behavior %s that JABS cannot use: %s",
                    behavior,
                    problems[0],
                )
            else:
                settings[key] = value
        destination.settings_manager.save_behavior(behavior, settings)

    # for each video in source, load the annotations and merge them into the destination project
    not_merged: dict[str, str] = {}
    for video in source.video_manager.videos:
        copied = video in videos_unique_to_source
        try:
            _merge_video(destination, source, video, strategy, copied)
        except (AnnotationStoreError, OSError, ValueError) as e:
            logger.error("Unable to merge annotations for video %s: %s", video, e, exc_info=True)
            not_merged[video] = str(e)
    return not_merged


def _merge_video(
    destination: "Project", source: "Project", video: str, strategy: MergeStrategy, copied: bool
) -> None:
    """Merge one video's annotations, waiting while another program saves them.

    Raises:
        AnnotationStoreError: If another program holds the video's lock for longer than other
            commands wait, or its labels were moved to another pose meanwhile.
        OSError: If the labels cannot be written.
        ValueError: If the labels cannot be merged.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT
    while True:
        try:
            _merge_annotations(destination, source, video, strategy, copied)
            return
        except LabelStoreBusy as e:
            if time.monotonic() >= deadline:
                raise
            logger.info("Waiting to merge annotations for video %s: %s", video, e)
            time.sleep(0.25)


def _merge_annotations(
    destination: "Project", source: "Project", video: str, strategy: MergeStrategy, copied: bool
) -> None:
    """Merge one video's annotations, without its pose file if that cannot be used."""
    reason = _unusable_reason(video, source, destination)
    if reason is not None:
        logger.warning(
            "Merging annotations for %s without its pose file, which is unusable: %s",
            video,
            reason,
        )
        _merge_annotations_without_pose(destination, source, video, strategy, copied)
        return
    try:
        _merge_annotations_with_pose(destination, source, video, strategy, copied)
    except PoseOpenError as e:
        # the scan accepted the pose, but it cannot be opened (e.g. the converter
        # refuses it): merge the annotations without it, as for an unusable video
        logger.warning(
            "Merging annotations for %s without its pose file, which cannot be opened: %s",
            video,
            e,
        )
        _merge_annotations_without_pose(destination, source, video, strategy, copied)
