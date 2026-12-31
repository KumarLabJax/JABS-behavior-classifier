"""Update a JABS project in place to replace labels with labels remapped from another project.

This is the inverse of ``update-pose``: instead of keeping the target's labels and
replacing its pose, ``update-labels`` keeps the target's pose and replaces its
labels with labels imported from a source JABS project. The source provides both
labels and its own pose; the target's existing pose is the destination for the
identity-aware remap.

The script validates both projects, then performs the label remap in two
disposable staging projects so the live target stays unchanged while the update
is underway. Labels are processed block by block, matched between the source
pose and the target pose by median segmentation mask IoU when both identities
have masks and by median bounding box IoU otherwise (``--match-by`` changes
this), and written directly to the staged destination label track.

Timeline annotations are carried forward: video-level annotations are copied
as-is, and identity-scoped annotations are remapped by the same interval-matching
logic. If ``--drop-timeline-annotations`` is provided, source timeline
annotations are discarded instead of being copied or remapped.

Before the live target is modified, the script creates a timestamped backup zip
under ``<project>/.backup`` containing every live file the update may overwrite
or delete: ``jabs/project.json``, labels, and predictions (pose files are
left untouched). If a failure occurs after the final live apply begins, the
script prints the backup path plus cleanup and manual restore instructions
instead of restoring automatically.

Labels keep who made them. A source whose labels record that (label format 2)
cannot be copied into a target that cannot (format 1): migrate the target first
with ``jabs-cli labels migrate``. Labels from a format 1 source arrive in a
format 2 target as legacy labels. In a format 2 target, labels another program
saves while the update runs are never overwritten: that video is reported and
left as it is, and the command exits with an error.

Behaviors named in the source project but not present in the target are merged
into the target's ``jabs/project.json`` so the imported labels are usable in the
GUI. Behaviors already configured in the target keep their existing
configuration. Existing target labels for videos that the source does not cover
are left untouched (per-video replace).

The target's pose is unchanged, so the feature cache stays valid and is not
regenerated. Predictions are cleared because they are stale relative to the new
labels; classifiers and the performance cache are left in place.

Example:
  jabs-cli update-labels /path/to/target_project /path/to/source_project --min-iou-thresh 0.5
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import click

from jabs.io.annotations import AnnotationStore, LocalAnnotationStore, annotation_filename
from jabs.io.pose_estimation import get_pose_path
from jabs.io.project import read_project_file, save_project_file
from jabs.project import Project
from jabs.scripts.initialize_project import DEFAULT_PROCESSES

from .label_remap_matching import MatchSettings
from .label_remap_options import identity_match_options, match_settings_from_options
from .update_pose import (
    _create_backup_archive,
    _handle_orphan_identities,
    _load_labels,
    _open_label_store,
    _orphan_identities,
    _print_manual_restore,
    _project_videos,
    _record_label_versions,
    _report_labels_not_updated,
    _require_behaviors_kept,
    _require_labels_fit_pose,
    _require_staged_poses_open,
    _restore_cleanup_paths,
    _run_staged_label_remap,
    _seed_stage_project,
    _validate_live_update_targets,
    _validate_pose_file,
    _write_staged_labels,
)

UPDATE_LABELS_AGENT: Final = "jabs-cli/update-labels"
"""The agent the timeline annotations update-labels adds are attributed to (label format 2).

They are made by the tool, so they are attributed as an agent acting for the person who
ran the command.
"""


def _source_annotated_videos(
    store: AnnotationStore,
    source_project_dir: Path,
    source_videos: set[str],
) -> list[str]:
    """Return source videos that have labels, sorted by the name of their label file.

    The source store's label files are matched against the video filenames found in
    the source project. A label file that matches no video in the source project is
    ignored with a warning.

    Args:
        store: The source project's label store.
        source_project_dir: The source project, for messages.
        source_videos: The source project's videos.
    """
    video_by_document = {
        annotation_filename(video, store.label_format): video for video in sorted(source_videos)
    }
    annotated: list[str] = []
    for document_name in store.document_filenames():
        video = video_by_document.get(document_name)
        if video is None:
            print(
                f"WARNING: Source annotation {document_name} has no matching "
                f"video file in {source_project_dir}; skipping.",
                file=sys.stderr,
            )
            continue
        annotated.append(video)
    return annotated


def _require_label_formats_compatible(
    source_store: AnnotationStore, target_store: AnnotationStore
) -> None:
    """Refuse to copy labels that record who made them into a project that cannot.

    A format 1 target has nowhere to record editors or agents, so AI labels would become
    the labels of whoever ran the command.

    Raises:
        ValueError: If the source's label format is newer than the target's.
    """
    if source_store.label_format > target_store.label_format:
        raise ValueError(
            "The source project's labels record who made each label (label format "
            f"{source_store.label_format}), but the target's (format "
            f"{target_store.label_format}) cannot, so AI labels would become the labels of "
            "whoever ran this command. Migrate the target project with `jabs-cli labels "
            "migrate` first, then run update-labels again."
        )


def _scan_target_for_init(target_dir: Path) -> list[str]:
    """Verify a non-initialized target directory looks like a JABS project before scaffolding.

    A target directory is acceptable for auto-init when it contains at least one
    video file and every video has a paired pose file. This is a stricter check
    than the basic "any video + any pose" gate in ``ProjectPaths.create_directories``
    and is meant to prevent silent scaffolding into an unrelated directory if the
    user mistyped the path.

    Args:
        target_dir: Directory expected to contain video and pose files.

    Returns:
        Sorted list of video filenames found in the directory.

    Raises:
        ValueError: If the directory has no videos, or any video is missing a paired
            pose file.
    """
    videos = _project_videos(target_dir)
    if not videos:
        raise ValueError(f"{target_dir} contains no video files (.avi or .mp4)")

    unpaired: list[str] = []
    for video in videos:
        try:
            pose_path = get_pose_path(target_dir / video)
        except ValueError:
            unpaired.append(video)
            continue
        if not pose_path.exists():
            unpaired.append(video)

    if unpaired:
        raise ValueError(f"{target_dir} is missing pose files for: {', '.join(unpaired)}")

    return videos


def _scaffold_target_project_if_missing(target_dir: Path) -> bool:
    """Scaffold a minimal JABS project in ``target_dir`` if it lacks ``jabs/project.json``.

    The target directory must already contain a self-consistent set of video and
    pose files (see ``_scan_target_for_init``) before any directories are created.
    Constructing :class:`Project` writes ``jabs/project.json`` with empty defaults
    and creates the standard subdirectory layout but does not compute features.

    Returns:
        ``True`` if the project was scaffolded, ``False`` if ``target_dir`` was
        already a valid JABS project.
    """
    if Project.is_valid_project_directory(target_dir):
        return False

    _scan_target_for_init(target_dir)
    print(
        f"INFO: {target_dir} has no jabs/ directory; initializing a minimal JABS project "
        "(features are not generated — run jabs-init separately to compute them).",
        file=sys.stderr,
    )
    Project(target_dir, enable_session_tracker=False)
    return True


def _preflight_label_update_inputs(
    target_dir: Path,
    source_project_dir: Path,
    *,
    tolerate_orphan_identities: bool = False,
) -> tuple[list[str], set[str]]:
    """Validate target and source inputs, scaffolding the target if needed.

    The source is validated as a JABS project first, so an invalid source path
    cannot leave a partially initialized target on disk. Only after the source
    looks valid is ``target_dir`` either accepted (if it is already a JABS
    project) or scaffolded (if it is a videos + pose directory with no
    ``jabs/``). Scaffolding only creates an empty ``jabs/`` skeleton — no labels,
    features, or pose changes — so on any subsequent failure the user is left
    with a harmless no-op directory that the next run reuses.

    Args:
        target_dir: Path to the target JABS project (or a videos+pose dir to scaffold).
        source_project_dir: Path to the source JABS project providing labels.
        tolerate_orphan_identities: When ``True``, orphan identity references in
            the source's annotations are warned about and remap continues, with
            the affected ``(identity, behavior)`` pairs skipped during remap.
            When ``False`` (default), the orphan check raises before any backup
            or mutation.

    Returns:
        Tuple ``(videos, live_annotation_videos)`` where ``videos`` is the sorted
        list of source-labeled videos to operate on (each also exists in the
        target project) and ``live_annotation_videos`` is the subset of those
        videos that already have labels in the live target.

    Raises:
        ValueError: If an input is missing or unusable, including source labels that
            cannot be read, or if the source's labels record who made them and the
            target's cannot.
    """
    if not Project.is_valid_project_directory(source_project_dir):
        raise ValueError(
            f"{source_project_dir} is not a valid JABS project directory (source labels)"
        )

    _scaffold_target_project_if_missing(target_dir)

    if not Project.is_valid_project_directory(target_dir):
        raise ValueError(f"{target_dir} is not a valid JABS project directory")

    source_store = _open_label_store(source_project_dir)
    target_store = _open_label_store(target_dir)
    _require_label_formats_compatible(source_store, target_store)

    target_videos = set(_project_videos(target_dir))
    if not target_videos:
        raise ValueError(f"No video files found in {target_dir}")

    source_videos = set(_project_videos(source_project_dir))
    if not source_videos:
        raise ValueError(f"No video files found in {source_project_dir}")

    labeled_videos = _source_annotated_videos(source_store, source_project_dir, source_videos)
    if not labeled_videos:
        raise ValueError(f"No labeled videos found in source project {source_project_dir}")

    missing_in_target = sorted(v for v in labeled_videos if v not in target_videos)
    if missing_in_target:
        raise ValueError(
            f"Source-labeled videos missing from target project: {', '.join(missing_in_target)}"
        )

    orphan_issues: list[tuple[str, int, list[int | str]]] = []

    for video in labeled_videos:
        source_video_path = source_project_dir / video
        source_pose_path = get_pose_path(source_video_path)
        _, source_num_identities = _validate_pose_file(
            video,
            source_video_path,
            source_pose_path,
            "source",
            require_bboxes=True,
        )

        target_video_path = target_dir / video
        target_pose_path = get_pose_path(target_video_path)
        _validate_pose_file(
            video,
            target_video_path,
            target_pose_path,
            "target",
            require_bboxes=True,
        )

        document = _load_labels(source_store, video, "source")
        orphans = [] if document is None else _orphan_identities(document, source_num_identities)
        if orphans:
            orphan_issues.append((video, source_num_identities, orphans))

    _handle_orphan_identities(
        orphan_issues, source_label="source", tolerate=tolerate_orphan_identities
    )

    live_annotation_videos = {
        video for video in labeled_videos if target_store.has_document(video)
    }

    _validate_live_update_targets(
        target_dir,
        labeled_videos,
        live_annotation_videos,
        require_writable_pose_files=False,
        derived_dir_names=("predictions",),
    )

    return labeled_videos, live_annotation_videos


def _merge_source_behaviors_into_staged_project(
    source_project_dir: Path,
    dest_stage: Path,
) -> list[str]:
    """Merge behaviors from the source project's project.json into the staged target.

    Behaviors already present in the staged target keep their existing configuration;
    behaviors that exist only in the source are added with the source's configuration
    so the imported labels are usable in the GUI. Returns the list of behavior names
    newly added to the staged target.
    """
    source_project_file = source_project_dir / "jabs" / "project.json"
    staged_project_file = dest_stage / "jabs" / "project.json"

    try:
        source_settings = json.loads(source_project_file.read_text())
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Source project file {source_project_file} is not valid JSON: {exc}"
        ) from exc

    source_behaviors = source_settings.get("behavior")
    if not isinstance(source_behaviors, dict) or not source_behaviors:
        return []

    try:
        staged_settings = json.loads(staged_project_file.read_text())
    except FileNotFoundError:
        staged_settings = {}
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Staged project file {staged_project_file} is not valid JSON: {exc}"
        ) from exc

    staged_behaviors = staged_settings.get("behavior")
    if not isinstance(staged_behaviors, dict):
        staged_behaviors = {}

    newly_added: list[str] = []
    for name, settings in source_behaviors.items():
        if name in staged_behaviors:
            continue
        staged_behaviors[name] = settings
        newly_added.append(name)

    if not newly_added:
        return []

    staged_settings["behavior"] = staged_behaviors
    tmp = staged_project_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(staged_settings, indent=2, sort_keys=True))
    tmp.replace(staged_project_file)
    return sorted(newly_added)


def _apply_live_label_update(
    project_dir: Path,
    label_dest_project: Project,
    videos: list[str],
    backup_path: Path,
    base_settings: dict[str, Any],
    *,
    live_store: LocalAnnotationStore | None = None,
    label_versions: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Apply staged label-update output back to the live target project.

    Writes the staged labels into the live target through its label store, saves the
    staged changes to ``project.json``, then removes the live ``predictions/`` directory.
    Pose files, the feature/perf cache, classifiers, and features are left untouched. In
    label format 2 a video whose labels another program saved while the update ran
    (since ``label_versions`` was recorded) keeps them, and is returned.

    Args:
        project_dir: Live target project directory.
        label_dest_project: Staged project that holds the output.
        videos: Videos whose labels were updated.
        backup_path: Backup archive of the live project.
        base_settings: Content of ``project.json`` when it was staged. Changes another
            program has saved to the live file since then are kept.
        live_store: The target's label store; opened from ``project_dir`` if None.
        label_versions: Each video's label version when the update started (format 2).

    Returns:
        Each video whose labels were not replaced, with the reason; empty when all were.

    Raises:
        RuntimeError: If labels are missing from the output, or if a behavior was
            renamed or removed since the project was staged. Nothing is changed.
    """
    if live_store is None:
        live_store = _open_label_store(project_dir)
    staged_store = label_dest_project.annotation_store

    missing_annotations = sorted(video for video in videos if not staged_store.has_document(video))
    if missing_annotations:
        raise RuntimeError(
            "staged label update did not produce annotations for: "
            + ", ".join(missing_annotations)
        )
    _require_behaviors_kept(project_dir, base_settings)

    cleanup_paths = _restore_cleanup_paths(
        project_dir,
        videos,
        None,
        staged_store,
        live_store,
    )

    try:
        not_updated = _write_staged_labels(staged_store, live_store, videos, label_versions or {})

        save_project_file(
            project_dir / "jabs" / "project.json",
            read_project_file(label_dest_project.project_paths.project_file),
            base=base_settings,
        )

        predictions_dir = project_dir / "jabs" / "predictions"
        if predictions_dir.exists():
            shutil.rmtree(predictions_dir)
    except Exception as exc:
        print(
            f"ERROR: Failed while applying the label update to the live project: {exc}",
            file=sys.stderr,
        )
        _print_manual_restore(project_dir, backup_path, cleanup_paths)
        raise SystemExit(1) from exc
    return not_updated


def update_project_labels_in_place(
    project_dir: Path,
    source_project_dir: Path,
    min_iou: float,
    verbose: bool = False,
    annotate_failures: bool = False,
    drop_timeline_annotations: bool = False,
    tolerate_orphan_identities: bool = False,
    *,
    match_settings: MatchSettings | None = None,
    processes: int = 1,
) -> tuple[int, int, Path, list[str]]:
    """Update a live project in place by replacing its labels from ``source_project_dir``.

    The target's pose is left unchanged; incoming labels are remapped to the
    target's existing identity numbering by segmentation mask or bbox IoU.

    Args:
        project_dir: Path to the live target project directory whose labels will be replaced.
        source_project_dir: Path to a JABS project providing the replacement labels and the
            pose used for IoU matching.
        min_iou: Minimum median IoU required to accept a block match.
        verbose: Whether to print successful block matches.
        annotate_failures: Whether to write timeline annotations for failed block matches.
        drop_timeline_annotations: Whether to discard source timeline annotations
            instead of copying or remapping them.
        tolerate_orphan_identities: When ``True``, warn about orphan identity
            references in the source's labels and skip the affected
            ``(identity, behavior)`` pairs during remap instead of aborting at
            preflight.
        match_settings: Matching options other than the bbox threshold (``min_iou``).
        processes: Number of worker processes for the label remap.

    Returns:
        Tuple ``(total_success, total_skipped, backup_path, newly_added_behaviors)``
        describing the completed update.

    Raises:
        SystemExit: If, in label format 2, another program saved the labels of some
            target videos while the update ran. Those keep their labels, the others are
            updated, and what happened is printed first.
    """
    project_dir = project_dir.resolve()
    source_project_dir = source_project_dir.resolve()

    if project_dir == source_project_dir:
        raise ValueError("Target and source project directories must be different")

    labeled_videos, _live_annotation_videos = _preflight_label_update_inputs(
        project_dir,
        source_project_dir,
        tolerate_orphan_identities=tolerate_orphan_identities,
    )
    live_store = _open_label_store(project_dir)
    label_versions = _record_label_versions(live_store, labeled_videos)
    backup_path = _create_backup_archive(
        project_dir,
        labeled_videos,
        include_pose_files=False,
        prefix="update_labels",
    )

    with tempfile.TemporaryDirectory(prefix="jabs-update-labels-") as temp_root:
        temp_root_path = Path(temp_root)
        source_stage = temp_root_path / "source_stage"
        dest_stage = temp_root_path / "dest_stage"

        _seed_stage_project(
            source_stage, source_project_dir, copy_annotations=True, videos=labeled_videos
        )
        _seed_stage_project(dest_stage, project_dir, copy_annotations=False)
        base_settings = read_project_file(dest_stage / "jabs" / "project.json")

        newly_added_behaviors = _merge_source_behaviors_into_staged_project(
            source_project_dir,
            dest_stage,
        )

        label_source_project = Project(
            source_stage,
            enable_session_tracker=False,
            video_dir=source_project_dir,
            pose_dir=source_project_dir,
            validate_project_dir=False,
        )
        label_dest_project = Project(
            dest_stage,
            enable_session_tracker=False,
            video_dir=project_dir,
            pose_dir=project_dir,
            validate_project_dir=False,
        )

        _require_staged_poses_open(label_source_project, labeled_videos, "source", processes)
        _require_labels_fit_pose(label_source_project, labeled_videos)

        total_success, total_skipped = _run_staged_label_remap(
            label_source_project,
            label_dest_project,
            min_iou,
            verbose,
            annotate_failures,
            drop_timeline_annotations,
            match_settings=match_settings,
            processes=processes,
            videos=labeled_videos,
            failure_description_phrase="label update",
            tool_agent=UPDATE_LABELS_AGENT,
        )

        not_updated = _apply_live_label_update(
            project_dir,
            label_dest_project,
            labeled_videos,
            backup_path,
            base_settings,
            live_store=live_store,
            label_versions=label_versions,
        )

    if not_updated:
        _report_labels_not_updated(
            not_updated, backup_path, command="update-labels", pose_kept=False
        )
        raise SystemExit(1)

    return total_success, total_skipped, backup_path, newly_added_behaviors


@click.command(
    name="update-labels",
    context_settings={"max_content_width": 120},
    help=__doc__,
)
@click.argument(
    "project",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.argument(
    "source_project",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@identity_match_options
@click.option(
    "-p",
    "--processes",
    "processes",
    type=click.IntRange(min=1),
    default=DEFAULT_PROCESSES,
    show_default=True,
    help=(
        "Number of worker processes used to remap videos in parallel"
        "; defaults to the logical CPU count. 1 remaps videos one at a time."
    ),
)
@click.option(
    "--verbose",
    is_flag=True,
    help="Print successful label remap assignments in addition to warnings.",
)
@click.option(
    "--annotate-failures",
    is_flag=True,
    help="Add timeline annotations to the target for each block whose label remap fails.",
)
@click.option(
    "--drop-timeline-annotations",
    is_flag=True,
    help="Discard source timeline annotations instead of copying or remapping them.",
)
@click.option(
    "--tolerate-orphan-identities",
    is_flag=True,
    help=(
        "Continue past orphan identity references in the source's annotation "
        "files (warn instead of erroring at preflight). The affected "
        "(identity, behavior) pairs are skipped during remap; all other labels "
        "are imported normally. By default, the command aborts at preflight."
    ),
)
def update_labels_command(
    project: Path,
    source_project: Path,
    min_iou: float,
    min_mask_iou: float,
    match_by: str,
    split_blocks: bool,
    min_run_frames: int,
    processes: int,
    verbose: bool,
    annotate_failures: bool,
    drop_timeline_annotations: bool,
    tolerate_orphan_identities: bool,
) -> None:
    """Update a JABS project in place by replacing labels imported from another project."""
    total_success, total_skipped, backup_path, newly_added_behaviors = (
        update_project_labels_in_place(
            project,
            source_project,
            min_iou,
            match_settings=match_settings_from_options(
                min_iou=min_iou,
                min_mask_iou=min_mask_iou,
                match_by=match_by,
                split_blocks=split_blocks,
                min_run_frames=min_run_frames,
            ),
            processes=processes,
            verbose=verbose,
            annotate_failures=annotate_failures,
            drop_timeline_annotations=drop_timeline_annotations,
            tolerate_orphan_identities=tolerate_orphan_identities,
        )
    )

    click.echo(f"Backup archive: {backup_path}")
    click.echo(
        f"Label update summary: {total_success} label parts assigned, "
        f"{total_skipped} label parts skipped "
        f"(match by {match_by}, mask IoU threshold={min_mask_iou}, "
        f"bbox IoU threshold={min_iou}, "
        f"split blocks={'on' if split_blocks else 'off'})"
    )
    if newly_added_behaviors:
        click.echo(
            "Behaviors added to project.json from source: " + ", ".join(newly_added_behaviors)
        )
    else:
        click.echo("No new behaviors added to project.json.")
