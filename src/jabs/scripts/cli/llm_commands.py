"""LLM- and automation-friendly CLI subcommands for full JABS project control.

Provides structured ``--json`` and human-readable subcommands on ``jabs-cli`` so
coding agents, LLMs, and automated pipelines can inspect, configure, label,
validate, train, classify, and search both Binary and Multi-Class JABS projects
without requiring the Qt GUI:

- ``jabs-cli status``: Project summary, class counts, CV readiness, and classifier state.
- ``jabs-cli config``: Update mode, behaviors, window size, class balancing, and features.
- ``jabs-cli labels``: List, add/set, clear, and validate behavior/None annotations.
- ``jabs-cli train``: Train and persist a Binary or Multi-Class classifier + training report.
- ``jabs-cli predict``: Run project-level inference into ``jabs/predictions/``.
- ``jabs-cli search``: Query manual labels, predictions, or timeline annotations.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import click
import numpy as np
from rich.console import Console
from rich.table import Table

from jabs.behavior.postprocessing import PostprocessingPipeline
from jabs.behavior_search import (
    LabelBehaviorSearchQuery,
    PredictionBehaviorSearchQuery,
    PredictionSearchKind,
    TimelineAnnotationSearchQuery,
    search_behaviors,
)
from jabs.classifier import (
    Classifier,
    MultiClassClassifier,
    TrainingReportData,
    classifier_utils,
    enabled_stage_configs,
    included_row_mask,
    run_leave_one_group_out_cv,
    save_training_report,
)
from jabs.classifier.inference import predict_identity
from jabs.classifier.training_report import generate_json_report
from jabs.core.constants import (
    CLASSIFIER_MODE_KEY,
    CV_GROUPING_KEY,
    CV_GROUPING_REGEX_KEY,
    FINAL_TRAIN_SEED,
    MULTICLASS_NONE_BEHAVIOR,
)
from jabs.core.enums import (
    ClassifierMode,
    ClassifierType,
    CrossValidationGroupingStrategy,
    ProjectDistanceUnit,
)
from jabs.core.utils.process_pool_manager import ProcessPoolManager, resolve_worker_count
from jabs.feature_extraction import DEFAULT_WINDOW_SIZE, IdentityFeatures
from jabs.project import Project, VideoLabels
from jabs.project.parallel_workers import preload_worker_modules
from jabs.project.prediction_manager import MULTICLASS_PREDICTION_KEY

logger = logging.getLogger(__name__)

BEHAVIOR_HOTKEYS: tuple[str, ...] = ("A", "S", "D", "F", "G", "H", "J", "K")
CLASSIFIER_CHOICES = Classifier().classifier_choices()
DEFAULT_CLASSIFIER_NAME: str = (
    ClassifierType.XGBOOST.name.lower()
    if ClassifierType.XGBOOST in CLASSIFIER_CHOICES
    else ClassifierType.RANDOM_FOREST.name.lower()
)


def _open_valid_project(directory: Path, process_pool: ProcessPoolManager | None = None) -> Project:
    """Validate and open a JABS project directory without session tracking.

    Args:
        directory: Path to the JABS project directory.
        process_pool: Optional worker pool for parallel feature extraction and loading.

    Returns:
        Loaded ``Project`` instance.

    Raises:
        click.ClickException: If ``directory`` is not a valid JABS project.
    """
    if not directory.is_dir() or not Project.is_valid_project_directory(directory):
        raise click.ClickException(f"Invalid JABS project directory: {directory}")
    return Project(directory, process_pool=process_pool, enable_session_tracker=False)


_default_open_valid_project = _open_valid_project


def _included_counts(project: Project, counts: dict) -> dict:
    """Filter a ``project.counts(...)`` dictionary to videos not excluded from training."""
    if not counts:
        return {}
    sm = project.settings_manager
    return {
        video: identities
        for video, identities in counts.items()
        if not sm.is_video_excluded(video)
    }


def _effective_multiclass_settings(project: Project) -> dict[str, Any]:
    """Return the active multi-class behavior/feature settings for ``project``."""
    defaults = dict(project.get_project_defaults())
    behaviors = list(project.settings_manager.behavior_names)
    if behaviors:
        first_beh = project.settings_manager.get_behavior(behaviors[0])
        if isinstance(first_beh, dict) and first_beh:
            defaults.update(first_beh)
    return defaults


def _try_load_project_classifier(
    project: Project, behavior: str | None = None
) -> Classifier | MultiClassClassifier | None:
    """Attempt to load a saved Binary or Multi-Class classifier from ``project``."""
    if hasattr(project, "try_load_classifier"):
        return project.try_load_classifier(behavior) if behavior else project.try_load_classifier()
    sm = project.settings_manager
    if sm.classifier_mode == ClassifierMode.MULTICLASS:
        clf_mc = MultiClassClassifier(list(sm.behavior_names))
        try:
            if project.load_classifier(clf_mc):
                return clf_mc
        except Exception:
            return None
        return None
    if not behavior:
        return None
    clf = Classifier()
    try:
        if project.load_classifier(clf, behavior):
            return clf
    except Exception:
        return None
    return None


def build_project_status(project: Project) -> dict[str, Any]:
    """Assemble a comprehensive status dictionary for a Binary or Multi-Class project.

    Args:
        project: Open JABS project.

    Returns:
        JSON-serializable status dictionary covering mode, behaviors, shortcuts,
        videos, settings, per-class counts, CV readiness, and trained classifiers.
    """
    sm = project.settings_manager
    mode = sm.classifier_mode
    behaviors = sorted(sm.behavior_names)
    videos = sorted(project.video_manager.videos)
    excluded_videos = sorted(v for v in videos if sm.is_video_excluded(v))
    included_videos = [v for v in videos if not sm.is_video_excluded(v)]
    strategy = sm.cv_grouping_strategy
    regex = sm.cv_grouping_regex

    hotkey_map = {
        beh: BEHAVIOR_HOTKEYS[idx]
        for idx, beh in enumerate(behaviors)
        if idx < len(BEHAVIOR_HOTKEYS)
    }
    distance_unit = (
        "cm" if project.feature_manager.distance_unit == ProjectDistanceUnit.CM else "pixel"
    )

    if mode == ClassifierMode.MULTICLASS:
        eff_settings = _effective_multiclass_settings(project)
        all_classes = [MULTICLASS_NONE_BEHAVIOR, *behaviors]
        counts_by_class = {
            cls_name: _included_counts(project, project.counts(cls_name))
            for cls_name in all_classes
        }
        train_ready = bool(
            behaviors
            and MultiClassClassifier.label_threshold_met(
                counts_by_behavior=counts_by_class,
                behavior_names=all_classes,
                min_groups=0,
                cv_grouping_strategy=strategy,
                cv_grouping_regex=regex,
            )
        )
        valid_cv_groups = (
            int(
                MultiClassClassifier.count_label_threshold(
                    counts_by_behavior=counts_by_class,
                    behavior_names=all_classes,
                    cv_grouping_strategy=strategy,
                    cv_grouping_regex=regex,
                )
            )
            if behaviors
            else 0
        )
        overlapping_videos = project.get_overlapping_behavior_label_videos()

        class_summary: list[dict[str, Any]] = []
        for cls_name in all_classes:
            cls_counts = counts_by_class[cls_name]
            frames = 0
            bouts = 0
            cv_groups = 0
            for _vid, id_dict in cls_counts.items():
                for _ident, c_entry in id_dict.items():
                    f_tuple = c_entry.get(
                        "fragmented_frame_counts", c_entry.get("unfragmented_frame_counts", (0, 0))
                    )
                    f_pos = int(f_tuple[0])
                    b_pos = int(c_entry["unfragmented_bout_counts"][0])
                    frames += f_pos
                    bouts += b_pos
                    if f_pos >= MultiClassClassifier.LABEL_THRESHOLD:
                        cv_groups += 1
            hotkey = "C" if cls_name == MULTICLASS_NONE_BEHAVIOR else hotkey_map.get(cls_name)
            class_summary.append(
                {
                    "class_name": cls_name,
                    "is_background": cls_name == MULTICLASS_NONE_BEHAVIOR,
                    "hotkey": hotkey,
                    "frames": frames,
                    "bouts": bouts,
                    "identities_ge_10_frames": cv_groups,
                    "threshold_met": frames >= MultiClassClassifier.LABEL_THRESHOLD,
                }
            )

        clf = _try_load_project_classifier(project)
        clf_path = project.project_paths.classifier_dir / "__multiclass__.pickle"
        clf_settings = clf.project_settings if clf is not None else None
        classify_ready = bool(
            clf is not None
            and clf_settings is not None
            and clf_settings.get("window_size") == eff_settings.get("window_size")
            and clf_settings.get("balance_labels") == eff_settings.get("balance_labels")
            and clf_settings.get("symmetric_behavior") == eff_settings.get("symmetric_behavior")
        )
        classifiers_info: dict[str, Any] = {
            "__multiclass__": {
                "exists": clf_path.is_file(),
                "loadable": clf is not None,
                "path": str(clf_path),
                "classifier_type": clf.classifier_name if clf is not None else None,
                "behavior_names": list(clf.behavior_names) if clf is not None else behaviors,
                "trained_settings": (
                    {
                        "window_size": clf_settings.get("window_size"),
                        "balance_labels": clf_settings.get("balance_labels"),
                        "symmetric_behavior": clf_settings.get("symmetric_behavior"),
                    }
                    if clf_settings
                    else None
                ),
                "classify_ready": classify_ready,
            }
        }
    else:
        eff_settings = (
            dict(sm.get_behavior(behaviors[0]))
            if behaviors
            else dict(project.get_project_defaults())
        )
        overlapping_videos = []
        class_summary = []
        classifiers_info = {}
        any_train_ready = False
        max_cv_groups = 0

        probe_clf = Classifier()
        for beh in behaviors:
            inc_counts = _included_counts(project, project.counts(beh))
            f_pos = 0
            f_neg = 0
            b_pos = 0
            b_neg = 0
            for _vid, id_dict in inc_counts.items():
                for _ident, c_entry in id_dict.items():
                    f_tuple = c_entry.get(
                        "fragmented_frame_counts", c_entry.get("unfragmented_frame_counts", (0, 0))
                    )
                    f_pos += int(f_tuple[0])
                    f_neg += int(f_tuple[1])
                    b_pos += int(c_entry["unfragmented_bout_counts"][0])
                    b_neg += int(c_entry["unfragmented_bout_counts"][1])
            beh_ready = bool(
                probe_clf.label_threshold_met(
                    inc_counts,
                    0,
                    cv_grouping_strategy=strategy,
                    cv_grouping_regex=regex,
                )
            )
            beh_groups = int(
                probe_clf.count_label_threshold(
                    inc_counts,
                    cv_grouping_strategy=strategy,
                    cv_grouping_regex=regex,
                )
            )
            any_train_ready = any_train_ready or beh_ready
            max_cv_groups = max(max_cv_groups, beh_groups)
            class_summary.append(
                {
                    "class_name": beh,
                    "is_background": False,
                    "hotkey": "Z",
                    "frames": f_pos,
                    "bouts": b_pos,
                    "not_behavior_frames": f_neg,
                    "not_behavior_bouts": b_neg,
                    "valid_cv_groups": beh_groups,
                    "threshold_met": beh_ready,
                }
            )
            beh_settings = sm.get_behavior(beh)
            loaded_clf = _try_load_project_classifier(project, beh)
            clf_settings = loaded_clf.project_settings if loaded_clf is not None else None
            classify_ready = bool(
                loaded_clf is not None
                and clf_settings is not None
                and clf_settings.get("window_size") == beh_settings.get("window_size")
                and clf_settings.get("balance_labels") == beh_settings.get("balance_labels")
                and clf_settings.get("symmetric_behavior")
                == beh_settings.get("symmetric_behavior")
            )
            classifiers_info[beh] = {
                "exists": loaded_clf is not None,
                "loadable": loaded_clf is not None,
                "classifier_type": loaded_clf.classifier_name if loaded_clf is not None else None,
                "trained_settings": (
                    {
                        "window_size": clf_settings.get("window_size"),
                        "balance_labels": clf_settings.get("balance_labels"),
                        "symmetric_behavior": clf_settings.get("symmetric_behavior"),
                    }
                    if clf_settings
                    else None
                ),
                "classify_ready": classify_ready,
            }
        train_ready = any_train_ready
        valid_cv_groups = max_cv_groups

    return {
        "project_dir": str(project.dir.resolve()),
        "classifier_mode": mode.value,
        "behaviors": behaviors,
        "classes": [MULTICLASS_NONE_BEHAVIOR, *behaviors]
        if mode == ClassifierMode.MULTICLASS
        else behaviors,
        "gui_shortcuts": {
            "behavior_select": hotkey_map,
            "animal_select": "0-9",
            "label_active_behavior": "Z",
            "clear_label": "X",
            "label_none_or_not_behavior": "C",
        },
        "num_videos": len(videos),
        "num_included_videos": len(included_videos),
        "excluded_videos": excluded_videos,
        "settings": {
            "window_size": eff_settings.get("window_size", DEFAULT_WINDOW_SIZE),
            "balance_labels": bool(eff_settings.get("balance_labels", False)),
            "symmetric_behavior": bool(eff_settings.get("symmetric_behavior", False)),
            "social": bool(eff_settings.get("social", False)),
            "fft": bool(eff_settings.get("fft", False)),
            "window": bool(eff_settings.get("window", True)),
            "segmentation": bool(eff_settings.get("segmentation", False)),
            "cv_grouping_strategy": strategy.value,
            "cv_grouping_regex": regex,
            "distance_unit": distance_unit,
            "cache_format": project.cache_format.value,
        },
        "train_ready": train_ready,
        "valid_cv_groups": valid_cv_groups,
        "overlapping_label_videos": overlapping_videos,
        "class_summary": class_summary,
        "classifiers": classifiers_info,
    }


@click.command(name="status")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output project status as machine-readable JSON.",
)
def status_command(directory: Path, as_json: bool) -> None:
    """Inspect a JABS project's mode, behaviors, label counts, CV groups, and classifiers."""
    project = _open_valid_project(directory)
    status = build_project_status(project)

    if as_json:
        click.echo(json.dumps(status, indent=2))
        return

    console = Console()
    console.print(
        f"\n[bold]JABS Project:[/bold] {status['project_dir']}\n"
        f"[bold]Mode:[/bold] {status['classifier_mode']} | "
        f"[bold]Videos:[/bold] {status['num_included_videos']}/{status['num_videos']} included | "
        f"[bold]Window Size:[/bold] {status['settings']['window_size']} | "
        f"[bold]Balance Labels:[/bold] {status['settings']['balance_labels']} | "
        f"[bold]Train Ready:[/bold] {status['train_ready']} "
        f"({status['valid_cv_groups']} valid CV groups)"
    )

    table = Table(title="Class & Label Summary")
    table.add_column("Key", justify="center")
    table.add_column("Class / Behavior", justify="left")
    table.add_column("Frames", justify="right")
    table.add_column("Bouts", justify="right")
    table.add_column("CV Groups / Tracks", justify="right")
    table.add_column("Ready", justify="center")

    for row in status["class_summary"]:
        groups_val = row.get("identities_ge_10_frames", row.get("valid_cv_groups", 0))
        table.add_row(
            f"[{row['hotkey']}]" if row.get("hotkey") else "-",
            str(row["class_name"]),
            f"{row['frames']:,}",
            f"{row['bouts']:,}",
            str(groups_val),
            "OK" if row["threshold_met"] else "LOW (<10f)",
        )
    console.print(table)


@click.command(name="config")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--mode",
    type=click.Choice(["binary", "multiclass"], case_sensitive=False),
    default=None,
    help="Set project classifier mode ('binary' or 'multiclass').",
)
@click.option(
    "--add-behavior",
    "add_behaviors",
    type=str,
    multiple=True,
    help="Add a behavior class to the project (repeatable).",
)
@click.option(
    "--archive-behavior",
    "archive_behaviors",
    type=str,
    multiple=True,
    help="Archive and remove a behavior class from the project (repeatable).",
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Target behavior for binary-mode settings updates (in multiclass mode, all behaviors are synced).",
)
@click.option(
    "--window-size",
    type=click.IntRange(min=1),
    default=None,
    help="Set feature window size (synced across all behaviors in multiclass mode).",
)
@click.option(
    "--balance-labels/--no-balance-labels",
    default=None,
    help="Enable or disable class balancing during training.",
)
@click.option(
    "--symmetric-behavior/--no-symmetric-behavior",
    default=None,
    help="Enable or disable left/right symmetric behavior augmentation.",
)
@click.option(
    "--grouping-strategy",
    type=click.Choice(["individual", "video", "filename"], case_sensitive=False),
    default=None,
    help="Set cross-validation grouping strategy.",
)
@click.option(
    "--grouping-pattern",
    type=str,
    default=None,
    help="Regex pattern for 'filename' cross-validation grouping strategy.",
)
@click.option("--social/--no-social", default=None, help="Enable or disable social features.")
@click.option("--fft/--no-fft", default=None, help="Enable or disable FFT window features.")
@click.option(
    "--window-features/--no-window-features",
    default=None,
    help="Enable or disable window features.",
)
@click.option(
    "--segmentation/--no-segmentation",
    default=None,
    help="Enable or disable segmentation features.",
)
@click.option(
    "--exclude-video",
    "exclude_videos",
    type=str,
    multiple=True,
    help="Exclude a video from classifier training (repeatable).",
)
@click.option(
    "--include-video",
    "include_videos",
    type=str,
    multiple=True,
    help="Include a previously excluded video in classifier training (repeatable).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output updated project status as JSON.",
)
def config_command(
    directory: Path,
    mode: str | None,
    add_behaviors: tuple[str, ...],
    archive_behaviors: tuple[str, ...],
    behavior: str | None,
    window_size: int | None,
    balance_labels: bool | None,
    symmetric_behavior: bool | None,
    grouping_strategy: str | None,
    grouping_pattern: str | None,
    social: bool | None,
    fft: bool | None,
    window_features: bool | None,
    segmentation: bool | None,
    exclude_videos: tuple[str, ...],
    include_videos: tuple[str, ...],
    as_json: bool,
) -> None:
    """Update JABS project mode, behaviors, and classifier/feature settings."""
    project = _open_valid_project(directory)
    sm = project.settings_manager

    # 1. Update top-level settings (mode, CV grouping)
    settings_section = dict(sm.project_settings.get("settings", {}))
    settings_changed = False
    if mode is not None:
        settings_section[CLASSIFIER_MODE_KEY] = ClassifierMode(mode.lower()).value
        settings_changed = True
    if grouping_strategy is not None:
        grouping_map = {
            "individual": CrossValidationGroupingStrategy.INDIVIDUAL.value,
            "video": CrossValidationGroupingStrategy.VIDEO.value,
            "filename": CrossValidationGroupingStrategy.FILENAME_PATTERN.value,
        }
        settings_section[CV_GROUPING_KEY] = grouping_map[grouping_strategy.lower()]
        settings_changed = True
    if grouping_pattern is not None:
        settings_section[CV_GROUPING_REGEX_KEY] = grouping_pattern
        settings_changed = True
    if settings_changed:
        sm.save_project_file({"settings": settings_section})

    # 2. Add or archive behaviors
    for new_beh in add_behaviors:
        cleaned = new_beh.strip()
        if not cleaned:
            raise click.ClickException("Behavior name cannot be empty.")
        if cleaned == MULTICLASS_NONE_BEHAVIOR:
            raise click.ClickException(
                f"'{MULTICLASS_NONE_BEHAVIOR}' is reserved for the background class."
            )
        if cleaned not in sm.behavior_names:
            template = (
                _effective_multiclass_settings(project)
                if sm.classifier_mode == ClassifierMode.MULTICLASS
                else {}
            )
            sm.save_behavior(cleaned, template)

    for arch_beh in archive_behaviors:
        if arch_beh not in sm.behavior_names:
            raise click.ClickException(f"Behavior '{arch_beh}' not found in project.")
        project.archive_behavior(arch_beh)

    # 3. Update per-behavior / shared multi-class settings
    behavior_updates: dict[str, Any] = {}
    if window_size is not None:
        behavior_updates["window_size"] = int(window_size)
        window_sizes = list(sm.project_settings.get("window_sizes", [DEFAULT_WINDOW_SIZE]))
        if int(window_size) not in window_sizes:
            window_sizes.append(int(window_size))
            window_sizes.sort()
            sm.save_project_file({"window_sizes": window_sizes})
    if balance_labels is not None:
        behavior_updates["balance_labels"] = bool(balance_labels)
    if symmetric_behavior is not None:
        behavior_updates["symmetric_behavior"] = bool(symmetric_behavior)
    if social is not None:
        behavior_updates["social"] = bool(social)
    if fft is not None:
        behavior_updates["fft"] = bool(fft)
    if window_features is not None:
        behavior_updates["window"] = bool(window_features)
    if segmentation is not None:
        behavior_updates["segmentation"] = bool(segmentation)

    if behavior_updates:
        if sm.classifier_mode == ClassifierMode.MULTICLASS:
            target_behaviors = list(sm.behavior_names)
            for b_name in target_behaviors:
                sm.save_behavior(b_name, dict(behavior_updates))
            defaults = dict(sm.project_settings.get("defaults", project.get_project_defaults()))
            defaults.update(behavior_updates)
            sm.save_project_file({"defaults": defaults})
        else:
            target_behaviors = [behavior] if behavior is not None else list(sm.behavior_names)
            for b_name in target_behaviors:
                if b_name not in sm.behavior_names:
                    raise click.ClickException(f"Behavior '{b_name}' not found in project.")
                sm.save_behavior(b_name, dict(behavior_updates))

    # 4. Video inclusion/exclusion
    known_videos = set(project.video_manager.videos)
    for vid in exclude_videos:
        if vid not in known_videos:
            raise click.ClickException(f"Video '{vid}' not found in project.")
        sm.set_video_excluded(vid, True)
    for vid in include_videos:
        if vid not in known_videos:
            raise click.ClickException(f"Video '{vid}' not found in project.")
        sm.set_video_excluded(vid, False)

    status = build_project_status(project)
    if as_json:
        click.echo(json.dumps(status, indent=2))
    else:
        click.echo(
            f"Updated project configuration for {project.dir} "
            f"(mode={status['classifier_mode']}, window_size={status['settings']['window_size']}, "
            f"balance_labels={status['settings']['balance_labels']})."
        )


def _apply_label_mutation(
    labels: VideoLabels,
    mode: ClassifierMode,
    identity_str: str,
    behavior: str | None,
    start: int,
    end: int,
    action: str,
    present: bool = True,
) -> list[str]:
    """Apply a mode-aware label mutation (``set`` or ``clear``) on ``VideoLabels``."""
    if action == "clear":
        if mode == ClassifierMode.MULTICLASS:
            cleared: list[str] = []
            for b_name, track in labels.iter_behavior_labels(identity_str):
                track.clear_labels(start, end)
                cleared.append(b_name)
            if behavior and behavior not in cleared:
                labels.get_track_labels(identity_str, behavior).clear_labels(start, end)
                cleared.append(behavior)
            return cleared
        if not behavior:
            raise click.ClickException("--behavior is required when clearing in binary mode.")
        labels.get_track_labels(identity_str, behavior).clear_labels(start, end)
        return [behavior]

    # action == "set"
    if mode == ClassifierMode.MULTICLASS:
        target_class = (
            MULTICLASS_NONE_BEHAVIOR
            if (behavior == MULTICLASS_NONE_BEHAVIOR or not present)
            else behavior
        )
        if not target_class:
            raise click.ClickException(
                "--behavior (or --behavior None / --not-present) is required when setting labels."
            )
        for b_name, track in labels.iter_behavior_labels(identity_str):
            if b_name != target_class:
                track.clear_labels(start, end)
        labels.get_track_labels(identity_str, target_class).label_behavior(start, end)
        return [target_class]

    if not behavior:
        raise click.ClickException("--behavior is required when setting labels in binary mode.")
    track = labels.get_track_labels(identity_str, behavior)
    if present:
        track.label_behavior(start, end)
    else:
        track.label_not_behavior(start, end)
    return [behavior]


@click.command(name="labels")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--list",
    "do_list",
    is_flag=True,
    default=False,
    help="List labeled bouts in the project (default if no action flag is given).",
)
@click.option(
    "--set",
    "do_set",
    is_flag=True,
    default=False,
    help="Label a frame range [start, end] on (--video, --identity).",
)
@click.option(
    "--clear",
    "do_clear",
    is_flag=True,
    default=False,
    help="Clear labels on [start, end] for (--video, --identity).",
)
@click.option(
    "--validate",
    "do_validate",
    is_flag=True,
    default=False,
    help="Validate project annotations against JABS training and mutual-exclusivity rules.",
)
@click.option("--video", type=str, default=None, help="Video filename (e.g. 'vid.mp4').")
@click.option("--identity", type=int, default=None, help="0-based animal identity index.")
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Behavior name (or 'None' for explicit background in multi-class mode).",
)
@click.option("--start", type=int, default=None, help="0-based inclusive start frame.")
@click.option("--end", type=int, default=None, help="0-based inclusive end frame.")
@click.option(
    "--present/--not-present",
    default=True,
    help="Label as Behavior (--present) or Not-Behavior / None (--not-present).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output results as machine-readable JSON.",
)
def labels_command(
    directory: Path,
    do_list: bool,
    do_set: bool,
    do_clear: bool,
    do_validate: bool,
    video: str | None,
    identity: int | None,
    behavior: str | None,
    start: int | None,
    end: int | None,
    present: bool,
    as_json: bool,
) -> None:
    """List, set, clear, or validate behavior annotations in a JABS project."""
    project = _open_valid_project(directory)
    sm = project.settings_manager
    mode = sm.classifier_mode

    actions_chosen = sum(bool(x) for x in (do_list, do_set, do_clear, do_validate))
    if actions_chosen > 1:
        raise click.ClickException("Choose only one of --list, --set, --clear, or --validate.")
    if actions_chosen == 0:
        do_list = True

    if do_set or do_clear:
        if video is None or identity is None or start is None or end is None:
            raise click.ClickException(
                "--video, --identity, --start, and --end are required for --set and --clear."
            )
        if video not in project.video_manager.videos:
            raise click.ClickException(f"Video '{video}' not found in project.")
        if start < 0 or end < start:
            raise click.ClickException(f"Invalid frame range: start={start}, end={end}.")

        pose = project.load_pose_est(project.video_manager.video_path(video))
        if identity < 0 or identity >= pose.num_identities:
            raise click.ClickException(
                f"Identity {identity} out of range [0, {pose.num_identities - 1}] for {video}."
            )
        if end >= pose.num_frames:
            raise click.ClickException(
                f"end={end} exceeds frame count ({pose.num_frames}) for {video}."
            )
        if (
            do_set
            and behavior is not None
            and behavior != MULTICLASS_NONE_BEHAVIOR
            and behavior not in sm.behavior_names
        ):
            raise click.ClickException(
                f"Behavior '{behavior}' is not defined in the project ({sm.behavior_names})."
            )

        video_labels = project.video_manager.load_video_labels(video)
        if video_labels is None:
            video_labels = VideoLabels(video, pose.num_frames)

        affected = _apply_label_mutation(
            labels=video_labels,
            mode=mode,
            identity_str=str(identity),
            behavior=behavior,
            start=start,
            end=end,
            action="set" if do_set else "clear",
            present=present,
        )
        project.save_annotations(video_labels, pose)
        result = {
            "action": "set" if do_set else "clear",
            "video": video,
            "identity": identity,
            "start": start,
            "end": end,
            "present": present if do_set else None,
            "affected_tracks": affected,
        }
        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(
                f"{result['action'].upper()} frames [{start}, {end}] on {video} [animal {identity}] "
                f"-> tracks={affected}"
            )
        return

    if do_validate:
        status = build_project_status(project)
        issues: list[str] = []
        if status["overlapping_label_videos"]:
            issues.append(
                f"Overlapping multi-class labels in videos: {status['overlapping_label_videos']}"
            )
        if not status["train_ready"]:
            issues.append("Not all classes meet the >= 10 labeled frames threshold.")
        if status["valid_cv_groups"] < 15:
            issues.append(
                f"valid_cv_groups ({status['valid_cv_groups']}) is below the recommended >= 15 threshold."
            )
        validation = {
            "valid": len(issues) == 0,
            "train_ready": status["train_ready"],
            "valid_cv_groups": status["valid_cv_groups"],
            "overlapping_label_videos": status["overlapping_label_videos"],
            "issues": issues,
            "class_summary": status["class_summary"],
        }
        if as_json:
            click.echo(json.dumps(validation, indent=2))
        else:
            click.echo(
                f"Validation {'PASSED' if validation['valid'] else 'FOUND ISSUES'}: "
                f"train_ready={validation['train_ready']}, "
                f"valid_cv_groups={validation['valid_cv_groups']}"
            )
            for issue in issues:
                click.echo(f"  - {issue}")
        return

    # --list
    bouts: list[dict[str, Any]] = []
    videos_to_scan = [video] if video is not None else sorted(project.video_manager.videos)
    for vid in videos_to_scan:
        anno = project.video_manager.load_annotations(vid)
        if anno is None:
            continue
        unfrag = anno.get("unfragmented_labels", anno.get("labels", {}))
        for ident_str, beh_dict in sorted(unfrag.items(), key=lambda kv: str(kv[0])):
            if identity is not None and str(identity) != str(ident_str):
                continue
            for beh_name, blocks in sorted(beh_dict.items()):
                if behavior is not None and beh_name != behavior:
                    continue
                for blk in blocks:
                    bouts.append(
                        {
                            "video": vid,
                            "identity": int(ident_str) if str(ident_str).isdigit() else ident_str,
                            "behavior": beh_name,
                            "start": int(blk["start"]),
                            "end": int(blk["end"]),
                            "frames": int(blk["end"]) - int(blk["start"]) + 1,
                            "present": bool(blk["present"]),
                        }
                    )
    payload = {"count": len(bouts), "bouts": bouts}
    if as_json:
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(f"Found {len(bouts)} labeled bout(s).")
        for b in bouts[:50]:
            state = "POS" if b["present"] else "NEG"
            click.echo(
                f"  {b['video']} [animal {b['identity']}] {b['behavior']} ({state}): "
                f"{b['start']}..{b['end']} ({b['frames']}f)"
            )


@click.command(name="train")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Behavior to train (required for binary projects; ignored in multi-class mode).",
)
@click.option(
    "--classifier",
    "classifier_name",
    default=DEFAULT_CLASSIFIER_NAME,
    type=click.Choice([c.name.lower() for c in CLASSIFIER_CHOICES], case_sensitive=False),
    show_default=True,
    help="Classifier algorithm to train.",
)
@click.option(
    "-k",
    type=int,
    default=10,
    show_default=True,
    help="Number of cross-validation splits (0 to skip CV, -1 for all valid splits).",
)
@click.option(
    "-j",
    "--n-jobs",
    "n_jobs",
    type=int,
    default=-1,
    show_default=True,
    help="Number of parallel worker threads for classifier training (-1 for all cores).",
)
@click.option(
    "--window-size",
    type=click.IntRange(min=1),
    default=None,
    help="Optional override for feature window size (persisted to project settings).",
)
@click.option(
    "--balance-labels/--no-balance-labels",
    default=None,
    help="Optional override for class balancing (persisted to project settings).",
)
@click.option(
    "--symmetric-behavior/--no-symmetric-behavior",
    default=None,
    help="Optional override for symmetric behavior (persisted to project settings).",
)
@click.option(
    "--report-file",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="Optional output path for the training report (.md or .json). Also saved to jabs/training_logs/.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output training and CV results as machine-readable JSON.",
)
def train_command(
    directory: Path,
    behavior: str | None,
    classifier_name: str,
    k: int,
    n_jobs: int,
    window_size: int | None,
    balance_labels: bool | None,
    symmetric_behavior: bool | None,
    report_file: Path | None,
    as_json: bool,
) -> None:
    """Train and save a JABS classifier (Multi-Class or Binary) and generate a training report."""
    effective_jobs = resolve_worker_count(n_jobs)
    pool = (
        ProcessPoolManager(
            max_workers=min(effective_jobs, 8),
            initializer=preload_worker_modules,
            cap_to_default=False,
            name="JABS-CLI-Train",
        )
        if effective_jobs > 1
        else None
    )
    try:
        project = (
            _open_valid_project(directory, process_pool=pool)
            if _open_valid_project is _default_open_valid_project
            else _open_valid_project(directory)
        )
        sm = project.settings_manager
        is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS
        classifier_type = ClassifierType[classifier_name.upper()]

        # Apply any CLI overrides to project settings first so GUI and pickle stay in sync
        overrides: dict[str, Any] = {}
        if window_size is not None:
            overrides["window_size"] = int(window_size)
        if balance_labels is not None:
            overrides["balance_labels"] = bool(balance_labels)
        if symmetric_behavior is not None:
            overrides["symmetric_behavior"] = bool(symmetric_behavior)

        if is_multiclass:
            behavior_names = list(sm.behavior_names)
            if not behavior_names:
                raise click.ClickException("Project has no behaviors defined.")
            if overrides:
                for b_name in behavior_names:
                    sm.save_behavior(b_name, dict(overrides))
                defaults = dict(sm.project_settings.get("defaults", project.get_project_defaults()))
                defaults.update(overrides)
                sm.save_project_file({"defaults": defaults})
            settings = _effective_multiclass_settings(project)
            classifier: Classifier | MultiClassClassifier = MultiClassClassifier(
                behavior_names, classifier_type=classifier_type, n_jobs=effective_jobs
            )
            classifier.set_dict_settings(settings)
            report_behavior_name = f"Multi-Class ({', '.join(behavior_names)})"
            report_prefix = "multiclass"
        else:
            if behavior is None:
                raise click.ClickException("--behavior is required for binary-mode projects.")
            if behavior not in sm.behavior_names:
                raise click.ClickException(f"Behavior '{behavior}' not found in project.")
            if overrides:
                sm.save_behavior(behavior, dict(overrides))
            settings = dict(sm.get_behavior(behavior))
            classifier = Classifier(classifier=classifier_type, n_jobs=effective_jobs)
            classifier.behavior_name = behavior
            classifier.set_project_settings(project, behavior)
            report_behavior_name = behavior
            report_prefix = behavior

        t0_ns = time.perf_counter_ns()
        if is_multiclass:
            features, group_mapping = project.get_multiclass_labeled_features(
                behavior_settings=settings
            )
        else:
            features, group_mapping = project.get_labeled_features(behavior)

        eval_pp = bool(not is_multiclass and behavior and sm.evaluate_postprocessing_in_cv(behavior))
        if pool is not None and (k == 0 or not eval_pp or effective_jobs >= 8):
            pool.shutdown(wait=True, cancel_futures=False)
            pool = None
            project._process_pool = None
            gc.collect()

        cv_warning: str | None = None

        def _record_warning(msg: str) -> None:
            nonlocal cv_warning
            cv_warning = msg

        cv_results = []
        if k != 0:
            effective_k: float | int = np.inf if k < 0 else k
            cv_results = run_leave_one_group_out_cv(
                classifier=classifier,
                project=project,
                features=features,
                group_mapping=group_mapping,
                behavior=behavior or "multiclass",
                k=effective_k,
                warning_callback=_record_warning,
                evaluate_postprocessing=(
                    sm.evaluate_postprocessing_in_cv(behavior)
                    if (not is_multiclass and behavior)
                    else False
                ),
            )

        full_dataset = classifier.combine_data(features["per_frame"], features["window"])
        feature_names = full_dataset.columns.to_list()
        mask = included_row_mask(features)

        if is_multiclass:
            assert isinstance(classifier, MultiClassClassifier)
            if mask is None:
                per_frame = features["per_frame"]
                window = features["window"]
                labels_by_behavior = features["labels_by_behavior"]
            else:
                per_frame = features["per_frame"][mask].reset_index(drop=True)
                window = features["window"][mask].reset_index(drop=True)
                labels_by_behavior = {
                    name: arr[mask] for name, arr in features["labels_by_behavior"].items()
                }
            classifier.set_dict_settings(settings)
            classifier.train(
                {
                    "per_frame": per_frame,
                    "window": window,
                    "labels_by_behavior": labels_by_behavior,
                    "settings": settings,
                    "feature_names": feature_names,
                },
                random_seed=FINAL_TRAIN_SEED,
            )
            project.save_classifier(classifier)
            classifier_path = project.project_paths.classifier_dir / "_multiclass.pickle"

            class_names = classifier.get_class_names()
            merged_labels, _ = classifier_utils.merge_labels(
                labels_by_behavior, classifier.behavior_names
            )
            class_frame_counts = {
                name: int(np.sum(merged_labels == idx)) for idx, name in enumerate(class_names)
            }
            class_bout_counts: dict[str, int] = {}
            for cls_name in class_names:
                bouts = 0
                for vid, vid_counts in project.counts(cls_name).items():
                    if sm.is_video_excluded(vid):
                        continue
                    for id_counts in vid_counts.values():
                        bouts += int(id_counts["unfragmented_bout_counts"][0])
                class_bout_counts[cls_name] = bouts
            frames_behavior = 0
            frames_not_behavior = 0
            bouts_behavior = 0
            bouts_not_behavior = 0
        else:
            assert isinstance(classifier, Classifier)
            assert behavior is not None
            if mask is None:
                training_data_df = full_dataset
                training_labels = features["labels"]
            else:
                training_data_df = full_dataset[mask].reset_index(drop=True)
                training_labels = features["labels"][mask]
            classifier.behavior_name = behavior
            classifier.set_project_settings(project, behavior)
            classifier.train(
                {
                    "training_data": training_data_df,
                    "training_labels": training_labels,
                    "feature_names": feature_names,
                },
                random_seed=FINAL_TRAIN_SEED,
            )
            project.save_classifier(classifier, behavior)
            classifier_path = project.project_paths.classifier_dir / f"{behavior}.pickle"

            frames_behavior = int(np.sum(training_labels == 1))
            frames_not_behavior = int(np.sum(training_labels == 0))
            bouts_behavior = 0
            bouts_not_behavior = 0
            for vid, vid_counts in project.counts(behavior).items():
                if sm.is_video_excluded(vid):
                    continue
                for id_counts in vid_counts.values():
                    bouts_behavior += int(id_counts["unfragmented_bout_counts"][0])
                    bouts_not_behavior += int(id_counts["unfragmented_bout_counts"][1])
            class_frame_counts = None
            class_bout_counts = None

        final_top_features = classifier.get_feature_importance(limit=20)
        elapsed_ms = int((time.perf_counter_ns() - t0_ns) // 1_000_000)
        unit = "cm" if project.feature_manager.distance_unit == ProjectDistanceUnit.CM else "pixel"
        now = datetime.now()

        report_data = TrainingReportData(
            behavior_name=report_behavior_name,
            classifier_type=classifier.classifier_name,
            balance_training_labels=bool(settings.get("balance_labels", False)),
            symmetric_behavior=bool(settings.get("symmetric_behavior", False)),
            distance_unit=unit,
            cv_results=cv_results,
            cv_warning=cv_warning,
            final_top_features=final_top_features,
            frames_behavior=frames_behavior,
            frames_not_behavior=frames_not_behavior,
            bouts_behavior=bouts_behavior,
            bouts_not_behavior=bouts_not_behavior,
            class_frame_counts=class_frame_counts,
            class_bout_counts=class_bout_counts,
            training_time_ms=elapsed_ms,
            timestamp=now,
            window_size=int(settings.get("window_size", DEFAULT_WINDOW_SIZE)),
            cv_grouping_strategy=sm.cv_grouping_strategy,
            cv_grouping_regex=(
                sm.cv_grouping_regex
                if sm.cv_grouping_strategy == CrossValidationGroupingStrategy.FILENAME_PATTERN
                else None
            ),
            postprocessing_stages=(
                enabled_stage_configs(sm.postprocessing_config(behavior))
                if (not is_multiclass and behavior and sm.evaluate_postprocessing_in_cv(behavior))
                else None
            ),
        )

        timestamp_str = now.strftime("%Y%m%d_%H%M%S")
        log_dir = project.project_paths.training_log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        log_report_path = log_dir / f"{report_prefix}_{timestamp_str}_training_report.md"
        save_training_report(report_data, log_report_path)
        if report_file is not None:
            save_training_report(report_data, report_file)

        json_report = generate_json_report(report_data)
        json_report["classifier_path"] = str(classifier_path)
        json_report["training_log_report_path"] = str(log_report_path)
        if report_file is not None:
            json_report["custom_report_path"] = str(report_file)

        if as_json:
            click.echo(json.dumps(json_report, indent=2))
        else:
            click.echo(
                f"Trained and saved {classifier.classifier_name} classifier to {classifier_path} "
                f"in {elapsed_ms / 1000:.2f}s (CV folds={len(cv_results)}).\n"
                f"Training report saved to: {log_report_path}"
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=False)


@click.command(name="predict")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Behavior to classify (required for binary projects; ignored in multi-class mode).",
)
@click.option(
    "--video",
    "videos",
    type=str,
    multiple=True,
    help="Restrict classification to specific video filename(s) (repeatable; default is all videos).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output prediction summary as machine-readable JSON.",
)
def predict_command(
    directory: Path,
    behavior: str | None,
    videos: tuple[str, ...],
    as_json: bool,
) -> None:
    """Classify project videos using the trained classifier and save into jabs/predictions/."""
    project = _open_valid_project(directory)
    sm = project.settings_manager
    is_multiclass = sm.classifier_mode == ClassifierMode.MULTICLASS

    if is_multiclass:
        classifier = _try_load_project_classifier(project)
        if classifier is None or not isinstance(classifier, MultiClassClassifier):
            raise click.ClickException(
                "No trained multi-class classifier found in jabs/classifiers/_multiclass.pickle. "
                "Run 'jabs-cli train' first."
            )
        project_settings = classifier.project_settings or _effective_multiclass_settings(project)
        prediction_behavior = MULTICLASS_PREDICTION_KEY
        class_names: list[str] | None = classifier.get_class_names()
        mc_pp_cfg = (
            sm.multiclass_postprocessing_config()
            if hasattr(sm, "multiclass_postprocessing_config")
            else project_settings.get("postprocessing", [])
        )
        postproc_pipeline = PostprocessingPipeline(mc_pp_cfg)
    else:
        if behavior is None:
            raise click.ClickException("--behavior is required for binary-mode projects.")
        classifier = _try_load_project_classifier(project, behavior)
        if classifier is None or not isinstance(classifier, Classifier):
            raise click.ClickException(
                f"No trained classifier found for '{behavior}'. Run 'jabs-cli train --behavior {behavior}' first."
            )
        project_settings = dict(sm.get_behavior(behavior))
        prediction_behavior = behavior
        class_names = None
        postproc_pipeline = PostprocessingPipeline(sm.postprocessing_config(behavior))

    target_videos = list(videos) if videos else list(project.video_manager.videos)
    for v in target_videos:
        if v not in project.video_manager.videos:
            raise click.ClickException(f"Video '{v}' not found in project.")

    t0_ns = time.perf_counter_ns()
    video_summaries: list[dict[str, Any]] = []

    for vid in target_videos:
        video_path = project.video_manager.video_path(vid)
        pose_est = project.load_pose_est(video_path)
        fps = pose_est.fps

        predictions: dict[int, np.ndarray] = {}
        probabilities: dict[int, np.ndarray] = {}
        postprocessed_predictions: dict[int, np.ndarray] = {}
        per_identity_counts: dict[str, dict[str, int]] = {}
        per_identity_counts_pp: dict[str, dict[str, int]] = {}

        for identity in pose_est.identities:
            features = IdentityFeatures(
                vid,
                identity,
                project.feature_dir,
                pose_est,
                fps=fps,
                op_settings=project_settings,
                cache_format=project.cache_format,
            )
            pred_res = predict_identity(
                classifier,
                features,
                int(project_settings.get("window_size", DEFAULT_WINDOW_SIZE)),
            )
            if pred_res is not None:
                predictions[identity] = pred_res.predictions
                if is_multiclass:
                    probabilities[identity] = pred_res.probabilities
                else:
                    probabilities[identity] = pred_res.confidence
            else:
                predictions[identity] = np.full(pose_est.num_frames, -1, dtype=np.int8)
                if is_multiclass and class_names is not None:
                    probabilities[identity] = np.zeros(
                        (pose_est.num_frames, len(class_names)), dtype=np.float32
                    )
                else:
                    probabilities[identity] = np.zeros(pose_est.num_frames, dtype=np.float32)

            if postproc_pipeline is not None:
                postprocessed = postproc_pipeline.run(
                    predictions[identity], probabilities[identity]
                )
                if postprocessed is not None:
                    postprocessed_predictions[identity] = postprocessed

            # Summarize predicted frame counts for this identity
            pred_arr = predictions[identity]
            if is_multiclass and class_names is not None:
                per_identity_counts[str(identity)] = {
                    cls_name: int(np.sum(pred_arr == idx))
                    for idx, cls_name in enumerate(class_names)
                }
                if identity in postprocessed_predictions:
                    pp_arr = postprocessed_predictions[identity]
                    per_identity_counts_pp[str(identity)] = {
                        cls_name: int(np.sum(pp_arr == idx))
                        for idx, cls_name in enumerate(class_names)
                    }
            else:
                assert behavior is not None
                per_identity_counts[str(identity)] = {
                    behavior: int(np.sum(pred_arr == 1)),
                    "Not_Behavior": int(np.sum(pred_arr == 0)),
                }

        project.save_predictions(
            pose_est,
            vid,
            predictions,
            probabilities,
            prediction_behavior,
            classifier,
            postprocessed_predictions=postprocessed_predictions,
            class_names=class_names,
        )
        vid_entry: dict[str, Any] = {
            "video": vid,
            "num_frames": int(pose_est.num_frames),
            "identities": per_identity_counts,
        }
        if per_identity_counts_pp:
            vid_entry["identities_postprocessed"] = per_identity_counts_pp
        video_summaries.append(vid_entry)

    elapsed_ms = int((time.perf_counter_ns() - t0_ns) // 1_000_000)
    payload = {
        "classifier_mode": sm.classifier_mode.value,
        "prediction_key": prediction_behavior,
        "class_names": class_names,
        "videos_classified": len(video_summaries),
        "elapsed_ms": elapsed_ms,
        "videos": video_summaries,
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(
            f"Classified {len(video_summaries)} video(s) in {elapsed_ms / 1000:.2f}s "
            f"(saved to jabs/predictions/)."
        )


@click.command(name="search")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--source",
    type=click.Choice(["labels", "predictions", "annotations"], case_sensitive=False),
    default="predictions",
    show_default=True,
    help="Search manual labels, classifier predictions, or timeline annotations.",
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Behavior name to filter by (omit to search across all behaviors).",
)
@click.option(
    "--kind",
    type=click.Choice(["positive", "negative", "probability"], case_sensitive=False),
    default="positive",
    show_default=True,
    help="Search kind for labels or predictions.",
)
@click.option("--min-prob", type=float, default=None, help="Minimum probability threshold.")
@click.option("--max-prob", type=float, default=None, help="Maximum probability threshold.")
@click.option(
    "--min-frames", type=int, default=None, help="Minimum contiguous bout length in frames."
)
@click.option(
    "--max-frames", type=int, default=None, help="Maximum contiguous bout length in frames."
)
@click.option("--tag", type=str, default=None, help="Tag filter when --source=annotations.")
@click.option(
    "--limit",
    type=int,
    default=100,
    show_default=True,
    help="Maximum number of search hits to return (0 for unlimited).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output search hits as machine-readable JSON.",
)
def search_command(
    directory: Path,
    source: str,
    behavior: str | None,
    kind: str,
    min_prob: float | None,
    max_prob: float | None,
    min_frames: int | None,
    max_frames: int | None,
    tag: str | None,
    limit: int,
    as_json: bool,
) -> None:
    """Search across JABS manual labels, classifier predictions, or timeline annotations."""
    project = _open_valid_project(directory)
    src = source.lower()
    k = kind.lower()

    if src == "labels":
        query = LabelBehaviorSearchQuery(
            behavior_label=behavior,
            positive=(k == "positive"),
            negative=(k == "negative"),
        )
    elif src == "predictions":
        kind_map = {
            "positive": PredictionSearchKind.POSITIVE_PREDICTION,
            "negative": PredictionSearchKind.NEGATIVE_PREDICTION,
            "probability": PredictionSearchKind.PROBABILITY_RANGE,
        }
        query = PredictionBehaviorSearchQuery(
            search_kind=kind_map[k],
            behavior_label=behavior,
            prob_greater_value=min_prob,
            prob_less_value=max_prob,
            min_contiguous_frames=min_frames,
            max_contiguous_frames=max_frames,
        )
    else:
        query = TimelineAnnotationSearchQuery(
            tag=tag,
            min_contiguous_frames=min_frames,
            max_contiguous_frames=max_frames,
        )

    hits = search_behaviors(project, query)
    total_hits = len(hits)
    if limit > 0:
        hits = hits[:limit]

    records = [
        {
            "file": h.file,
            "identity": h.identity,
            "behavior": h.behavior,
            "start_frame": int(h.start_frame),
            "end_frame": int(h.end_frame),
            "frames": int(h.end_frame) - int(h.start_frame) + 1,
        }
        for h in hits
    ]
    payload = {
        "source": src,
        "behavior": behavior,
        "kind": k,
        "total_hits": total_hits,
        "returned_hits": len(records),
        "hits": records,
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(f"Found {total_hits} hit(s) (showing {len(records)}):")
        for r in records:
            click.echo(
                f"  {r['file']} [animal {r['identity']}] {r['behavior']}: "
                f"{r['start_frame']}..{r['end_frame']} ({r['frames']}f)"
            )


@click.command(name="explore-labels")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Target behavior name (defaults to first project behavior).",
)
@click.option(
    "--space",
    type=click.Choice(["classifier", "unsupervised", "rf_proximity"], case_sensitive=False),
    default="classifier",
    show_default=True,
    help="Representation space weighting.",
)
@click.option(
    "--include-predictions/--no-predictions",
    default=False,
    show_default=True,
    help="Also extract unlabeled predicted bouts from jabs/predictions/*.h5.",
)
@click.option(
    "--max-predicted-bouts",
    type=int,
    default=500,
    show_default=True,
    help="Maximum predicted bouts to sample (70% highest doubt + 30% stratified).",
)
@click.option(
    "--top-suspects",
    type=int,
    default=20,
    show_default=True,
    help="Number of top suspect/doubt bouts to display.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Optional directory to write CSV and paired PNG+SVG summary figures.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output full Label Explorer report as machine-readable JSON.",
)
def explore_labels_command(
    directory: Path,
    behavior: str | None,
    space: str,
    include_predictions: bool,
    max_predicted_bouts: int,
    top_suspects: int,
    out_dir: Path | None,
    as_json: bool,
) -> None:
    """Audit labeled and predicted bouts in representation space (confusion, boundary slop, outliers)."""
    from jabs.label_explorer import export_explorer_summary_figure, run_label_explorer

    project = _open_valid_project(directory)
    report = run_label_explorer(
        project,
        behavior,
        include_predictions=include_predictions,
        max_predicted_bouts=max_predicted_bouts,
        space=space.lower(),  # type: ignore[arg-type]
    )

    exported_files: dict[str, str] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"label_explorer_{report.behavior}"
        csv_path = out_dir / f"{stem}.csv"
        png_path = out_dir / f"{stem}.png"
        svg_path = out_dir / f"{stem}.svg"
        report.to_dataframe().to_csv(csv_path, index=False)
        export_explorer_summary_figure(report, png_path, svg_path)
        exported_files = {
            "csv": str(csv_path.resolve()),
            "png": str(png_path.resolve()),
            "svg": str(svg_path.resolve()),
        }

    if as_json:
        payload = report.to_dict(top_n=top_suspects)
        if exported_files:
            payload["exported_files"] = exported_files
        click.echo(json.dumps(payload, indent=2))
        return

    console = Console()
    df = report.to_dataframe()
    n_lab = int((df["source"] == "labeled").sum()) if not df.empty else 0
    n_pred = int((df["source"] == "predicted").sum()) if not df.empty else 0
    console.print(
        f"\n[bold]JABS Label & Bout Explorer:[/bold] {report.behavior} ({report.space} space)\n"
        f"[bold]Bouts:[/bold] {n_lab} labeled, {n_pred} predicted | "
        f"[bold]Sub-Type Clusters:[/bold] k={report.embedding.optimal_k} "
        f"(Silhouette={report.embedding.silhouette:.3f}) | "
        f"[bold]Dual-Class CV Groups:[/bold] {report.cv_groups_count} "
        f"(ADR-0002={'OK' if report.adr0002_met else 'WARN'})\n"
        f"[bold]Runtime:[/bold] {report.timings_ms.get('total_ms', 0.0):.1f} ms"
    )

    if not df.empty:
        df_sorted = df.sort_values("confusion_score", ascending=False).head(top_suspects)
        table = Table(title=f"Top {len(df_sorted)} Suspect / High-Doubt Bouts")
        table.add_column("ID", justify="right")
        table.add_column("Source", justify="left")
        table.add_column("Class", justify="left")
        table.add_column("Video", justify="left")
        table.add_column("Animal", justify="right")
        table.add_column("Frames", justify="right")
        table.add_column("Conf/Doubt", justify="right")
        table.add_column("Trans", justify="right")
        table.add_column("Outlier", justify="right")
        table.add_column("Action", justify="left")

        for _, row in df_sorted.iterrows():
            table.add_row(
                f"#{int(row['bout_id'])}",
                str(row["source"]),
                str(row["class_name"]),
                str(row["video"]),
                str(row["identity"]),
                f"{int(row['start_frame'])}-{int(row['end_frame'])}",
                f"{float(row['confusion_score']):.2f}",
                f"{float(row['transition_score']):.2f}",
                f"{float(row['outlier_score']):.2f} ({int(row['outlier_votes_5'])}/5)",
                str(row["recommended_action"]),
            )
        console.print(table)
    if exported_files:
        console.print(f"[green]Exported files:[/green] {exported_files}")
