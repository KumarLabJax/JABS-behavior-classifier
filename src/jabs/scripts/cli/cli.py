"""The JABS CLI

This module provides a command-line interface to interact with a JABS project.
Initially, it was developed as a collect-all of smaller utilities that didn't
warrant their own scripts, but it might eventually evolve into a more
comprehensive tool for managing JABS projects (possibly integrating
functionality from existing JABS scripts such as `jabs-init` or `jabs-merge`).
"""

import logging
from collections.abc import Container
from pathlib import Path

import click
from rich.console import Console

from jabs.classifier import Classifier, MlflowLoggingError, mlflow_available, parse_kv_tags
from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode, ClassifierType, CrossValidationGroupingStrategy
from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.io.annotations import AnnotationStoreError
from jabs.io.internal.pose.convert_to_nwb import require_nwb_support
from jabs.io.internal.pose_file.cli import main as pose_file_main
from jabs.project import (
    Project,
    export_training_data,
    export_training_data_multiclass,
    get_videos_to_prune,
)
from jabs.scripts.n_jobs_option import n_jobs_option, resolve_n_jobs

from .behavior_tables import behavior_tables_command
from .classifier_info import classifier_info_command
from .compute_features import compute_features_command
from .convert_from_sleap import convert_from_sleap_command
from .convert_parquet import convert_parquet_command
from .cross_validation import run_cross_validation
from .draw_path import draw_path_command
from .evaluate import evaluate_command
from .export_classifier import export_classifier_command
from .export_video import export_video_command
from .label_filter_options import label_filter_from_options, label_filter_options
from .labels import labels_group
from .link_nwb_video import link_nwb_video_command
from .merge_behavior_tables import merge_behavior_tables_command
from .merge_projects import merge_projects_command
from .optional_extras import missing_extra_error
from .pose_cache_options import pose_cache_dir_option
from .postprocessing import apply_postprocessing_command
from .sample_frames import sample_frames_command
from .sample_pose_intervals import sample_pose_intervals_command
from .update_labels import update_labels_command
from .update_pose import update_pose_command

# find out which classifiers are supported in this environment
CLASSIFIER_CHOICES = Classifier().classifier_choices()


def default_classifier_name(choices: Container[ClassifierType]) -> str:
    """Return the default value for a ``--classifier`` option.

    The ``--classifier`` options below accept ``ClassifierType`` *names* (see their
    ``click.Choice``), so the default has to be a name as well: the enum's ``value`` is
    a display string, and ``ClassifierType.RANDOM_FOREST.value`` ("Random Forest") is
    not a valid choice.

    Args:
        choices: Classifier types available in this environment.

    Returns:
        A lowercased ``ClassifierType`` name: XGBoost when it is available, otherwise
        RandomForest, which is always available.
    """
    preferred = (
        ClassifierType.XGBOOST
        if ClassifierType.XGBOOST in choices
        else ClassifierType.RANDOM_FOREST
    )
    return preferred.name.lower()


DEFAULT_CLASSIFIER: str = default_classifier_name(CLASSIFIER_CHOICES)


logger = logging.getLogger(__name__)


@click.group(context_settings={"max_content_width": 120})
@click.option("--verbose", is_flag=True, help="Enable verbose output.")
@click.pass_context
def cli(ctx: click.Context, verbose):
    """JABS CLI."""
    ctx.ensure_object(dict)
    ctx.obj["VERBOSE"] = verbose


cli.add_command(apply_postprocessing_command)
cli.add_command(behavior_tables_command)
cli.add_command(classifier_info_command)
cli.add_command(compute_features_command)
cli.add_command(draw_path_command)
cli.add_command(evaluate_command)
cli.add_command(export_classifier_command)
cli.add_command(convert_from_sleap_command)
cli.add_command(convert_parquet_command)
cli.add_command(merge_behavior_tables_command)
cli.add_command(labels_group)
cli.add_command(merge_projects_command)
cli.add_command(update_pose_command)
cli.add_command(update_labels_command)
cli.add_command(sample_pose_intervals_command)
cli.add_command(sample_frames_command)
cli.add_command(export_video_command)
cli.add_command(link_nwb_video_command)


@cli.command(name="export-training")
@click.argument(
    "directory",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "--behavior",
    required=False,
    default=None,
    type=str,
    help="Behavior to export. Required for binary-mode projects; ignored for multi-class projects.",
)
@click.option(
    "--classifier",
    "classifier",
    default=DEFAULT_CLASSIFIER,
    type=click.Choice([c.name for c in CLASSIFIER_CHOICES], case_sensitive=False),
    help=f"Default classifier set in the training file. Default is '{DEFAULT_CLASSIFIER}'.",
)
@click.option(
    "--outfile",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    required=False,
    help=(
        "Optional path to write the exported training data file. "
        "Default is <project_dir>/<behavior>_training_<YYYYMMDD_HHMMSS>.h5 (binary) "
        "or <project_dir>/multiclass_training_<YYYYMMDD_HHMMSS>.h5 (multi-class)."
    ),
)
@label_filter_options
@click.pass_context
def export_training(
    ctx: click.Context,
    directory: Path,
    behavior: str | None,
    classifier: str,
    outfile: Path | None,
    only_editors: tuple[str, ...],
    exclude_editors: tuple[str, ...],
    agents: str,
    exclude_legacy: bool,
):
    """Export training data for a JABS project directory.

    For binary-mode projects, --behavior is required. For multi-class projects, all
    behaviors are exported together and --behavior is not used.

    Videos marked "Exclude from Training" are left out of the export. By default AI labels
    no person has confirmed are left out too; the label options change which labels are
    exported, and the file records the selection and the counts by source.
    """
    classifier_type = ClassifierType[classifier.upper()]
    jabs_project = Project(directory, enable_session_tracker=False)
    jabs_project.training_label_filter = label_filter_from_options(
        only_editors, exclude_editors, agents, exclude_legacy
    )
    classifier_mode = jabs_project.settings_manager.classifier_mode

    if classifier_mode == ClassifierMode.MULTICLASS:
        if behavior is not None:
            click.echo("Note: --behavior is ignored for multi-class projects.")
        if ctx.obj["VERBOSE"]:
            click.echo("Exporting multi-class training data with the following parameters:")
            click.echo(f"\tClassifier type: {classifier}")
            click.echo(f"\tJABS project directory: {directory}")
        console = Console()
        status_text = f"Exporting multi-class training data (classifier={classifier_type.name})"
        try:
            with console.status(status_text, spinner="dots"):
                outfile = export_training_data_multiclass(
                    jabs_project,
                    jabs_project.feature_manager.capabilities,
                    classifier_type,
                    out_file=outfile,
                )
        except ValueError as e:
            raise click.ClickException(str(e)) from e
    else:
        if behavior is None:
            raise click.ClickException("--behavior is required for binary-mode projects.")
        if behavior not in jabs_project.settings["behavior"]:
            raise click.ClickException(f"Behavior '{behavior}' not found in project.")
        if ctx.obj["VERBOSE"]:
            click.echo("Exporting training data with the following parameters:")
            click.echo(f"\tBehavior: {behavior}")
            click.echo(f"\tClassifier type: {classifier}")
            click.echo(f"\tJABS project directory: {directory}")
        console = Console()
        status_text = (
            f"Exporting training data (behavior={behavior}, classifier={classifier_type.name})"
        )
        try:
            with console.status(status_text, spinner="dots"):
                outfile = export_training_data(
                    jabs_project,
                    behavior,
                    jabs_project.feature_manager.capabilities,
                    classifier_type,
                    out_file=outfile,
                )
        except ValueError as e:
            raise click.ClickException(str(e)) from e

    # unusable videos (including any refused while collecting features) are left
    # out of the export; say so once
    jabs_project.warn_unusable_videos()
    exported = (
        [MULTICLASS_NONE_BEHAVIOR, *jabs_project.settings_manager.behavior_names]
        if classifier_mode == ClassifierMode.MULTICLASS
        else [behavior]
    )
    for line in jabs_project.label_provenance(exported).describe():
        click.echo(line)
    for video, reason in sorted(jabs_project.training_skipped.items()):
        click.echo(f"Warning: not using the labels of {video}: {reason}")
    click.echo(f"Exported training data to {outfile}")


@cli.command(name="rename-behavior")
@click.argument(
    "directory",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.argument(
    "old-name",
    type=str,
)
@click.argument(
    "new-name",
    type=str,
)
@click.pass_context
def rename_behavior(ctx: click.Context, directory: Path, old_name: str, new_name: str) -> None:
    """Rename a behavior in a JABS project.

    The new name is also written into the behavior's saved classifier. A classifier saved
    as a pickle by an earlier JABS release is converted to HDF5, which that release can't
    read. If the project's classifier can't be loaded here, nothing is renamed.
    """
    # Args:
    #    ctx: Click context.
    #    directory (Path): Path to the JABS project directory.
    #    old_name (str): Current name of the behavior to rename.
    #    new_name (str): New name for the behavior.
    #
    # Raises:
    #    click.ClickException: If the old behavior name does not exist or
    #        the new behavior name already exists.

    if ctx.obj["VERBOSE"]:
        click.echo("Renaming behavior with the following parameters:")
        click.echo(f"\tOld behavior name: {old_name}")
        click.echo(f"\tNew behavior name: {new_name}")
        click.echo(f"\tJABS project directory: {directory}")

    if not Project.is_valid_project_directory(directory):
        raise click.ClickException(f"Invalid JABS project directory: {directory}")

    jabs_project = Project(directory, enable_session_tracker=False)

    # validate that the old behavior exists in the project
    if old_name not in jabs_project.settings["behavior"]:
        raise click.ClickException(f"Behavior '{old_name}' not found in project.")

    # validate that the new behavior does not already exist in the project
    if new_name in jabs_project.settings["behavior"]:
        raise click.ClickException(f"Behavior '{new_name}' already exists in project.")

    console = Console()
    status_text = f"Renaming behavior '{old_name}' to '{new_name}'"
    with console.status(status_text, spinner="dots"):
        try:
            jabs_project.rename_behavior(old_name, new_name)
        except KeyError as e:
            # a video already has labels under the new name; str() would quote the message
            raise click.ClickException(str(e.args[0])) from e
        except (ValueError, OSError) as e:
            raise click.ClickException(str(e)) from e
        except AnnotationStoreError as e:
            raise click.ClickException(
                f"{e}. Some videos may already have the new name. Run the command again to "
                "finish the rename."
            ) from e


def _delete_pruned_file(path: Path, description: str) -> None:
    """Delete one of a pruned video's files, reporting a failure without stopping.

    ``prune`` removes several files per video - the video, its pose file, an
    optional parquet file and every derived file - and most of them are optional,
    so a file that is already gone is not an error. Anything else is reported and
    the prune carries on: one undeletable file should not leave the rest of a
    video's files behind.

    Args:
        path: File to delete.
        description: What the file is, used in the warning so the user can tell
            which of a video's files could not be removed.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except Exception as e:
        click.echo(f"Warning: failed to delete {description} {path}: {e}")


@cli.command(name="prune")
@click.argument(
    "directory",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Filter by behavior name. If provided, only videos labeled for this behavior will be retained; otherwise, all videos with any labeled behavior are kept.",
)
@click.pass_context
def prune(ctx: click.Context, directory: Path, behavior: str | None):
    """Prune unused videos from a JABS project directory."""
    if not Project.is_valid_project_directory(directory):
        raise click.ClickException(f"Invalid JABS project directory: {directory}")

    project = Project(directory)
    videos_to_prune = get_videos_to_prune(project, behavior)

    if not videos_to_prune:
        click.echo("No videos to prune.")
        return

    click.echo(
        f"Found {len(videos_to_prune)} videos to prune out of {len(project.video_manager.videos)} total videos."
    )
    click.echo("The following videos will be removed:")
    for video_path in videos_to_prune:
        click.echo(f" - {video_path.video_path.name}")

    confirm = click.confirm("Do you want to proceed with pruning these videos?", default=False)

    if not confirm:
        click.echo("Pruning cancelled.")
        return

    for video_paths in videos_to_prune:
        # get related files that also need to be cleaned up
        derived_files = project.get_derived_file_paths(video_paths.video_path.name)

        _delete_pruned_file(video_paths.video_path, "video file")
        _delete_pruned_file(video_paths.pose_path, "pose file")

        # remove parquet files too, these aren't used by JABS but may be present in
        # envision derived JABS projects
        _delete_pruned_file(video_paths.video_path.with_suffix(".parquet"), "parquet file")

        for file in derived_files:
            _delete_pruned_file(file, "derived file")

        # remove from the project.json file
        project.settings_manager.remove_video_from_project_file(
            video_paths.video_path.name, sync=False
        )
    project.settings_manager.save_project_file()


@cli.command(name="cross-validation")
@click.argument(
    "directory",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        path_type=Path,
    ),
)
@click.option(
    "-k",
    type=int,
    default=0,
    show_default=True,
    help="Number of cross-validation splits (0 for all splits). A value below the number "
    "of valid splits holds out a randomly chosen subset of the groups, drawn afresh on "
    "each run.",
)
@click.option(
    "--behavior",
    type=str,
    default=None,
    help="Behavior to perform cross-validation on. Required for binary projects; can be quoted "
    "if it contains spaces and must match an existing behavior in the project. Ignored for "
    "multi-class projects, which cross-validate all behaviors together.",
)
@click.option(
    "--grouping-strategy",
    type=click.Choice(["video", "individual", "filename"], case_sensitive=False),
    default=None,
    help=(
        "Cross validation grouping strategy. If not provided, use the project setting. "
        "The 'filename' strategy groups videos by a regular expression applied to their "
        "filenames and requires --grouping-pattern (or a pattern saved in the project)."
    ),
)
@click.option(
    "--grouping-pattern",
    "grouping_pattern",
    type=str,
    default=None,
    help=(
        "Regular expression used to extract a grouping key from each video filename. "
        "Only used with '--grouping-strategy filename'. If not provided, the pattern saved "
        "in the project settings is used."
    ),
)
@click.option(
    "--classifier",
    "classifier",
    default=DEFAULT_CLASSIFIER,
    type=click.Choice([c.name for c in CLASSIFIER_CHOICES], case_sensitive=False),
    help=f"Default classifier set in the training file. Default is '{DEFAULT_CLASSIFIER}'.",
)
@click.option(
    "--report-file",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
    default=None,
    help="Optional path to write the cross-validation report. "
    "Report format will be determined by extension (.md for Markdown, .json for JSON). "
    "If not provided, a default filename will be used.",
)
@click.option(
    "--postprocessing/--no-postprocessing",
    "evaluate_postprocessing",
    default=None,
    help="Also report cross-validation metrics with the behavior's prediction "
    "postprocessing pipeline applied, so raw and postprocessed performance can be "
    "compared. This re-predicts each held-out group's full tracks, costing roughly "
    "one classification pass over the labeled identities. Binary mode only. "
    "Defaults to the behavior's saved project setting.",
)
@click.option(
    "--mlflow",
    "mlflow_env",
    is_flag=False,
    flag_value="",
    default=None,
    metavar="ENV_FILE",
    help="Enable opt-in MLflow logging of the cross-validation results (aggregate "
    "metrics, params, the training report artifact, and a zip of the project's "
    "annotations). Optionally takes a path to a "
    ".env file holding MLFLOW_* settings (tracking URI, experiment, auth, TLS); with no "
    "path, those are read from the ambient environment. Absent leaves the command's "
    "behavior unchanged. Requires the optional 'mlflow' extra "
    "(pip install 'jabs-behavior-classifier[mlflow]').",
)
@click.option(
    "--mlflow-experiment",
    "mlflow_experiment",
    type=str,
    default=None,
    metavar="NAME",
    help="With --mlflow, the MLflow experiment to log the run under. If not provided, "
    "defaults to the MLFLOW_EXPERIMENT_NAME environment variable, else 'jabs-<behavior>' "
    "(one experiment per behavior, or per behavior set for multi-class projects, "
    "e.g. 'jabs-Walk+Run'). "
    "No-op without --mlflow.",
)
@click.option(
    "--mlflow-tag",
    "mlflow_tags",
    multiple=True,
    metavar="KEY=VALUE",
    help="With --mlflow, add a free-form run tag (repeatable), e.g. purpose=baseline. "
    "Merges over the auto-derived tags. No-op without --mlflow.",
)
@click.option(
    "--mlflow-no-report",
    "mlflow_no_report",
    is_flag=True,
    help="With --mlflow, skip uploading the training report artifact. No-op without --mlflow.",
)
@click.option(
    "--mlflow-no-annotations",
    "mlflow_no_annotations",
    is_flag=True,
    help="With --mlflow, skip uploading the zipped label files (jabs/annotations or "
    "jabs/labels). No-op without --mlflow.",
)
@label_filter_options
@n_jobs_option
@click.pass_context
def cross_validation(
    ctx: click.Context,
    directory: Path,
    behavior: str | None,
    k: int,
    grouping_strategy: str | None,
    grouping_pattern: str | None,
    classifier: str,
    report_file: Path | None,
    evaluate_postprocessing: bool | None,
    mlflow_env: str | None,
    mlflow_experiment: str | None,
    mlflow_tags: tuple[str, ...],
    mlflow_no_report: bool,
    mlflow_no_annotations: bool,
    only_editors: tuple[str, ...],
    exclude_editors: tuple[str, ...],
    agents: str,
    exclude_legacy: bool,
    n_jobs: int | None,
):
    """Run leave-one-group-out cross-validation for a JABS project.

    By default AI labels no person has confirmed are left out; the label options change
    which labels are used, and the counts by source are printed.
    """
    if report_file is not None and report_file.suffix.lower() not in {".md", ".json"}:
        raise click.ClickException(
            "Report file must have a .md (Markdown) or .json (JSON) extension."
        )

    cv_grouping_by_name = {
        "video": CrossValidationGroupingStrategy.VIDEO,
        "individual": CrossValidationGroupingStrategy.INDIVIDUAL,
        "filename": CrossValidationGroupingStrategy.FILENAME_PATTERN,
    }
    cv_grouping = cv_grouping_by_name[grouping_strategy.lower()] if grouping_strategy else None

    # --mlflow: absent -> None (disabled); bare flag -> "" (ambient env);
    # with a path -> that .env file.
    mlflow_enabled = mlflow_env is not None
    mlflow_env_file: Path | None = None
    parsed_mlflow_tags: dict[str, str] = {}

    # If MLflow logging was explicitly requested but the optional 'mlflow' extra
    # is not installed, fail fast before running the (potentially long)
    # cross-validation rather than silently producing a run with no logging.
    if mlflow_enabled and not mlflow_available():
        raise click.ClickException(
            "MLflow logging was requested (--mlflow) but the optional 'mlflow' "
            "dependency is not installed. Install it with "
            "\"pip install 'jabs-behavior-classifier[mlflow]'\", or omit --mlflow."
        )

    # Only interpret the other MLflow options when logging is actually enabled.
    # They are documented as no-ops without --mlflow, so e.g. a malformed
    # --mlflow-tag is ignored rather than failing the command.
    if mlflow_enabled:
        if mlflow_env:
            # Validate an explicit --mlflow env-file path up front. Logging runs
            # only after the (potentially long) cross-validation, so a missing
            # file should fail fast here (exit 1) instead of aborting the push at
            # the very end (exit 3). expanduser() so a literal '~' still resolves.
            mlflow_env_file = Path(mlflow_env).expanduser()
            if not mlflow_env_file.is_file():
                raise click.ClickException(f"--mlflow env file not found: {mlflow_env_file}")
        try:
            parsed_mlflow_tags = parse_kv_tags(list(mlflow_tags))
        except ValueError as e:
            raise click.ClickException(str(e)) from e

    try:
        classifier_type = ClassifierType[classifier.upper()]
        run_cross_validation(
            directory,
            behavior,
            classifier_type,
            cv_grouping,
            k,
            report_file,
            grouping_regex=grouping_pattern,
            evaluate_postprocessing=evaluate_postprocessing,
            mlflow_enabled=mlflow_enabled,
            mlflow_env_file=mlflow_env_file,
            mlflow_experiment=mlflow_experiment,
            mlflow_tags=parsed_mlflow_tags,
            mlflow_log_report=not mlflow_no_report,
            mlflow_log_annotations=not mlflow_no_annotations,
            n_jobs=resolve_n_jobs(n_jobs),
            label_filter=label_filter_from_options(
                only_editors, exclude_editors, agents, exclude_legacy
            ),
        )
    except MlflowLoggingError:
        # Cross-validation and the report succeeded; only the optional MLflow
        # push failed (already reported on the console). Use a distinct, non-zero
        # exit code so automation can tell this apart from a CV failure.
        ctx.exit(3)
    except Exception as e:
        raise click.ClickException(str(e)) from e


@cli.command(name="convert-to-nwb")
@click.argument(
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.argument(
    "output",
    type=click.Path(dir_okay=False, writable=True, path_type=Path),
)
@click.option(
    "--multisubject",
    is_flag=True,
    default=False,
    help=(
        "Write a single multi-subject NWB file (using the ndx-multisubjects "
        "extension) instead of the default one file per identity. The combined "
        "file is written directly to OUTPUT."
    ),
)
@click.option(
    "--session-description",
    type=str,
    default=None,
    help="NWB session description string. Defaults to 'JABS PoseEstimation Data'.",
)
@click.option(
    "--subjects",
    "subjects_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Path to a JSON file containing per-animal biological metadata. "
        "Required: the DANDI archive rejects output without it. "
        "Keys are identity names: use the external IDs from the pose file "
        "if present (e.g. 'mouse_a'), or 'subject_1', 'subject_2', … (1-based) if "
        "the pose file has no external IDs. "
        "Every identity needs species (Latin binomial, e.g. 'Mus musculus'), "
        "sex ('M', 'F', 'O' or 'U'), and age (ISO 8601 duration, e.g. 'P70D') "
        "or date_of_birth (ISO 8601 datetime). "
        "Optional fields: subject_id (defaults to the identity name), genotype, "
        "strain, weight ('[numeric] [unit]', e.g. '25 g'), description, and the "
        "study-specific fields cfi, cfi_norm, pll (numbers), diet, housing_id, "
        "test_chamber (strings)."
    ),
)
@click.option(
    "--session-metadata",
    "session_metadata_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Path to a JSON file containing NWB session-level metadata. "
        "Supported keys: session_start_time (ISO 8601 string), "
        "experimenter (string or list of strings), "
        "lab, institution, experiment_description, session_id (strings), "
        "keywords (list of strings), batch and tester (strings, aging study)."
    ),
)
@click.option(
    "--segmentation/--no-segmentation",
    default=True,
    help=(
        "Whether to include instance segmentation contours alongside the pose skeleton. "
        "Defaults to --segmentation. Segmentation needs a pose file that actually contains "
        "it: version 6 or newer and generated with segmentation, which is optional even in "
        "v6+. Files without it convert the same either way."
    ),
)
@pose_cache_dir_option
@click.pass_context
def convert_to_nwb(
    ctx: click.Context,
    input_path: Path,
    output: Path,
    multisubject: bool,
    session_description: str | None,
    subjects_path: Path | None,
    session_metadata_path: Path | None,
    segmentation: bool,
    cache_dir: Path | None,
) -> None:
    """DEPRECATED: use jabs-pose-file convert-to-nwb.

    This command forwards its arguments to ``jabs-pose-file convert-to-nwb``,
    from the jabs-io package, which takes the same arguments and options.

    INPUT_PATH is a JABS pose file: a unified <video>_pose.h5 file, or a legacy
    <video>_pose_est_v<N>.h5 file (v2-v8). The format is told by the filename.

    OUTPUT is the destination NWB file. By default one file per identity is
    written: OUTPUT is a naming template and is not created directly; instead
    one file per identity is written as {output_stem}_{identity_name}.nwb in the
    same directory. With --multisubject, a single combined file is written
    directly to OUTPUT.

    --subjects is required: the conversion fails without the biological metadata
    the DANDI archive demands.

    Example:

    \b
        jabs-pose-file convert-to-nwb session_pose_est_v6.h5 session.nwb \\
            --subjects subjects.json
    """
    logger.warning(
        "jabs-cli convert-to-nwb is deprecated and will be removed; "
        "use jabs-pose-file convert-to-nwb instead."
    )
    try:
        require_nwb_support(multisubject=multisubject)
    except MissingOptionalDependencyError as e:
        raise missing_extra_error(e) from e

    # Options as --name=value and the paths after "--", so a value that starts
    # with "-" is never read as an option.
    args = ["--multisubject"] if multisubject else []
    if session_description is not None:
        args.append(f"--session-description={session_description}")
    if subjects_path is not None:
        args.append(f"--subjects={subjects_path}")
    if session_metadata_path is not None:
        args.append(f"--session-metadata={session_metadata_path}")
    if not segmentation:
        args.append("--no-segmentation")
    if cache_dir is not None:
        args.append(f"--cache-dir={cache_dir}")
    ctx.exit(pose_file_main(["convert-to-nwb", *args, "--", str(input_path), str(output)]))


def main():
    """Entry point for the JABS CLI."""
    cli(obj={})


if __name__ == "__main__":
    main()
