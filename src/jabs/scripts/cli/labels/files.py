"""``jabs-cli labels`` commands for the label files themselves: migrate, check and git support."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import click

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.io.annotations import AnnotationStoreError, LocalAnnotationStore
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelFormatError,
    PoseMergeConflict,
    decode_jsonl,
    encode_jsonl,
    merge3,
)
from jabs.io.project import (
    MigrationError,
    ProjectPaths,
    label_format_status,
    load_project_settings,
    migrate_project,
)

from .common import emit, json_option, label_store, project_paths

MERGE_DRIVER_NAME = "jabs-labels"
"""The name ``.gitattributes`` gives the label merge driver."""


@click.command(name="migrate")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--assume-editor",
    metavar="NAME",
    help="Attribute labels in files that name no valid labeler to this person, rather "
    "than 'unknown'. Every migrated label is marked legacy either way.",
)
@json_option
def migrate_command(directory: Path, assume_editor: str | None, as_json: bool) -> None:
    """Migrate a project's labels to label format 2, which records who set each label.

    The migration is one way: older JABS versions refuse to open a migrated project.
    The format 1 files are moved into jabs/archive/, not deleted. Every converted label is
    marked legacy, because a format 1 label an AI wrote under a person's name cannot be
    told apart. An interrupted migration is finished the next time the project is opened.
    """
    paths = project_paths(directory)
    try:
        editor = None if assume_editor is None else Editor(assume_editor)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--assume-editor") from e
    try:
        result = migrate_project(
            paths,
            assume_editor=editor,
            progress=None if as_json else _progress_printer(),
        )
    except MigrationError as e:
        raise click.ClickException(str(e)) from e
    lines = [
        f"Migrated {len(result.reports)} label file(s) in {directory} to label format 2.",
        *[f"  {line}" for line in result.messages()],
    ]
    lines.extend(f"Format 1 labels archived in {archive}" for archive in result.archives)
    emit(
        as_json,
        {
            "migrated": result.migrated,
            "files": len(result.reports),
            "reports": [r.to_dict() for r in result.reports],
            "reconverted": result.reconverted,
            "archives": [str(a) for a in result.archives],
        },
        lines,
    )


def _progress_printer() -> Callable[[int, int], None]:
    """Return a callback that prints conversion progress every 100 files."""

    def report(done: int, total: int) -> None:
        if done == total or done % 100 == 0:
            click.echo(f"  converted {done} of {total}", err=True)

    return report


@click.command(name="check")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--fix", is_flag=True, help="Rewrite valid files that are not in canonical form.")
@json_option
def check_command(directory: Path, fix: bool, as_json: bool) -> None:
    """Validate a project's label files.

    Reports files that are invalid (naming the line), files that are valid but not
    canonical (as a clean git merge can leave them), frames labeled as more than one
    behavior in a multi-class project, and behaviors the project does not define.
    """
    paths = project_paths(directory)
    store = label_store(paths)
    if not isinstance(store, LocalAnnotationStore) or store.label_format != 2:
        raise click.ClickException("labels check needs a project in label format 2")
    settings = load_project_settings(paths.project_file)
    defined = set(settings.behavior_names)
    if settings.classifier_mode == ClassifierMode.MULTICLASS:
        defined.add(MULTICLASS_NONE_BEHAVIOR)
    problems: list[dict[str, object]] = []
    fixed: list[str] = []
    for name in store.document_filenames():
        path = store.document_path(name)
        data = path.read_bytes()
        try:
            document = store.load_labels(name)
        except LabelFormatError as e:
            problems.append({"file": name, "line": e.line, "problem": str(e)})
            continue
        assert document is not None
        if encode_jsonl(document).encode("utf-8") != data:
            if fix:
                try:
                    _rewrite(store, document, path)
                    fixed.append(name)
                except (AnnotationStoreError, ValueError) as e:
                    problems.append({"file": name, "line": None, "problem": f"not rewritten: {e}"})
            else:
                problems.append({"file": name, "line": None, "problem": "not in canonical form"})
        for problem in document.validate():
            problems.append({"file": name, "line": None, "problem": problem})
        for behavior in document.behaviors(include_cleared=True):
            if behavior not in defined:
                problems.append(
                    {
                        "file": name,
                        "line": None,
                        "problem": f"behavior {behavior!r} is not defined",
                    }
                )
    lines = [f"{p['file']}: {p['problem']}" for p in problems]
    lines.extend(f"{name}: rewritten in canonical form" for name in fixed)
    if not problems and not fixed:
        lines.append("All label files are valid.")
    emit(as_json, {"problems": problems, "fixed": fixed}, lines)
    if problems:
        sys.exit(1)


def _rewrite(store: LocalAnnotationStore, document: LabelDocument, path: Path) -> None:
    """Save a label file in canonical form, unless another program saved it meanwhile.

    A document is saved to the file named after its video. The header can name another video,
    if the video's files were renamed or copied, so it gets the name of the file it is from.

    Raises:
        ValueError: If the header's video name has no extension to give the new name.
    """
    if store.document_path(document.video) != path:
        video = path.stem + Path(document.video).suffix
        if store.document_path(video) != path:
            raise ValueError(f"its header names another video, {document.video!r}")
        document.rename_video(video)
    store.save_labels(document)


@click.command(name="git-setup")
@click.argument(
    "repository",
    required=False,
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@json_option
def git_setup_command(repository: Path, as_json: bool) -> None:
    """Register the label merge driver in a git clone's configuration.

    Git does not version merge-driver definitions, so every clone runs this once. Label
    files are mapped to the driver by jabs/labels/.gitattributes, which migration writes.
    """
    git = shutil.which("git")
    if git is None:
        raise click.ClickException("git is not installed")
    for key, value in (
        (f"merge.{MERGE_DRIVER_NAME}.name", "JABS label merge driver"),
        (f"merge.{MERGE_DRIVER_NAME}.driver", "jabs-cli labels git-merge-driver %O %A %B %P"),
    ):
        subprocess.run([git, "-C", str(repository), "config", key, value], check=True)
    emit(
        as_json,
        {"repository": str(repository), "merge_driver": MERGE_DRIVER_NAME},
        [f"Registered the {MERGE_DRIVER_NAME} merge driver in {repository}"],
    )


@click.command(name="git-merge-driver")
@click.argument("base", type=click.Path(path_type=Path))
@click.argument("ours", type=click.Path(path_type=Path))
@click.argument("theirs", type=click.Path(path_type=Path))
@click.argument("pathname", type=str)
def git_merge_driver_command(base: Path, ours: Path, theirs: Path, pathname: str) -> None:
    """Merge a label file frame by frame, for git (%O %A %B %P).

    Writes the merged file over OURS. Exits 0 when the merge is clean and 1 when it
    resolved conflicts, which it prints; the file is valid either way. Refuses (exit 2)
    when it cannot tell from PATHNAME whether the project is multi-class.
    """
    exclusive = _exclusive_for(Path(pathname))
    if exclusive is None:
        click.echo(f"jabs-labels: cannot find the project of {pathname}; not merging", err=True)
        sys.exit(2)
    try:
        base_text = base.read_text(encoding="utf-8")
        base_document = (
            None if not base_text.strip() else decode_jsonl(base_text, exclusive=exclusive)
        )
        ours_document = decode_jsonl(ours.read_text(encoding="utf-8"), exclusive=exclusive)
        theirs_document = decode_jsonl(theirs.read_text(encoding="utf-8"), exclusive=exclusive)
    except (OSError, LabelFormatError) as e:
        click.echo(f"jabs-labels: {pathname}: {e}", err=True)
        sys.exit(2)
    try:
        result = merge3(base_document, ours_document, theirs_document)
    except ValueError as e:
        click.echo(f"jabs-labels: {pathname}: {e}; not merging", err=True)
        sys.exit(2)
    ours.write_text(encode_jsonl(result.document), encoding="utf-8", newline="\n")
    if result.conflicts:
        for conflict in result.conflicts:
            click.echo(f"jabs-labels: {pathname}: {conflict.describe()}", err=True)
        if any(isinstance(c, PoseMergeConflict) for c in result.conflicts):
            click.echo(
                f"jabs-labels: {pathname}: kept our side; resolve by choosing a side", err=True
            )
        sys.exit(1)


def _exclusive_for(pathname: Path) -> bool | None:
    """Return whether the project a label file belongs to is multi-class, or None if unknown.

    ``pathname`` is the file's path in the repository, ``<project>/jabs/labels/<video>.jsonl``.
    """
    parts = pathname.parts
    if len(parts) < 3 or parts[-3:-1] != ("jabs", "labels"):
        return None
    project_dir = Path(*parts[:-3]) if len(parts) > 3 else Path(".")
    paths = ProjectPaths(project_dir)
    if not paths.project_file.exists():
        return None
    try:
        settings = load_project_settings(paths.project_file)
    except (OSError, ValueError):
        return None
    if label_format_status(paths, settings).label_format != 2:
        return None
    return settings.classifier_mode == ClassifierMode.MULTICLASS


__all__ = [
    "check_command",
    "git_merge_driver_command",
    "git_setup_command",
    "migrate_command",
]
