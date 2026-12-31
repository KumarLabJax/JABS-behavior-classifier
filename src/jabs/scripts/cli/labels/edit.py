"""``jabs-cli labels`` commands that change labels: set, clear, apply, remove, confirm, reassign.

Every change names its editor (see :mod:`.common`), and goes through
:func:`jabs.io.annotations.edit_labels`: after a conflict with another session's save it
is applied again to the labels as they are now, never merged, so an agent's change skips
whatever a person labeled in the meantime. Changes are checked against the video's pose
file first: identities and frames must exist, and labels made against another pose are
refused.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import click

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierMode
from jabs.io.annotations import (
    AnnotationConflict,
    AnnotationStore,
    AnnotationStoreError,
    PoseConflictError,
    edit_labels,
)
from jabs.io.labels import (
    AgentPolicy,
    EditOp,
    Editor,
    EditResult,
    LabelDocument,
    LabelEdit,
    LabelFilter,
    LabelValue,
)
from jabs.io.pose_estimation import PoseOpenError, open_pose_file
from jabs.io.project import ProjectPaths, ProjectReader, load_project_settings

from .common import editor_options, emit, json_option, label_store, project_paths, resolve_editor

F = TypeVar("F", bound=Callable[..., Any])


class _VideoPose:
    """What a change needs from one video's pose file: frames, identities and pose hash."""

    def __init__(self, paths: ProjectPaths, video: str) -> None:
        reader = ProjectReader(paths.project_dir)
        if video not in reader.videos():
            raise click.ClickException(f"{video} is not a video in the project")
        pose_path = reader.pose_files().get(video)
        if pose_path is None:
            raise click.ClickException(f"{video} has no pose file")
        try:
            with open_pose_file(pose_path, paths.cache_dir, read_only_cache=True) as pose:
                self.num_frames = pose.num_frames
                self.num_identities = pose.num_identities
                self.data_hash = pose.data_hash
        except PoseOpenError as e:
            raise click.ClickException(f"cannot open the pose file of {video}: {e.reason}") from e
        self.video = video

    def check(self, identity: int, start: int, end: int) -> None:
        """Refuse an identity or frames the pose does not have."""
        if not 0 <= identity < self.num_identities:
            raise click.ClickException(
                f"{self.video} has identities 0 to {self.num_identities - 1}, not {identity}"
            )
        if not 0 <= start <= end < self.num_frames:
            raise click.ClickException(
                f"{self.video} has frames 0 to {self.num_frames - 1}; {start}-{end} is not a "
                "valid range in it"
            )

    def check_document(self, document: LabelDocument) -> None:
        """Refuse labels made against another pose, and record the hash in labels without one."""
        if document.pose is None:
            document.pose = self.data_hash
        elif document.pose != self.data_hash:
            raise PoseConflictError(
                self.video,
                document.pose,
                self.data_hash,
                message=(
                    f"The labels of {self.video} were made against a different pose file. "
                    "Put that pose file back. To use another one, then move the labels to it "
                    "with jabs-cli update-pose."
                ),
            )

    def new_document(self, exclusive: bool) -> Callable[[], LabelDocument]:
        """Return a factory for the document of a video that has no labels yet."""

        def make() -> LabelDocument:
            document = LabelDocument.new(self.video, self.num_frames, exclusive=exclusive)
            document.pose = self.data_hash
            return document

        return make


def _edit_video(
    store: AnnotationStore,
    pose: _VideoPose,
    change: Callable[[LabelDocument], EditResult],
) -> EditResult:
    """Apply a change to one video's labels through the store."""

    def edit(document: LabelDocument) -> EditResult:
        pose.check_document(document)
        return change(document)

    try:
        return edit_labels(
            store, pose.video, edit, new_document=pose.new_document(store.exclusive)
        )
    except (AnnotationConflict, AnnotationStoreError) as e:
        raise click.ClickException(str(e)) from e
    except ValueError as e:
        raise click.ClickException(str(e)) from e


def _check_behaviors(paths: ProjectPaths, behaviors: Iterable[str]) -> None:
    """Refuse to label a behavior the project does not have, such as a misspelled one.

    JABS neither shows such labels nor trains on them.

    Raises:
        click.ClickException: Naming the project's behaviors.
    """
    settings = load_project_settings(paths.project_file)
    known = list(settings.behavior_names)
    if settings.classifier_mode == ClassifierMode.MULTICLASS:
        known.append(MULTICLASS_NONE_BEHAVIOR)
    unknown = sorted(set(behaviors) - set(known))
    if unknown:
        raise click.ClickException(
            f"the project has no behavior {', '.join(map(repr, unknown))}. Its behaviors are: "
            f"{', '.join(known) or 'none'}. Add a new one in JABS first."
        )


def _labeled_videos(
    paths: ProjectPaths, store: AnnotationStore, videos: tuple[str, ...]
) -> list[str]:
    """Return the videos a project-wide change applies to.

    Args:
        paths: The project's paths.
        store: Its label store.
        videos: The videos named on the command line, or none for every video with labels.

    Raises:
        click.ClickException: If a named video is not in the project.
    """
    known = ProjectReader(paths.project_dir).videos()
    for video in videos:
        if video not in known:
            raise click.ClickException(f"{video} is not a video in the project")
    if not videos:
        files = {store.document_path(video).name for video in known}
        for name in store.document_filenames():
            if name not in files:
                click.echo(f"Warning: {name} is for no video in the project; skipped", err=True)
    return [video for video in videos or known if store.has_document(video)]


def _change_each(
    store: AnnotationStore,
    videos: Iterable[str],
    change: Callable[[LabelDocument], EditResult],
) -> tuple[dict[str, EditResult], dict[str, str]]:
    """Apply a change that needs no pose file to each video, going on after a failure.

    Returns:
        What changed in each video that was saved, and why each other one was not.
    """
    results: dict[str, EditResult] = {}
    failed: dict[str, str] = {}
    for video in videos:
        try:
            results[video] = edit_labels(store, video, change)
        except (AnnotationStoreError, ValueError, OSError) as e:
            failed[video] = str(e)
    return results, failed


def _format_2_store(directory: Path) -> tuple[ProjectPaths, AnnotationStore]:
    """Open a project's label store, refusing a format 1 project, which records no editors."""
    paths = project_paths(directory)
    store = label_store(paths)
    if store.label_format != 2:
        raise click.ClickException(
            "This project's labels are in label format 1, which cannot record who made them. "
            "Migrate it first with `jabs-cli labels migrate`."
        )
    return paths, store


def _report(
    as_json: bool,
    editor: Editor,
    results: dict[str, EditResult],
    failed: dict[str, str] | None = None,
) -> None:
    """Print what a change did, per video, and exit 1 if any video was not changed."""
    lines = [
        f"{video}: {r.frames_changed} frame(s) changed"
        + (
            f", {r.frames_skipped} skipped because a person labeled them"
            if r.frames_skipped
            else ""
        )
        + (f", {r.annotations_deleted} annotation(s) deleted" if r.annotations_deleted else "")
        for video, r in results.items()
    ]
    data = {
        "editor": editor.user,
        "agent": editor.agent,
        "videos": {video: r.to_dict() for video, r in results.items()},
    }
    if failed is not None:
        data["failed"] = failed
        lines.extend(f"{video}: not changed: {reason}" for video, reason in failed.items())
    emit(as_json, data, lines)
    if failed:
        sys.exit(1)


def _span_options(func: F) -> F:
    """Add the options that name one span of one track."""
    options = [
        click.option("--video", required=True, help="The video."),
        click.option("--identity", required=True, type=int, help="The identity."),
        click.option("--behavior", required=True, help="The behavior."),
        click.option("--start", required=True, type=int, help="The first frame, inclusive."),
        click.option("--end", required=True, type=int, help="The last frame, inclusive."),
    ]
    for option in reversed(options):
        func = option(func)
    return func


@click.command(name="set")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_span_options
@click.option(
    "--value",
    type=click.Choice(["behavior", "not-behavior"], case_sensitive=False),
    default="behavior",
    show_default=True,
    help="The label. In a multi-class project, label the background with --behavior None.",
)
@editor_options
@json_option
def set_command(
    directory: Path,
    video: str,
    identity: int,
    behavior: str,
    start: int,
    end: int,
    value: str,
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Label a span of frames.

    An agent's label skips frames a person labeled, unless --overwrite-human is given.
    """
    editor = resolve_editor(editor_name, agent_name, as_human)
    paths, store = _format_2_store(directory)
    _check_behaviors(paths, [behavior])
    pose = _VideoPose(paths, video)
    pose.check(identity, start, end)
    label = LabelValue.BEHAVIOR if value.lower() == "behavior" else LabelValue.NOT_BEHAVIOR
    result = _edit_video(
        store,
        pose,
        lambda d: d.set_label(
            behavior, identity, start, end, label, editor, overwrite_human=overwrite_human
        ),
    )
    _report(as_json, editor, {video: result})


@click.command(name="clear")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_span_options
@editor_options
@json_option
def clear_command(
    directory: Path,
    video: str,
    identity: int,
    behavior: str,
    start: int,
    end: int,
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Remove the labels of a span of frames, recording who removed them."""
    editor = resolve_editor(editor_name, agent_name, as_human)
    paths, store = _format_2_store(directory)
    pose = _VideoPose(paths, video)
    pose.check(identity, start, end)
    result = _edit_video(
        store,
        pose,
        lambda d: d.clear(behavior, identity, start, end, editor, overwrite_human=overwrite_human),
    )
    _report(as_json, editor, {video: result})


def _read_edits(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list or JSON Lines file of edits."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        records = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise click.ClickException(f"{path} line {number}: not valid JSON: {e}") from e
    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict) or not isinstance(record.get("video"), str):
            raise click.ClickException(f"{path}: edit {i} has no video")
    return records


@click.command(name="apply")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--edits",
    "edits_file",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help='A JSON list or JSON Lines file of edits, each like {"video": "v.mp4", "op": "set", '
    '"behavior": "grooming", "identity": 0, "start": 10, "end": 20, "value": "behavior"}. '
    "op is set, clear or confirm.",
)
@editor_options
@json_option
def apply_command(
    directory: Path,
    edits_file: Path,
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Apply many edits in one command, as an agent proposing dozens of bouts would.

    Every edit is checked first, and any invalid one stops the command before anything is
    saved. Each video is then saved on its own, all of its edits or none; if one fails,
    the output says which videos were saved.
    """
    editor = resolve_editor(editor_name, agent_name, as_human)
    paths, store = _format_2_store(directory)
    by_video: dict[str, list[LabelEdit]] = defaultdict(list)
    for i, record in enumerate(_read_edits(edits_file), start=1):
        try:
            by_video[record["video"]].append(LabelEdit.from_dict(record))
        except ValueError as e:
            raise click.ClickException(f"edit {i}: {e}") from e
    _check_behaviors(
        paths,
        (e.behavior for edits in by_video.values() for e in edits if e.op is EditOp.SET),
    )
    poses: dict[str, _VideoPose] = {}
    for video, edits in by_video.items():
        pose = _VideoPose(paths, video)
        for edit in edits:
            pose.check(edit.identity, edit.start, edit.end)
        trial = store.load_labels(video) or pose.new_document(store.exclusive)()
        try:
            pose.check_document(trial)
            trial.apply(edits, editor, overwrite_human=overwrite_human)
        except (ValueError, PoseConflictError) as e:
            raise click.ClickException(f"{video}: {e}") from e
        poses[video] = pose
    results: dict[str, EditResult] = {}
    for video, edits in by_video.items():
        try:
            results[video] = _edit_video(
                store,
                poses[video],
                lambda d, edits=edits: d.apply(edits, editor, overwrite_human=overwrite_human),
            )
        except click.ClickException as e:
            saved = ", ".join(results) or "none"
            raise click.ClickException(f"{video}: {e.message} (videos saved: {saved})") from e
    _report(as_json, editor, results)


@click.command(name="remove")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--video", "videos", multiple=True, help="Only this video (repeatable).")
@click.option("--behavior", "behaviors", multiple=True, help="Only this behavior (repeatable).")
@click.option("--by-agent", "by_agents", multiple=True, help="Labels this agent set (repeatable).")
@click.option(
    "--by-editor", "by_editors", multiple=True, help="Labels this person is accountable for."
)
@click.option("--ai-only", is_flag=True, help="Only unconfirmed AI labels.")
@editor_options
@json_option
def remove_command(
    directory: Path,
    videos: tuple[str, ...],
    behaviors: tuple[str, ...],
    by_agents: tuple[str, ...],
    by_editors: tuple[str, ...],
    ai_only: bool,
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Remove the labels a selection names, such as one agent's proposals.

    The removed frames are marked as cleared by the editor. Without --behavior, the
    timeline annotations the selection names are deleted too.
    """
    if not (by_agents or by_editors or ai_only):
        raise click.UsageError("say whose labels to remove: --by-agent, --by-editor or --ai-only")
    editor = resolve_editor(editor_name, agent_name, as_human)
    paths, store = _format_2_store(directory)
    label_filter = LabelFilter(
        users=frozenset(by_editors) if by_editors else None,
        only_agents=frozenset(by_agents) if by_agents else None,
        agents=AgentPolicy.ONLY if ai_only else AgentPolicy.INCLUDE,
    )

    def change(document: LabelDocument) -> EditResult:
        if not behaviors:
            return document.remove_where(label_filter, editor, overwrite_human=overwrite_human)
        total = EditResult()
        for behavior in behaviors:
            total += document.remove_where(
                label_filter, editor, behavior=behavior, overwrite_human=overwrite_human
            )
        return total

    # which frames an editor labeled doesn't depend on the pose, so its file isn't needed
    _report(as_json, editor, *_change_each(store, _labeled_videos(paths, store, videos), change))


@click.command(name="confirm")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--video", required=True, help="The video.")
@click.option("--behavior", "behaviors", multiple=True, help="Only this behavior (repeatable).")
@click.option("--identity", "identities", multiple=True, type=int, help="Only this identity.")
@click.option("--start", type=int, help="The first frame, inclusive. Default: the first.")
@click.option("--end", type=int, help="The last frame, inclusive. Default: the last.")
@click.option("--proposals-of", "agents", multiple=True, help="Only this agent's proposals.")
@editor_options
@json_option
def confirm_command(
    directory: Path,
    video: str,
    behaviors: tuple[str, ...],
    identities: tuple[int, ...],
    start: int | None,
    end: int | None,
    agents: tuple[str, ...],
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Confirm AI proposals: they become the person's labels, and keep the agent's name.

    Only agents' labels are confirmed; labels people made are left as they are. Agents
    cannot confirm.
    """
    editor = resolve_editor(editor_name, agent_name, as_human)
    if editor.is_agent:
        raise click.UsageError("an agent cannot confirm labels; a person has to")
    paths, store = _format_2_store(directory)
    pose = _VideoPose(paths, video)
    first = 0 if start is None else start
    last = pose.num_frames - 1 if end is None else end
    if first > last:
        raise click.BadParameter("--start is after --end")

    def change(document: LabelDocument) -> EditResult:
        edits = [
            LabelEdit(
                EditOp.CONFIRM,
                run.behavior,
                run.identity,
                max(run.start, first),
                min(run.end, last),
            )
            for run in document.runs()
            if run.editor.is_agent
            and (not agents or run.editor.agent in agents)
            and (not behaviors or run.behavior in behaviors)
            and (not identities or run.identity in identities)
            and run.end >= first
            and run.start <= last
        ]
        return document.apply(edits, editor) if edits else EditResult()

    _report(as_json, editor, {video: _edit_video(store, pose, change)})


@click.command(name="reassign")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--from", "old", required=True, metavar="NAME", help="The editor name to replace.")
@click.option("--to", "new", required=True, metavar="NAME", help="The editor name to use instead.")
@click.option("--video", "videos", multiple=True, help="Only this video (repeatable).")
@editor_options
@json_option
def reassign_command(
    directory: Path,
    old: str,
    new: str,
    videos: tuple[str, ...],
    editor_name: str | None,
    agent_name: str | None,
    as_human: bool,
    overwrite_human: bool,
    as_json: bool,
) -> None:
    """Rename a person on every label and annotation, for one person known by two names.

    Each label keeps its agent and its other attribution, so this cannot turn an agent's
    label into a person's. An agent needs --overwrite-human, since the labels are a
    person's.
    """
    editor = resolve_editor(editor_name, agent_name, as_human)
    if editor.is_agent and not overwrite_human:
        raise click.UsageError(
            "reassign changes who labels a person made are credited to, which an agent may do "
            "only with --overwrite-human. If a person directed this change, pass --as-human "
            "instead of --agent."
        )
    try:
        Editor(new)
    except ValueError as e:
        raise click.BadParameter(str(e), param_hint="--to") from e
    paths, store = _format_2_store(directory)
    results, failed = _change_each(
        store,
        _labeled_videos(paths, store, videos),
        lambda d: EditResult(frames_changed=d.reassign(old, new)),
    )
    _report(as_json, editor, results, failed)
