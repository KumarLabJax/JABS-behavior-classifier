"""``jabs-cli labels`` commands that read labels: list, blame, summary and export."""

from __future__ import annotations

import csv
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import click
import numpy as np
import numpy.typing as npt

from jabs.io.annotations import PoseConflictError
from jabs.io.labels import (
    AgentPolicy,
    LabelDocument,
    LabelFilter,
    LabelFormatError,
    LabelRun,
    LabelValue,
    annotations_table,
    attribution_summary,
    encode_jsonl,
    iter_documents,
    runs_table,
    to_v1,
)
from jabs.io.pose_estimation import PoseOpenError, open_pose_file
from jabs.io.project import ProjectReader
from jabs.project.parallel_workers import pose_mismatch

from .common import emit, json_option, label_store, project_paths

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_VALUE_NAMES = {
    LabelValue.BEHAVIOR: "behavior",
    LabelValue.NOT_BEHAVIOR: "not behavior",
    LabelValue.NONE: "cleared",
}


def _selection_filter(
    editors: tuple[str, ...], agents: tuple[str, ...], ai_only: bool
) -> LabelFilter | None:
    """Return the filter for the --editor, --agent and --ai-only options, or None."""
    if not editors and not agents and not ai_only:
        return None
    return LabelFilter(
        users=frozenset(editors) if editors else None,
        only_agents=frozenset(agents) if agents else None,
        agents=AgentPolicy.ONLY if ai_only else AgentPolicy.INCLUDE,
    )


def _run_dict(video: str, run: LabelRun) -> dict[str, object]:
    """Return a run as a JSON-ready dict."""
    data: dict[str, object] = {
        "video": video,
        "behavior": run.behavior,
        "identity": run.identity,
        "start": run.start,
        "end": run.end,
        "value": _VALUE_NAMES[run.value],
        "editor": run.editor.user,
    }
    for key in ("agent", "proposed_by"):
        if getattr(run.editor, key) is not None:
            data[key] = getattr(run.editor, key)
    if run.editor.legacy:
        data["legacy"] = True
    return data


def _selection_options(func: F) -> F:
    """Add the options that select which labels to read."""
    options = [
        click.option("--video", "videos", multiple=True, help="Only this video (repeatable)."),
        click.option(
            "--behavior", "behaviors", multiple=True, help="Only this behavior (repeatable)."
        ),
        click.option(
            "--identity", "identities", multiple=True, type=int, help="Only this identity."
        ),
        click.option(
            "--editor",
            "editors",
            multiple=True,
            help="Only labels this person is accountable for.",
        ),
        click.option("--agent", "agents", multiple=True, help="Only labels this agent set."),
        click.option("--ai-only", is_flag=True, help="Only unconfirmed AI labels."),
    ]
    for option in reversed(options):
        func = option(func)
    return func


@click.command(name="list")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@_selection_options
@click.option("--runs", is_flag=True, help="List runs (one per editor) instead of bouts.")
@click.option("--include-cleared", is_flag=True, help="With --runs, include cleared runs.")
@json_option
def list_command(
    directory: Path,
    videos: tuple[str, ...],
    behaviors: tuple[str, ...],
    identities: tuple[int, ...],
    editors: tuple[str, ...],
    agents: tuple[str, ...],
    ai_only: bool,
    runs: bool,
    include_cleared: bool,
    as_json: bool,
) -> None:
    """List labels: bouts, or with --runs the runs that say who set each frame.

    A bout joins neighboring frames with the same label whoever set them; it is mixed
    when more than one person or agent set its frames.
    """
    store = label_store(project_paths(directory))
    label_filter = _selection_filter(editors, agents, ai_only)
    entries: list[dict[str, object]] = []
    for document in iter_documents(store, videos=list(videos) or None):
        if runs:
            selected = document.runs(label_filter=label_filter, include_cleared=include_cleared)
            for run in selected:
                if (behaviors and run.behavior not in behaviors) or (
                    identities and run.identity not in identities
                ):
                    continue
                entries.append(_run_dict(document.video, run))
        else:
            for bout in document.bouts(label_filter=label_filter):
                if (behaviors and bout.behavior not in behaviors) or (
                    identities and bout.identity not in identities
                ):
                    continue
                entries.append(
                    {
                        "video": document.video,
                        "behavior": bout.behavior,
                        "identity": bout.identity,
                        "start": bout.start,
                        "end": bout.end,
                        "value": _VALUE_NAMES[bout.value],
                        "editors": sorted(e.describe() for e in bout.editors),
                        "mixed": bout.mixed,
                    }
                )
    lines = []
    for e in entries:
        who = e["editors"] if "editors" in e else [_who(e)]
        lines.append(
            f"{e['video']}  {e['behavior']}  id {e['identity']}  {e['start']}-{e['end']}  "
            f"{e['value']}  {', '.join(who)}"  # type: ignore[arg-type]
        )
    emit(as_json, {"bouts" if not runs else "runs": entries}, lines)


def _who(entry: dict[str, object]) -> str:
    """Describe the editor of a run dict."""
    text = str(entry["editor"])
    if "agent" in entry:
        text += f" via {entry['agent']}"
    if "proposed_by" in entry:
        text += f" (proposed by {entry['proposed_by']})"
    if entry.get("legacy"):
        text += " (legacy)"
    return text


@click.command(name="blame")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("video")
@click.option("--behavior", required=True, help="The behavior.")
@click.option("--identity", required=True, type=int, help="The identity.")
@click.option("--frames", metavar="START-END", help="Only these frames, inclusive.")
@json_option
def blame_command(
    directory: Path, video: str, behavior: str, identity: int, frames: str | None, as_json: bool
) -> None:
    """Show who last set each frame of one track, including who cleared labels."""
    store = label_store(project_paths(directory))
    document = store.load_labels(video)
    if document is None:
        raise click.ClickException(f"{video} has no labels")
    track = document.track(behavior, identity)
    runs = [] if track is None else track.runs(include_cleared=True)
    if frames is not None:
        try:
            start, end = (int(x) for x in frames.split("-", 1))
        except ValueError:
            raise click.BadParameter("use START-END", param_hint="--frames") from None
        runs = [r for r in runs if r.end >= start and r.start <= end]
    entries = [_run_dict(document.video, r) for r in runs]
    lines = [f"  {e['start']}-{e['end']}  {e['value']:<12}  {_who(e)}" for e in entries]
    emit(
        as_json,
        {"video": document.video, "behavior": behavior, "identity": identity, "runs": entries},
        lines,
    )


@click.command(name="summary")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--behavior", "behaviors", multiple=True, help="Only this behavior (repeatable).")
@json_option
def summary_command(directory: Path, behaviors: tuple[str, ...], as_json: bool) -> None:
    """Count labels per behavior, editor and agent, and timeline annotations per editor.

    Every editor name in the project is listed, so one person under two names (gbeane on
    a laptop and glen.beane on the cluster) shows up; `labels reassign` fixes that.
    """
    store = label_store(project_paths(directory))
    table = attribution_summary(store, behaviors=list(behaviors) or None)
    rows = [
        {column: _plain(table[column][i]) for column in table}
        for i in range(len(table["behavior"]))
    ]
    annotations = annotations_table(store)
    by_editor = Counter(
        (annotations["editor"][i], annotations["agent"][i]) for i in range(len(annotations["id"]))
    )
    annotation_rows = [
        {"editor": editor, "agent": agent, "annotations": n}
        for (editor, agent), n in sorted(
            by_editor.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")
        )
    ]
    lines = []
    for row in rows:
        if row["mixed"]:
            lines.append(f"{row['behavior']}: {row['bouts']} mixed bouts")
            continue
        who = str(row["editor"])
        if row["agent"]:
            who += f" via {row['agent']}"
        if row["proposed_by"]:
            who += f" (confirmed from {row['proposed_by']})"
        if row["legacy"]:
            who += " (legacy)"
        lines.append(
            f"{row['behavior']}: {who}: {row['labeled_frames']:,} frames "
            f"({row['behavior_frames']:,} behavior) in {row['bouts']:,} bouts, "
            f"{row['videos']} video(s)"
        )
    for row in annotation_rows:
        who = row["editor"] + (f" via {row['agent']}" if row["agent"] else "")
        lines.append(f"timeline annotations: {who}: {row['annotations']}")
    emit(as_json, {"labels": rows, "annotations": annotation_rows}, lines)


def _plain(value: object) -> object:
    """Return a numpy scalar as a plain Python value."""
    return value.item() if hasattr(value, "item") else value


@click.command(name="export")
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--format",
    "export_format",
    type=click.Choice(["v1", "jsonl", "csv"], case_sensitive=False),
    required=True,
    help="v1: one format 1 JSON file per video, for tools that still read that format; "
    "jsonl: one format 2 file per video; csv: one table of every run.",
)
@click.option(
    "--out",
    "out",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory for v1 and jsonl; file for csv.",
)
@click.option("--video", "videos", multiple=True, help="Only this video (repeatable).")
@json_option
def export_command(
    directory: Path, export_format: str, out: Path, videos: tuple[str, ...], as_json: bool
) -> None:
    """Export a project's labels in another form.

    A v1 export fragments each identity's blocks by its pose file's identity mask, as
    JABS-postprocess expects; a video whose pose file cannot be opened is exported with
    unmasked blocks, with a warning. A video whose labels were made against another pose file
    is left out, since a v1 file could not say so. The command goes on after a video it leaves
    out, such as one whose label file is damaged, names it, and exits 1.
    """
    paths = project_paths(directory)
    store = label_store(paths)
    export_format = export_format.lower()
    left_out: dict[str, str] = {}
    names: list[str] = []
    for name in list(videos) or store.document_filenames():
        try:
            if store.load_labels(name) is not None:
                names.append(name)
        except (LabelFormatError, OSError) as e:
            left_out[name] = str(e)
    if export_format == "csv":
        table = runs_table(store, videos=names, include_cleared=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(table))
            for i in range(len(table["video"])):
                writer.writerow([_plain(table[c][i]) for c in table])
        data = {"format": "csv", "out": str(out), "runs": len(table["video"])}
        _report_export(as_json, data, f"Wrote {len(table['video'])} runs to {out}", left_out)
        return
    out.mkdir(parents=True, exist_ok=True)
    pose_files = ProjectReader(paths.project_dir).pose_files() if export_format == "v1" else {}
    count = 0
    for document in iter_documents(store, videos=names):
        stem = Path(document.video).stem
        if export_format == "jsonl":
            (out / f"{stem}.jsonl").write_text(
                encode_jsonl(document), encoding="utf-8", newline="\n"
            )
        else:
            try:
                masks = _identity_masks(pose_files.get(document.video), paths.cache_dir, document)
            except PoseConflictError as e:
                left_out[document.video] = str(e)
                continue
            (out / f"{stem}.json").write_text(
                json.dumps(to_v1(document, identity_masks=masks), indent=2), encoding="utf-8"
            )
        count += 1
    data = {"format": export_format, "out": str(out), "videos": count}
    _report_export(as_json, data, f"Exported {count} video(s) to {out}", left_out)


def _report_export(
    as_json: bool, data: dict[str, object], summary: str, left_out: dict[str, str]
) -> None:
    """Print what was exported, and exit 1 if any video's labels were left out."""
    lines = [summary, *(f"{name}: not exported: {reason}" for name, reason in left_out.items())]
    emit(as_json, {**data, "left_out": left_out}, lines)
    if left_out:
        sys.exit(1)


def _identity_masks(
    pose_path: Path | None, cache_dir: Path | None, document: LabelDocument
) -> dict[int, npt.NDArray[np.bool_]] | None:
    """Open a video's pose file for its identity masks, or warn and return None.

    Raises:
        PoseConflictError: If the labels were not made against that pose, whose masks are
            then other animals'.
    """
    if pose_path is None:
        click.echo(
            f"Warning: {document.video} has no pose file; its blocks are not masked", err=True
        )
        return None
    try:
        with open_pose_file(pose_path, cache_dir, read_only_cache=True) as pose:
            pose_hash = None if document.pose is None else pose.data_hash
            if reason := pose_mismatch(document, pose_hash, pose.num_frames):
                raise PoseConflictError(document.video, document.pose, pose_hash, message=reason)
            return {
                identity: pose.identity_mask(identity).astype(bool)
                for identity in document.identities()
                if identity < pose.num_identities
            }
    except PoseOpenError as e:
        click.echo(
            f"Warning: cannot open the pose file of {document.video} ({e.reason}); its blocks "
            "are not masked",
            err=True,
        )
        return None
