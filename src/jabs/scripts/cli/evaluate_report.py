"""Rendering for classifier evaluation results.

Turns an :class:`~jabs.scripts.cli.evaluate_results.EvaluationResult` into the
four output forms the evaluate command offers: Rich tables on the console, a
JSON metrics summary, a per-bout CSV, and a markdown report.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from jabs.behavior.evaluation import BoutMetrics, FrameMetrics

from .evaluate_results import (
    BoutRecord,
    EvaluationResult,
    IdentityResult,
    aggregate_bout_metrics,
    aggregate_frame_metrics,
    format_rate,
)

# Columns of the two metrics tables, in the order ``_frame_row`` and ``_bout_row``
# emit their cells. Declared once because each table is rendered twice - as a Rich
# table on the console and as a markdown table in the report - and a heading added
# to one rendering but not the other silently mislabels every column after it.
_FRAME_COLUMNS: tuple[str, ...] = (
    "",
    "Frames",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "TP",
    "FP",
    "FN",
)

_BOUT_COLUMNS: tuple[str, ...] = (
    "",
    "GT bouts",
    "Detected",
    "Detection rate",
    "Pred bouts",
    "Precision",
    "F1",
    "Fragmented",
    "Merged",
)

# Console headings that breaking at a space cannot produce. A Rich column is at least
# as wide as its heading, so the single word "Fragmented" would widen the bout table on
# its own; it is hyphenated by hand instead.
_CONSOLE_HEADINGS: dict[str, str] = {"Fragmented": "Frag-\nmented"}


def _console_heading(heading: str) -> str:
    """Return the console form of a column heading.

    The console tables are narrower than the markdown ones, so a heading of several
    words is broken onto one line per word rather than widening its column.

    Args:
        heading: Heading as the markdown report writes it.

    Returns:
        The heading as the Rich table declares it.
    """
    return _CONSOLE_HEADINGS.get(heading, heading.replace(" ", "\n"))


def _frame_row(label: str, metrics: FrameMetrics) -> list[str]:
    """Build a frame-metrics table row.

    Args:
        label: Row label (a stage, video, or identity).
        metrics: Frame counts to render.

    Returns:
        Cell values in the order the frame table declares its columns.
    """
    return [
        label,
        f"{metrics.evaluated_frames:,}",
        format_rate(metrics.accuracy),
        format_rate(metrics.precision_behavior),
        format_rate(metrics.recall_behavior),
        format_rate(metrics.f1_behavior),
        f"{metrics.true_positive:,}",
        f"{metrics.false_positive:,}",
        f"{metrics.false_negative:,}",
    ]


def _bout_row(label: str, metrics: BoutMetrics) -> list[str]:
    """Build a bout-metrics table row.

    Args:
        label: Row label (a stage, video, or identity).
        metrics: Bout counts to render.

    Returns:
        Cell values in the order the bout table declares its columns.
    """
    return [
        label,
        f"{metrics.evaluable_truth_bouts:,}",
        f"{metrics.detected_truth_bouts:,}",
        format_rate(metrics.detection_rate),
        f"{metrics.evaluable_predicted_bouts:,}",
        format_rate(metrics.precision),
        format_rate(metrics.f1),
        f"{metrics.fragmented_truth_bouts:,}",
        f"{metrics.merged_predicted_bouts:,}",
    ]


def _metrics_table(title: str, columns: Sequence[str]) -> Table:
    """Create an empty metrics table with its columns declared.

    Args:
        title: Table title.
        columns: Column headings, the row-label column first.

    Returns:
        A Rich table whose label column is left-justified and whose metric
        columns are right-justified.
    """
    table = Table(title=title, title_justify="left")
    for index, heading in enumerate(columns):
        table.add_column(_console_heading(heading), justify="left" if index == 0 else "right")
    return table


def _frame_table(title: str) -> Table:
    """Create an empty frame-metrics table with its columns declared.

    Args:
        title: Table title.

    Returns:
        A Rich table ready for ``_frame_row`` values.
    """
    return _metrics_table(title, _FRAME_COLUMNS)


def _bout_table(title: str) -> Table:
    """Create an empty bout-metrics table with its columns declared.

    Args:
        title: Table title.

    Returns:
        A Rich table ready for ``_bout_row`` values.
    """
    return _metrics_table(title, _BOUT_COLUMNS)


def _sweep_rows(result: EvaluationResult, criterion: str) -> list[list[str]]:
    """Build the sweep table rows for one match criterion, best first.

    Args:
        result: Evaluation holding the sweep stages.
        criterion: Match-criterion label to score by.

    Returns:
        One row per combination: the axis values, then that criterion's bout
        metrics. Sorted by bout F1 descending, with undefined F1 last.
    """
    scored = []
    for stage in result.sweep_stages:
        rows = result.for_stage(stage)
        bouts = aggregate_bout_metrics(rows, criterion)
        frames = aggregate_frame_metrics(rows)
        scored.append((bouts.f1 if bouts.f1 is not None else -1.0, stage, bouts, frames))
    scored.sort(key=lambda entry: entry[0], reverse=True)

    rows_out: list[list[str]] = []
    for _score, stage, bouts, frames in scored:
        marker = " *" if stage == result.best_stage else ""
        rows_out.append(
            [
                *(str(v) for v in result.sweep_values.get(stage, ())),
                format_rate(bouts.f1) + marker,
                format_rate(bouts.detection_rate),
                format_rate(bouts.precision),
                f"{bouts.fragmented_truth_bouts:,}",
                f"{bouts.merged_predicted_bouts:,}",
                format_rate(frames.f1_behavior),
            ]
        )
    return rows_out


def sweep_table_title(criterion: str) -> str:
    """Build the title for one criterion's sweep table.

    Deliberately short. Rich wraps a table title to the table's own width, which
    is driven by the columns, so a long title breaks across two lines on a
    narrow sweep table. What the star means is explained once in the note
    printed below all the tables rather than repeated in each title.

    Args:
        criterion: Match-criterion label the table covers.

    Returns:
        The table title.
    """
    return f"Postprocessing sweep - {criterion} (sorted by bout F1)"


def _sweep_headers(result: EvaluationResult) -> list[str]:
    """Column headings for the sweep table.

    Args:
        result: Evaluation holding the sweep axis names.

    Returns:
        The axis columns followed by the metric columns.
    """
    return [
        *result.sweep_axis_names,
        "bout F1",
        "detect",
        "precision",
        "frag",
        "merged",
        "frame F1",
    ]


def print_sweep_tables(result: EvaluationResult, console: Console) -> None:
    """Print one table per criterion covering every swept combination.

    Args:
        result: Evaluation holding the sweep stages.
        console: Rich console to print to.
    """
    headers = _sweep_headers(result)
    for criterion in result.criteria:
        table = Table(title=sweep_table_title(criterion), title_justify="left")
        for index, heading in enumerate(headers):
            table.add_column(
                heading, justify="left" if index < len(result.sweep_axis_names) else "right"
            )
        for row in _sweep_rows(result, criterion):
            table.add_row(*row)
        console.print(table)
        console.print()

    console.print(
        "[dim]Each table is sorted by bout F1 under its own criterion. * marks the one "
        "combination the detailed tables below describe, chosen by bout F1 under "
        f"{result.criteria[-1]} (the strictest criterion) with frame F1 breaking ties - so "
        "it is not necessarily the top row of every table.[/dim]"
    )
    console.print()


def print_console_report(result: EvaluationResult, console: Console, per_video: bool) -> None:
    """Print the evaluation tables to the console.

    Args:
        result: Evaluation to render.
        console: Rich console to print to.
        per_video: Also print a per-video breakdown under each summary table.
    """
    console.print()
    console.print(f"[bold]Behavior:[/bold] {result.behavior}")
    console.print(f"[bold]Classifier:[/bold] {result.classifier_path}")
    console.print(
        f"[bold]Type:[/bold] {result.classifier_type}   "
        f"[bold]Window size:[/bold] {result.window_size}"
    )
    console.print(f"[bold]Project:[/bold] {result.project_dir}")
    if result.postprocess_stages:
        console.print(f"[bold]Postprocessing:[/bold] {', '.join(result.postprocess_stages)}")
    console.print()

    if result.is_sweep:
        print_sweep_tables(result, console)

    # --- frame-level ---------------------------------------------------------
    table = _frame_table("Frame-level agreement")
    for stage in result.detail_stages:
        table.add_row(
            *_frame_row(result.label_for(stage), aggregate_frame_metrics(result.for_stage(stage)))
        )
    console.print(table)

    totals = aggregate_frame_metrics(result.for_stage(result.stages[0]))
    excluded = []
    if totals.unlabeled_frames:
        excluded.append(f"{totals.unlabeled_frames:,} unlabeled")
    if totals.unpredicted_frames:
        excluded.append(f"{totals.unpredicted_frames:,} labeled but unscored (no pose)")
    if excluded:
        console.print(f"[dim]Frames excluded from the comparison: {', '.join(excluded)}.[/dim]")
    console.print()

    if per_video:
        for stage in result.detail_stages:
            table = _frame_table(f"Frame-level agreement by video - {result.label_for(stage)}")
            for video in result.videos:
                table.add_row(
                    *_frame_row(video, aggregate_frame_metrics(result.for_video(stage, video)))
                )
            console.print(table)
            console.print()

    # --- bout-level ----------------------------------------------------------
    for criterion in result.criteria:
        table = _bout_table(f"Bout-level agreement - {criterion}")
        for stage in result.detail_stages:
            table.add_row(
                *_bout_row(
                    result.label_for(stage),
                    aggregate_bout_metrics(result.for_stage(stage), criterion),
                )
            )
        console.print(table)
        console.print()

        if per_video:
            for stage in result.detail_stages:
                table = _bout_table(f"Bouts by video - {criterion} - {result.label_for(stage)}")
                for video in result.videos:
                    table.add_row(
                        *_bout_row(
                            video,
                            aggregate_bout_metrics(result.for_video(stage, video), criterion),
                        )
                    )
                console.print(table)
                console.print()

    bouts = aggregate_bout_metrics(result.for_stage(result.stages[0]), result.criteria[0])
    notes = []
    if bouts.unevaluable_truth_bouts:
        notes.append(
            f"{bouts.unevaluable_truth_bouts:,} ground-truth bout(s) lay entirely in unscored "
            "frames and are excluded from the detection rate"
        )
    if bouts.unevaluable_predicted_bouts:
        notes.append(
            f"{bouts.unevaluable_predicted_bouts:,} predicted bout(s) lay entirely in unlabeled "
            "frames and are excluded from precision"
        )
    for note in notes:
        console.print(f"[dim]Note: {note}.[/dim]")

    for video, reason in result.prediction_write_errors:
        console.print(f"[red]Could not write predictions for {video}: {reason}[/red]")
    if result.prediction_files:
        console.print(
            f"[dim]Wrote {len(result.prediction_files)} prediction file(s) to "
            f"{result.prediction_files[0].parent}.[/dim]"
        )

    for video, reason in result.skipped_videos:
        console.print(f"[yellow]Skipped {video}: {reason}[/yellow]")
    if result.unlabeled_identities:
        console.print(
            f"[dim]{len(result.unlabeled_identities)} identity/identities had no "
            f"'{result.behavior}' ground truth and contributed nothing.[/dim]"
        )


def _metrics_block(results: Iterable[IdentityResult], criteria: Iterable[str]) -> dict:
    """Build the JSON block for one aggregation scope.

    Args:
        results: Results to aggregate.
        criteria: Match-criterion labels to include.

    Returns:
        Mapping with ``frames`` and ``bouts`` sub-blocks.
    """
    results = list(results)
    return {
        "frames": aggregate_frame_metrics(results).as_dict(),
        "bouts": {c: aggregate_bout_metrics(results, c).as_dict() for c in criteria},
    }


def build_summary(result: EvaluationResult, timestamp: datetime) -> dict:
    """Build the JSON-serializable summary of an evaluation.

    Args:
        result: Evaluation to summarize.
        timestamp: Time the evaluation completed.

    Returns:
        Nested mapping: run metadata, then per stage an overall block, a
        per-video block, and a per-identity block within each video.
    """
    summary: dict = {
        "generated": timestamp.isoformat(timespec="seconds"),
        "behavior": result.behavior,
        "project_dir": str(result.project_dir),
        "classifier": {
            "path": str(result.classifier_path),
            "type": result.classifier_type,
            "window_size": result.window_size,
        },
        "postprocessing_stages": list(result.postprocess_stages),
        "criteria": list(result.criteria),
        "sweep": (
            {
                "axes": list(result.sweep_axis_names),
                "best_stage": result.best_stage,
                "combinations": [
                    {
                        "stage": stage,
                        "label": result.label_for(stage),
                        "values": list(result.sweep_values.get(stage, ())),
                    }
                    for stage in result.sweep_stages
                ],
            }
            if result.is_sweep
            else None
        ),
        "stage_labels": {s: result.label_for(s) for s in result.stages},
        "skipped_videos": [{"video": v, "reason": r} for v, r in result.skipped_videos],
        "unlabeled_identities": [
            {"video": v, "identity": i} for v, i in result.unlabeled_identities
        ],
        "prediction_files": [str(p) for p in result.prediction_files],
        "prediction_write_errors": [
            {"video": v, "reason": r} for v, r in result.prediction_write_errors
        ],
        "stages": {},
    }

    # every stage, including every sweep combination: the JSON is the
    # machine-readable record, so it must not narrow to the detail views
    # bucket once rather than rescanning identity_results per (stage, video):
    # a 256-combination sweep makes that list ~50k long, and the nested scan is
    # quadratic in the number of stages
    by_stage_video: dict[tuple[str, str], list[IdentityResult]] = defaultdict(list)
    by_stage: dict[str, list[IdentityResult]] = defaultdict(list)
    for row in result.identity_results:
        by_stage_video[(row.stage, row.video)].append(row)
        by_stage[row.stage].append(row)

    videos_in_order = result.videos
    for stage in result.stages:
        videos: dict[str, dict] = {}
        for video in videos_in_order:
            video_results = by_stage_video.get((stage, video), [])
            block = _metrics_block(video_results, result.criteria)
            block["identities"] = {
                str(r.identity): _metrics_block([r], result.criteria) for r in video_results
            }
            videos[video] = block
        summary["stages"][stage] = {
            "overall": _metrics_block(by_stage.get(stage, []), result.criteria),
            "videos": videos,
        }

    return summary


def write_json(result: EvaluationResult, path: Path, timestamp: datetime) -> None:
    """Write the JSON metrics summary.

    Args:
        result: Evaluation to serialize.
        path: Destination file.
        timestamp: Time the evaluation completed.

    Raises:
        OSError: If the file cannot be written.
    """
    path.write_text(
        json.dumps(build_summary(result, timestamp), indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(records: list[BoutRecord], path: Path) -> None:
    """Write the per-bout detail rows.

    Args:
        records: Bout rows to write. An empty list still writes the header, so
            the file is readable rather than zero-length.
        path: Destination file.

    Raises:
        OSError: If the file cannot be written.
    """
    columns = [f.name for f in fields(BoutRecord)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def _markdown_table(headers: Sequence[str], rows: list[list[str]]) -> list[str]:
    """Render a markdown table.

    Args:
        headers: Column headings.
        rows: Row cell values, each the same length as ``headers``.

    Returns:
        Lines of the rendered table, with a trailing blank line.
    """
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.append("")
    return lines


def render_markdown(result: EvaluationResult, timestamp: datetime) -> str:
    """Render the evaluation as a markdown report.

    Args:
        result: Evaluation to render.
        timestamp: Time the evaluation completed.

    Returns:
        The report as a single string.
    """
    lines = [
        f"# Classifier Evaluation: {result.behavior}",
        "",
        f"- **Generated:** {timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Project:** `{result.project_dir}`",
        f"- **Classifier:** `{result.classifier_path}`",
        f"- **Classifier type:** {result.classifier_type}",
        f"- **Window size:** {result.window_size}",
        f"- **Videos evaluated:** {len(result.videos)}",
    ]
    if result.postprocess_stages:
        lines.append(f"- **Postprocessing:** {', '.join(result.postprocess_stages)}")
    lines.append("")

    if result.is_sweep:
        lines.append("## Postprocessing sweep")
        lines.append("")
        lines.append(
            f"{len(result.sweep_stages)} parameter combination(s), all applied to a single "
            "classification pass. Each table below is sorted by bout F1 under its own "
            "criterion. `*` marks the one combination the detailed sections describe, chosen "
            f"by bout F1 under `{result.criteria[-1]}` (the strictest criterion) with frame F1 "
            "breaking ties - so it is not necessarily the top row of every table."
        )
        lines.append("")
        for criterion in result.criteria:
            lines.append(f"### Sweep - {criterion}")
            lines.append("")
            lines.extend(_markdown_table(_sweep_headers(result), _sweep_rows(result, criterion)))

    lines.append("## Frame-level agreement")
    lines.append("")
    lines.extend(
        _markdown_table(
            _FRAME_COLUMNS,
            [
                _frame_row(result.label_for(s), aggregate_frame_metrics(result.for_stage(s)))
                for s in result.detail_stages
            ],
        )
    )

    totals = aggregate_frame_metrics(result.for_stage(result.stages[0]))
    lines.append(
        f"Excluded from the comparison: {totals.unlabeled_frames:,} unlabeled frame(s) and "
        f"{totals.unpredicted_frames:,} labeled frame(s) the classifier could not score."
    )
    lines.append("")

    lines.append("## Bout-level agreement")
    lines.append("")
    lines.append(
        "A ground-truth bout counts as detected when at least one predicted bout satisfies the "
        "criterion against it, so a true bout split into several predictions is still detected; "
        "the split is reported as *Fragmented*. *Merged* counts predicted bouts spanning two or "
        "more true bouts."
    )
    lines.append("")

    for criterion in result.criteria:
        lines.append(f"### {criterion}")
        lines.append("")
        lines.extend(
            _markdown_table(
                _BOUT_COLUMNS,
                [
                    _bout_row(
                        result.label_for(s), aggregate_bout_metrics(result.for_stage(s), criterion)
                    )
                    for s in result.detail_stages
                ],
            )
        )

    lines.append("## Per-video breakdown")
    lines.append("")
    for stage in result.detail_stages:
        lines.append(f"### {result.label_for(stage)} - frames")
        lines.append("")
        lines.extend(
            _markdown_table(
                _FRAME_COLUMNS,
                [
                    _frame_row(v, aggregate_frame_metrics(result.for_video(stage, v)))
                    for v in result.videos
                ],
            )
        )
        for criterion in result.criteria:
            lines.append(f"### {result.label_for(stage)} - bouts ({criterion})")
            lines.append("")
            lines.extend(
                _markdown_table(
                    _BOUT_COLUMNS,
                    [
                        _bout_row(v, aggregate_bout_metrics(result.for_video(stage, v), criterion))
                        for v in result.videos
                    ],
                )
            )

    if result.prediction_write_errors:
        lines.append("## Prediction files that could not be written")
        lines.append("")
        lines.extend(f"- `{video}`: {reason}" for video, reason in result.prediction_write_errors)
        lines.append("")

    if result.prediction_files:
        lines.append("## Saved predictions")
        lines.append("")
        lines.append(
            f"{len(result.prediction_files)} prediction file(s) written to "
            f"`{result.prediction_files[0].parent}`."
        )
        lines.append("")

    if result.skipped_videos:
        lines.append("## Skipped videos")
        lines.append("")
        lines.extend(f"- `{video}`: {reason}" for video, reason in result.skipped_videos)
        lines.append("")

    if result.unlabeled_identities:
        lines.append("## Identities without ground truth")
        lines.append("")
        lines.extend(
            f"- `{video}` identity {identity}" for video, identity in result.unlabeled_identities
        )
        lines.append("")

    return "\n".join(lines) + "\n"


def write_markdown(result: EvaluationResult, path: Path, timestamp: datetime) -> None:
    """Write the markdown report.

    Args:
        result: Evaluation to render.
        path: Destination file.
        timestamp: Time the evaluation completed.

    Raises:
        OSError: If the file cannot be written.
    """
    path.write_text(render_markdown(result, timestamp), encoding="utf-8")
