"""Tests for the ``jabs-cli labels`` command group (ADR 0004).

Each test works on a copy of a small real project: two empty videos, ``a.avi`` and
``b.avi``, beside copies of a 120-frame, three-identity ``pose_est_v8`` file.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

import jabs.scripts.cli.labels.edit as labels_edit
from jabs.io.annotations import LabelStoreBusy, LocalAnnotationStore
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelRun,
    LabelValue,
    TimelineAnnotation,
    decode_jsonl,
    encode_jsonl,
    write_labeler_name,
)
from jabs.io.pose_estimation import pose_data_hash
from jabs.project import Project
from jabs.project.video_labels import VideoLabels
from jabs.scripts.cli.cli import cli

from .conftest import FRAMES, LEGACY_SOURCE

AGENT = "claude-code/claude-opus-5-5"
OTHER_AGENT = "jabs-mcp/claude-opus-5-5"
OTHER_POSE = "points-blake2b:" + "0" * 64
VIDEOS = ("a.avi", "b.avi")
BEHAVIORS = ("grooming", "rearing")
AGENT_MARKERS = ("CLAUDECODE", "GEMINI_CLI", "CODEX_SANDBOX", "CODEX_SANDBOX_NETWORK_DISABLED")

ALICE = Editor("alice")
BOB = Editor("bob")
ALICE_VIA_AGENT = Editor("alice", agent=AGENT)


# ---- fixtures and helpers ---------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_editor_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear agent markers and editor variables, and keep the labeler preference in tmp."""
    for name in (*AGENT_MARKERS, "JABS_AGENT", "JABS_EDITOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JABS_CONFIG_DIR", str(tmp_path / "config"))


def _make_project_dir(directory: Path) -> Path:
    """Lay out empty videos beside copies of the legacy pose file."""
    directory.mkdir(parents=True)
    for video in VIDEOS:
        (directory / video).touch()
        shutil.copyfile(LEGACY_SOURCE, directory / f"{Path(video).stem}_pose_est_v8.h5")
    return directory


def _define_behaviors(project: Project) -> None:
    """Add the test behaviors to a project's settings."""
    for behavior in BEHAVIORS:
        project.settings_manager.save_behavior(behavior, {})


def _set_multiclass(directory: Path) -> None:
    """Record multi-class mode in a project's project.json."""
    project_file = directory / "jabs" / "project.json"
    data = json.loads(project_file.read_text())
    data.setdefault("settings", {})["classifier_mode"] = "multiclass"
    project_file.write_text(json.dumps(data))


@pytest.fixture(scope="module")
def format_2_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A format 2 project without labels, made once per module."""
    directory = _make_project_dir(tmp_path_factory.mktemp("format-2") / "project")
    project = Project(
        directory, enable_session_tracker=False, new_label_format=2, editor=Editor("alice")
    )
    _define_behaviors(project)
    return directory


@pytest.fixture(scope="module")
def format_1_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A format 1 project whose a.avi alice labeled, made once per module."""
    directory = _make_project_dir(tmp_path_factory.mktemp("format-1") / "project")
    project = Project(
        directory, enable_session_tracker=False, new_label_format=1, editor=Editor("alice")
    )
    _define_behaviors(project)
    pose = project.load_pose_est(project.video_manager.video_path("a.avi"))
    labels = VideoLabels("a.avi", FRAMES, editor=project.editor)
    labels.get_track_labels("0", "grooming").label_behavior(10, 20)
    labels.get_track_labels("0", "grooming").label_not_behavior(30, 40)
    project.save_annotations(labels, pose)
    pose.close()
    return directory


@pytest.fixture(scope="module")
def pose_hash(format_2_template: Path) -> str:
    """The pose hash of the fixture's pose file."""
    return pose_data_hash(
        format_2_template / "a_pose_est_v8.h5", format_2_template / "jabs" / "cache"
    )


@pytest.fixture
def project(format_2_template: Path, tmp_path: Path) -> Path:
    """A fresh copy of the format 2 project."""
    return Path(shutil.copytree(format_2_template, tmp_path / "project"))


@pytest.fixture
def v1_project(format_1_template: Path, tmp_path: Path) -> Path:
    """A fresh copy of the format 1 project."""
    return Path(shutil.copytree(format_1_template, tmp_path / "project"))


@pytest.fixture
def multiclass_project(project: Path) -> Path:
    """A fresh copy of the format 2 project, in multi-class mode."""
    _set_multiclass(project)
    return project


def _invoke(*args: object) -> Result:
    """Run ``jabs-cli labels`` with some arguments."""
    return CliRunner().invoke(cli, ["labels", *(str(a) for a in args)])


def _json(result: Result) -> Any:
    """Parse a command's JSON output, failing with the output if it did not succeed."""
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _store(directory: Path, *, exclusive: bool = False) -> LocalAnnotationStore:
    """Return a project's format 2 label store."""
    return LocalAnnotationStore(directory / "jabs" / "labels", label_format=2, exclusive=exclusive)


def _label_file(directory: Path, video: str) -> Path:
    """Return the path of a video's format 2 label file."""
    return directory / "jabs" / "labels" / f"{Path(video).stem}.jsonl"


def _seed(
    directory: Path,
    video: str,
    edit: Callable[[LabelDocument], object],
    *,
    pose: str | None = None,
    exclusive: bool = False,
) -> LabelDocument:
    """Write a video's labels as ``edit`` makes them, and return the document."""
    document = LabelDocument.new(video, FRAMES, exclusive=exclusive)
    document.pose = pose
    edit(document)
    _store(directory, exclusive=exclusive).save_labels(document, unconditional=True)
    return document


def _load(directory: Path, video: str) -> LabelDocument | None:
    """Read a video's labels back."""
    return _store(directory).load_labels(video)


def _runs(directory: Path, video: str, *, include_cleared: bool = False) -> list[LabelRun]:
    """Return a video's runs, failing if it has no labels."""
    document = _load(directory, video)
    assert document is not None
    return list(document.runs(include_cleared=include_cleared))


def _person_and_agent(document: LabelDocument) -> None:
    """Alice labels grooming 10-20; an agent for her proposes 21-30 and rearing 50-60."""
    document.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE)
    document.set_label("grooming", 0, 21, 30, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)
    document.set_label("rearing", 1, 50, 60, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)


def _alice_grooming(document: LabelDocument) -> None:
    """Alice labels grooming on identity 0, frames 10-20."""
    document.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE)


def _snapshot(directory: Path) -> dict[str, bytes]:
    """Return the bytes of every file under a project's jabs directory, by relative path."""
    jabs_dir = directory / "jabs"
    return {
        str(path.relative_to(jabs_dir)): path.read_bytes()
        for path in sorted(jabs_dir.rglob("*"))
        if path.is_file() and "cache" not in path.relative_to(jabs_dir).parts
    }


# ---- list ---------------------------------------------------------------------------------


def test_list_joins_runs_of_different_editors_into_bouts(project: Path) -> None:
    """A bout spans neighboring runs with the same value, and says when it is mixed."""
    _seed(project, "a.avi", _person_and_agent)

    bouts = _json(_invoke("list", project, "--json"))["bouts"]

    assert bouts == [
        {
            "video": "a.avi",
            "behavior": "grooming",
            "identity": 0,
            "start": 10,
            "end": 30,
            "value": "behavior",
            "editors": sorted(["alice", f"alice via {AGENT}"]),
            "mixed": True,
        },
        {
            "video": "a.avi",
            "behavior": "rearing",
            "identity": 1,
            "start": 50,
            "end": 60,
            "value": "behavior",
            "editors": [f"alice via {AGENT}"],
            "mixed": False,
        },
    ]


def test_list_runs_says_who_set_each_frame(project: Path) -> None:
    """--runs lists one entry per editor, with the agent where an agent set the frames."""
    _seed(project, "a.avi", _person_and_agent)

    runs = _json(_invoke("list", project, "--runs", "--json"))["runs"]

    assert [(r["behavior"], r["start"], r["end"], r["editor"], r.get("agent")) for r in runs] == [
        ("grooming", 10, 20, "alice", None),
        ("grooming", 21, 30, "alice", AGENT),
        ("rearing", 50, 60, "alice", AGENT),
    ]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--agent", AGENT], [21, 50]),
        (["--agent", OTHER_AGENT], []),
        (["--ai-only"], [21, 50]),
        (["--editor", "alice"], [10, 21, 50]),
        (["--editor", "bob"], []),
        (["--behavior", "rearing"], [50]),
        (["--identity", "0"], [10, 21]),
    ],
    ids=["agent", "other-agent", "ai-only", "editor", "other-editor", "behavior", "identity"],
)
def test_list_runs_selection(project: Path, options: list[str], expected: list[int]) -> None:
    """The selection options choose runs by editor, agent, behavior and identity."""
    _seed(project, "a.avi", _person_and_agent)

    runs = _json(_invoke("list", project, "--runs", "--json", *options))["runs"]

    assert [r["start"] for r in runs] == expected


def test_list_selects_videos(project: Path) -> None:
    """--video lists only that video's labels."""
    _seed(project, "a.avi", _alice_grooming)
    _seed(project, "b.avi", lambda d: d.set_label("rearing", 2, 0, 5, LabelValue.BEHAVIOR, BOB))

    everything = _json(_invoke("list", project, "--json"))["bouts"]
    only_b = _json(_invoke("list", project, "--json", "--video", "b.avi"))["bouts"]

    assert [b["video"] for b in everything] == ["a.avi", "b.avi"]
    assert [(b["video"], b["behavior"], b["identity"]) for b in only_b] == [
        ("b.avi", "rearing", 2)
    ]


def test_list_include_cleared(project: Path) -> None:
    """Cleared runs are listed only with --include-cleared, naming who cleared them."""

    def edit(document: LabelDocument) -> None:
        _alice_grooming(document)
        document.clear("grooming", 0, 15, 20, BOB)

    _seed(project, "a.avi", edit)

    plain = _json(_invoke("list", project, "--runs", "--json"))["runs"]
    with_cleared = _json(_invoke("list", project, "--runs", "--include-cleared", "--json"))["runs"]

    assert [(r["start"], r["end"], r["value"]) for r in plain] == [(10, 14, "behavior")]
    assert [(r["start"], r["end"], r["value"], r["editor"]) for r in with_cleared] == [
        (10, 14, "behavior", "alice"),
        (15, 20, "cleared", "bob"),
    ]


def test_list_prints_text(project: Path) -> None:
    """Without --json, list prints one line per bout."""
    _seed(project, "a.avi", _alice_grooming)

    result = _invoke("list", project)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["a.avi  grooming  id 0  10-20  behavior  alice"]


def test_list_of_a_format_1_project_reads_its_labels_as_legacy(v1_project: Path) -> None:
    """Reading commands read a format 1 project, whose labels have unknown provenance."""
    runs = _json(_invoke("list", v1_project, "--runs", "--json"))["runs"]

    assert [(r["start"], r["end"], r["value"], r["editor"], r.get("legacy")) for r in runs] == [
        (10, 20, "behavior", "alice", True),
        (30, 40, "not behavior", "alice", True),
    ]


def test_list_refuses_a_directory_that_is_not_a_project(tmp_path: Path) -> None:
    """A directory without jabs/project.json is refused."""
    result = _invoke("list", tmp_path)

    assert result.exit_code == 1
    assert "not a JABS project" in result.output


# ---- blame --------------------------------------------------------------------------------


def test_blame_shows_who_set_and_cleared_each_frame(project: Path) -> None:
    """Blame lists every run of the track, including who cleared labels."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.set_label("grooming", 0, 40, 45, LabelValue.NOT_BEHAVIOR, BOB)
        document.clear("grooming", 0, 44, 45, BOB)

    _seed(project, "a.avi", edit)

    result = _invoke("blame", project, "a.avi", "--behavior", "grooming", "--identity", 0)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].split() == ["10-20", "behavior", "alice"]
    assert lines[1].split() == ["21-30", "behavior", "alice", "via", AGENT]
    assert lines[2].split() == ["40-43", "not", "behavior", "bob"]
    assert lines[3].split() == ["44-45", "cleared", "bob"]


def test_blame_frames_selects_overlapping_runs(project: Path) -> None:
    """--frames keeps only the runs that overlap the range."""
    _seed(project, "a.avi", _person_and_agent)

    data = _json(
        _invoke(
            "blame",
            project,
            "a.avi",
            "--behavior",
            "grooming",
            "--identity",
            0,
            "--frames",
            "25-100",
            "--json",
        )
    )

    assert data["video"] == "a.avi"
    assert [(r["start"], r["end"], r["agent"]) for r in data["runs"]] == [(21, 30, AGENT)]


def test_blame_refuses_bad_frames(project: Path) -> None:
    """--frames must be START-END."""
    _seed(project, "a.avi", _alice_grooming)

    result = _invoke(
        "blame", project, "a.avi", "--behavior", "grooming", "--identity", 0, "--frames", "10"
    )

    assert result.exit_code == 2
    assert "START-END" in result.output


def test_blame_of_a_video_without_labels(project: Path) -> None:
    """Blaming a video that has no labels is an error."""
    result = _invoke("blame", project, "a.avi", "--behavior", "grooming", "--identity", 0)

    assert result.exit_code == 1
    assert "has no labels" in result.output


# ---- summary ------------------------------------------------------------------------------


def test_summary_counts_labels_per_editor_and_agent(project: Path) -> None:
    """Summary has a row per behavior and editor, a row for mixed bouts, and annotations."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.upsert_annotation(
            TimelineAnnotation(id="note-1", start=0, end=5, tag="odd", color="#FF0000"), ALICE
        )
        document.upsert_annotation(
            TimelineAnnotation(id="note-2", start=6, end=9, tag="odd", color="#FF0000"),
            ALICE_VIA_AGENT,
        )

    _seed(project, "a.avi", edit)

    data = _json(_invoke("summary", project, "--json"))

    rows = {
        (r["behavior"], r["editor"], r["agent"], r["mixed"]): (
            r["labeled_frames"],
            r["behavior_frames"],
            r["bouts"],
            r["videos"],
        )
        for r in data["labels"]
    }
    assert rows == {
        ("grooming", "alice", None, False): (11, 11, 1, 1),
        ("grooming", "alice", AGENT, False): (10, 10, 1, 1),
        ("grooming", None, None, True): (0, 0, 1, 1),
        ("rearing", "alice", AGENT, False): (11, 11, 1, 1),
    }
    assert data["annotations"] == [
        {"editor": "alice", "agent": None, "annotations": 1},
        {"editor": "alice", "agent": AGENT, "annotations": 1},
    ]


def test_summary_text_and_behavior_selection(project: Path) -> None:
    """Summary prints a line per row, and --behavior keeps only that behavior."""
    _seed(project, "a.avi", _person_and_agent)

    result = _invoke("summary", project, "--behavior", "rearing")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        f"rearing: alice via {AGENT}: 11 frames (11 behavior) in 1 bouts, 1 video(s)"
    ]


def test_summary_lists_one_person_under_two_names(project: Path) -> None:
    """Every editor name in the project is listed, so a person under two names shows up."""
    _seed(project, "a.avi", _alice_grooming)
    _seed(
        project,
        "b.avi",
        lambda d: d.set_label("grooming", 0, 0, 9, LabelValue.BEHAVIOR, Editor("alice.smith")),
    )

    data = _json(_invoke("summary", project, "--json"))

    assert {r["editor"] for r in data["labels"]} == {"alice", "alice.smith"}


# ---- export -------------------------------------------------------------------------------


def test_export_jsonl_writes_the_canonical_files(project: Path, tmp_path: Path) -> None:
    """A jsonl export holds each video's canonical format 2 file."""
    _seed(project, "a.avi", _person_and_agent)
    _seed(project, "b.avi", _alice_grooming)
    out = tmp_path / "export"

    result = _invoke("export", project, "--format", "jsonl", "--out", out)

    assert result.exit_code == 0, result.output
    assert "Exported 2 video(s)" in result.output
    for video in VIDEOS:
        stem = Path(video).stem
        assert (out / f"{stem}.jsonl").read_bytes() == _label_file(project, video).read_bytes()


def test_export_v1_writes_format_1_documents(project: Path, tmp_path: Path) -> None:
    """A v1 export has both block lists, without attribution, as JABS-postprocess reads."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.set_label("grooming", 0, 40, 45, LabelValue.NOT_BEHAVIOR, BOB)

    _seed(project, "a.avi", edit)
    out = tmp_path / "export"

    result = _invoke("export", project, "--format", "V1", "--out", out, "--video", "a.avi")

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == ["a.json"]
    exported = json.loads((out / "a.json").read_text())
    assert exported["file"] == "a.avi"
    assert exported["num_frames"] == FRAMES
    grooming = [
        {"start": 10, "end": 30, "present": True},
        {"start": 40, "end": 45, "present": False},
    ]
    assert exported["unfragmented_labels"]["0"]["grooming"] == grooming
    # every identity is present in every frame of the fixture, so masking changes nothing
    assert exported["labels"]["0"]["grooming"] == grooming
    assert exported["labels"]["1"]["rearing"] == [{"start": 50, "end": 60, "present": True}]
    assert "editor" not in json.dumps(exported)


def test_export_csv_writes_every_run(project: Path, tmp_path: Path) -> None:
    """A csv export is one table of every run, cleared runs included."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.clear("rearing", 1, 55, 60, BOB)

    _seed(project, "a.avi", edit)
    out = tmp_path / "out" / "runs.csv"

    result = _invoke("export", project, "--format", "csv", "--out", out)

    assert result.exit_code == 0, result.output
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == [
        "video",
        "behavior",
        "identity",
        "start",
        "end",
        "present",
        "editor",
        "agent",
        "proposed_by",
        "legacy",
        "cleared",
    ]
    assert [(r["behavior"], r["start"], r["end"], r["agent"], r["cleared"]) for r in rows] == [
        ("grooming", "10", "20", "", "False"),
        ("grooming", "21", "30", AGENT, "False"),
        ("rearing", "50", "54", AGENT, "False"),
        ("rearing", "55", "60", "", "True"),
    ]
    assert "Wrote 4 runs" in result.output


# ---- set and clear ------------------------------------------------------------------------


def test_set_creates_labels_with_the_pose_hash_and_editor(project: Path, pose_hash: str) -> None:
    """A video's first label makes a document with the pose's frame count and hash."""
    data = _json(
        _invoke(
            "set",
            project,
            "--video",
            "a.avi",
            "--identity",
            1,
            "--behavior",
            "grooming",
            "--start",
            10,
            "--end",
            20,
            "--editor",
            "bob",
            "--json",
        )
    )

    assert data == {
        "editor": "bob",
        "agent": None,
        "videos": {"a.avi": {"frames_changed": 11, "frames_skipped": 0, "annotations_deleted": 0}},
    }
    document = _load(project, "a.avi")
    assert document is not None
    assert document.num_frames == FRAMES
    assert document.pose == pose_hash
    assert list(document.runs()) == [
        LabelRun("grooming", 1, 10, 20, LabelValue.BEHAVIOR, Editor("bob"))
    ]


def test_set_not_behavior_and_text_output(project: Path) -> None:
    """--value not-behavior labels frames as not the behavior, and prints the frames changed."""
    result = _invoke(
        "set",
        project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        0,
        "--end",
        4,
        "--value",
        "not-behavior",
        "--editor",
        "bob",
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["a.avi: 5 frame(s) changed"]
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 0, 4, LabelValue.NOT_BEHAVIOR, Editor("bob"))
    ]


def test_set_records_the_pose_hash_in_labels_without_one(project: Path, pose_hash: str) -> None:
    """Labels from another tool without a pose hash get it on the next save."""
    _seed(project, "a.avi", _alice_grooming)

    result = _invoke(
        "set",
        project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        30,
        "--end",
        31,
        "--editor",
        "bob",
    )

    assert result.exit_code == 0, result.output
    document = _load(project, "a.avi")
    assert document is not None
    assert document.pose == pose_hash


@pytest.mark.parametrize(
    ("identity", "start", "end", "message"),
    [
        (3, 0, 5, "identities 0 to 2"),
        (0, 100, FRAMES, "frames 0 to 119"),
        (0, 20, 10, "not a valid range"),
    ],
    ids=["identity", "past-the-end", "reversed"],
)
def test_set_refuses_what_the_pose_does_not_have(
    project: Path, identity: int, start: int, end: int, message: str
) -> None:
    """An identity or frame range the pose file does not have is refused; nothing is written."""
    result = _invoke(
        "set",
        project,
        "--video",
        "a.avi",
        "--identity",
        identity,
        "--behavior",
        "grooming",
        "--start",
        start,
        "--end",
        end,
        "--editor",
        "bob",
    )

    assert result.exit_code == 1
    assert message in result.output
    assert not _label_file(project, "a.avi").exists()


def test_set_refuses_a_video_not_in_the_project(project: Path) -> None:
    """A video the project does not have is refused."""
    result = _invoke(
        "set",
        project,
        "--video",
        "c.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        0,
        "--end",
        1,
        "--editor",
        "bob",
    )

    assert result.exit_code == 1
    assert "not a video in the project" in result.output


def test_set_refuses_labels_made_against_another_pose(project: Path) -> None:
    """Labels that name a different pose are not changed."""
    _seed(project, "a.avi", _alice_grooming, pose=OTHER_POSE)
    before = _label_file(project, "a.avi").read_bytes()

    result = _invoke(
        "set",
        project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        30,
        "--end",
        31,
        "--editor",
        "bob",
    )

    assert result.exit_code == 1
    assert "different pose" in result.output
    assert _label_file(project, "a.avi").read_bytes() == before


def test_set_refuses_not_behavior_in_a_multiclass_project(multiclass_project: Path) -> None:
    """A multi-class project refuses not-behavior and points to the None behavior."""
    result = _invoke(
        "set",
        multiclass_project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        0,
        "--end",
        5,
        "--value",
        "not-behavior",
        "--editor",
        "bob",
    )

    assert result.exit_code == 1
    assert "None" in result.output
    assert not _label_file(multiclass_project, "a.avi").exists()


def test_set_in_a_multiclass_project_replaces_the_other_behavior(multiclass_project: Path) -> None:
    """In a multi-class project a label replaces another behavior's on the same frames."""
    _seed(multiclass_project, "a.avi", _alice_grooming, exclusive=True)

    result = _invoke(
        "set",
        multiclass_project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "None",
        "--start",
        15,
        "--end",
        20,
        "--editor",
        "bob",
    )

    assert result.exit_code == 0, result.output
    runs = _runs(multiclass_project, "a.avi", include_cleared=True)
    assert [(r.behavior, r.start, r.end, r.value) for r in runs] == [
        ("None", 15, 20, LabelValue.BEHAVIOR),
        ("grooming", 10, 14, LabelValue.BEHAVIOR),
    ]


def test_clear_removes_labels_and_records_who_cleared_them(project: Path) -> None:
    """Clearing leaves a marker naming who removed the labels."""
    _seed(project, "a.avi", _alice_grooming)

    data = _json(
        _invoke(
            "clear",
            project,
            "--video",
            "a.avi",
            "--identity",
            0,
            "--behavior",
            "grooming",
            "--start",
            15,
            "--end",
            30,
            "--editor",
            "bob",
            "--json",
        )
    )

    assert data["videos"]["a.avi"]["frames_changed"] == 6
    assert _runs(project, "a.avi", include_cleared=True) == [
        LabelRun("grooming", 0, 10, 14, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 15, 20, LabelValue.NONE, BOB),
    ]


def test_clear_of_a_video_without_labels_changes_nothing(project: Path) -> None:
    """Clearing frames that were never labeled changes no frame."""
    data = _json(
        _invoke(
            "clear",
            project,
            "--video",
            "a.avi",
            "--identity",
            0,
            "--behavior",
            "grooming",
            "--start",
            0,
            "--end",
            9,
            "--editor",
            "bob",
            "--json",
        )
    )

    assert data["videos"]["a.avi"]["frames_changed"] == 0


# ---- apply --------------------------------------------------------------------------------


def _edit(video: str, op: str, start: int, end: int, **extra: object) -> dict[str, object]:
    """Return one edit record for ``apply``."""
    return {
        "video": video,
        "op": op,
        "behavior": extra.pop("behavior", "grooming"),
        "identity": extra.pop("identity", 0),
        "start": start,
        "end": end,
        **extra,
    }


def test_apply_a_json_list_of_edits(project: Path, tmp_path: Path) -> None:
    """apply makes every edit, saving each video, and reports per video."""
    _seed(project, "b.avi", _alice_grooming)
    edits = tmp_path / "edits.json"
    edits.write_text(
        json.dumps(
            [
                _edit("a.avi", "set", 10, 20, value="behavior"),
                _edit("a.avi", "set", 30, 35, value="not-behavior"),
                _edit("b.avi", "clear", 15, 20),
            ]
        )
    )

    data = _json(_invoke("apply", project, "--edits", edits, "--editor", "bob", "--json"))

    assert data["videos"] == {
        "a.avi": {"frames_changed": 17, "frames_skipped": 0, "annotations_deleted": 0},
        "b.avi": {"frames_changed": 6, "frames_skipped": 0, "annotations_deleted": 0},
    }
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, BOB),
        LabelRun("grooming", 0, 30, 35, LabelValue.NOT_BEHAVIOR, BOB),
    ]
    assert _runs(project, "b.avi") == [LabelRun("grooming", 0, 10, 14, LabelValue.BEHAVIOR, ALICE)]


def test_apply_json_lines_as_an_agent(project: Path, tmp_path: Path) -> None:
    """apply reads JSON Lines too, and attributes an agent's edits to the agent."""
    edits = tmp_path / "edits.jsonl"
    edits.write_text(
        "\n".join(
            json.dumps(e)
            for e in (
                _edit("a.avi", "set", 0, 9, value="behavior"),
                _edit("b.avi", "set", 5, 6, value="behavior", behavior="rearing", identity=2),
            )
        )
        + "\n\n"
    )

    result = _invoke("apply", project, "--edits", edits, "--editor", "alice", "--agent", AGENT)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "a.avi: 10 frame(s) changed",
        "b.avi: 2 frame(s) changed",
    ]
    assert _runs(project, "b.avi") == [
        LabelRun("rearing", 2, 5, 6, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)
    ]


@pytest.mark.parametrize(
    "bad",
    [
        _edit("b.avi", "set", 0, 5, value="maybe"),
        _edit("b.avi", "set", 0, 5),
        _edit("b.avi", "clear", 0, 5, value="behavior"),
        _edit("b.avi", "set", 0, 5, value="behavior", identity=7),
        _edit("b.avi", "set", 0, FRAMES, value="behavior"),
        _edit("c.avi", "set", 0, 5, value="behavior"),
        _edit("b.avi", "paint", 0, 5),
        {"op": "set", "behavior": "grooming", "identity": 0, "start": 0, "end": 1},
    ],
    ids=[
        "bad-value",
        "set-without-value",
        "clear-with-value",
        "identity",
        "frames",
        "unknown-video",
        "unknown-op",
        "no-video",
    ],
)
def test_apply_saves_nothing_when_any_edit_is_invalid(
    project: Path, tmp_path: Path, bad: dict[str, object]
) -> None:
    """Every edit is checked first; one invalid edit stops the command before any save."""
    _seed(project, "b.avi", _alice_grooming)
    before = _snapshot(project)
    edits = tmp_path / "edits.json"
    edits.write_text(json.dumps([_edit("a.avi", "set", 10, 20, value="behavior"), bad]))

    result = _invoke("apply", project, "--edits", edits, "--editor", "bob")

    assert result.exit_code == 1, result.output
    assert _snapshot(project) == before


def test_apply_refuses_a_line_that_is_not_json(project: Path, tmp_path: Path) -> None:
    """A JSON Lines file with a damaged line names the line."""
    edits = tmp_path / "edits.jsonl"
    edits.write_text(json.dumps(_edit("a.avi", "set", 0, 1, value="behavior")) + "\n{oops\n")

    result = _invoke("apply", project, "--edits", edits, "--editor", "bob")

    assert result.exit_code == 1
    assert "line 2" in result.output
    assert not _label_file(project, "a.avi").exists()


def test_apply_refuses_an_agent_confirming(project: Path, tmp_path: Path) -> None:
    """A confirm edit from an agent is refused before anything is saved."""
    edits = tmp_path / "edits.json"
    edits.write_text(
        json.dumps(
            [_edit("a.avi", "set", 0, 1, value="behavior"), _edit("a.avi", "confirm", 0, 1)]
        )
    )

    result = _invoke("apply", project, "--edits", edits, "--editor", "alice", "--agent", AGENT)

    assert result.exit_code == 1
    assert "cannot confirm" in result.output
    assert not _label_file(project, "a.avi").exists()


def test_apply_names_the_videos_saved_before_one_failed(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each video is saved on its own; if one fails, the output says which were saved."""
    real_edit_labels = labels_edit.edit_labels

    def busy_for_b(store: Any, video: str, *args: Any, **kwargs: Any) -> Any:
        if video == "b.avi":
            raise LabelStoreBusy(Path("b.jsonl.lock"))
        return real_edit_labels(store, video, *args, **kwargs)

    monkeypatch.setattr(labels_edit, "edit_labels", busy_for_b)
    edits = tmp_path / "edits.json"
    edits.write_text(
        json.dumps(
            [
                _edit("a.avi", "set", 0, 1, value="behavior"),
                _edit("b.avi", "set", 0, 1, value="behavior"),
            ]
        )
    )

    result = _invoke("apply", project, "--edits", edits, "--editor", "bob")

    assert result.exit_code == 1
    assert "videos saved: a.avi" in result.output
    assert _label_file(project, "a.avi").exists()
    assert not _label_file(project, "b.avi").exists()


def test_apply_checks_every_videos_pose_before_saving_any(project: Path, tmp_path: Path) -> None:
    """Labels made against another pose stop apply before any video is saved."""
    _seed(project, "b.avi", _alice_grooming, pose=OTHER_POSE)
    edits = tmp_path / "edits.json"
    edits.write_text(
        json.dumps(
            [
                _edit("a.avi", "set", 0, 1, value="behavior"),
                _edit("b.avi", "set", 30, 31, value="behavior"),
            ]
        )
    )

    result = _invoke("apply", project, "--edits", edits, "--editor", "bob")

    assert result.exit_code == 1
    assert not _label_file(project, "a.avi").exists()


# ---- remove -------------------------------------------------------------------------------


def test_remove_needs_a_selection(project: Path) -> None:
    """remove refuses to run without saying whose labels to remove."""
    result = _invoke("remove", project, "--editor", "alice")

    assert result.exit_code == 2
    assert "--by-agent" in result.output


def test_remove_by_agent_leaves_peoples_labels(project: Path) -> None:
    """Removing one agent's proposals clears them, marked as cleared by the person."""
    _seed(project, "a.avi", _person_and_agent)
    _seed(project, "b.avi", _alice_grooming)

    data = _json(_invoke("remove", project, "--by-agent", AGENT, "--editor", "alice", "--json"))

    assert data["videos"] == {
        "a.avi": {"frames_changed": 21, "frames_skipped": 0, "annotations_deleted": 0},
        "b.avi": {"frames_changed": 0, "frames_skipped": 0, "annotations_deleted": 0},
    }
    assert _runs(project, "a.avi", include_cleared=True) == [
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 21, 30, LabelValue.NONE, ALICE),
        LabelRun("rearing", 1, 50, 60, LabelValue.NONE, ALICE),
    ]


def test_remove_ai_only_deletes_agents_annotations_too(project: Path) -> None:
    """--ai-only removes unconfirmed AI labels and, without --behavior, their annotations."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.upsert_annotation(
            TimelineAnnotation(id="mine", start=0, end=5, tag="odd", color="#FF0000"), ALICE
        )
        document.upsert_annotation(
            TimelineAnnotation(id="theirs", start=6, end=9, tag="odd", color="#FF0000"),
            ALICE_VIA_AGENT,
        )

    _seed(project, "a.avi", edit)

    data = _json(_invoke("remove", project, "--ai-only", "--editor", "alice", "--json"))

    assert data["videos"]["a.avi"] == {
        "frames_changed": 21,
        "frames_skipped": 0,
        "annotations_deleted": 1,
    }
    document = _load(project, "a.avi")
    assert document is not None
    assert [a.id for a in document.annotations()] == ["mine"]
    assert [r.start for r in document.runs()] == [10]


def test_remove_one_behavior_keeps_annotations(project: Path) -> None:
    """With --behavior, only that behavior's labels are removed, and no annotation."""

    def edit(document: LabelDocument) -> None:
        _person_and_agent(document)
        document.upsert_annotation(
            TimelineAnnotation(id="theirs", start=6, end=9, tag="odd", color="#FF0000"),
            ALICE_VIA_AGENT,
        )

    _seed(project, "a.avi", edit)

    result = _invoke(
        "remove",
        project,
        "--ai-only",
        "--behavior",
        "rearing",
        "--video",
        "a.avi",
        "--editor",
        "alice",
        "--json",
    )

    data = _json(result)
    assert data["videos"]["a.avi"]["frames_changed"] == 11
    document = _load(project, "a.avi")
    assert document is not None
    assert [a.id for a in document.annotations()] == ["theirs"]
    assert [(r.behavior, r.start) for r in document.runs()] == [("grooming", 10), ("grooming", 21)]


def test_remove_by_an_agent_skips_peoples_labels(project: Path) -> None:
    """An agent removing a person's labels skips them and says how many it skipped."""
    _seed(project, "a.avi", _person_and_agent)

    result = _invoke(
        "remove", project, "--by-editor", "alice", "--editor", "alice", "--agent", AGENT
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "a.avi: 21 frame(s) changed, 11 skipped because a person labeled them"
    ]
    assert [r.start for r in _runs(project, "a.avi")] == [10]


# ---- confirm ------------------------------------------------------------------------------


def test_confirm_turns_proposals_into_the_persons_labels(project: Path) -> None:
    """Confirmed proposals become the person's labels and keep the agent in proposed_by."""
    _seed(project, "a.avi", _person_and_agent)

    data = _json(_invoke("confirm", project, "--video", "a.avi", "--editor", "alice", "--json"))

    assert data["videos"]["a.avi"]["frames_changed"] == 21
    confirmed = Editor("alice", proposed_by=AGENT)
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 21, 30, LabelValue.BEHAVIOR, confirmed),
        LabelRun("rearing", 1, 50, 60, LabelValue.BEHAVIOR, confirmed),
    ]


def test_confirm_selects_frames_behaviors_and_agents(project: Path) -> None:
    """confirm takes only the selected agent's proposals in the selected frames."""
    _seed(project, "a.avi", _person_and_agent)

    other = _json(
        _invoke(
            "confirm",
            project,
            "--video",
            "a.avi",
            "--proposals-of",
            OTHER_AGENT,
            "--editor",
            "alice",
            "--json",
        )
    )
    partial = _json(
        _invoke(
            "confirm",
            project,
            "--video",
            "a.avi",
            "--behavior",
            "grooming",
            "--identity",
            0,
            "--start",
            25,
            "--end",
            100,
            "--editor",
            "alice",
            "--json",
        )
    )

    assert other["videos"]["a.avi"]["frames_changed"] == 0
    assert partial["videos"]["a.avi"]["frames_changed"] == 6
    assert [(r.behavior, r.start, r.end, r.editor) for r in _runs(project, "a.avi")] == [
        ("grooming", 10, 20, ALICE),
        ("grooming", 21, 24, ALICE_VIA_AGENT),
        ("grooming", 25, 30, Editor("alice", proposed_by=AGENT)),
        ("rearing", 50, 60, ALICE_VIA_AGENT),
    ]


def test_confirm_refuses_an_agent(project: Path) -> None:
    """An agent cannot confirm labels."""
    _seed(project, "a.avi", _person_and_agent)
    before = _label_file(project, "a.avi").read_bytes()

    result = _invoke("confirm", project, "--video", "a.avi", "--editor", "alice", "--agent", AGENT)

    assert result.exit_code == 2
    assert "an agent cannot confirm" in result.output
    assert _label_file(project, "a.avi").read_bytes() == before


def test_confirm_refuses_start_after_end(project: Path) -> None:
    """--start after --end is refused."""
    _seed(project, "a.avi", _person_and_agent)

    result = _invoke(
        "confirm", project, "--video", "a.avi", "--start", 50, "--end", 10, "--editor", "alice"
    )

    assert result.exit_code == 2


# ---- reassign -----------------------------------------------------------------------------


def test_reassign_renames_a_person_and_keeps_agents(project: Path) -> None:
    """reassign moves every label and annotation to the new name, agents unchanged."""

    def edit(document: LabelDocument) -> None:
        document.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, Editor("glen.beane"))
        document.set_label(
            "grooming", 0, 21, 30, LabelValue.BEHAVIOR, Editor("glen.beane", agent=AGENT)
        )
        document.upsert_annotation(
            TimelineAnnotation(id="n", start=0, end=5, tag="odd", color="#FF0000"),
            Editor("glen.beane"),
        )

    _seed(project, "a.avi", edit)
    _seed(project, "b.avi", _alice_grooming)

    data = _json(
        _invoke(
            "reassign", project, "--from", "glen.beane", "--to", "gbeane", "--as-human", "--json"
        )
    )

    assert data["videos"]["a.avi"]["frames_changed"] == 21
    assert data["videos"]["b.avi"]["frames_changed"] == 0
    document = _load(project, "a.avi")
    assert document is not None
    assert [r.editor for r in document.runs()] == [
        Editor("gbeane"),
        Editor("gbeane", agent=AGENT),
    ]
    assert [a.editor for a in document.annotations()] == [Editor("gbeane")]


def test_reassign_by_an_agent_needs_overwrite_human(project: Path) -> None:
    """An agent can't move a person's labels to another name unless told it may."""
    _seed(project, "a.avi", _alice_grooming)
    before = _label_file(project, "a.avi").read_bytes()
    command = ("reassign", project, "--from", "alice", "--to", "bob", "--agent", AGENT)

    refused = _invoke(*command)

    assert refused.exit_code == 2
    assert "--overwrite-human" in refused.output
    assert _label_file(project, "a.avi").read_bytes() == before
    assert _invoke(*command, "--overwrite-human").exit_code == 0
    assert {run.editor for run in _runs(project, "a.avi")} == {BOB}


def test_reassign_refuses_an_invalid_name(project: Path) -> None:
    """--to must be a valid editor name."""
    _seed(project, "a.avi", _alice_grooming)

    result = _invoke("reassign", project, "--from", "alice", "--to", " bad ")

    assert result.exit_code == 2
    assert "--to" in result.output


def test_reassign_moves_a_hub_user_id_and_refuses_two_people(project: Path) -> None:
    """A name's Hub user ID goes with it, and names of two Hub accounts are not joined."""

    def edit(document: LabelDocument) -> None:
        document.set_editor_id("asmith", "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11")
        document.set_editor_id("bob", "a1b2c3d4-e5f6-4789-abcd-ef0123456789")
        document.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, Editor("asmith"))
        document.set_label("grooming", 0, 30, 40, LabelValue.BEHAVIOR, Editor("bob"))

    _seed(project, "a.avi", edit)

    refused = _invoke("reassign", project, "--from", "asmith", "--to", "bob", "--as-human")
    assert refused.exit_code == 1
    assert "different Hub user IDs" in refused.output

    _invoke("reassign", project, "--from", "asmith", "--to", "alice", "--as-human")
    document = _load(project, "a.avi")
    assert document is not None
    assert document.editor_ids == {
        "alice": "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11",
        "bob": "a1b2c3d4-e5f6-4789-abcd-ef0123456789",
    }


# ---- migrate ------------------------------------------------------------------------------


def test_migrate_converts_a_format_1_project(v1_project: Path) -> None:
    """migrate converts labels as legacy, archives format 1 and records format 2."""
    data = _json(_invoke("migrate", v1_project, "--json"))

    assert data["migrated"] is True
    assert data["files"] == 1
    assert data["reports"][0]["video"] == "a.avi"
    assert data["reports"][0]["editor"] == "alice"
    assert len(data["archives"]) == 1
    jabs_dir = v1_project / "jabs"
    assert (jabs_dir / "annotations").is_file()
    assert (jabs_dir / "labels" / ".gitattributes").read_text() == (
        "*.jsonl text eol=lf merge=jabs-labels\n"
    )
    assert json.loads((jabs_dir / "project.json").read_text())["label_format"] == 2
    assert Path(data["archives"][0]).name.startswith("annotations-v1-")
    assert (Path(data["archives"][0]) / "a.json").is_file()
    document = _load(v1_project, "a.avi")
    assert document is not None
    assert document.migrated_from == {"version": 1, "labeler": "alice"}
    legacy = Editor("alice", legacy=True)
    assert list(document.runs()) == [
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, legacy),
        LabelRun("grooming", 0, 30, 40, LabelValue.NOT_BEHAVIOR, legacy),
    ]


def test_migrate_prints_what_it_did(v1_project: Path) -> None:
    """Without --json, migrate says how many files it converted and where it archived them."""
    result = _invoke("migrate", v1_project)

    assert result.exit_code == 0, result.output
    assert "Migrated 1 label file(s)" in result.stdout
    assert "Format 1 labels archived in" in result.stdout
    assert "converted 1 of 1" in result.stderr


def test_migrate_assume_editor_names_files_without_a_labeler(v1_project: Path) -> None:
    """--assume-editor attributes files that name no valid labeler, and the report says so."""
    path = v1_project / "jabs" / "annotations" / "a.json"
    content = json.loads(path.read_text())
    content["labeler"] = " not valid "
    path.write_text(json.dumps(content))

    data = _json(_invoke("migrate", v1_project, "--assume-editor", "carol", "--json"))

    assert data["reports"][0]["invalid_labeler"] is True
    assert data["reports"][0]["editor"] == "carol"
    document = _load(v1_project, "a.avi")
    assert document is not None
    assert {r.editor for r in document.runs()} == {Editor("carol", legacy=True)}
    assert document.migrated_from == {"version": 1, "labeler": " not valid "}


def test_migrate_without_assume_editor_uses_unknown(v1_project: Path) -> None:
    """Without --assume-editor, a file without a labeler is attributed to unknown."""
    path = v1_project / "jabs" / "annotations" / "a.json"
    content = json.loads(path.read_text())
    del content["labeler"]
    path.write_text(json.dumps(content))

    _json(_invoke("migrate", v1_project, "--json"))

    document = _load(v1_project, "a.avi")
    assert document is not None
    assert {r.editor for r in document.runs()} == {Editor("unknown", legacy=True)}


def test_migrate_refuses_an_invalid_assume_editor(v1_project: Path) -> None:
    """An invalid --assume-editor is refused before anything changes."""
    before = _snapshot(v1_project)

    result = _invoke("migrate", v1_project, "--assume-editor", "")

    assert result.exit_code == 2
    assert "--assume-editor" in result.output
    assert _snapshot(v1_project) == before


def test_migrate_stops_on_a_file_it_cannot_convert(v1_project: Path) -> None:
    """A format 1 file that cannot be converted stops the migration, changing nothing."""
    (v1_project / "jabs" / "annotations" / "b.json").write_text("{not json")
    before = _snapshot(v1_project)

    result = _invoke("migrate", v1_project)

    assert result.exit_code == 1
    assert "b.json" in result.output
    assert _snapshot(v1_project) == before
    assert (v1_project / "jabs" / "annotations").is_dir()
    assert not (v1_project / "jabs" / "labels").exists()
    assert not (v1_project / "jabs" / "labels.staging").exists()


def test_migrate_a_format_2_project_changes_nothing(project: Path) -> None:
    """Migrating a project already in format 2 converts nothing."""
    _seed(project, "a.avi", _alice_grooming)
    before = _label_file(project, "a.avi").read_bytes()

    data = _json(_invoke("migrate", project, "--json"))

    assert data["migrated"] is True
    assert data["files"] == 0
    assert _label_file(project, "a.avi").read_bytes() == before


def test_migrate_then_agent_skips_legacy_labels(v1_project: Path) -> None:
    """Legacy labels count as a person's, so an agent's write skips them."""
    _json(_invoke("migrate", v1_project, "--json"))

    data = _json(
        _invoke(
            "set",
            v1_project,
            "--video",
            "a.avi",
            "--identity",
            0,
            "--behavior",
            "grooming",
            "--start",
            0,
            "--end",
            25,
            "--value",
            "not-behavior",
            "--editor",
            "alice",
            "--agent",
            AGENT,
            "--json",
        )
    )

    assert data["videos"]["a.avi"]["frames_changed"] == 15
    assert data["videos"]["a.avi"]["frames_skipped"] == 11


# ---- check --------------------------------------------------------------------------------


def test_check_passes_valid_files(project: Path) -> None:
    """A project whose files are valid and canonical passes."""
    _seed(project, "a.avi", _person_and_agent)

    result = _invoke("check", project)

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["All label files are valid."]


def _non_canonical(directory: Path) -> tuple[Path, str]:
    """Write a valid label file whose runs are out of order and not coalesced."""
    lines = [
        '{"jabs_labels":2,"video":"a.avi","num_frames":120}',
        '{"behavior":"grooming","identity":0,"start":15,"end":20,"present":true,"editor":"alice"}',
        '{"behavior":"grooming","identity":0,"start":10,"end":14,"present":true,"editor":"alice"}',
    ]
    path = _label_file(directory, "a.avi")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    canonical = (
        '{"jabs_labels":2,"video":"a.avi","num_frames":120}\n'
        '{"behavior":"grooming","identity":0,"start":10,"end":20,"present":true,"editor":"alice"}\n'
    )
    return path, canonical


def test_check_reports_a_file_not_in_canonical_form(project: Path) -> None:
    """A valid file that is not canonical is reported, and check exits 1."""
    path, _ = _non_canonical(project)
    before = path.read_bytes()

    result = _invoke("check", project, "--json")

    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data == {
        "problems": [{"file": "a.jsonl", "line": None, "problem": "not in canonical form"}],
        "fixed": [],
    }
    assert path.read_bytes() == before


def test_check_fix_writes_the_file_it_read(project: Path) -> None:
    """A file whose header names another video never replaces that video's labels."""
    _seed(project, "b.avi", _person_and_agent)
    other = _label_file(project, "b.avi").read_bytes()
    path, canonical = _non_canonical(project)
    path.write_bytes(path.read_bytes().replace(b'"a.avi"', b'"b.avi"'))

    result = _invoke("check", project, "--fix", "--json")

    assert _json(result) == {"problems": [], "fixed": ["a.jsonl"]}
    assert _label_file(project, "b.avi").read_bytes() == other
    assert path.read_text(encoding="utf-8") == canonical


def test_check_fix_keeps_labels_saved_meanwhile(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file another program saves while check runs is reported and left alone."""
    path, _ = _non_canonical(project)
    load = LocalAnnotationStore.load_labels
    raced: list[bytes] = []

    def load_then_race(store: LocalAnnotationStore, name: str) -> LabelDocument | None:
        document = load(store, name)
        if not raced:
            raced.append(b"")
            _seed(
                project,
                "a.avi",
                lambda d: d.set_label("rearing", 0, 50, 60, LabelValue.BEHAVIOR, BOB),
            )
            raced[0] = path.read_bytes()
        return document

    monkeypatch.setattr(LocalAnnotationStore, "load_labels", load_then_race)

    result = _invoke("check", project, "--fix", "--json")

    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["fixed"] == []
    assert "not rewritten" in data["problems"][0]["problem"]
    assert path.read_bytes() == raced[0]


def test_check_fix_rewrites_in_canonical_form(project: Path) -> None:
    """--fix rewrites a valid file in canonical form, after which check passes."""
    path, canonical = _non_canonical(project)

    result = _invoke("check", project, "--fix")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["a.jsonl: rewritten in canonical form"]
    assert path.read_bytes() == canonical.encode("utf-8")
    assert _invoke("check", project).exit_code == 0


def test_check_names_the_line_of_an_invalid_file(project: Path) -> None:
    """An invalid file is reported with the line at fault, and --fix leaves it alone."""
    path = _label_file(project, "a.avi")
    text = (
        '{"jabs_labels":2,"video":"a.avi","num_frames":120}\n'
        '{"behavior":"grooming","identity":0,"start":10,"end":200,"present":true,"editor":"a"}\n'
    )
    path.write_text(text)

    result = _invoke("check", project, "--fix", "--json")

    assert result.exit_code == 1
    problems = json.loads(result.stdout)["problems"]
    assert [(p["file"], p["line"]) for p in problems] == [("a.jsonl", 2)]
    assert path.read_text() == text


def test_check_reports_behaviors_the_project_does_not_define(project: Path) -> None:
    """A behavior the project does not define is reported."""
    _seed(
        project,
        "a.avi",
        lambda d: d.set_label("sniffing", 0, 0, 5, LabelValue.BEHAVIOR, ALICE),
    )

    result = _invoke("check", project)

    assert result.exit_code == 1
    assert "a.jsonl: behavior 'sniffing' is not defined" in result.stdout


def test_check_reports_two_behaviors_on_one_frame_in_a_multiclass_project(
    multiclass_project: Path,
) -> None:
    """A line merge can label one frame as two behaviors; check reports it."""
    _label_file(multiclass_project, "a.avi").write_text(
        '{"jabs_labels":2,"video":"a.avi","num_frames":120}\n'
        '{"behavior":"grooming","identity":0,"start":10,"end":20,"present":true,"editor":"alice"}\n'
        '{"behavior":"rearing","identity":0,"start":15,"end":25,"present":true,"editor":"bob"}\n'
    )

    result = _invoke("check", multiclass_project)

    assert result.exit_code == 1
    assert (
        "a.jsonl: identity 0 frames 15-20 are labeled as more than one behavior: "
        "grooming, rearing" in result.stdout
    )


def test_check_accepts_the_none_behavior_in_a_multiclass_project(
    multiclass_project: Path,
) -> None:
    """The reserved None behavior is defined in a multi-class project."""
    _seed(
        multiclass_project,
        "a.avi",
        lambda d: d.set_label("None", 0, 0, 5, LabelValue.BEHAVIOR, ALICE),
        exclusive=True,
    )

    result = _invoke("check", multiclass_project)

    assert result.exit_code == 0, result.output


def test_check_refuses_a_format_1_project(v1_project: Path) -> None:
    """check needs a project in label format 2."""
    result = _invoke("check", v1_project)

    assert result.exit_code == 1
    assert "label format 2" in result.output


# ---- git support --------------------------------------------------------------------------


def _write_doc(path: Path, document: LabelDocument) -> Path:
    """Write a document's canonical text to a file."""
    path.write_text(encode_jsonl(document), encoding="utf-8", newline="\n")
    return path


def _git_paths(project: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Change to the project's parent, as git runs drivers, and return the %P path."""
    monkeypatch.chdir(project.parent)
    return f"{project.name}/jabs/labels/a.jsonl"


def test_git_merge_driver_merges_cleanly(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edits to different frames merge with no conflict, and OURS holds the result."""
    base_doc = LabelDocument.new("a.avi", FRAMES)
    _alice_grooming(base_doc)
    ours_doc = base_doc.copy()
    ours_doc.set_label("grooming", 0, 21, 30, LabelValue.BEHAVIOR, ALICE)
    theirs_doc = base_doc.copy()
    theirs_doc.set_label("rearing", 1, 50, 60, LabelValue.BEHAVIOR, BOB)
    base = _write_doc(tmp_path / "base.jsonl", base_doc)
    ours = _write_doc(tmp_path / "ours.jsonl", ours_doc)
    theirs = _write_doc(tmp_path / "theirs.jsonl", theirs_doc)
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 0, result.output
    merged = decode_jsonl(ours.read_text())
    assert list(merged.runs()) == [
        LabelRun("grooming", 0, 10, 30, LabelValue.BEHAVIOR, ALICE),
        LabelRun("rearing", 1, 50, 60, LabelValue.BEHAVIOR, BOB),
    ]
    assert ours.read_text() == encode_jsonl(merged)


def test_git_merge_driver_keeps_a_persons_label_over_an_agents(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine conflict resolves to the person's label, whichever side it is on; exit 1."""
    base_doc = LabelDocument.new("a.avi", FRAMES)
    _alice_grooming(base_doc)
    ours_doc = base_doc.copy()
    ours_doc.set_label(
        "grooming", 0, 10, 20, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT, overwrite_human=True
    )
    theirs_doc = base_doc.copy()
    theirs_doc.set_label("grooming", 0, 10, 20, LabelValue.BEHAVIOR, BOB)
    base = _write_doc(tmp_path / "base.jsonl", base_doc)
    ours = _write_doc(tmp_path / "ours.jsonl", ours_doc)
    theirs = _write_doc(tmp_path / "theirs.jsonl", theirs_doc)
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 1
    assert "jabs-labels:" in result.stderr
    assert "frames 10-20" in result.stderr
    merged = decode_jsonl(ours.read_text())
    assert list(merged.runs()) == [LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, BOB)]


def test_git_merge_driver_with_an_empty_base(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two first saves of a video merge as two sets of additions."""
    ours_doc = LabelDocument.new("a.avi", FRAMES)
    _alice_grooming(ours_doc)
    theirs_doc = LabelDocument.new("a.avi", FRAMES)
    theirs_doc.set_label("rearing", 2, 0, 3, LabelValue.BEHAVIOR, BOB)
    base = tmp_path / "base.jsonl"
    base.write_text("")
    ours = _write_doc(tmp_path / "ours.jsonl", ours_doc)
    theirs = _write_doc(tmp_path / "theirs.jsonl", theirs_doc)
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 0, result.output
    merged = decode_jsonl(ours.read_text())
    assert [(r.behavior, r.identity, r.editor) for r in merged.runs()] == [
        ("grooming", 0, ALICE),
        ("rearing", 2, BOB),
    ]


def test_git_merge_driver_keeps_ours_when_the_poses_differ(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sides made against different poses are not merged: ours is kept, and exit 1."""
    base_doc = LabelDocument.new("a.avi", FRAMES)
    base_doc.pose = OTHER_POSE
    ours_doc = base_doc.copy()
    _alice_grooming(ours_doc)
    theirs_doc = LabelDocument.new("a.avi", FRAMES)
    theirs_doc.pose = "points-blake2b:" + "1" * 64
    theirs_doc.set_label("rearing", 2, 0, 3, LabelValue.BEHAVIOR, BOB)
    base = _write_doc(tmp_path / "base.jsonl", base_doc)
    ours = _write_doc(tmp_path / "ours.jsonl", ours_doc)
    ours_text = ours.read_text()
    theirs = _write_doc(tmp_path / "theirs.jsonl", theirs_doc)
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 1
    assert "kept our side" in result.stderr
    assert ours.read_text() == ours_text


def test_git_merge_driver_refuses_a_path_outside_a_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path whose project cannot be found is not merged (exit 2)."""
    document = LabelDocument.new("a.avi", FRAMES)
    files = [_write_doc(tmp_path / f"{n}.jsonl", document) for n in ("base", "ours", "theirs")]
    monkeypatch.chdir(tmp_path)

    for pathname in ("a.jsonl", "nowhere/jabs/labels/a.jsonl"):
        result = _invoke("git-merge-driver", *files, pathname)
        assert result.exit_code == 2
        assert "cannot find the project" in result.stderr


def test_git_merge_driver_refuses_a_format_1_project(
    v1_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label path in a project that is not in format 2 is not merged (exit 2)."""
    document = LabelDocument.new("a.avi", FRAMES)
    files = [_write_doc(tmp_path / f"{n}.jsonl", document) for n in ("base", "ours", "theirs")]
    pathname = _git_paths(v1_project, monkeypatch)

    result = _invoke("git-merge-driver", *files, pathname)

    assert result.exit_code == 2


def test_git_merge_driver_refuses_sides_for_different_videos(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Files that name different videos are not merged (exit 2), and OURS is untouched."""
    base = _write_doc(tmp_path / "base.jsonl", LabelDocument.new("a.avi", FRAMES))
    ours_doc = LabelDocument.new("a.avi", FRAMES)
    _alice_grooming(ours_doc)
    ours = _write_doc(tmp_path / "ours.jsonl", ours_doc)
    theirs_doc = LabelDocument.new("a.mp4", FRAMES)
    theirs_doc.set_label("rearing", 2, 0, 3, LabelValue.BEHAVIOR, BOB)
    theirs = _write_doc(tmp_path / "theirs.jsonl", theirs_doc)
    before = ours.read_text()
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 2
    assert "a.mp4" in result.stderr
    assert ours.read_text() == before


def test_git_merge_driver_refuses_an_invalid_file(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A side that is not a valid label file is not merged (exit 2), and OURS is untouched."""
    document = LabelDocument.new("a.avi", FRAMES)
    base = _write_doc(tmp_path / "base.jsonl", document)
    ours = _write_doc(tmp_path / "ours.jsonl", document)
    theirs = tmp_path / "theirs.jsonl"
    theirs.write_text("<<<<<<< conflict\n")
    before = ours.read_text()
    pathname = _git_paths(project, monkeypatch)

    result = _invoke("git-merge-driver", base, ours, theirs, pathname)

    assert result.exit_code == 2
    assert ours.read_text() == before


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_setup_registers_the_merge_driver(tmp_path: Path) -> None:
    """git-setup registers the jabs-labels merge driver in a clone's configuration."""
    repository = tmp_path / "repo"
    repository.mkdir()
    git = shutil.which("git")
    assert git is not None
    subprocess.run([git, "init", "-q", str(repository)], check=True)

    result = _invoke("git-setup", repository)

    assert result.exit_code == 0, result.output
    driver = subprocess.run(
        [git, "-C", str(repository), "config", "merge.jabs-labels.driver"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert driver == "jabs-cli labels git-merge-driver %O %A %B %P"


@pytest.mark.parametrize(
    "command",
    [
        "list",
        "blame",
        "summary",
        "set",
        "clear",
        "apply",
        "remove",
        "confirm",
        "reassign",
        "migrate",
        "check",
        "git-setup",
        "export",
    ],
)
def test_every_command_but_the_merge_driver_takes_json(command: str) -> None:
    """Every labels command except git-merge-driver has a --json option."""
    result = _invoke(command, "--help")

    assert result.exit_code == 0, result.output
    assert "--json" in result.output


@pytest.mark.parametrize("command", ["set", "clear", "apply", "remove", "confirm", "reassign"])
def test_changing_commands_take_the_editor_options(command: str) -> None:
    """Every command that changes labels takes --editor, --agent and --overwrite-human."""
    result = _invoke(command, "--help")

    assert result.exit_code == 0, result.output
    for option in ("--editor", "--agent", "--overwrite-human", "--as-human"):
        assert option in result.output


# ---- who is writing -----------------------------------------------------------------------


def _writing_command(project: Path, tmp_path: Path, command: str) -> list[object]:
    """Return arguments for a writing command against a.avi, without editor options."""
    if command == "set":
        return [command, project, "--video", "a.avi", "--identity", 0, "--behavior", "grooming",
                "--start", 0, "--end", 5]  # fmt: skip
    if command == "clear":
        return [command, project, "--video", "a.avi", "--identity", 0, "--behavior", "grooming",
                "--start", 10, "--end", 12]  # fmt: skip
    if command == "apply":
        edits = tmp_path / "edits.json"
        edits.write_text(json.dumps([_edit("a.avi", "set", 0, 5, value="behavior")]))
        return [command, project, "--edits", edits]
    if command == "remove":
        return [command, project, "--by-editor", "alice"]
    if command == "confirm":
        return [command, project, "--video", "a.avi"]
    if command == "reassign":
        return [command, project, "--from", "alice", "--to", "gbeane"]
    raise ValueError(command)


WRITING_COMMANDS = ["set", "clear", "apply", "remove", "confirm", "reassign"]


@pytest.mark.parametrize("command", WRITING_COMMANDS)
def test_writing_commands_refuse_in_an_agent_shell(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """With CLAUDECODE set and no agent named, a writing command refuses and writes nothing."""
    _seed(project, "a.avi", _person_and_agent)
    before = _snapshot(project)
    monkeypatch.setenv("CLAUDECODE", "1")

    result = _invoke(*_writing_command(project, tmp_path, command), "--editor", "alice")

    assert result.exit_code == 2
    assert "CLAUDECODE is set" in result.output
    assert "--as-human" in result.output
    assert _snapshot(project) == before


@pytest.mark.parametrize("marker", AGENT_MARKERS)
def test_every_agent_marker_is_detected(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str
) -> None:
    """Each known agent environment marker makes a writing command refuse."""
    monkeypatch.setenv(marker, "1")

    result = _invoke(*_writing_command(project, tmp_path, "set"), "--editor", "alice")

    assert result.exit_code == 2
    assert f"{marker} is set" in result.output
    assert not _label_file(project, "a.avi").exists()


def test_as_human_writes_as_the_person_in_an_agent_shell(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--as-human states that a person directed the change, which is theirs."""
    monkeypatch.setenv("CLAUDECODE", "1")

    result = _invoke(
        *_writing_command(project, tmp_path, "set"), "--editor", "alice", "--as-human"
    )

    assert result.exit_code == 0, result.output
    assert _runs(project, "a.avi") == [LabelRun("grooming", 0, 0, 5, LabelValue.BEHAVIOR, ALICE)]


def test_jabs_agent_names_the_agent_in_an_agent_shell(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JABS_AGENT names the agent, so the write is allowed and attributed to it."""
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("JABS_AGENT", AGENT)

    result = _invoke(*_writing_command(project, tmp_path, "set"), "--editor", "alice")

    assert result.exit_code == 0, result.output
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 0, 5, LabelValue.BEHAVIOR, ALICE_VIA_AGENT)
    ]


def test_as_human_with_an_agent_is_refused(project: Path, tmp_path: Path) -> None:
    """--as-human and an agent contradict each other."""
    result = _invoke(
        *_writing_command(project, tmp_path, "set"),
        "--editor",
        "alice",
        "--agent",
        AGENT,
        "--as-human",
    )

    assert result.exit_code == 2
    assert not _label_file(project, "a.avi").exists()


@pytest.mark.parametrize(
    ("option", "value"), [("--editor", " bad"), ("--agent", "no spaces allowed")]
)
def test_invalid_names_are_refused(project: Path, tmp_path: Path, option: str, value: str) -> None:
    """An invalid editor or agent name is refused before anything is written."""
    args = _writing_command(project, tmp_path, "set")
    if option == "--agent":
        args += ["--editor", "alice"]

    result = _invoke(*args, option, value)

    assert result.exit_code == 2
    assert not _label_file(project, "a.avi").exists()


def test_editor_comes_from_jabs_editor(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --editor, JABS_EDITOR names the person."""
    monkeypatch.setenv("JABS_EDITOR", "carol")

    result = _invoke(*_writing_command(project, tmp_path, "set"))

    assert result.exit_code == 0, result.output
    assert {r.editor for r in _runs(project, "a.avi")} == {Editor("carol")}


def test_editor_comes_from_the_labeler_preference(project: Path, tmp_path: Path) -> None:
    """Without --editor or JABS_EDITOR, the Labeler name preference names the person."""
    write_labeler_name("dora")

    result = _invoke(*_writing_command(project, tmp_path, "set"))

    assert result.exit_code == 0, result.output
    assert {r.editor for r in _runs(project, "a.avi")} == {Editor("dora")}


def test_agent_set_skips_frames_a_person_labeled(project: Path) -> None:
    """An agent's label skips frames a person labeled, and says how many it skipped."""
    _seed(project, "a.avi", _alice_grooming)

    result = _invoke(
        "set",
        project,
        "--video",
        "a.avi",
        "--identity",
        0,
        "--behavior",
        "grooming",
        "--start",
        0,
        "--end",
        30,
        "--value",
        "not-behavior",
        "--editor",
        "alice",
        "--agent",
        AGENT,
    )

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "a.avi: 20 frame(s) changed, 11 skipped because a person labeled them"
    ]
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 0, 9, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT),
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 21, 30, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT),
    ]


def test_agent_set_with_overwrite_human(project: Path) -> None:
    """--overwrite-human lets an agent change a person's labels."""
    _seed(project, "a.avi", _alice_grooming)

    data = _json(
        _invoke(
            "set",
            project,
            "--video",
            "a.avi",
            "--identity",
            0,
            "--behavior",
            "grooming",
            "--start",
            15,
            "--end",
            20,
            "--value",
            "not-behavior",
            "--editor",
            "alice",
            "--agent",
            AGENT,
            "--overwrite-human",
            "--json",
        )
    )

    assert data["agent"] == AGENT
    assert data["videos"]["a.avi"]["frames_skipped"] == 0
    assert data["videos"]["a.avi"]["frames_changed"] == 6
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 10, 14, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 15, 20, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT),
    ]


def test_agent_clear_skips_frames_a_person_labeled(project: Path) -> None:
    """An agent's clear removes only agents' labels unless --overwrite-human is given."""
    _seed(project, "a.avi", _person_and_agent)
    span = ["--video", "a.avi", "--identity", 0, "--behavior", "grooming", "--start", 0]

    protected = _json(
        _invoke(
            "clear", project, *span, "--end", 40, "--editor", "alice", "--agent", AGENT, "--json"
        )  # fmt: skip
    )

    assert protected["videos"]["a.avi"] == {
        "frames_changed": 10,
        "frames_skipped": 11,
        "annotations_deleted": 0,
    }
    assert [(r.start, r.end, r.value) for r in _runs(project, "a.avi", include_cleared=True)][
        :2
    ] == [(10, 20, LabelValue.BEHAVIOR), (21, 30, LabelValue.NONE)]

    overwritten = _json(
        _invoke(
            "clear",
            project,
            *span,
            "--end",
            40,
            "--editor",
            "alice",
            "--agent",
            AGENT,
            "--overwrite-human",
            "--json",
        )  # fmt: skip
    )

    assert overwritten["videos"]["a.avi"]["frames_changed"] == 11
    assert overwritten["videos"]["a.avi"]["frames_skipped"] == 0


def test_agent_edit_is_applied_again_after_a_person_saves_meanwhile(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An agent's save that conflicts is not merged: the edit runs again and skips the person."""
    real_edit_labels = labels_edit.edit_labels
    person_saved: list[str] = []

    def person_saves_during_the_first_attempt(
        store: Any, video: str, edit: Callable[[LabelDocument], Any], **kwargs: Any
    ) -> Any:
        def edit_then_person_saves(document: LabelDocument) -> Any:
            result = edit(document)
            if not person_saved:
                person_saved.append(video)
                _seed(project, video, _alice_grooming)
            return result

        return real_edit_labels(store, video, edit_then_person_saves, **kwargs)

    monkeypatch.setattr(labels_edit, "edit_labels", person_saves_during_the_first_attempt)

    data = _json(
        _invoke(
            "set",
            project,
            "--video",
            "a.avi",
            "--identity",
            0,
            "--behavior",
            "grooming",
            "--start",
            0,
            "--end",
            30,
            "--value",
            "not-behavior",
            "--editor",
            "alice",
            "--agent",
            AGENT,
            "--json",
        )
    )

    assert person_saved == ["a.avi"]
    assert data["videos"]["a.avi"]["frames_skipped"] == 11
    assert _runs(project, "a.avi") == [
        LabelRun("grooming", 0, 0, 9, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT),
        LabelRun("grooming", 0, 10, 20, LabelValue.BEHAVIOR, ALICE),
        LabelRun("grooming", 0, 21, 30, LabelValue.NOT_BEHAVIOR, ALICE_VIA_AGENT),
    ]


@pytest.mark.parametrize("command", WRITING_COMMANDS)
def test_writing_commands_refuse_a_format_1_project(
    v1_project: Path, tmp_path: Path, command: str
) -> None:
    """A format 1 project cannot record editors, so writing commands refuse it."""
    before = _snapshot(v1_project)

    result = _invoke(*_writing_command(v1_project, tmp_path, command), "--editor", "alice")

    assert result.exit_code == 1
    assert "label format 1" in result.output
    assert "labels migrate" in result.output
    assert _snapshot(v1_project) == before


# ---- commands go on after a problem in one video --------------------------------------------


@pytest.mark.parametrize("command", ["remove", "reassign"])
def test_project_wide_changes_need_no_pose_file(project: Path, command: str) -> None:
    """Which frames a person or agent labeled doesn't depend on the pose."""
    _seed(project, "a.avi", _alice_grooming, pose=OTHER_POSE)
    _seed(project, "b.avi", _alice_grooming)
    for pose in project.glob("b_pose*"):
        pose.write_bytes(b"damaged")
    options = {
        "remove": ("--by-editor", "alice"),
        "reassign": ("--from", "alice", "--to", "bob"),
    }

    data = _json(_invoke(command, project, *options[command], "--editor", "alice", "--json"))

    assert set(data["videos"]) == {"a.avi", "b.avi"}
    assert all(video["frames_changed"] for video in data["videos"].values())
    assert data["failed"] == {}


def test_reassign_reports_a_video_it_cannot_change_and_goes_on(project: Path) -> None:
    """The output says what was changed and what was not, and the command exits 1."""
    _seed(project, "a.avi", _alice_grooming)
    _label_file(project, "a.avi").write_text("damaged\n", encoding="utf-8")
    _seed(project, "b.avi", _alice_grooming)

    result = _invoke("reassign", project, "--from", "alice", "--to", "bob", "--as-human")

    assert result.exit_code == 1
    assert "a.avi: not changed: " in result.output
    assert {run.editor for run in _runs(project, "b.avi")} == {BOB}


def test_remove_finds_a_video_with_a_dot_in_its_name(project: Path) -> None:
    """mouse.1.avi has mouse.1.jsonl, and the part after the dot is not a suffix."""
    for path in project.glob("a[._]*"):
        path.rename(path.with_name(f"mouse.1{path.name[1:]}"))
    _seed(project, "mouse.1.avi", _person_and_agent)
    _seed(project, "gone.avi", _person_and_agent)

    result = _invoke("remove", project, "--ai-only", "--editor", "alice")

    assert result.exit_code == 0, result.output
    assert "mouse.1.avi: " in result.output
    assert "gone.jsonl is for no video in the project" in result.output
    assert not any(run.editor.is_agent for run in _runs(project, "mouse.1.avi"))


@pytest.mark.parametrize("command", ["set", "apply"])
def test_a_behavior_the_project_lacks_cannot_be_labeled(
    project: Path, tmp_path: Path, command: str
) -> None:
    """JABS would neither show the labels of a misspelled behavior nor train on them."""
    if command == "set":
        options = ("--video", "a.avi", "--behavior", "groming", "--identity", 0)
        result = _invoke("set", project, *options, "--start", 1, "--end", 5, "--editor", "alice")
    else:
        edits = tmp_path / "edits.json"
        edit = {**_edit("a.avi", "set", 1, 5, value="behavior"), "behavior": "groming"}
        edits.write_text(json.dumps([edit]))
        result = _invoke("apply", project, "--edits", edits, "--editor", "alice")

    assert result.exit_code == 1
    assert "'groming'" in result.output
    assert "grooming, rearing" in result.output
    assert not _label_file(project, "a.avi").exists()


def test_export_names_files_after_the_videos_as_they_are_now(
    project: Path, tmp_path: Path
) -> None:
    """a.jsonl can still name another video that also has labels, after files were renamed."""
    _seed(project, "b.avi", _alice_grooming)
    shutil.copyfile(_label_file(project, "b.avi"), _label_file(project, "a.avi"))

    data = _json(
        _invoke("export", project, "--format", "jsonl", "--out", tmp_path / "out", "--json")
    )
    listed = _json(_invoke("list", project, "--json"))

    assert data["videos"] == 2
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.jsonl", "b.jsonl"]
    assert "a.avi" in json.dumps(listed)


@pytest.mark.parametrize("problem", ["another pose", "another length"])
def test_v1_export_leaves_out_labels_of_another_pose(
    project: Path, tmp_path: Path, problem: str
) -> None:
    """A v1 file can't say its labels belong to other animals than the pose file's."""
    _seed(project, "a.avi", _alice_grooming)
    if problem == "another pose":
        _seed(project, "b.avi", _alice_grooming, pose=OTHER_POSE)
    else:
        document = LabelDocument.new("b.avi", FRAMES + 10)
        _alice_grooming(document)
        _store(project).save_labels(document)
    out = tmp_path / "out"

    result = _invoke("export", project, "--format", "v1", "--out", out, "--json")

    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["videos"] == 1
    assert list(data["left_out"]) == ["b.avi"]
    assert [p.name for p in out.iterdir()] == ["a.json"]


@pytest.mark.parametrize("export_format", ["v1", "jsonl", "csv"])
def test_export_goes_on_after_a_damaged_label_file(
    project: Path, tmp_path: Path, export_format: str
) -> None:
    """The other videos are exported, and the output names the damaged file."""
    _seed(project, "a.avi", _alice_grooming)
    _label_file(project, "a.avi").write_text("<<<<<<< ours\n", encoding="utf-8")
    _seed(project, "b.avi", _alice_grooming)
    out = tmp_path / ("out.csv" if export_format == "csv" else "out")

    result = _invoke("export", project, "--format", export_format, "--out", out, "--json")

    assert result.exit_code == 1
    assert list(json.loads(result.stdout)["left_out"]) == ["a.jsonl"]
    if export_format == "csv":
        assert "b.avi" in out.read_text(encoding="utf-8")
    else:
        assert [path.stem for path in out.iterdir()] == ["b"]
