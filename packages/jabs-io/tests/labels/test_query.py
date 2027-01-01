"""Tests for project-level label queries over a store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jabs.io.annotations import LocalAnnotationStore
from jabs.io.labels import (
    AgentPolicy,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelValue,
    TimelineAnnotation,
    annotations_table,
    attribution_summary,
    iter_documents,
    iter_runs,
    runs_table,
)

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR

CLAUDE = "claude-code/claude-opus-5-5"
ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor.agent_for(agent=CLAUDE, user="alice")

RUN_COLUMNS = [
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
]


@pytest.fixture
def store(tmp_path: Path) -> LocalAnnotationStore:
    """A format 2 store with two labeled videos.

    v1.mp4: grooming 0-9 alice, 10-19 agent (one mixed bout), 20-29 not-behavior bob,
    a marker 30-34 by bob; rearing identity 1 0-4 alice, confirmed proposal 5-9.
    v2.mp4: grooming 0-4 agent; one video-wide annotation by alice and one by the agent.
    """
    store = LocalAnnotationStore(tmp_path / "jabs" / "labels", label_format=2)
    v1 = LabelDocument.new("v1.mp4", 100)
    v1.set_label("grooming", 0, 0, 9, B, ALICE)
    v1.set_label("grooming", 0, 10, 19, B, AGENT)
    v1.set_label("grooming", 0, 20, 29, NB, BOB)
    v1.set_label("grooming", 0, 30, 34, B, BOB)
    v1.clear("grooming", 0, 30, 34, BOB)
    v1.set_label("rearing", 1, 0, 4, B, ALICE)
    v1.set_label("rearing", 1, 5, 9, B, AGENT)
    v1.confirm("rearing", 1, 5, 9, ALICE)
    store.save_labels(v1)
    v2 = LabelDocument.new("v2.mp4", 50)
    v2.set_label("grooming", 0, 0, 4, B, AGENT)
    v2.upsert_annotation(TimelineAnnotation("n1", 1, 2, "odd", "#F00", description="d"), ALICE)
    v2.upsert_annotation(TimelineAnnotation("n2", 3, 4, "odd", "#F00", identity=2), AGENT)
    store.save_labels(v2)
    return store


def test_iter_documents(store: LocalAnnotationStore) -> None:
    """Documents come in filename order, and missing videos are skipped."""
    assert [d.video for d in iter_documents(store)] == ["v1.mp4", "v2.mp4"]
    assert [d.video for d in iter_documents(store, videos=["v2.mp4", "missing.mp4"])] == ["v2.mp4"]


def test_iter_runs_selection(store: LocalAnnotationStore) -> None:
    """iter_runs selects by video, behavior and filter, and adds markers on request."""
    everything = list(iter_runs(store))
    rearing = list(iter_runs(store, behaviors=["rearing"]))
    people = list(iter_runs(store, label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE)))
    with_markers = list(iter_runs(store, videos=["v1.mp4"], include_cleared=True))

    assert len(everything) == 6
    assert {run.behavior for _, run in rearing} == {"rearing"}
    assert all(not run.editor.is_agent for _, run in people)
    assert len(people) == 4
    assert sum(run.cleared for _, run in with_markers) == 1
    assert {video for video, _ in with_markers} == {"v1.mp4"}


def test_runs_table_columns(store: LocalAnnotationStore) -> None:
    """runs_table is columnar, one row per run in canonical order, ready for a data frame."""
    table = runs_table(store)

    assert list(table) == RUN_COLUMNS
    assert {len(column) for column in table.values()} == {6}
    assert table["identity"].dtype == np.int64
    assert table["start"].dtype == np.int64
    assert table["end"].dtype == np.int64
    assert table["present"].dtype == bool
    assert table["legacy"].dtype == bool
    assert table["video"].dtype == object
    assert table["video"].tolist() == ["v1.mp4"] * 5 + ["v2.mp4"]
    assert not table["legacy"].any()
    rows = list(
        zip(
            table["behavior"].tolist(),
            table["identity"].tolist(),
            table["start"].tolist(),
            table["end"].tolist(),
            table["present"].tolist(),
            table["editor"].tolist(),
            table["agent"].tolist(),
            table["proposed_by"].tolist(),
            strict=True,
        )
    )
    assert rows == [
        ("grooming", 0, 0, 9, True, "alice", None, None),
        ("grooming", 0, 10, 19, True, "alice", CLAUDE, None),
        ("grooming", 0, 20, 29, False, "bob", None, None),
        ("rearing", 1, 0, 4, True, "alice", None, None),
        ("rearing", 1, 5, 9, True, "alice", None, CLAUDE),
        ("grooming", 0, 0, 4, True, "alice", CLAUDE, None),
    ]


def test_runs_table_is_labels_only_unless_asked(store: LocalAnnotationStore) -> None:
    """Cleared runs appear only with include_cleared, with a cleared column."""
    plain = runs_table(store, videos=["v1.mp4"])
    with_markers = runs_table(store, videos=["v1.mp4"], include_cleared=True)

    assert "cleared" not in plain
    assert list(with_markers) == [*RUN_COLUMNS, "cleared"]
    cleared_rows = np.flatnonzero(with_markers["cleared"])
    assert len(cleared_rows) == 1
    row = int(cleared_rows[0])
    assert (with_markers["start"][row], with_markers["end"][row]) == (30, 34)
    assert not with_markers["present"][row]
    assert with_markers["editor"][row] == "bob"


def test_runs_table_with_a_filter(store: LocalAnnotationStore) -> None:
    """A filter selects rows by provenance."""
    table = runs_table(store, label_filter=LabelFilter(agents=AgentPolicy.ONLY))

    assert table["agent"].tolist() == [CLAUDE, CLAUDE]
    assert table["video"].tolist() == ["v1.mp4", "v2.mp4"]


def test_empty_runs_table(tmp_path: Path) -> None:
    """A store with no documents gives empty columns of the right types."""
    table = runs_table(LocalAnnotationStore(tmp_path, label_format=2))

    assert list(table) == RUN_COLUMNS
    assert all(len(column) == 0 for column in table.values())
    assert table["start"].dtype == np.int64


def test_annotations_table(store: LocalAnnotationStore) -> None:
    """Annotations are columnar, with identity -1 for a video-wide annotation."""
    table = annotations_table(store)

    assert list(table) == [
        "video",
        "id",
        "identity",
        "start",
        "end",
        "tag",
        "description",
        "editor",
        "agent",
        "proposed_by",
        "legacy",
    ]
    assert table["id"].tolist() == ["n1", "n2"]
    assert table["identity"].tolist() == [-1, 2]
    assert table["description"].tolist() == ["d", None]
    assert table["agent"].tolist() == [None, CLAUDE]
    filtered = annotations_table(store, label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE))
    assert filtered["id"].tolist() == ["n1"]


def _summary_rows(table: dict[str, np.ndarray]) -> dict[tuple, tuple[int, int, int, int]]:
    """Return an attribution summary keyed by (behavior, editor, agent, proposed_by, mixed)."""
    return {
        (
            table["behavior"][i],
            table["editor"][i],
            table["agent"][i],
            table["proposed_by"][i],
            bool(table["mixed"][i]),
        ): (
            int(table["videos"][i]),
            int(table["labeled_frames"][i]),
            int(table["behavior_frames"][i]),
            int(table["bouts"][i]),
        )
        for i in range(len(table["behavior"]))
    }


def test_attribution_summary(store: LocalAnnotationStore) -> None:
    """Counts per behavior and editor; a mixed bout counts for each editor and on its own row."""
    table = attribution_summary(store)

    assert list(table) == [
        "behavior",
        "editor",
        "agent",
        "proposed_by",
        "legacy",
        "mixed",
        "videos",
        "labeled_frames",
        "behavior_frames",
        "bouts",
    ]
    assert _summary_rows(table) == {
        # v1 bout 0-19 is mixed: alice and the agent each count it, and so does the mixed row
        ("grooming", "alice", None, None, False): (1, 10, 10, 1),
        ("grooming", "alice", CLAUDE, None, False): (2, 15, 15, 2),
        ("grooming", "bob", None, None, False): (1, 10, 0, 1),
        ("grooming", None, None, None, True): (1, 0, 0, 1),
        # a confirmed proposal beside the same person's label is not a mixed bout
        ("rearing", "alice", None, None, False): (1, 5, 5, 1),
        ("rearing", "alice", None, CLAUDE, False): (1, 5, 5, 1),
    }


def test_attribution_summary_selection(store: LocalAnnotationStore) -> None:
    """The summary takes the same selection as the other queries."""
    people = attribution_summary(store, label_filter=LabelFilter(agents=AgentPolicy.EXCLUDE))
    rearing = attribution_summary(store, behaviors=["rearing"], videos=["v1.mp4"])

    assert CLAUDE not in people["agent"].tolist()
    assert not people["mixed"].any()
    assert set(rearing["behavior"].tolist()) == {"rearing"}


def test_attribution_summary_order(store: LocalAnnotationStore) -> None:
    """By behavior, with the mixed bouts last, and then by who set the labels."""
    table = attribution_summary(store)
    keys = ("behavior", "editor", "agent", "proposed_by")
    assert list(zip(*(table[key].tolist() for key in keys), strict=True)) == [
        ("grooming", "alice", None, None),
        ("grooming", "alice", CLAUDE, None),
        ("grooming", "bob", None, None),
        ("grooming", None, None, None),
        ("rearing", "alice", None, None),
        ("rearing", "alice", None, CLAUDE),
    ]


def test_a_list_changed_in_the_loop_skips_no_video(store: LocalAnnotationStore) -> None:
    """Such as a list of the videos still to do."""
    to_do = ["v1.mp4", "v2.mp4"]
    done = []
    for document in iter_documents(store, videos=to_do):
        to_do.remove(document.video)
        done.append(document.video)

    assert done == ["v1.mp4", "v2.mp4"]


def test_labels_of_one_file_are_counted_once(store: LocalAnnotationStore) -> None:
    """A video listed twice has one label file, and so have two with names that differ at the end."""
    expected = attribution_summary(store, videos=["v1.mp4"])

    for videos in (["v1.mp4", "v1.mp4"], ["v1.mp4", "v1.avi"], ["v1.mp4", "v1.jsonl"]):
        assert [document.video for document in iter_documents(store, videos=videos)] == ["v1.mp4"]
        summary = attribution_summary(store, videos=videos)
        assert summary.keys() == expected.keys()
        for column, values in expected.items():
            np.testing.assert_array_equal(summary[column], values)
