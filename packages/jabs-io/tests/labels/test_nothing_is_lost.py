"""Copying, merging, remapping and reading keep every label, or say which they could not."""

from __future__ import annotations

from pathlib import Path

import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    Editor,
    LabelDocument,
    LabelFormatError,
    LabelValue,
    TimelineAnnotation,
    decode_jsonl,
    encode_jsonl,
    from_v1,
    merge3,
    read_labels,
)

ANN, BOB = Editor("ann"), Editor("bob")
YES = LabelValue.BEHAVIOR
USER_IDS = ("11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222")


def _labeled(num_frames: int = 100, *, exclusive: bool = False) -> LabelDocument:
    """Return a document with one label by ann."""
    document = LabelDocument("v.mp4", num_frames, exclusive=exclusive)
    document.set_label("groom", 0, 10, 20, YES, ANN)
    return document


def test_copies_and_merges_keep_what_format_1_saves_back() -> None:
    """An annotation past the last frame, and labels of an identity that is not a number."""
    blocks = [{"start": 1, "end": 2, "present": True}]
    annotation = {"start": 5, "end": 20, "tag": "note", "color": "#fff"}
    document, _report = from_v1(
        {
            "file": "v.mp4",
            "num_frames": 10,
            "labels": {"mouse": {"groom": blocks}, "0": {"groom": blocks}},
            "annotations": [annotation],
        }
    )
    ours, theirs = document.copy(), document.copy()
    ours.set_label("groom", 1, 0, 1, YES, ANN)
    one_side = merge3(document, ours, theirs).document
    theirs.set_label("groom", 2, 0, 1, YES, BOB)

    for kept in (document.copy(), one_side, merge3(document, ours, theirs).document):
        assert [a.end for a in kept.outside_annotations] == [20]
        assert kept.unconverted_labels == document.unconverted_labels != {}
    ours.unconverted_labels.clear()
    assert document.unconverted_labels


def test_a_remap_reports_labels_that_a_multi_class_project_has_no_room_for() -> None:
    """Two animals' behaviors land on one animal, which can have only one."""
    document = _labeled(exclusive=True)
    document.set_label("rear", 1, 15, 30, YES, BOB)
    labeled = 11 + 16

    collisions = document.remap_identities(
        lambda bout: [(bout.start, bout.end, 2)], lambda annotation: [annotation]
    )

    left = sum(run.end - run.start + 1 for run in document.runs())
    [collision] = collisions
    assert {collision.behavior, collision.other_behavior} == {"groom", "rear"}
    assert collision.conflicting_frames == labeled - left == 6


def test_a_remap_that_fails_changes_nothing() -> None:
    """A caller that reports the error and saves must not save half of the labels."""
    document = _labeled()
    document.set_label("groom", 1, 10, 20, YES, BOB)
    document.upsert_annotation(TimelineAnnotation("a", 1, 2, "note", "#fff"), ANN)
    before = encode_jsonl(document)

    def fail(_annotation: TimelineAnnotation) -> list[TimelineAnnotation]:
        raise KeyError("no such identity")

    with pytest.raises(KeyError):
        document.remap_identities(lambda bout: [(bout.start, bout.end, 5)], fail)

    assert encode_jsonl(document) == before


@pytest.mark.parametrize("mine", [True, False])
def test_a_side_that_did_not_change_never_conflicts(mine: bool) -> None:
    """Also if the other moved to a pose with another number of frames."""
    base = _labeled()
    moved = _labeled(101)
    moved.pose = "points-blake2b:" + "0" * 64
    ours, theirs = (moved, base.copy()) if mine else (base.copy(), moved)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.content_equals(moved)


def test_a_deleted_annotation_stays_deleted_after_someone_elses_save() -> None:
    """Empty extras are not written, which must not make the annotation a changed one."""
    base = _labeled()
    base.upsert_annotation(TimelineAnnotation("a", 1, 2, "note", "#fff", extras={}), ANN)
    ours, theirs = base.copy(), decode_jsonl(encode_jsonl(base))
    ours.delete_annotation("a", ANN)
    theirs.set_label("groom", 1, 0, 5, YES, BOB)

    result = merge3(base, ours, theirs)

    assert result.conflicts == []
    assert result.document.annotations() == []


def test_changing_extras_in_place_changes_only_the_callers_copy() -> None:
    """Otherwise a changed annotation would look unchanged, and the agent's only confirmed."""
    document = _labeled()
    agent = Editor("bob", agent="bot/1")
    document.upsert_annotation(TimelineAnnotation("a", 1, 2, "t", "#fff", extras={"k": 1}), agent)
    base = document.copy()

    annotation = document.annotation("a")
    annotation.extras["k"] = 2
    assert document.annotation("a").extras == {"k": 1}
    document.upsert_annotation(annotation, BOB)

    assert base.annotation("a").extras == {"k": 1}
    assert document.annotation("a").extras == {"k": 2}
    assert document.annotation("a").editor == BOB


def test_a_project_merge_takes_the_account_of_the_labels_it_copies() -> None:
    """The name bob is left over from labels that are gone, and was another person's."""
    destination = LabelDocument("v.mp4", 100)
    destination.set_label("groom", 0, 0, 9, YES, BOB)
    destination.set_editor_id("bob", USER_IDS[0])
    destination.set_label("groom", 0, 0, 9, YES, ANN)
    source = LabelDocument("v.mp4", 100)
    source.set_label("groom", 1, 0, 9, YES, BOB)
    source.set_editor_id("bob", USER_IDS[1])

    destination.merge_from(source, MergeStrategy.DESTINATION_WINS)

    assert destination.editor_ids == {"bob": USER_IDS[1]}


def test_text_format_1_could_hold_is_replaced_and_reported() -> None:
    """JSON can spell half a character, which a format 2 file cannot store."""
    entry = {"start": 1, "end": 2, "tag": "note", "color": "#fff", "description": "x\ud800"}
    document, report = from_v1({"file": "v.mp4", "num_frames": 10, "annotations": [entry]})

    [annotation] = document.annotations()
    assert annotation.description == "x\N{REPLACEMENT CHARACTER}"
    assert "Unicode" in report.dropped[0]
    encode_jsonl(document).encode("utf-8")


def test_a_file_that_is_not_utf_8_is_named(tmp_path: Path) -> None:
    """Code that skips a damaged label file has to recognize this one too."""
    path = tmp_path / "v.jsonl"
    path.write_bytes("é".encode("latin-1"))

    with pytest.raises(LabelFormatError, match=r"v\.jsonl.*UTF-8"):
        read_labels(path)
