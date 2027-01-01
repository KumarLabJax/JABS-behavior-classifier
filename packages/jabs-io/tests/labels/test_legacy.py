"""Tests for converting label format 1 documents to and from format 2."""

from __future__ import annotations

import json
import math
import uuid
from typing import Any

import numpy as np
import pytest

from jabs.io.labels import (
    UNKNOWN_EDITOR,
    Editor,
    LabelDocument,
    LabelFormatError,
    LabelValue,
    MigrationReport,
    TimelineAnnotation,
    annotation_to_v1,
    count_v1_document,
    encode_jsonl,
    from_v1,
    invalid_v1_behaviors,
    invalid_v1_identities,
    is_valid_v1_tag,
    pop_behavior_v1,
    rename_behavior_v1,
    to_v1,
    v1_external_identities,
    v1_labeler,
)
from jabs.io.labels.legacy import V1_ANNOTATION_ID_NAMESPACE

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR

PINNED_NAMESPACE = uuid.UUID("a43690c5-4e7b-51b9-8754-90477fb09351")


def _v1(**fields: Any) -> dict[str, Any]:
    """Return a format 1 document for video1.mp4 with 100 frames, plus the given fields."""
    document: dict[str, Any] = {"version": 1, "file": "video1.mp4", "num_frames": 100}
    document.update(fields)
    return document


def _blocks(document: LabelDocument, behavior: str = "g", identity: int = 0) -> list[tuple]:
    """Return one track's runs as (start, end, value)."""
    return [(r.start, r.end, r.value) for r in document.runs(behavior, identity)]


def _entry(start: int, end: int, **fields: Any) -> dict[str, Any]:
    """Return a format 1 timeline annotation."""
    return {"start": start, "end": end, "tag": "note", "color": "#fff", **fields}


# ---- from_v1: labels ----------------------------------------------------------------------


def test_from_v1_uses_unfragmented_labels_and_drops_derived_data() -> None:
    """Unmasked blocks are converted; the masked copy and copied metadata are not kept."""
    v1 = _v1(
        labeler="gbeane",
        labels={"0": {"g": [{"start": 25, "end": 40, "present": True}]}},
        unfragmented_labels={
            "0": {"g": [{"start": 25, "end": 50, "present": True}]},
            "2": {"r": [{"start": 0, "end": 9, "present": False}]},
        },
        metadata={"project": {"x": 1}, "video": {"y": 2}},
        external_identities={"0": "mouse_a"},
    )

    document, report = from_v1(v1)

    assert document.video == "video1.mp4"
    assert document.num_frames == 100
    assert _blocks(document) == [(25, 50, B)]
    assert _blocks(document, "r", 2) == [(0, 9, NB)]
    assert report.is_clean
    assert report.editor == Editor("gbeane", legacy=True)
    text = encode_jsonl(document)
    for derived in ("mouse_a", "metadata", "external_identities", '"x"'):
        assert derived not in text


def test_from_v1_reads_labels_when_unfragmented_is_absent() -> None:
    """Files that predate unfragmented_labels are read from labels."""
    document, _ = from_v1(_v1(labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}}))

    assert _blocks(document) == [(1, 2, B)]


def test_from_v1_marks_everything_legacy_and_records_the_migration() -> None:
    """Every converted run and annotation is legacy; the header records migrated_from."""
    document, _ = from_v1(
        _v1(
            labeler="gbeane",
            unfragmented_labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}},
            annotations=[{"start": 0, "end": 1, "tag": "odd", "color": "#F00", "id": "x"}],
        )
    )

    assert {r.editor for r in document.runs()} == {Editor("gbeane", legacy=True)}
    assert document.annotations()[0].editor == Editor("gbeane", legacy=True)
    assert document.migrated_from == {"version": 1, "labeler": "gbeane"}
    header = json.loads(encode_jsonl(document).splitlines()[0])
    assert header["migrated_from"] == {"version": 1, "labeler": "gbeane"}
    assert "pose" not in header


def test_from_v1_overlapping_blocks_later_wins() -> None:
    """Where v1 blocks overlap, the later block wins, as TrackLabels.load reads them."""
    v1 = _v1(
        unfragmented_labels={
            "0": {
                "g": [
                    {"start": 10, "end": 30, "present": True},
                    {"start": 20, "end": 40, "present": False},
                ]
            }
        }
    )

    document, report = from_v1(v1)

    assert _blocks(document) == [(10, 19, B), (20, 40, NB)]
    assert len(report.overlaps) == 1
    assert "20-40" in report.overlaps[0]
    assert not report.is_clean


def test_from_v1_clips_frames_past_the_end() -> None:
    """Frames past num_frames are clipped and reported."""
    document, report = from_v1(
        _v1(unfragmented_labels={"0": {"g": [{"start": 90, "end": 150, "present": True}]}})
    )

    assert _blocks(document) == [(90, 99, B)]
    assert len(report.clipped) == 1


def test_from_v1_clips_negative_starts_instead_of_counting_from_the_end() -> None:
    """A negative start is clipped to 0; it does not count from the end like a slice."""
    document, report = from_v1(
        _v1(unfragmented_labels={"0": {"g": [{"start": -5, "end": 3, "present": True}]}})
    )

    assert _blocks(document) == [(0, 3, B)]
    assert document.labels("g", 0)[95:].tolist() == [LabelValue.NONE] * 5
    assert len(report.clipped) == 1


@pytest.mark.parametrize(
    "block",
    [
        {"start": -10, "end": -5, "present": True},
        {"start": 100, "end": 120, "present": True},
        {"start": 20, "end": 10, "present": True},
        {"start": 1.0, "end": 5, "present": True},
        {"start": "1", "end": 5, "present": True},
        {"start": 1, "end": None, "present": True},
        {"start": True, "end": 5, "present": True},
        {"start": 1, "end": 5},
        "not a block",
    ],
    ids=[
        "all-negative",
        "past-the-end",
        "reversed",
        "float-start",
        "string-start",
        "null-end",
        "bool-start",
        "no-present",
        "not-an-object",
    ],
)
def test_from_v1_drops_unusable_blocks(block: object) -> None:
    """Reversed, non-integer and out-of-video blocks are dropped and reported."""
    v1 = _v1(unfragmented_labels={"0": {"g": [block, {"start": 50, "end": 60, "present": True}]}})

    document, report = from_v1(v1)

    assert _blocks(document) == [(50, 60, B)]
    assert len(report.dropped) == 1


@pytest.mark.parametrize(
    ("raw_identity", "kept"),
    [("0", True), ("12", True), ("-1", False), ("mouse", False), ("1.5", False)],
    ids=["zero", "twelve", "negative", "name", "float-string"],
)
def test_from_v1_identity_keys(raw_identity: str, kept: bool) -> None:
    """Identity keys are non-negative integer strings; others are dropped and reported."""
    document, report = from_v1(
        _v1(unfragmented_labels={raw_identity: {"g": [{"start": 1, "end": 2, "present": True}]}})
    )

    assert bool(document.identities()) is kept
    assert bool(report.dropped) is not kept


def test_from_v1_tolerates_malformed_containers() -> None:
    """Containers of the wrong type are dropped and reported, not fatal."""
    document, report = from_v1(
        _v1(
            unfragmented_labels={"0": ["not", "a", "mapping"], "1": {"g": "not a list", "": []}},
            annotations={"not": "a list"},
        )
    )

    assert document.is_empty()
    assert len(report.dropped) == 4


@pytest.mark.parametrize(
    "v1",
    [
        {"num_frames": 10},
        {"file": "", "num_frames": 10},
        {"file": "v.mp4"},
        {"file": "v.mp4", "num_frames": -1},
        {"file": "v.mp4", "num_frames": 10.0},
        ["not", "a", "document"],
    ],
    ids=["no-file", "empty-file", "no-frames", "negative-frames", "float-frames", "list"],
)
def test_from_v1_needs_file_and_num_frames(v1: Any) -> None:
    """A document without a valid file or num_frames cannot be converted."""
    with pytest.raises(LabelFormatError):
        from_v1(v1)


def test_from_v1_exclusive() -> None:
    """The caller says whether the project is multi-class."""
    document, _ = from_v1(_v1(), exclusive=True)

    assert document.exclusive


# ---- from_v1: attribution -----------------------------------------------------------------


def test_valid_labeler_is_the_editor_and_beats_assume_editor() -> None:
    """A valid labeler is used as-is, whatever assume_editor says."""
    document, report = from_v1(
        _v1(
            labeler="Glen Beane",
            unfragmented_labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}},
        ),
        assume_editor=Editor("someone-else"),
    )

    assert {r.editor for r in document.runs()} == {Editor("Glen Beane", legacy=True)}
    assert not report.invalid_labeler


def test_missing_labeler_falls_back_to_assume_editor_then_unknown() -> None:
    """Without a labeler, assume_editor and then 'unknown' are used."""
    v1 = _v1(unfragmented_labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}})

    assumed, assumed_report = from_v1(v1, assume_editor=Editor("gbeane"))
    unknown, unknown_report = from_v1(v1)

    assert {r.editor for r in assumed.runs()} == {Editor("gbeane", legacy=True)}
    assert {r.editor for r in unknown.runs()} == {Editor(UNKNOWN_EDITOR.user, legacy=True)}
    assert not assumed_report.invalid_labeler
    assert not unknown_report.invalid_labeler
    assert unknown.migrated_from == {"version": 1, "labeler": None}


def test_assume_editor_uses_only_its_user() -> None:
    """An agent passed as assume_editor does not make legacy labels an agent's."""
    document, _ = from_v1(
        _v1(unfragmented_labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}}),
        assume_editor=Editor.agent_for(agent="bot", user="gbeane"),
    )

    assert {r.editor for r in document.runs()} == {Editor("gbeane", legacy=True)}


@pytest.mark.parametrize(
    ("labeler", "recorded"),
    [(" gbeane", " gbeane"), ("", ""), ("a\nb", "a\nb"), ("x" * 129, "x" * 129), (5, None)],
    ids=["padded", "empty", "control-character", "too-long", "not-a-string"],
)
def test_invalid_labeler_counts_as_missing(labeler: object, recorded: object) -> None:
    """An invalid labeler is reported, replaced, and kept as it was in migrated_from."""
    document, report = from_v1(
        _v1(
            labeler=labeler,
            unfragmented_labels={"0": {"g": [{"start": 1, "end": 2, "present": True}]}},
        ),
        assume_editor=Editor("gbeane"),
    )

    assert {r.editor for r in document.runs()} == {Editor("gbeane", legacy=True)}
    assert report.invalid_labeler
    assert report.labeler == labeler
    assert document.migrated_from == {"version": 1, "labeler": recorded}
    assert any("not a valid editor name" in m for m in report.messages())


# ---- from_v1: timeline annotations ----------------------------------------------------------


def test_annotation_without_id_gets_a_pinned_deterministic_id() -> None:
    """The namespace and rule never change once released; this test pins the ids."""
    entry = {"start": 1, "end": 2, "tag": "odd", "color": "#FF0000"}
    v1 = _v1(annotations=[dict(entry), dict(entry)])

    document, _ = from_v1(v1)

    assert V1_ANNOTATION_ID_NAMESPACE == PINNED_NAMESPACE
    assert sorted(a.id for a in document.annotations()) == [
        "09dd63b8-76ca-5021-bec5-d8101bc0f7b3",
        "30902728-8303-5f58-8b1b-e81d43c9b96e",
    ]


def test_deterministic_ids_follow_the_documented_rule() -> None:
    """The id is a uuid5 over the video, the canonical v1 fields without id, and an ordinal."""
    entry = {"tag": "odd", "start": 1, "end": 2, "color": "#FF0000", "identity": 0}
    canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    document, _ = from_v1(_v1(annotations=[entry]))

    expected = uuid.uuid5(PINNED_NAMESPACE, f"video1.mp4\n{canonical}\n0")
    assert document.annotations()[0].id == str(expected)


def test_deterministic_ids_repeat_across_conversions() -> None:
    """Separate migrations and repeated reads assign the same ids."""
    v1 = _v1(
        annotations=[
            {"start": 1, "end": 2, "tag": "odd", "color": "#FF0000"},
            {"start": 5, "end": 9, "tag": "other", "color": "#00FF00", "identity": 1},
        ]
    )

    first, _ = from_v1(v1)
    second, _ = from_v1(json.loads(json.dumps(v1)))

    assert [a.id for a in first.annotations()] == [a.id for a in second.annotations()]


def test_exact_duplicates_get_distinct_ids_by_ordinal() -> None:
    """Annotations with identical fields differ by their ordinal among duplicates."""
    entry = {"start": 1, "end": 2, "tag": "odd", "color": "#FF0000"}

    document, report = from_v1(_v1(annotations=[dict(entry), dict(entry)]))

    ids = [a.id for a in document.annotations()]
    assert len(set(ids)) == 2
    assert report.renamed_ids == []


def test_ids_depend_on_the_video() -> None:
    """The same annotation in two videos gets two ids."""
    entry = {"start": 1, "end": 2, "tag": "odd", "color": "#FF0000"}

    a, _ = from_v1(_v1(annotations=[entry]))
    b, _ = from_v1({**_v1(annotations=[entry]), "file": "video2.mp4"})

    assert a.annotations()[0].id != b.annotations()[0].id


def test_existing_ids_are_kept() -> None:
    """A v1 annotation with an id keeps it."""
    document, _ = from_v1(
        _v1(annotations=[{"start": 1, "end": 2, "tag": "odd", "color": "#F00", "id": "keep-me"}])
    )

    assert document.annotations()[0].id == "keep-me"


def test_duplicate_ids_first_keeps_it_others_are_reported() -> None:
    """If several annotations share an id, the first keeps it and the rest are renamed."""
    entries = [
        {"start": 1, "end": 2, "tag": "first", "color": "#F00", "id": "dup"},
        {"start": 3, "end": 4, "tag": "second", "color": "#F00", "id": "dup"},
        {"start": 5, "end": 6, "tag": "third", "color": "#F00", "id": "dup"},
    ]

    document, report = from_v1(_v1(annotations=entries))
    again, _ = from_v1(_v1(annotations=entries))

    by_tag = {a.tag: a.id for a in document.annotations()}
    assert by_tag["first"] == "dup"
    assert len(set(by_tag.values())) == 3
    assert len(report.renamed_ids) == 2
    assert by_tag == {a.tag: a.id for a in again.annotations()}


@pytest.mark.parametrize(
    "tag",
    ["has space", "", "x" * 33, "bad!", 5, None],
    ids=["space", "empty", "too-long", "punctuation", "number", "none"],
)
def test_invalid_tags_are_dropped(tag: object) -> None:
    """Entries today's loader skips, such as one with an invalid tag, are dropped."""
    document, report = from_v1(
        _v1(
            annotations=[
                {"start": 1, "end": 2, "tag": tag, "color": "#F00"},
                {"start": 1, "end": 2, "tag": "ok_tag-1", "color": "#F00"},
            ]
        )
    )

    assert [a.tag for a in document.annotations()] == ["ok_tag-1"]
    assert len(report.dropped) == 1


def test_is_valid_v1_tag() -> None:
    """Tags are 1 to 32 letters, digits, underscores or hyphens."""
    assert is_valid_v1_tag("a" * 32)
    assert is_valid_v1_tag("Odd_posture-2")
    assert not is_valid_v1_tag("a" * 33)
    assert not is_valid_v1_tag("a b")


@pytest.mark.parametrize(
    "entry",
    [
        {"end": 2, "tag": "t", "color": "#F00"},
        {"start": 1, "tag": "t", "color": "#F00"},
        {"start": 1, "end": 2, "color": "#F00"},
        {"start": 1, "end": 2, "tag": "t"},
        {"start": 1, "end": 2, "tag": "t", "color": 5},
        {"start": 3, "end": 2, "tag": "t", "color": "#F00"},
        {"start": 1.5, "end": 2, "tag": "t", "color": "#F00"},
        {"start": 100, "end": 200, "tag": "t", "color": "#F00"},
        "not an annotation",
    ],
    ids=[
        "no-start",
        "no-end",
        "no-tag",
        "no-color",
        "numeric-color",
        "reversed",
        "float-start",
        "outside-video",
        "not-an-object",
    ],
)
def test_unusable_annotations_are_dropped(entry: object) -> None:
    """Annotations without a frame in the video, or missing fields, are dropped and reported."""
    document, report = from_v1(_v1(annotations=[entry]))

    assert document.annotations() == []
    assert len(report.dropped) == 1


def test_annotations_are_clipped_to_the_video() -> None:
    """Annotations are clipped like blocks, including negative starts."""
    document, report = from_v1(
        _v1(annotations=[{"start": -3, "end": 150, "tag": "t", "color": "#F00", "id": "a"}])
    )

    annotation = document.annotations()[0]
    assert (annotation.start, annotation.end) == (0, 99)
    assert len(report.clipped) == 1


def test_unreadable_identity_is_kept_as_raw_identity() -> None:
    """An identity the loader cannot read is kept in extras as raw_identity."""
    document, _ = from_v1(
        _v1(
            annotations=[
                {"start": 1, "end": 2, "tag": "t", "color": "#F00", "identity": "mouse_a"}
            ]
        )
    )

    annotation = document.annotations()[0]
    assert annotation.identity is None
    assert annotation.extras == {"raw_identity": "mouse_a"}
    assert annotation_to_v1(annotation)["identity"] == "mouse_a"


def test_numeric_string_identity_is_read() -> None:
    """An identity given as a numeric string is read as an integer."""
    document, _ = from_v1(
        _v1(annotations=[{"start": 1, "end": 2, "tag": "t", "color": "#F00", "identity": "3"}])
    )

    assert document.annotations()[0].identity == 3
    assert document.annotations()[0].extras is None


def test_unknown_fields_go_to_extras_except_nan() -> None:
    """Unknown top-level fields are kept in extras; one holding NaN or an infinity is dropped."""
    entry = {
        "start": 1,
        "end": 2,
        "tag": "t",
        "color": "#F00",
        "description": "desc",
        "score": 0.5,
        "nested": {"b": [1, 2], "a": "x"},
        "bad": math.nan,
        "worse": {"deep": [math.inf]},
    }

    document, report = from_v1(_v1(annotations=[entry]))

    annotation = document.annotations()[0]
    assert annotation.description == "desc"
    assert annotation.extras == {"score": 0.5, "nested": {"b": [1, 2], "a": "x"}}
    assert len(report.dropped) == 2
    # the converted document can be written, which NaN would prevent
    assert "NaN" not in encode_jsonl(document)


def test_non_string_description_is_dropped() -> None:
    """A description that is not a string is dropped, keeping the annotation."""
    document, report = from_v1(
        _v1(annotations=[{"start": 1, "end": 2, "tag": "t", "color": "#F00", "description": 5}])
    )

    assert document.annotations()[0].description is None
    assert len(report.dropped) == 1


def test_report_messages_and_dict() -> None:
    """The report names the video on every line and converts to JSON."""
    _, report = from_v1(
        _v1(
            labeler=" bad",
            unfragmented_labels={"0": {"g": [{"start": 90, "end": 150, "present": True}]}},
        )
    )

    messages = report.messages()
    assert len(messages) == 2
    assert all(m.startswith("video1.mp4: ") for m in messages)
    data = json.loads(json.dumps(report.to_dict()))
    assert data["invalid_labeler"] is True
    assert data["labeler"] == " bad"
    assert data["editor"] == "unknown"


# ---- to_v1 -------------------------------------------------------------------------------------


def _attributed_document() -> LabelDocument:
    """Return a document whose bouts span several editors, with a marker and an annotation."""
    document = LabelDocument.new("video1.mp4", 100)
    document.set_label("g", 0, 10, 20, B, Editor("alice"))
    document.set_label("g", 0, 21, 30, B, Editor.agent_for(agent="bot", user="alice"))
    document.set_label("g", 0, 31, 40, NB, Editor("bob"))
    document.set_label("g", 0, 41, 50, B, Editor("bob"))
    document.clear("g", 0, 41, 50, Editor("bob"))
    document.set_label("r", 1, 0, 4, B, Editor("bob"))
    document.upsert_annotation(
        TimelineAnnotation("a1", 1, 2, "odd", "#F00", identity=0, extras={"score": 1}),
        Editor("alice"),
    )
    return document


def test_to_v1_blocks_are_bouts() -> None:
    """Blocks are bouts, joined across editors, without markers or attribution."""
    v1 = to_v1(_attributed_document())

    assert v1["version"] == 1
    assert v1["file"] == "video1.mp4"
    assert v1["num_frames"] == 100
    assert v1["unfragmented_labels"] == {
        "0": {
            "g": [
                {"start": 10, "end": 30, "present": True},
                {"start": 31, "end": 40, "present": False},
            ]
        },
        "1": {"r": [{"start": 0, "end": 4, "present": True}]},
    }
    assert v1["labels"] == v1["unfragmented_labels"]
    assert "labeler" not in v1
    assert "bob" not in json.dumps(v1)


def test_to_v1_masks_labels_per_identity() -> None:
    """The masked labels key splits blocks where the identity is missing."""
    mask = np.ones(100, dtype=bool)
    mask[15:18] = False

    v1 = to_v1(_attributed_document(), identity_masks={0: mask})

    assert v1["labels"]["0"]["g"] == [
        {"start": 10, "end": 14, "present": True},
        {"start": 18, "end": 30, "present": True},
        {"start": 31, "end": 40, "present": False},
    ]
    assert v1["labels"]["1"] == v1["unfragmented_labels"]["1"]
    assert v1["unfragmented_labels"]["0"]["g"][0] == {"start": 10, "end": 30, "present": True}


def test_to_v1_annotations() -> None:
    """Annotations are exported with their extras at the top level."""
    v1 = to_v1(_attributed_document())

    assert v1["annotations"] == [
        {
            "score": 1,
            "start": 1,
            "end": 2,
            "tag": "odd",
            "color": "#F00",
            "identity": 0,
            "id": "a1",
        }
    ]
    assert "annotations" not in to_v1(LabelDocument.new("v.mp4", 10))


def test_to_v1_then_from_v1_keeps_bouts() -> None:
    """Exporting and reading back keeps bout counts and durations."""
    document = _attributed_document()

    restored, report = from_v1(to_v1(document))

    assert report.is_clean
    assert [(b.behavior, b.identity, b.start, b.end, b.value) for b in restored.bouts()] == [
        (b.behavior, b.identity, b.start, b.end, b.value) for b in document.bouts()
    ]
    assert [a.id for a in restored.annotations()] == ["a1"]


def test_a_behavior_name_with_control_characters_is_dropped() -> None:
    """Such a name cannot be written in format 2, so its labels are dropped and reported."""
    document, report = from_v1(
        _v1(
            unfragmented_labels={
                "0": {
                    "\x00*": [{"start": 0, "end": 5, "present": True}],
                    "groom": [{"start": 10, "end": 15, "present": True}],
                }
            }
        )
    )

    assert document.behaviors() == ["groom"]
    assert any("invalid behavior" in entry for entry in report.dropped)


# ---- labels a document cannot hold --------------------------------------------------------


@pytest.mark.parametrize("sections", [("labels",), ("labels", "unfragmented_labels")])
def test_from_v1_keeps_labels_it_cannot_convert_beside_the_document(
    sections: tuple[str, ...],
) -> None:
    """A format 1 project writes them back, also to a section an old file does not have."""
    blocks = [{"start": 1, "end": 5, "present": True}]
    labels = {"0": {"g": blocks, "a\tb": blocks}, "mouse": {"g": blocks}}
    v1 = _v1(**dict.fromkeys(sections, labels))

    document, report = from_v1(v1)

    assert document.behaviors() == ["g"]
    assert document.identities() == [0]
    lost = {"0": {"a\tb": blocks}, "mouse": {"g": blocks}}
    assert document.unconverted_labels == {"labels": lost, "unfragmented_labels": lost}
    assert len(report.dropped) == 2
    assert invalid_v1_behaviors(v1) == ["a\tb"]
    assert "mouse" not in encode_jsonl(document)


@pytest.mark.parametrize("identity", [math.nan, math.inf, [math.nan]])
def test_from_v1_drops_an_annotation_identity_json_cannot_hold(identity: Any) -> None:
    """The annotation stays, for the whole video, and the report says what was dropped."""
    entry = {"start": 1, "end": 2, "tag": "x", "color": "#FF0000", "identity": identity}

    document, report = from_v1(_v1(annotations=[entry]))

    [annotation] = document.annotations()
    assert annotation.identity is None
    assert "identity" in report.dropped[0]
    encode_jsonl(document)


# ---- the edges of blocks, videos and annotations ---------------------------------------------


def test_blocks_and_annotations_of_one_frame_are_kept() -> None:
    """Also at both ends of the video, and where clipping leaves one frame."""
    spans = [(0, 0), (50, 50), (99, 99)]
    blocks = [{"start": s, "end": e, "present": True} for s, e in spans]
    clipped = [{"start": -5, "end": 0, "present": False}, {"start": 99, "end": 120, "present": 0}]
    document, report = from_v1(
        _v1(
            unfragmented_labels={"0": {"g": blocks, "clipped": clipped}},
            annotations=[_entry(*span) for span in [*spans, (-5, 0), (99, 120)]],
        )
    )
    assert _blocks(document) == [(s, e, B) for s, e in spans]
    assert _blocks(document, "clipped") == [(0, 0, NB), (99, 99, NB)]
    assert [(a.start, a.end) for a in document.annotations()] == [
        (0, 0),
        (0, 0),
        (50, 50),
        (99, 99),
        (99, 99),
    ]
    assert report.dropped == []
    assert len(report.clipped) == 4


def test_only_annotations_past_the_last_frame_are_kept_apart() -> None:
    """The others are saved from the document, and would be saved twice."""
    entries = [_entry(0, 9), _entry(90, 99), _entry(90, 100), _entry(120, 130), _entry(-9, -1)]
    document, report = from_v1(_v1(annotations=entries))
    assert [(a.start, a.end) for a in document.outside_annotations] == [(90, 100), (120, 130)]
    assert [(a.start, a.end) for a in document.annotations()] == [(0, 9), (90, 99), (90, 99)]
    assert len(report.dropped) == 2


def test_reversed_blocks_and_labels_that_are_not_objects_are_reported() -> None:
    """Nothing of them can be kept, so the report has to say so."""
    document, report = from_v1(
        _v1(
            unfragmented_labels={"0": {"g": [{"start": 9, "end": 5, "present": True}]}},
            annotations={"a": 1},
        )
    )
    assert document.is_empty()
    assert "block 9-5 is reversed" in report.dropped[0]
    assert "annotations are not a list" in report.dropped[1]
    _document, report = from_v1(_v1(labels=[1]))
    assert report.dropped == ["labels are not an object (list); dropped"]


def test_blocks_that_only_touch_do_not_overlap() -> None:
    """Overlaps are reported, down to one frame."""
    spans = [(20, 24), (25, 29), (15, 19), (29, 32), (10, 15)]
    blocks = [{"start": s, "end": e, "present": True} for s, e in spans]
    _document, report = from_v1(_v1(unfragmented_labels={"0": {"g": blocks}}))
    at_the_start, at_the_end = report.overlaps
    assert "block 29-32 overlaps" in at_the_start
    assert "block 10-15 overlaps" in at_the_end


def test_a_video_without_frames_converts() -> None:
    """Its labels are all outside the video."""
    document, _report = from_v1({"file": "v.mp4", "num_frames": 0})
    assert document.num_frames == 0
    with pytest.raises(LabelFormatError):
        from_v1({"file": "v.mp4", "num_frames": -1})


def test_labels_a_document_can_hold_are_not_kept_apart() -> None:
    """They would be saved back over the user's later edits."""
    blocks = [{"start": 1, "end": 2, "present": True}]
    document, _report = from_v1(_v1(unfragmented_labels={"0": {"g": blocks}}))
    assert document.unconverted_labels == {}


@pytest.mark.parametrize("raw", ["mouse", True, 2.5, -1])
def test_an_unknown_identity_is_kept_beside_other_unknown_fields(raw: object) -> None:
    """Both come back when the annotation is saved in format 1."""
    entry = _entry(1, 2, id="a", identity=raw, note="x")
    document, _report = from_v1(_v1(annotations=[entry]))
    [annotation] = document.annotations()
    assert annotation.identity is None
    assert annotation.extras == {"note": "x", "raw_identity": raw}
    assert annotation_to_v1(annotation) == entry


@pytest.mark.parametrize("raw", [3, "3"])
def test_an_annotations_identity_can_be_a_number_or_text(raw: object) -> None:
    """JABS has written both."""
    document, _report = from_v1(_v1(annotations=[_entry(1, 2, identity=raw)]))
    [annotation] = document.annotations()
    assert annotation.identity == 3


def test_text_in_lists_is_replaced_too() -> None:
    """A lone surrogate anywhere would make a file that cannot be written."""
    document, _report = from_v1(_v1(annotations=[_entry(1, 2, notes=["a", ["x\ud800"]])]))
    [annotation] = document.annotations()
    assert annotation.extras == {"notes": ["a", ["x\N{REPLACEMENT CHARACTER}"]]}


def test_annotations_without_an_id_get_different_ones() -> None:
    """Also if they are alike in everything, or one's own id is what another would get."""
    alike = [_entry(1, 2)] * 3
    ids = [a.id for a in from_v1(_v1(annotations=alike))[0].annotations()]
    assert len(set(ids)) == 3
    taken = [_entry(5, 6, id=ids[0]), *alike]
    again = [a.id for a in from_v1(_v1(annotations=taken))[0].annotations()]
    assert len(set(again)) == 4


def test_a_generated_id_never_changes() -> None:
    """Two clones convert the same file apart, and their annotations must be the same ones."""
    entry = _entry(1, 2, description="élan 日本", identity=0)
    document, _report = from_v1(_v1(annotations=[entry]))
    fields = (
        '{"color":"#fff","description":"élan 日本","end":2,"identity":0,"start":1,"tag":"note"}'
    )
    [annotation] = document.annotations()
    assert annotation.id == str(uuid.uuid5(PINNED_NAMESPACE, f"video1.mp4\n{fields}\n0"))


# ---- the report -----------------------------------------------------------------------------


def test_the_report_lists_every_kind_of_change() -> None:
    """The migration prints these lines; one left out is a label dropped in silence."""
    report = MigrationReport(
        "v.mp4",
        labeler="  ",
        invalid_labeler=True,
        overlaps=["overlap"],
        clipped=["clip"],
        dropped=["drop"],
        renamed_ids=["rename"],
    )
    first, *others = report.messages()
    assert "not a valid editor name" in first
    assert others == ["v.mp4: overlap", "v.mp4: clip", "v.mp4: drop", "v.mp4: rename"]
    assert MigrationReport("v.mp4").messages() == []


def test_the_report_is_json_whatever_the_file_held() -> None:
    """A labeler that is not text is left out."""
    _document, report = from_v1(_v1(labeler={"name": "x"}))
    assert report.to_dict()["labeler"] is None
    assert report.to_dict()["invalid_labeler"] is True
    assert from_v1(_v1(labeler="ann"))[1].to_dict()["labeler"] == "ann"


# ---- back to format 1 ------------------------------------------------------------------------


def test_annotations_go_back_to_format_1_as_they_were() -> None:
    """With the description, and without an identity if there was none."""
    entries = [
        _entry(1, 2, id="a", description="note to self", identity=1, extra=[1, {"k": None}]),
        _entry(3, 4, id="b"),
    ]
    document, _report = from_v1(_v1(annotations=entries))
    assert to_v1(document)["annotations"] == entries


# ---- format 1 documents as they are ------------------------------------------------------------


def _two_sections() -> dict[str, Any]:
    """Return a format 1 document with different blocks in its two label sections."""
    return _v1(
        labels={"0": {"g": ["masked 0"], "h": ["h 0"]}, "1": {"h": ["h 1"]}},
        unfragmented_labels={"0": {"g": ["all 0"]}, "2": {"g": ["all 2"], "h": ["h 2"]}},
    )


def test_pop_behavior_v1_returns_what_it_removes() -> None:
    """The archive is the only copy left of the behavior's labels."""
    document = _two_sections()
    assert pop_behavior_v1(document, "g") == {
        "num_frames": 100,
        "labels": {"g": {"0": ["masked 0"]}},
        "unfragmented_labels": {"g": {"0": ["all 0"], "2": ["all 2"]}},
    }
    assert document["labels"] == {"0": {"h": ["h 0"]}, "1": {"h": ["h 1"]}}
    assert document["unfragmented_labels"] == {"0": {}, "2": {"h": ["h 2"]}}
    assert pop_behavior_v1(_v1(), "g")["labels"] == {"g": {}}


def test_rename_behavior_v1_renames_both_sections() -> None:
    """Every identity's blocks are kept, and the other behaviors are left alone."""
    document = _two_sections()
    rename_behavior_v1(document, "g", "new")
    assert document["labels"] == {"0": {"new": ["masked 0"], "h": ["h 0"]}, "1": {"h": ["h 1"]}}
    assert document["unfragmented_labels"] == {
        "0": {"new": ["all 0"]},
        "2": {"new": ["all 2"], "h": ["h 2"]},
    }


def test_rename_behavior_v1_changes_nothing_if_the_new_name_is_taken() -> None:
    """Renaming over it would lose its labels. Renaming again does nothing."""
    document = _two_sections()
    with pytest.raises(KeyError, match="already exists"):
        rename_behavior_v1(document, "g", "h")
    assert document == _two_sections()
    rename_behavior_v1(document, "missing", "h")
    assert document == _two_sections()


def test_v1_labeler() -> None:
    """The editor that the labels would convert to."""
    assert v1_labeler(_v1(labeler="ann")) == Editor("ann", legacy=True)
    assert v1_labeler(_v1(labeler="")) == Editor("unknown", legacy=True)
    assert v1_labeler(_v1()) == Editor("unknown", legacy=True)


def test_invalid_v1_identities_are_listed_once() -> None:
    """A project merge stops for them, since it would lose their labels."""
    document = _v1(labels={"mouse": {}, "0": {}, "-1": {}}, unfragmented_labels={"mouse": {}})
    assert invalid_v1_identities(document) == ["mouse", "-1"]
    assert invalid_v1_identities(_v1()) == []


def test_v1_external_identities() -> None:
    """A copy of the mapping, or None."""
    document = _v1(external_identities={"0": "a"})
    external = v1_external_identities(document)
    assert external == {"0": "a"}
    assert external is not document["external_identities"]
    assert v1_external_identities(_v1()) is None
    assert v1_external_identities(_v1(external_identities=["a"])) is None


def test_labels_are_read_if_the_unfragmented_ones_are_null() -> None:
    """As if the file had no such section, and not as if it had no labels."""
    blocks = [{"start": 0, "end": 3, "present": True}]
    labels = {"0": {"g": blocks}, "mouse": {"g": blocks}}
    older = {"file": "v.mp4", "num_frames": 10, "labels": labels}

    expected, _report = from_v1(older)
    document, _report = from_v1({**older, "unfragmented_labels": None})

    assert [(r.start, r.end) for r in document.runs()] == [(0, 3)]
    assert document.content_equals(expected)
    assert document.unconverted_labels == expected.unconverted_labels != {}
    assert count_v1_document({**older, "unfragmented_labels": None}, "g") == count_v1_document(
        older, "g"
    )


def test_two_spellings_of_one_identity_are_reported_where_they_overlap() -> None:
    """One of the two labels is lost there. Elsewhere both are kept."""

    def convert(start: int) -> tuple[list[tuple[int, int, bool]], MigrationReport]:
        document, report = from_v1(
            {
                "file": "v.mp4",
                "num_frames": 10,
                "labels": {
                    "0": {"g": [{"start": 0, "end": 3, "present": True}]},
                    "00": {"g": [{"start": start, "end": 5, "present": False}]},
                },
            }
        )
        return [(r.start, r.end, r.value == LabelValue.BEHAVIOR) for r in document.runs()], report

    runs, report = convert(4)
    assert runs == [(0, 3, True), (4, 5, False)]
    assert report.is_clean

    runs, report = convert(2)
    assert runs == [(0, 1, True), (2, 5, False)]
    [overlap] = report.overlaps
    assert "identity 0 behavior 'g'" in overlap and "'00'" in overlap and "2 frames" in overlap
