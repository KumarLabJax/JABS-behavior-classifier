"""Edits also reach what a format 1 file holds and a label document cannot.

That is the part of a timeline annotation past the last frame, and labels of identities or
behaviors with an invalid name. A format 1 project saves both back, so an edit that missed
them would be undone by the next save.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import random
from collections import Counter
from typing import Any

import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    AgentEditError,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelValue,
    TimelineAnnotation,
    from_v1,
    merge3,
    to_v1,
)

FRAMES = 10
ANN, BOB = Editor("ann"), Editor("bob")
AGENT = Editor("bob", agent="bot/1")
BLOCKS = [{"start": 1, "end": 2, "present": True}]


def _entry(start: int, end: int, **fields: Any) -> dict[str, Any]:
    """Return a format 1 annotation."""
    return {"id": "a", "start": start, "end": end, "tag": "note", "color": "#fff", **fields}


def _document(
    *annotations: dict[str, Any], labels: dict[str, Any] | None = None, frames: int = FRAMES
) -> LabelDocument:
    """Return a format 1 file's labels as a document."""
    document, _report = from_v1(
        {
            "file": "v.mp4",
            "num_frames": frames,
            "labeler": "ann",
            "labels": labels or {},
            "annotations": list(annotations),
        }
    )
    return document


def _frames(annotations: list[TimelineAnnotation]) -> list[tuple[int, int]]:
    """Return the frames of annotations."""
    return [(a.start, a.end) for a in annotations]


# ---- annotations past the last frame ---------------------------------------------------------


def test_an_edited_annotation_keeps_its_end_past_the_last_frame() -> None:
    """The document shows it up to the last frame, and that is what a caller changes."""
    document = _document(_entry(5, 15))
    [annotation] = document.annotations()
    assert _frames([annotation]) == [(5, 9)]

    document.upsert_annotation(dataclasses.replace(annotation, tag="other", start=6), BOB)

    [outside] = document.outside_annotations
    assert (outside.start, outside.end, outside.tag, outside.editor) == (6, 15, "other", BOB)


def test_an_annotation_can_also_be_edited_with_all_its_frames() -> None:
    """As ``outside_annotations`` returns it, also if the video has none of them."""
    document = _document(_entry(5, 15), _entry(12, 15, id="b"))

    for annotation in document.outside_annotations:
        document.upsert_annotation(dataclasses.replace(annotation, tag="other"), BOB)

    assert _frames(document.outside_annotations) == [(5, 15), (12, 15)]
    assert {a.tag for a in document.outside_annotations} == {"other"}


@pytest.mark.parametrize("end", [10, 14, 16])
def test_an_annotation_can_not_be_given_another_end_past_the_last_frame(end: int) -> None:
    """Only the one it has is let through."""
    document = _document(_entry(5, 15))

    with pytest.raises(ValueError, match="outside a video"):
        document.upsert_annotation(TimelineAnnotation("a", 5, end, "note", "#fff"), BOB)

    assert _frames(document.outside_annotations) == [(5, 15)]


def test_an_annotation_changed_to_end_earlier_is_not_outside() -> None:
    """Its old end is gone, and does not come back with a later change."""
    document = _document(_entry(5, 15))
    [annotation] = document.annotations()

    document.upsert_annotation(dataclasses.replace(annotation, end=8), BOB)
    assert document.outside_annotations == []

    document.upsert_annotation(annotation, BOB)
    assert document.outside_annotations == []


@pytest.mark.parametrize("how", ["delete", "remove"])
def test_an_id_used_again_does_not_bring_the_old_end_back(how: str) -> None:
    """Nothing of a deleted annotation is left."""
    document = _document(_entry(5, 15))
    if how == "delete":
        document.delete_annotation("a", BOB)
    else:
        document.remove_where(LabelFilter(users=frozenset({"ann"})), BOB)

    document.upsert_annotation(TimelineAnnotation("a", 1, FRAMES - 1, "note", "#fff"), BOB)

    assert document.outside_annotations == []


@pytest.mark.parametrize(
    ("frames", "shown"),
    [((5, 15), (5, 9)), ((9, 10), (9, 9)), ((10, 12), (10, 12)), ((12, 15), (12, 15))],
)
def test_an_annotation_past_the_last_frame_is_found_and_confirmed(
    frames: tuple[int, int], shown: tuple[int, int]
) -> None:
    """Like any other, by its id."""
    document = _document(_entry(*frames))

    document.confirm_annotation("a", BOB)

    found = document.annotation("a")
    assert ((found.start, found.end), found.editor) == (shown, BOB)
    assert [a.editor for a in document.outside_annotations] == [BOB]


@pytest.mark.parametrize("frames", [(5, 15), (12, 15), (10, 10)])
def test_a_deleted_annotation_is_deleted_everywhere(frames: tuple[int, int]) -> None:
    """Also one of which the video has no frame."""
    document = _document(_entry(*frames))
    assert _frames(document.outside_annotations) == [frames]

    with pytest.raises(AgentEditError):
        document.delete_annotation("a", AGENT)
    assert document.delete_annotation("a", BOB) is True

    assert document.outside_annotations == document.annotations() == []
    assert document.delete_annotation("a", BOB) is False


def test_an_annotation_moved_into_the_video_is_not_past_its_end() -> None:
    """It would be saved twice."""
    document = _document(_entry(12, 15))

    moved = TimelineAnnotation("a", 2, 3, "note", "#fff")
    with pytest.raises(AgentEditError):
        document.upsert_annotation(moved, AGENT)
    document.upsert_annotation(moved, BOB)

    assert document.outside_annotations == []
    assert _frames(document.annotations()) == [(2, 3)]


def test_a_person_is_renamed_on_annotations_past_the_last_frame() -> None:
    """Both on one that is partly in the video and on one that is not."""
    document = _document(_entry(5, 15), _entry(12, 15, id="b"))

    document.reassign("ann", "carol")

    assert [a.editor.user for a in document.outside_annotations] == ["carol", "carol"]


def test_removing_a_persons_labels_removes_their_annotations_past_the_last_frame() -> None:
    """All are counted once, and an agent leaves them alone."""
    document = _document(_entry(5, 15), _entry(12, 15, id="b"))
    of_ann = LabelFilter(users=frozenset({"ann"}))

    assert document.remove_where(of_ann, AGENT).annotations_deleted == 0
    assert document.remove_where(LabelFilter(users=frozenset({"x"})), BOB) is not None
    assert len(document.outside_annotations) == 2
    assert document.remove_where(of_ann, BOB).annotations_deleted == 2

    assert document.outside_annotations == []


def test_copies_do_not_share_annotations_past_the_last_frame() -> None:
    """An edit of one changes only that one, and so does a change of what a caller was given."""
    document = _document(_entry(5, 15, extra=[1]), _entry(12, 15, id="b", extra=[1]))
    copied = document.copy()
    for annotation in document.outside_annotations:
        annotation.extras["extra"].append(2)
    for annotation_id in "ab":
        document.delete_annotation(annotation_id, BOB)

    assert document.outside_annotations == []
    assert [a.extras for a in copied.outside_annotations] == [{"extra": [1]}] * 2


# ---- remapping -------------------------------------------------------------------------------


def _remap(document: LabelDocument, *pieces: tuple[int, int, int]) -> None:
    """Remap every annotation to pieces, and no labels."""
    document.remap_identities(
        lambda bout: [],
        lambda a: [
            dataclasses.replace(a, start=start, end=end, identity=identity)
            for start, end, identity in pieces
        ],
    )


def test_a_remap_moves_an_annotation_that_ends_past_the_last_frame() -> None:
    """Saved with its old identity, it would be on the wrong animal."""
    document = _document(_entry(5, 15, identity=0))

    _remap(document, (5, 9, 1))

    assert [(a.id, a.start, a.end, a.identity) for a in document.outside_annotations] == [
        ("a", 5, 15, 1)
    ]


def test_of_a_split_annotation_only_the_last_part_goes_past_the_last_frame() -> None:
    """The other part ends where the match changed."""
    document = _document(_entry(5, 15, identity=0))

    _remap(document, (5, 7, 1), (8, 9, 2))

    assert [(a.start, a.end, a.identity) for a in document.annotations()] == [(5, 7, 1), (8, 9, 2)]
    [outside] = document.outside_annotations
    assert (outside.start, outside.end, outside.identity) == (8, 15, 2)


@pytest.mark.parametrize("pieces", [[], [(5, 7, 1)]], ids=["no match", "a match until frame 7"])
def test_what_a_remap_drops_does_not_come_back(pieces: list[tuple[int, int, int]]) -> None:
    """Not even the frames past the last one."""
    document = _document(_entry(5, 15, identity=0))

    _remap(document, *pieces)

    assert document.outside_annotations == []
    assert len(document.annotations()) == len(pieces)


def test_a_remap_drops_and_reports_an_annotation_it_has_no_frame_to_match(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One of the whole video names no animal, so it stays."""
    document = _document(
        _entry(12, 15, identity=0, tag="of-a-mouse"), _entry(12, 15, id="b", tag="of-the-video")
    )

    with caplog.at_level(logging.WARNING):
        _remap(document)

    assert [a.tag for a in document.outside_annotations] == ["of-the-video"]
    [record] = caplog.records
    assert "of-a-mouse" in record.getMessage() and "v.mp4" in record.getMessage()


def test_a_remap_that_fails_keeps_the_annotations_past_the_last_frame() -> None:
    """Like everything else in the document."""
    document = _document(_entry(5, 15, identity=0), _entry(12, 15, id="b", identity=0))
    before = document.outside_annotations
    calls: list[int] = []

    def fail_later(annotation: TimelineAnnotation) -> list[TimelineAnnotation]:
        calls.append(1)
        return [dataclasses.replace(annotation, end=FRAMES)]

    with pytest.raises(ValueError, match="outside a video"):
        document.remap_identities(lambda bout: [], fail_later)

    assert calls and document.outside_annotations == before


# ---- merging ---------------------------------------------------------------------------------


def test_a_project_merge_takes_annotations_with_their_own_end() -> None:
    """As it always has. One that both have stays as it is here."""
    ours = _document(_entry(5, 15, tag="ours"))
    theirs = _document(
        _entry(5, 12, tag="theirs"),
        _entry(7, 20, id="b"),
        _entry(12, 15, id="c"),
        _entry(1, 2, id="d"),
    )

    ours.merge_from(theirs, MergeStrategy.DESTINATION_WINS)

    assert [(a.id, a.start, a.end) for a in ours.outside_annotations] == [
        ("a", 5, 15),
        ("b", 7, 20),
        ("c", 12, 15),
    ]
    assert [(a.id, a.start, a.end) for a in ours.annotations()] == [
        ("d", 1, 2),
        ("a", 5, 9),
        ("b", 7, 9),
    ]


def test_a_three_way_merge_keeps_an_end_from_either_side() -> None:
    """An annotation that only one side added is merged, so its end is too."""
    base = _document()
    ours, theirs = _document(_entry(5, 15)), _document(_entry(7, 20, id="b"))

    merged = merge3(base, ours, theirs).document

    assert _frames(merged.outside_annotations) == [(5, 15), (7, 20)]


@pytest.mark.parametrize("shortened_by", ["ours", "theirs"])
def test_a_three_way_merge_takes_the_end_with_the_annotation(shortened_by: str) -> None:
    """An end that one side moved does not come back from the other."""
    base = _document(_entry(5, 15))
    ours, theirs = base.copy(), base.copy()
    changed, other = (ours, theirs) if shortened_by == "ours" else (theirs, ours)
    changed.upsert_annotation(TimelineAnnotation("a", 5, 8, "note", "#fff"), BOB)
    other.set_label("groom", 0, 0, 1, LabelValue.BEHAVIOR, ANN)

    merged = merge3(base, ours, theirs)

    assert merged.conflicts == []
    assert _frames(merged.document.annotations()) == [(5, 8)]
    assert merged.document.outside_annotations == []


def test_a_three_way_merge_keeps_our_annotations_past_the_last_frame() -> None:
    """Ours is the document that is saved back."""
    base = _document(_entry(12, 15))
    ours, theirs = base.copy(), base.copy()
    ours.set_label("groom", 0, 0, 1, LabelValue.BEHAVIOR, BOB)
    theirs.set_label("groom", 1, 0, 1, LabelValue.BEHAVIOR, ANN)

    assert _frames(merge3(base, ours, theirs).document.outside_annotations) == [(12, 15)]


# ---- labels that could not be converted ------------------------------------------------------


def _unconverted() -> LabelDocument:
    """Return labels of an identity that is not a number, beside others."""
    return _document(
        labels={
            "mouse": {"groom": BLOCKS, "rear": BLOCKS},
            "cage": {"rear": BLOCKS},
            "0": {"groom": BLOCKS, "bad\nname": BLOCKS},
        }
    )


def test_renaming_a_behavior_renames_it_in_labels_that_were_not_converted() -> None:
    """Saved under the old name, the project would have both."""
    document = _unconverted()

    document.rename_behavior("groom", "wash")

    assert document.behaviors() == ["wash"]
    for section in ("labels", "unfragmented_labels"):
        assert document.unconverted_labels[section] == {
            "mouse": {"rear": BLOCKS, "wash": BLOCKS},
            "cage": {"rear": BLOCKS},
            "0": {"bad\nname": BLOCKS},
        }


def test_a_behavior_with_only_labels_that_were_not_converted_can_be_renamed() -> None:
    """An invalid name too: that is how a user gets rid of it."""
    document = _unconverted()

    document.rename_behavior("bad\nname", "good")
    document.rename_behavior("rear", "stand")

    assert document.unconverted_labels["labels"] == {
        "mouse": {"groom": BLOCKS, "stand": BLOCKS},
        "cage": {"stand": BLOCKS},
        "0": {"good": BLOCKS},
    }


@pytest.mark.parametrize(("old", "new"), [("groom", "rear"), ("rear", "groom")])
def test_a_rename_does_not_mix_with_labels_that_were_not_converted(old: str, new: str) -> None:
    """Whichever of the two names has only such labels."""
    document = _unconverted()
    before = copy.deepcopy(document.unconverted_labels)

    with pytest.raises(KeyError, match="both"):
        document.rename_behavior(old, new)

    assert document.unconverted_labels == before
    assert document.behaviors() == ["groom"]


def test_deleting_a_behavior_returns_its_labels_that_were_not_converted() -> None:
    """They are archived with the rest, and not saved back."""
    document = _unconverted()

    removed = document.delete_behavior("groom")

    assert [run.behavior for run in removed.runs()] == ["groom"]
    for section in ("labels", "unfragmented_labels"):
        assert removed.unconverted_labels[section] == {"mouse": {"groom": BLOCKS}}
        assert "groom" not in document.unconverted_labels[section]["mouse"]
        assert document.unconverted_labels[section]["cage"] == {"rear": BLOCKS}


def test_format_1_is_written_back_as_it_was() -> None:
    """With what a document can't hold, and not once more in the document itself."""
    labels = {"mouse": {"groom": BLOCKS}, "0": {"groom": BLOCKS, "bad\nname": BLOCKS}}
    document = _document(
        _entry(1, 2, id="b"), _entry(5, 15), _entry(12, 15, id="c"), labels=labels
    )

    written = to_v1(document)

    assert written["labels"] == written["unfragmented_labels"] == labels
    assert [(a["id"], a["start"], a["end"]) for a in written["annotations"]] == [
        ("b", 1, 2),
        ("a", 5, 15),
        ("c", 12, 15),
    ]
    written["labels"]["mouse"]["groom"].clear()
    assert document.unconverted_labels["labels"]["mouse"]["groom"] == BLOCKS


# ---- random edits ----------------------------------------------------------------------------


def _id_of(document: LabelDocument, like: TimelineAnnotation) -> str:
    """Return the id of an annotation with the same content: a split makes ids anew."""
    whole = {a.id: a for a in [*document.annotations(), *document.outside_annotations]}
    return next(a.id for a in whole.values() if _content([a]) == _content([like]))


def _random_edit(
    rng: random.Random, short: LabelDocument, long: LabelDocument, log: list[str]
) -> None:
    """Make one edit of a video's annotations, and the same one in a longer video."""
    everywhere = long.annotations()
    inside = [a for a in everywhere if a.start < FRAMES]
    kind = rng.choice(("tag", "delete", "reassign", "remove", "remap"))
    if kind == "tag" and inside:
        chosen, tag, identity = rng.choice(inside), rng.choice("xyz"), rng.choice((None, 0, 1))
        log.append(f"change {chosen} to {tag} {identity}")
        for document in (short, long):
            annotation = document.annotation(_id_of(document, chosen))
            document.upsert_annotation(
                dataclasses.replace(annotation, tag=tag, identity=identity), BOB
            )
    elif kind == "delete" and everywhere:
        chosen = rng.choice(everywhere)
        log.append(f"delete {chosen}")
        for document in (short, long):
            assert document.delete_annotation(_id_of(document, chosen), BOB), "\n".join(log)
    elif kind == "reassign":
        old, new = rng.sample(("ann", "bob", "carol"), 2)
        log.append(f"reassign {old} {new}")
        for document in (short, long):
            document.reassign(old, new)
    elif kind == "remove":
        user = rng.choice(("ann", "bob", "carol"))
        log.append(f"remove {user}")
        removed = [
            document.remove_where(LabelFilter(users=frozenset({user})), BOB).annotations_deleted
            for document in (short, long)
        ]
        assert removed[0] == removed[1], "\n".join(log)
    elif kind == "remap":
        cut, lost = rng.randrange(1, FRAMES), rng.random() < 0.2
        log.append(f"remap, cut at {cut}, {lost=}")

        def remap(annotation: TimelineAnnotation) -> list[TimelineAnnotation]:
            if annotation.identity is None or annotation.start >= FRAMES:
                # what is past the end of the short video can't be matched there
                return [annotation] if annotation.identity is None else []
            if not annotation.start < cut <= min(annotation.end, FRAMES - 1):
                return [dataclasses.replace(annotation, identity=1 - annotation.identity)]
            parts = [
                dataclasses.replace(annotation, end=cut - 1, identity=0),
                dataclasses.replace(annotation, start=cut, identity=1),
            ]
            return parts[:1] if lost else parts

        for document in (short, long):
            document.remap_identities(lambda bout: [], remap)


def _content(annotations: list[TimelineAnnotation]) -> Counter[tuple[Any, ...]]:
    """Return annotations without their ids, which a split makes anew."""
    return Counter((a.start, a.end, a.tag, a.identity, a.editor) for a in annotations)


@pytest.mark.parametrize("seed", range(4))
def test_a_video_that_is_too_short_loses_nothing(seed: int) -> None:
    """With any edits, its annotations stay those of a video that has all their frames."""
    for case in range(250):
        rng = random.Random(seed * 1_000_000 + case)
        entries = []
        for i in range(rng.randrange(1, 5)):
            start = rng.randrange(15)
            identity = rng.choice((None, 0, 1))
            entries.append(_entry(start, rng.randrange(start, 20), id=f"a{i}", identity=identity))
        short, long = _document(*entries), _document(*entries, frames=20)
        log = [str(entry) for entry in entries]
        for _ in range(rng.randrange(1, 7)):
            _random_edit(rng, short, long, log)
            if rng.random() < 0.2:
                short = short.copy()
            whole = long.annotations()
            assert _content(short.outside_annotations) == _content(
                [a for a in whole if a.end >= FRAMES]
            ), "\n".join(log)
            assert _content(short.annotations()) == _content(
                [
                    dataclasses.replace(a, end=min(a.end, FRAMES - 1))
                    for a in whole
                    if a.start < FRAMES
                ]
            ), "\n".join(log)


def test_labels_are_not_touched_by_any_of_this() -> None:
    """What is kept beside a document is not part of its content."""
    document = _document(_entry(12, 15), labels={"mouse": {"groom": BLOCKS}})

    assert document.is_empty()
    assert document.content_equals(
        LabelDocument("v.mp4", FRAMES, migrated_from=document.migrated_from)
    )
    document.set_label("groom", 0, 0, 1, LabelValue.BEHAVIOR, BOB)
    assert len(document.outside_annotations) == 1
