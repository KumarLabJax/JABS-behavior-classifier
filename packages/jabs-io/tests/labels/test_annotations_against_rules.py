"""Random edits and merges of timeline annotations, checked against ADR 0004's rules.

As ``test_against_reference.py`` does for labels. The rules for annotations are few enough to
be written here, with a plain dictionary from id to annotation as the reference.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import replace

import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    TRAINING_FILTER,
    AgentEditError,
    AgentPolicy,
    Editor,
    LabelDocument,
    LabelFilter,
    TimelineAnnotation,
    decode_jsonl,
    encode_jsonl,
    merge3,
)

FRAMES = 10
USERS = ("ann", "bob")
AGENTS = (None, None, "bot/1", "bot/2")
# as reading format 1 gives an annotation that has no id: made from its fields
GENERATED = tuple(str(uuid.uuid5(uuid.NAMESPACE_DNS, str(i))) for i in range(3))
IDS = ("x", "y", " z ", *GENERATED)
FILTERS = (
    TRAINING_FILTER,
    LabelFilter(agents=AgentPolicy.ONLY),
    LabelFilter(users=frozenset({"ann"})),
)

Reference = dict[str, TimelineAnnotation]


def _held(document: LabelDocument) -> Reference:
    """Return a document's annotations by id."""
    return {annotation.id: annotation for annotation in document.annotations()}


def _annotation(rng: random.Random) -> TimelineAnnotation:
    """Return an annotation that often shares its id, or its frames and tag, with another."""
    start = rng.randrange(FRAMES)
    return TimelineAnnotation(
        rng.choice(IDS),
        start,
        min(FRAMES - 1, start + rng.randrange(3)),
        rng.choice(["t", "T", "u"]),
        "#ffffff",
        identity=rng.choice([None, 0]),
        description=rng.choice([None, "d"]),
        extras=rng.choice([None, {"k": 1}]),
    )


def _save(document: LabelDocument, held: Reference, new: TimelineAnnotation, by: Editor) -> None:
    """Save an annotation: an agent can't change a person's, and a person confirms an agent's."""
    old = held.get(new.id)
    if old is not None and by.is_agent and not old.editor.is_agent:
        with pytest.raises(AgentEditError):
            document.upsert_annotation(new, by)
        return
    document.upsert_annotation(new, by)
    stamp = by
    if old is not None and not by.is_agent and replace(old, editor=new.editor) == new:
        stamp = replace(by, proposed_by=old.editor.agent or old.editor.proposed_by)
    held[new.id] = replace(new, editor=stamp)


def _edit(rng: random.Random, document: LabelDocument, held: Reference) -> LabelDocument:
    """Make one random change to a document and to the reference."""
    by = Editor(rng.choice(USERS), agent=rng.choice(AGENTS))
    kind = rng.choice(["new", "new", "same", "delete", "confirm", "remove", "rest"])
    if kind == "new" or (kind in ("same", "confirm") and not held):
        _save(document, held, _annotation(rng), by)
    elif kind == "same":
        _save(document, held, rng.choice(list(held.values())), by)
    elif kind == "delete":
        annotation_id = rng.choice(IDS)
        old = held.get(annotation_id)
        if old is not None and by.is_agent and not old.editor.is_agent:
            with pytest.raises(AgentEditError):
                document.delete_annotation(annotation_id, by)
        else:
            assert document.delete_annotation(annotation_id, by) is (old is not None)
            held.pop(annotation_id, None)
    elif kind == "confirm":
        annotation_id = rng.choice(list(held))
        old = held[annotation_id].editor
        document.confirm_annotation(annotation_id, Editor(by.user))
        confirmed = Editor(by.user, proposed_by=old.agent or old.proposed_by)
        held[annotation_id] = replace(held[annotation_id], editor=confirmed)
    elif kind == "remove":
        label_filter, overwrite = rng.choice(FILTERS), rng.random() < 0.3
        document.remove_where(label_filter, by, overwrite_human=overwrite)
        for annotation_id, old in list(held.items()):
            allowed = overwrite or old.editor.is_agent or not by.is_agent
            if allowed and label_filter.accepts(old.editor):
                del held[annotation_id]
    else:
        text = encode_jsonl(document)
        document = decode_jsonl(text)
        assert encode_jsonl(document) == text
    return document


def _merged(base: Reference, ours: Reference, theirs: Reference) -> tuple[Reference, set[str]]:
    """Merge by id. A clash keeps ours, or the changed one if the other side deleted it."""
    merged: Reference = {}
    clashes: set[str] = set()
    for annotation_id in {*base, *ours, *theirs}:
        b, o, t = (side.get(annotation_id) for side in (base, ours, theirs))
        if o == b:
            kept = t
        elif t in (b, o):
            kept = o
        else:
            clashes.add(annotation_id)
            kept = o or t
        if kept is not None:
            merged[annotation_id] = kept
    return merged, clashes


def _is_same(a: TimelineAnnotation, b: TimelineAnnotation) -> bool:
    """Return whether two projects' annotations are one: a generated id does not tell."""
    if a.id == b.id:
        return True
    generated = a.id in GENERATED or b.id in GENERATED
    return (
        generated
        and all(getattr(a, name) == getattr(b, name) for name in ("start", "end", "identity"))
        and a.tag.lower() == b.tag.lower()
    )


@pytest.mark.parametrize("seed", range(6))
def test_random_annotation_edits_and_merges_follow_the_adr(seed: int) -> None:
    """Edits, removal, saving and both kinds of merge give what the ADR says."""
    for case in range(150):
        rng = random.Random(seed * 1_000_000 + case)
        document, held = LabelDocument("v.mp4", FRAMES), {}
        for _ in range(rng.randrange(1, 9)):
            document = _edit(rng, document, held)
            assert _held(document) == held, (seed, case)

        # two people go on from the same version
        sides = []
        for _ in range(2):
            side, side_held = document.copy(), dict(held)
            for _ in range(rng.randrange(4)):
                side = _edit(rng, side, side_held)
            sides.append((side, side_held))
        (ours, our_held), (theirs, their_held) = sides

        for base, base_held in ((document, held), (None, {})):
            result = merge3(base, ours, theirs)
            expected, clashes = _merged(base_held, our_held, their_held)
            assert _held(result.document) == expected, (seed, case)
            assert {conflict.annotation_id for conflict in result.conflicts} == clashes
        ours.merge_from(theirs, MergeStrategy.DESTINATION_WINS)
        new = {
            annotation_id: annotation
            for annotation_id, annotation in their_held.items()
            if not any(_is_same(annotation, own) for own in our_held.values())
        }
        assert _held(ours) == {**new, **our_held}, (seed, case)
