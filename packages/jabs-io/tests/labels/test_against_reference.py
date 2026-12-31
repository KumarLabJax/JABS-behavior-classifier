"""Random edits and merges, checked against a second implementation of ADR 0004's rules.

``reference_model.py`` follows the text of the ADR one frame at a time. A rule that the library
gets wrong, or that a change breaks, shows up here as a difference, whichever rule it is.
"""

from __future__ import annotations

import random

import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    TRAINING_FILTER,
    AgentPolicy,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelRun,
    MergeConflict,
    MergeResult,
    decode_jsonl,
    encode_jsonl,
    merge3,
)

from .reference_model import NOT, YES, Cell, Model, merge3_model, state

FRAMES = 8
BEHAVIORS = ("a", "b", "c")
USERS = ("ann", "bob")
AGENTS = (None, None, "bot/1", "bot/2")
FILTERS = (
    LabelFilter(),
    TRAINING_FILTER,
    LabelFilter(agents=AgentPolicy.ONLY),
    LabelFilter(users=frozenset({"ann"})),
    LabelFilter(exclude_users=frozenset({"bob"})),
    LabelFilter(only_agents=frozenset({"bot/1"})),
    LabelFilter(exclude_agents=frozenset({"bot/2"})),
)

POSES = ("points-blake2b:" + "a" * 64, "points-blake2b:" + "b" * 64)

Pair = tuple[LabelDocument, Model]


def _editor(rng: random.Random, *, person: bool = False) -> Editor:
    """Return a person, or possibly an agent acting for one."""
    return Editor(rng.choice(USERS), agent=None if person else rng.choice(AGENTS))


def _transform(rng: random.Random, pair: Pair, log: list[str]) -> None:
    """Rename or delete a behavior."""
    document, model = pair
    behavior = rng.choice(BEHAVIORS)
    if rng.random() < 0.5:
        log.append(f"delete {behavior}")
        assert state(document.delete_behavior(behavior)) == model.delete(behavior), "\n".join(log)
    elif new := next((b for b in BEHAVIORS if b not in model.behaviors()), None):
        log.append(f"rename {behavior} to {new}")
        document.rename_behavior(behavior, new)
        model.rename(behavior, new)


def _edit(rng: random.Random, pair: Pair, log: list[str]) -> Pair:
    """Make one random change to a document and to the model of it."""
    document, model = pair
    behavior, identity = rng.choice(BEHAVIORS), rng.randrange(2)
    start = rng.randrange(FRAMES)
    end = min(FRAMES - 1, start + rng.randrange(5))
    where, frames = (behavior, identity, start, end), range(start, end + 1)
    overwrite = rng.random() < 0.15
    kind = rng.choice(["set", "set", "set", "clear", "confirm", "remove", "undo", "rest"])
    editor = _editor(rng, person=kind == "confirm")
    log.append(f"{kind} {where} by {editor} overwrite_human={overwrite}")
    if kind == "set":
        value = YES if document.exclusive else rng.choice([YES, NOT])
        log[-1] += f" {value.name}"
        document.set_label(*where, value, editor, overwrite_human=overwrite)
        model.set_label(behavior, identity, frames, value, editor, overwrite)
    elif kind == "clear":
        document.clear(*where, editor, overwrite_human=overwrite)
        model.clear(behavior, identity, frames, editor, overwrite)
    elif kind == "confirm":
        document.confirm(*where, editor)
        model.confirm(behavior, identity, frames, editor)
    elif kind == "remove":
        label_filter = rng.choice(FILTERS[1:])
        log[-1] += f" {label_filter}"
        document.remove_where(label_filter, editor)
        model.remove_where(label_filter.accepts, editor)
    elif kind == "undo":
        before = document.capture(identity, [(start, end)])
        document.set_label(*where, YES, editor, overwrite_human=True)
        after = document.capture(identity, [(start, end)])
        assert document.restore(before, expected=after)
    elif rng.random() < 0.2:
        log[-1] = "reassign bob to ann"
        document.reassign("bob", "ann")
        model.reassign("bob", "ann")
    else:
        log[-1] = "save and load"
        text = encode_jsonl(document)
        document = decode_jsonl(text, exclusive=document.exclusive)
        assert encode_jsonl(document) == text
    return document, model


def _edited(rng: random.Random, pair: Pair, edits: int, log: list[str]) -> Pair:
    """Make random changes, comparing the two after each."""
    for _ in range(edits):
        if rng.random() < 0.1:
            _transform(rng, pair, log)
        else:
            pair = _edit(rng, pair, log)
        document, model = pair
        assert state(document) == model.cells, "\n".join(log)
        if document.exclusive:
            assert document.validate() == [], "\n".join(log)
    return pair


def _cell(run: LabelRun | None) -> Cell | None:
    """Return what a run says about each of its frames."""
    return None if run is None else (run.value, run.editor)


def _check_conflicts(result: MergeResult, ours: Model, theirs: Model) -> None:
    """Check that each conflict says, for all of its frames, what was there and who set it."""
    merged = state(result.document)
    for conflict in result.conflicts:
        assert isinstance(conflict, MergeConflict)
        track, other = conflict.track, conflict.other_track
        for frame in range(conflict.start, conflict.end + 1):
            sides = [m.get(track.behavior, track.identity, frame) for m in (ours, theirs)]
            if other is None:
                assert [_cell(conflict.ours), _cell(conflict.theirs)] == sides, conflict
                continue
            removed = [m.get(other.behavior, other.identity, frame) for m in (ours, theirs)]
            assert _cell(conflict.ours) in sides, conflict
            assert _cell(conflict.ours) == merged[track.behavior, track.identity][frame], conflict
            assert _cell(conflict.theirs) in removed, conflict


@pytest.mark.parametrize("seed", range(8))
def test_random_edits_and_merges_follow_the_adr(seed: int) -> None:
    """Edits, undo, filters, saving and both kinds of merge give what the ADR says."""
    for case in range(120):
        rng = random.Random(seed * 1_000_000 + case)
        exclusive = rng.random() < 0.5
        log = [f"exclusive={exclusive}"]
        start = (LabelDocument("v.mp4", FRAMES, exclusive=exclusive), Model(FRAMES, exclusive))
        document, model = _edited(rng, start, rng.randrange(1, 9), log)

        for label_filter in FILTERS:
            bouts = sorted(
                (b.behavior, b.identity, b.start, b.end, int(b.value))
                for b in document.bouts(label_filter=label_filter)
            )
            assert bouts == model.bouts(label_filter.accepts), "\n".join(log)

        # two people go on from the same version
        log.append("--- ours")
        ours, our_model = _edited(rng, (document.copy(), model.copy()), rng.randrange(4), log)
        log.append("--- theirs")
        theirs, their_model = _edited(rng, (document.copy(), model.copy()), rng.randrange(4), log)

        # markers that say nothing about the version both have
        for shared, shared_model in ((document, model), (None, None)):
            tidied, tidied_model = ours.copy(), our_model.copy()
            tidied.drop_unshared_clears(shared)
            tidied_model.drop_unshared_clears(shared_model)
            assert state(tidied) == tidied_model.cells, "\n".join([*log, "drop markers"])

        for base, base_model in ((document, model), (None, None)):
            result = merge3(base, ours, theirs)
            merged = result.document
            expected = merge3_model(base_model, our_model, their_model)
            assert state(merged) == expected.cells, "\n".join([*log, f"merge3, {base=}"])
            assert not merged.exclusive or merged.validate() == []
            _check_conflicts(result, our_model, their_model)

        # both moved to another pose since, whose identities are not the ones of the version
        # they started from
        document.pose, ours.pose, theirs.pose = POSES[0], POSES[1], POSES[1]
        moved = merge3(document, ours, theirs).document
        expected = merge3_model(None, our_model, their_model)
        assert state(moved) == expected.cells, "\n".join([*log, "merge3, another pose"])

        for strategy in MergeStrategy:
            destination, destination_model = ours.copy(), our_model.copy()
            destination.merge_from(theirs, strategy)
            destination_model.merge_from(their_model, strategy)
            assert state(destination) == destination_model.cells, "\n".join([*log, strategy.name])
