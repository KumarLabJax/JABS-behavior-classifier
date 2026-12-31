"""Random edits and merges, checked against a second implementation of ADR 0004's rules.

``reference_model.py`` follows the text of the ADR one frame at a time. A rule that the library
gets wrong, or that a change breaks, shows up here as a difference, whichever rule it is.
"""

from __future__ import annotations

import itertools
import random

import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import (
    TRAINING_FILTER,
    AgentPolicy,
    Bout,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelRun,
    MergeConflict,
    MergeResult,
    decode_jsonl,
    encode_jsonl,
    from_v1,
    merge3,
)

from .reference_model import (
    NOT,
    YES,
    Cell,
    Conflicts,
    Model,
    Track,
    is_label,
    merge3_model,
    state,
)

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


def _start(rng: random.Random) -> Pair:
    """Return an empty document, or one converted from a format 1 file.

    A multi-class project can hold not-behavior labels, from before it was one.
    """
    exclusive = rng.random() < 0.5
    model = Model(FRAMES, exclusive)
    if rng.random() < 0.5:
        return LabelDocument("v.mp4", FRAMES, exclusive=exclusive), model
    legacy = Editor("ann", legacy=True)
    labels: dict[str, dict[str, list[dict[str, int | bool]]]] = {}
    for behavior, identity in itertools.product(BEHAVIORS, range(2)):
        start = rng.randrange(FRAMES)
        end = min(FRAMES - 1, start + rng.randrange(3))
        present = not exclusive and rng.random() < 0.5
        if rng.random() < 0.5:
            block = {"start": start, "end": end, "present": present}
            labels.setdefault(str(identity), {})[behavior] = [block]
            for frame in range(start, end + 1):
                model.put(behavior, identity, frame, (YES if present else NOT, legacy))
    old = {"file": "v.mp4", "num_frames": FRAMES, "labeler": "ann", "labels": labels}
    return from_v1(old, exclusive=exclusive)[0], model


def _check(document: LabelDocument, model: Model, log: list[str], what: str = "") -> None:
    """Check what a document holds and what a save of it writes."""
    text = "\n".join([*log, what])
    assert state(document) == model.cells, text
    # a track's lines are kept from the save before, unless a change drops them
    saved = decode_jsonl(encode_jsonl(document), exclusive=document.exclusive)
    assert state(saved) == model.cells, f"{text}\nsaved"
    assert document.validate() == [], text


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
    kind = rng.choice(["set", "set", "set", "clear", "confirm", "remove", "rest"])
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
        _check(*pair, log)
    return pair


def _cell(run: LabelRun | None) -> Cell | None:
    """Return what a run says about each of its frames."""
    return None if run is None else (run.value, run.editor)


def _check_conflicts(
    result: MergeResult, expected: Conflicts, ours: Model, theirs: Model, text: str
) -> None:
    """Check that every conflict is reported, with what was there and who set it."""
    merged = state(result.document)
    reported = [
        (conflict.track.behavior, conflict.other_track.behavior, conflict.track.identity, frame)
        if conflict.other_track is not None
        else (None, conflict.track.behavior, conflict.track.identity, frame)
        for conflict in result.conflicts
        for frame in range(conflict.start, conflict.end + 1)
    ]
    assert len(reported) == len(set(reported)), text
    assert set(reported) == expected, text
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
        start = _start(rng)
        log = [f"exclusive={start[0].exclusive}", f"start: {start[1].cells}"]
        document, model = _edited(rng, start, rng.randrange(1, 9), log)

        for label_filter in FILTERS:
            bouts = sorted(
                (b.behavior, b.identity, b.start, b.end, int(b.value))
                for b in document.bouts(label_filter=label_filter)
            )
            assert bouts == model.bouts(label_filter.accepts), "\n".join(log)
        for behavior, identity in model.cells:
            for frame in range(FRAMES):
                run = document.blame(behavior, identity, frame)
                assert _cell(run) == model.get(behavior, identity, frame), "\n".join(log)
                assert run is None or run in document.runs(include_cleared=True)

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
            _check(tidied, tidied_model, log, "drop markers")

        for base, base_model in ((document, model), (None, None)):
            result = merge3(base, ours, theirs)
            expected, conflicts = merge3_model(base_model, our_model, their_model)
            what = f"merge3 with {'a' if base else 'no'} base"
            _check(result.document, expected, log, what)
            _check_conflicts(result, conflicts, our_model, their_model, "\n".join([*log, what]))

        # both moved to another pose since, whose identities are not the ones of the version
        # they started from
        document.pose, ours.pose, theirs.pose = POSES[0], POSES[1], POSES[1]
        moved = merge3(document, ours, theirs).document
        _check(moved, merge3_model(None, our_model, their_model)[0], log, "merge3, another pose")

        for strategy in MergeStrategy:
            destination, destination_model = ours.copy(), our_model.copy()
            destination.merge_from(theirs, strategy)
            destination_model.merge_from(their_model, strategy)
            _check(destination, destination_model, log, strategy.name)


@pytest.mark.parametrize("seed", range(4))
def test_random_remaps_follow_the_adr(seed: int) -> None:
    """A pose update keeps one label where two meet, and reports each one it could not keep."""
    for case in range(250):
        rng = random.Random(seed * 1_000_000 + case)
        start = _start(rng)
        log = [f"exclusive={start[0].exclusive}", f"start: {start[1].cells}"]
        document, model = _edited(rng, start, rng.randrange(1, 9), log)
        whole = [rng.choice((None, 0, 1, 1, 2)) for _identity in range(2)]
        split = rng.random() < 0.5
        moved = {
            (identity, frame): rng.choice((None, 0, 1, 1, 2)) if split else whole[identity]
            for identity in range(2)
            for frame in range(FRAMES)
        }
        log.append(f"remap {moved}")

        def pieces(bout: Bout, moved: dict = moved) -> list[tuple[int, int, int]]:
            frames = range(bout.start, bout.end + 1)
            return [
                (group[0], group[-1], to)
                for to, part in itertools.groupby(frames, lambda f: moved[bout.identity, f])
                if to is not None and (group := list(part))
            ]

        labels = sum(
            is_label(cell) and moved[identity, frame] is not None
            for (_behavior, identity), track in model.cells.items()
            for frame, cell in track.items()
        )
        collisions = document.remap_identities(pieces, lambda annotation: [annotation])
        model.remap(lambda identity, frame, moved=moved: moved[identity, frame])

        _check(document, model, log)
        kept = sum(run.end - run.start + 1 for run in document.runs())
        reported = sum(c.identical_frames + c.conflicting_frames for c in collisions)
        assert reported == labels - kept, "\n".join(log)


Frames = dict[tuple[Track, int], Cell]


def _split(
    cells: dict[Track, dict[int, Cell]],
    identity: int,
    spans: list[tuple[int, int]],
    behaviors: list[str] | None,
) -> tuple[Frames, Frames]:
    """Return the frames that a capture covers, and the others."""
    covered: Frames = {}
    others: Frames = {}
    for track, frames in cells.items():
        named = track[1] == identity and (behaviors is None or track[0] in behaviors)
        for frame, cell in frames.items():
            inside = named and any(start <= frame <= end for start, end in spans)
            (covered if inside else others)[track, frame] = cell
    return covered, others


@pytest.mark.parametrize("seed", range(4))
def test_undo_puts_back_exactly_what_was_there_or_nothing(seed: int) -> None:
    """Undo restores values and editors, and is refused if the frames changed since."""
    refused = 0
    for case in range(250):
        rng = random.Random(seed * 1_000_000 + case)
        log: list[str] = []
        document, model = _edited(rng, _start(rng), rng.randrange(1, 6), log)
        identity = rng.randrange(2)
        spans = [(1, 2), (4, 6)] if rng.random() < 0.5 else [(2, 5)]
        behaviors = None if document.exclusive or rng.random() < 0.5 else ["a", "c"]
        before, before_cells = (
            document.capture(identity, spans, behaviors=behaviors),
            state(document),
        )
        document, model = _edited(rng, (document, model), rng.randrange(3), log)
        after, after_cells = (
            document.capture(identity, spans, behaviors=behaviors),
            state(document),
        )
        log.append("--- since then")
        document, model = _edited(rng, (document, model), rng.randrange(2), log)
        now = state(document)

        restored = document.restore(before, expected=after)

        where = (identity, spans, behaviors)
        held, others = _split(now, *where)
        assert restored == (held == _split(after_cells, *where)[0]), "\n".join(log)
        refused += not restored
        there_before = _split(before_cells, *where)[0]
        model.cells = {}
        for (track, frame), cell in {**others, **(there_before if restored else held)}.items():
            model.put(*track, frame, cell)
        _check(document, model, log, f"{restored=}")
        assert document.restore(before)
        assert _split(state(document), *where)[0] == there_before, "\n".join(log)
    assert 10 < refused < 125
