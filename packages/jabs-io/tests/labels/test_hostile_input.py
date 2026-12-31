"""Two rules that every edit follows, checked with random input that is often invalid.

- What a document accepts can be saved, and reads back the same. An edit that can't be saved
  would cost the user everything else in the document too.
- An edit that raises has changed nothing.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from jabs.io.labels import (
    EditOp,
    Editor,
    LabelDocument,
    LabelEdit,
    LabelValue,
    TimelineAnnotation,
    decode_jsonl,
    encode_jsonl,
)

FRAMES = 10
NAN = float("nan")
INTEGERS: tuple[Any, ...] = (0, 1, 2, 5, 9, np.int64(1), np.uint8(3), np.int16(9), -1, 10, 1.0)
NUMBERS: tuple[Any, ...] = (*INTEGERS, True, None, "0", NAN)
TEXTS: tuple[Any, ...] = ("a", "é", "two words", " b ", "", "a\tb", "\ud800", "x\udfff", None, 5)
EXTRAS: tuple[Any, ...] = (
    None,
    {},
    {"k": 1},
    {"k": (1, 2), "n": {"m": [None, 1.5]}},
    {"k": np.int64(1)},
    {"k": NAN},
    {"k": "\ud800"},
    {"\ud800": 1},
    {1: "k"},
    {"k": {1}},
    {"k": np.array([1])},
    "text",
    ["k"],
)
VALUES: tuple[Any, ...] = (*LabelValue, 1, 0, -1, 7, "BEHAVIOR", None)
OPS: tuple[Any, ...] = (*EditOp, "set", "clear", "confirm", "remove", None)
EDITORS = (Editor("ann"), Editor("bob", agent="bot/1"))
POSES: tuple[Any, ...] = (None, "points-blake2b:" + "0f" * 32, "0f" * 32, "", 5)


def _random_edit(rng: random.Random, document: LabelDocument) -> None:
    """Try one edit with arguments that may be invalid."""
    pick: Callable[[tuple[Any, ...]], Any] = rng.choice
    # mostly a valid value, so that an invalid one is usually the only one
    behavior = pick(TEXTS) if rng.random() < 0.3 else "a"
    identity, start, end = (
        pick(NUMBERS) if rng.random() < 0.3 else good for good in (np.int64(1), 2, np.int32(6))
    )
    editor = pick(EDITORS)
    kind = rng.randrange(7)
    if kind == 0:
        document.set_label(behavior, identity, start, end, pick(VALUES), editor)
    elif kind == 1:
        document.clear(behavior, identity, start, end, editor)
    elif kind == 2:
        edits = [LabelEdit(pick(OPS), behavior, identity, start, end, pick(VALUES))]
        document.apply([LabelEdit("clear", "a", 1, 0, 9), *edits], editor)
    elif kind == 3:
        text = {name: pick(TEXTS) if rng.random() < 0.3 else "a" for name in ("id", "tag")}
        annotation = TimelineAnnotation(
            text["id"],
            start,
            end,
            text["tag"],
            pick(TEXTS) if rng.random() < 0.3 else "#fff",
            identity=identity,
            description=pick(TEXTS),
            extras=pick(EXTRAS),
        )
        document.upsert_annotation(annotation, editor)
    elif kind == 4:
        document.pose = pick(POSES)
    elif kind == 5:
        document.rename_behavior("a", pick(TEXTS))
    else:
        # one frame too far, for some of the bouts
        beyond = rng.randrange(2)
        document.remap_identities(
            lambda bout: [(bout.start, bout.end + beyond * bout.identity, identity)],
            lambda annotation: [annotation, annotation][: rng.randrange(3)],
        )


@pytest.mark.parametrize("seed", range(6))
def test_what_is_accepted_can_be_saved_and_what_raises_changes_nothing(seed: int) -> None:
    """Whatever the arguments, there is always a document that can be saved."""
    raised = 0
    for case in range(250):
        rng = random.Random(seed * 1_000_000 + case)
        document = LabelDocument("v.mp4", FRAMES, exclusive=rng.random() < 0.3)
        document.set_label("a", 0, 0, 4, LabelValue.BEHAVIOR, Editor("ann"))
        document.set_label("a", 1, 3, 8, LabelValue.BEHAVIOR, Editor("bob", agent="bot/1"))
        for _ in range(4):
            before = encode_jsonl(document)
            try:
                _random_edit(rng, document)
            except (ValueError, TypeError, KeyError):
                raised += 1
                assert encode_jsonl(document) == before, (seed, case)
            text = encode_jsonl(document)
            text.encode("utf-8")
            read = decode_jsonl(text, exclusive=document.exclusive)
            assert encode_jsonl(read) == text, (seed, case)
            assert read.annotations() == document.annotations(), (seed, case)
            assert list(read.runs(include_cleared=True)) == list(
                document.runs(include_cleared=True)
            )
    assert 100 < raised < 900
