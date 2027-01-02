"""``jabs.io.labels`` reads format 1 label files as JABS itself does.

Random label files, many of them damaged in ways that JABS has always tolerated, are read by
the app's own loader and by ``from_v1``, and compared. Once the app uses ``LabelDocument``
itself there will be nothing left to compare, and this test can go.
"""

from __future__ import annotations

import copy
import json
import logging
import random
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jabs.io.labels import (
    UNKNOWN_EDITOR,
    count_document,
    count_v1_document,
    decode_jsonl,
    encode_jsonl,
    from_v1,
    to_v1,
)
from jabs.project.video_labels import VideoLabels

FRAMES = 12
IDENTITIES = ("0", "1", "2", "10")
BEHAVIORS = ("walk", "None", "Rear up", "é")


class _Pose:
    """The part of a pose that saving format 1 uses: when each animal is present."""

    external_identities = None

    def __init__(self, rng: random.Random) -> None:
        self.masks: dict[int, npt.NDArray[np.bool_]] = {
            int(i): np.array([rng.random() < 0.75 for _ in range(FRAMES)]) for i in IDENTITIES
        }

    def identity_mask(self, identity: int) -> npt.NDArray[np.bool_]:
        """Return the frames an animal is present in."""
        return self.masks[identity]


def _block(rng: random.Random) -> dict[str, Any]:
    """Return a label block, sometimes past the end of the video or reversed.

    Not before its start: there the ADR departs from today's loader on purpose, which takes a
    negative frame for one counted from the end.
    """
    start, end = rng.randrange(FRAMES + 3), rng.randrange(FRAMES + 4)
    if rng.random() < 0.85:
        start, end = min(start, end), max(start, end)
    return {"start": start, "end": end, "present": rng.choice([True, False, 1, 0])}


def _labels(rng: random.Random) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return blocks, which may overlap, for some animals and behaviors."""
    return {
        identity: {
            behavior: [_block(rng) for _ in range(rng.randrange(4))]
            for behavior in rng.sample(BEHAVIORS, rng.randrange(1, 4))
        }
        for identity in rng.sample(IDENTITIES, rng.randrange(4))
    }


def _annotation(rng: random.Random) -> dict[str, Any]:
    """Return a timeline annotation, often with a field JABS does not accept."""
    start, end = rng.randrange(-1, FRAMES + 2), rng.randrange(-1, FRAMES + 4)
    entry: dict[str, Any] = {
        "start": min(start, end),
        "end": max(start, end),
        "tag": rng.choice(["note", "a-b", "ümlaut", "two words", "", "x" * 33]),
        "color": "#FF0000",
    }
    optional = {
        "description": rng.choice([None, "text", "#tag", ""]),
        "identity": rng.choice([None, 0, 1, "1", "mouse", -1, 1.0, True, " 3 "]),
        "id": rng.choice([None, "id1", "id2", " id3 ", "  ", 5]),
        "author": {"name": ["x"]},
    }
    entry.update({key: value for key, value in optional.items() if rng.random() < 0.5})
    if rng.random() < 0.05:
        del entry[rng.choice(["start", "end", "tag", "color"])]
    return entry


def _file(rng: random.Random) -> dict[str, Any]:
    """Return a format 1 document, sometimes one that predates ``unfragmented_labels``."""
    document: dict[str, Any] = {"version": 1, "file": "v.mp4", "num_frames": FRAMES}
    document["labels"] = _labels(rng)
    if rng.random() < 0.8:
        document["unfragmented_labels"] = _labels(rng)
    if rng.random() < 0.7:
        document["annotations"] = [_annotation(rng) for _ in range(rng.randrange(4))]
    if rng.random() < 0.6:
        document["labeler"] = rng.choice(["ann", " not a name ", "", None, 7])
    return document


def _without_empty(section: dict[str, dict[str, list[Any]]]) -> dict[str, Any]:
    """Leave out animals and behaviors without a block."""
    kept = {i: {b: blocks for b, blocks in by.items() if blocks} for i, by in section.items()}
    return {identity: by for identity, by in kept.items() if by}


def _comparable(annotations: list[dict[str, Any]]) -> list[str]:
    """Return annotations clipped to the video, as the ADR says, without their ids.

    Today's loader gives one that has no id a random one.
    """
    return sorted(
        json.dumps(
            {
                **{key: value for key, value in a.items() if key != "id" and value is not None},
                "start": max(a["start"], 0),
                "end": min(a["end"], FRAMES - 1),
            },
            sort_keys=True,
        )
        for a in annotations
        if a["start"] < FRAMES and a["end"] >= 0
    )


@pytest.mark.parametrize("seed", range(6))
def test_format_1_files_are_read_as_jabs_reads_them(
    seed: int, caplog: pytest.LogCaptureFixture
) -> None:
    """The same labels, bouts, counts and annotations, also after saving in format 2."""
    caplog.set_level(logging.CRITICAL)
    for case in range(150):
        rng = random.Random(seed * 1_000_000 + case)
        content = _file(rng)
        where = json.dumps(content, ensure_ascii=False)
        pose = _Pose(rng)
        today = VideoLabels.load(copy.deepcopy(content))
        document, _report = from_v1(content)

        labeled = content.get("unfragmented_labels", content["labels"])
        for identity, by_behavior in labeled.items():
            for behavior in by_behavior:
                expected = today.get_track_labels(identity, behavior).get_labels()
                np.testing.assert_array_equal(
                    document.labels(behavior, int(identity)), expected, err_msg=where
                )

        saved = today.as_dict(pose)
        converted = to_v1(document, identity_masks=pose.masks)
        for section in ("labels", "unfragmented_labels"):
            assert _without_empty(converted[section]) == _without_empty(saved[section]), where
        for behavior in BEHAVIORS:
            counts = count_document(document, behavior, identity_masks=pose.masks)
            expected_counts = count_v1_document(saved, behavior)
            assert {i: c.to_list() for i, c in counts.items() if any(c.to_list())} == {
                i: c.to_list() for i, c in expected_counts.items() if any(c.to_list())
            }, where
        assert _comparable(converted.get("annotations", [])) == _comparable(
            today.timeline_annotations.serialize()
        ), where
        # saved back in format 1, also with the frames past the last one
        assert sorted(a["end"] for a in converted.get("annotations", [])) == sorted(
            a["end"] for a in today.timeline_annotations.serialize() if a["end"] >= 0
        ), where

        user = "ann" if content.get("labeler") == "ann" else UNKNOWN_EDITOR.user
        editors = {entry.editor for entry in [*document.runs(), *document.annotations()]}
        assert all(e.user == user and e.legacy and not e.is_agent for e in editors), where
        # the same file always converts to the same bytes, and they read back unchanged
        text = encode_jsonl(document)
        assert encode_jsonl(from_v1(content)[0]) == text
        read_back = to_v1(decode_jsonl(text), identity_masks=pose.masks)
        # format 2 has no place for frames past the last one
        assert _comparable(read_back.pop("annotations", [])) == _comparable(
            converted.pop("annotations", [])
        ), where
        assert read_back == converted, where
