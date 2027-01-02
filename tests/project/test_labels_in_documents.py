"""The app's labels are kept in a label document, and its label files stay as they were.

``_Plain`` does with plain arrays what JABS did before (one array for each identity and behavior),
so that the two can be compared for any sequence of edits. The files have to be the same to the
byte: projects are kept in git repositories and compared by hash.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jabs.core.enums import MergeStrategy
from jabs.io.labels import Editor, LabelRun
from jabs.project.track_labels import TrackLabels, default_editor
from jabs.project.video_labels import VideoLabels

NONE, NOT, YES = TrackLabels.Label.NONE, TrackLabels.Label.NOT_BEHAVIOR, TrackLabels.Label.BEHAVIOR
ANN, BOB = Editor("ann"), Editor("bob")
# a label document can't name the last ones, or not apart from "0" and "1"
IDENTITIES = ("0", "1", "10", "00", "+1", "-1")
BEHAVIORS = ("walk", "é", "None", "", "a\tb")


class _Pose:
    """An identity mask for each identity, and nothing else."""

    external_identities = None

    def __init__(self, rng: random.Random, num_frames: int) -> None:
        self._masks = [
            np.array([rng.random() < 0.8 for _ in range(num_frames)], dtype=bool) for _ in range(4)
        ]

    def identity_mask(self, identity: int) -> npt.NDArray[np.bool_]:
        """Return the frames an identity is on."""
        return self._masks[identity % 4]


class _Plain:
    """One array of labels for each identity and behavior, in the order they were added."""

    def __init__(self, document: dict[str, Any]) -> None:
        self.num_frames = document["num_frames"]
        self.tracks: dict[str, dict[str, npt.NDArray[np.int8]]] = {}
        for identity, by_behavior in document["unfragmented_labels"].items():
            self.tracks[identity] = {}
            for behavior, blocks in by_behavior.items():
                track = self.track(identity, behavior)
                for block in blocks:
                    track[block["start"] : block["end"] + 1] = YES if block["present"] else NOT

    def track(self, identity: str, behavior: str) -> npt.NDArray[np.int8]:
        """Return the labels of an identity and behavior, adding them if there are none."""
        tracks = self.tracks.setdefault(identity, {})
        return tracks.setdefault(behavior, np.full(self.num_frames, NONE, dtype=np.int8))

    def rename(self, old: str, new: str) -> bool:
        """Rename a behavior, unless an identity has the new name."""
        if any(new in tracks for tracks in self.tracks.values()):
            return False
        for tracks in self.tracks.values():
            if old in tracks:
                tracks[new] = tracks.pop(old)
        return True

    def merge(self, other: _Plain, strategy: MergeStrategy) -> None:
        """Take another video's labels where there are none, or where the strategy says so."""
        for identity, tracks in other.tracks.items():
            for behavior, theirs in tracks.items():
                ours = self.track(identity, behavior)
                ours[ours == NONE] = theirs[ours == NONE]
                wins = {MergeStrategy.BEHAVIOR_WINS: YES, MergeStrategy.NOT_BEHAVIOR_WINS: NOT}
                if strategy in wins:
                    ours[theirs == wins[strategy]] = wins[strategy]

    def saved(self, pose: _Pose) -> dict[str, Any]:
        """Return the two label sections of the label file."""
        sections: dict[str, Any] = {"labels": {}, "unfragmented_labels": {}}
        for identity, tracks in self.tracks.items():
            for section, mask in (
                ("labels", pose.identity_mask(int(identity))),
                ("unfragmented_labels", np.ones(self.num_frames, dtype=bool)),
            ):
                sections[section][identity] = {
                    behavior: blocks
                    for behavior, track in tracks.items()
                    if (blocks := _blocks(np.where(mask, track, NONE)))
                }
        return sections


def _blocks(labels: npt.NDArray[np.int8]) -> list[dict[str, Any]]:
    """Return the labeled blocks of an array, one frame at a time."""
    blocks: list[dict[str, Any]] = []
    for frame, label in enumerate(labels.tolist()):
        if label == NONE:
            continue
        last = blocks[-1] if blocks else None
        if last and last["end"] == frame - 1 and last["present"] == (label == YES):
            last["end"] = frame
        else:
            blocks.append({"start": frame, "end": frame, "present": label == YES})
    return blocks


def _file(rng: random.Random, num_frames: int) -> dict[str, Any]:
    """Return a random label file, with blocks that can overlap or go on past the last frame."""

    def block() -> dict[str, Any]:
        start = rng.randrange(num_frames + 2)
        end = start + rng.randrange(-1, 8)
        return {"start": start, "end": end, "present": rng.random() < 0.6}

    labels = {
        identity: {
            behavior: [block() for _ in range(rng.randrange(4))]
            for behavior in rng.sample(BEHAVIORS, rng.randrange(4))
        }
        for identity in rng.sample(IDENTITIES, rng.randrange(4))
    }
    return {"file": "v.mp4", "num_frames": num_frames, "labels": {}, "unfragmented_labels": labels}


def _edit(rng: random.Random, labels: VideoLabels, plain: _Plain) -> None:
    """Make one edit of both."""
    identity, behavior = rng.choice(IDENTITIES), rng.choice(BEHAVIORS)
    labeled = [(i, b) for i, tracks in plain.tracks.items() for b in tracks]
    if labeled and rng.random() < 0.7:
        identity, behavior = rng.choice(labeled)
    start = rng.randrange(plain.num_frames + 1)
    end = start + rng.choice((-1, 0, 3, 100))
    kind = rng.randrange(6)
    if kind == 5:
        new = rng.choice((*BEHAVIORS, "run", "c\td"))
        if plain.rename(behavior, new):
            labels.rename_behavior(behavior, new)
        else:
            with pytest.raises(KeyError, match="already exists"):
                labels.rename_behavior(behavior, new)
        return
    track, expected = labels.get_track_labels(identity, behavior), plain.track(identity, behavior)
    if kind == 0:
        track.label_behavior(start, end)
        expected[start : end + 1] = YES
    elif kind == 1:
        track.label_not_behavior(np.int64(start), np.int64(end))
        expected[start : end + 1] = NOT
    elif kind == 2:
        track.clear_labels(start, end)
        expected[start : end + 1] = NONE
    elif kind == 3 and start <= end < plain.num_frames:
        mask = np.array([rng.randrange(3) for _ in range(end - start + 1)])
        track.label_behavior(start, end, mask)
        expected[start : end + 1][mask != 0] = YES


@pytest.mark.parametrize("seed", range(4))
def test_the_label_file_is_the_same_after_any_edits(seed: int) -> None:
    """And so is everything the app reads from the labels."""
    for case in range(150):
        rng = random.Random(seed * 1_000_000 + case)
        num_frames = rng.choice((1, 12, 30))
        content, pose = _file(rng, num_frames), _Pose(rng, num_frames)
        labels, plain = VideoLabels.load(copy.deepcopy(content)), _Plain(content)
        for _ in range(rng.randrange(8)):
            _edit(rng, labels, plain)
        if rng.random() < 0.5:
            other, strategy = _file(rng, num_frames), rng.choice(list(MergeStrategy))
            source = VideoLabels.load(other)
            labels.merge(source, strategy)
            plain.merge(_Plain(other), strategy)
            assert source.as_dict(pose)["labels"] == _Plain(other).saved(pose)["labels"]

        written, expected = labels.as_dict(pose), plain.saved(pose)
        for section, by_identity in expected.items():
            # as text, which has an order
            assert json.dumps(written[section]) == json.dumps(by_identity), (seed, case)
        for identity, behavior, track in labels.iter_identity_behavior_labels():
            values = plain.track(identity, behavior)
            assert track.get_labels().dtype == np.int8
            np.testing.assert_array_equal(track.get_labels(), values)
            blocks = _blocks(values)
            behavior_bouts = sum(block["present"] for block in blocks)
            assert track.bout_count == (behavior_bouts, len(blocks) - behavior_bouts)
            assert track.get_slice_blocks(2, 9) == _blocks(values[2:10])


# ---- who made each label ---------------------------------------------------------------------


def _runs(labels: VideoLabels) -> list[tuple[str, int, int, int, int, Editor]]:
    """Return the labels that the document holds."""

    def row(run: LabelRun) -> tuple[str, int, int, int, int, Editor]:
        return run.behavior, run.identity, run.start, run.end, run.value, run.editor

    return [row(run) for run in labels._document.runs()]


def _loaded(labeler: str | None = "ann", editor: Editor = BOB) -> VideoLabels:
    """Return labels from a file, edited by bob."""
    blocks = [{"start": 0, "end": 9, "present": True}]
    labels = VideoLabels.load(
        {"file": "v.mp4", "num_frames": 20, "labels": {"0": {"walk": blocks}}, "labeler": labeler}
    )
    labels._editor = editor
    return labels


@pytest.mark.parametrize(("labeler", "name"), [("ann", "ann"), (None, "unknown"), ("", "unknown")])
def test_labels_from_a_file_are_credited_to_its_labeler(labeler: str | None, name: str) -> None:
    """Marked legacy, since the file names one person for all of them."""
    assert _runs(_loaded(labeler)) == [("walk", 0, 0, 9, YES, Editor(name, legacy=True))]


def test_an_edit_is_credited_to_the_editor() -> None:
    """Only the frames that were edited are, and labels that were cleared are gone."""
    labels = _loaded()
    track = labels.get_track_labels("0", "walk")

    track.label_not_behavior(5, 6)
    track.clear_labels(8, 9)
    labels.get_track_labels("1", "run").label_behavior(0, 1)

    old = Editor("ann", legacy=True)
    assert _runs(labels) == [
        ("run", 1, 0, 1, YES, BOB),
        ("walk", 0, 0, 4, YES, old),
        ("walk", 0, 5, 6, NOT, BOB),
        ("walk", 0, 7, 7, YES, old),
    ]


def test_a_rename_and_a_merge_keep_who_made_each_label() -> None:
    """Neither makes the one who ran it the author of every label."""
    labels, other = _loaded(), _loaded(labeler="carol")
    labels.get_track_labels("0", "walk").clear_labels(9, 9)
    other.get_track_labels("0", "walk").label_behavior(12, 14)
    labels.rename_behavior("walk", "run")
    other.rename_behavior("walk", "run")
    # also who removed one
    assert labels._document.blame("run", 0, 9).editor == BOB

    labels.merge(other, MergeStrategy.DESTINATION_WINS)

    assert _runs(labels) == [
        ("run", 0, 0, 8, YES, Editor("ann", legacy=True)),
        ("run", 0, 9, 9, YES, Editor("carol", legacy=True)),
        ("run", 0, 12, 14, YES, BOB),
    ]


def test_a_name_the_document_cannot_hold_leaves_nothing_behind_in_it() -> None:
    """The labels would be back if the old name were used again."""
    labels = _loaded()

    labels.rename_behavior("walk", "a\tb")

    assert _runs(labels) == []
    assert not labels.get_track_labels("0", "walk").get_blocks()
    assert labels.get_track_labels("0", "a\tb").get_blocks() == [
        {"start": 0, "end": 9, "present": True}
    ]


def test_labels_of_an_identity_that_is_not_a_number_are_kept() -> None:
    """Without a pose file they can be saved, as before."""
    blocks = [{"start": 0, "end": 9, "present": True}]
    content = {"mouse": {"walk": blocks}, "0": {"walk": blocks}}
    labels = VideoLabels.load({"file": "v.mp4", "num_frames": 20, "unfragmented_labels": content})

    labels.get_track_labels("mouse", "walk").clear_labels(0, 4)

    assert labels.as_dict(None)["unfragmented_labels"] == {
        "mouse": {"walk": [{"start": 5, "end": 9, "present": True}]},
        "0": {"walk": blocks},
    }


def test_the_editor_is_the_person_using_jabs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A name that is not valid must not keep them from labeling: no file has it yet."""
    monkeypatch.setenv("JABS_EDITOR", "dana")
    assert default_editor() == Editor("dana")
    labels = VideoLabels("v.mp4", 10)
    labels.get_track_labels("0", "walk").label_behavior(0, 1)
    monkeypatch.setenv("JABS_EDITOR", "a\nb")
    labels.get_track_labels("0", "walk").label_behavior(5, 6)
    assert {run[-1] for run in _runs(labels)} == {Editor("dana")}

    other = VideoLabels("v.mp4", 10)
    other.get_track_labels("0", "walk").label_behavior(0, 1)

    assert {run[-1] for run in _runs(other)} == {Editor("unknown")}


def test_labels_are_read_only_and_follow_edits() -> None:
    """A change of the array would be a label that no one made."""
    track = _loaded().get_track_labels("0", "walk")
    labels = track.get_labels()

    with pytest.raises(ValueError, match="read-only"):
        labels[0] = NONE
    track.clear_labels(0, 9)

    assert (labels == NONE).all()
