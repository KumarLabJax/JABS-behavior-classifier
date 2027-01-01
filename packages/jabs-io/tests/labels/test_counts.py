"""Tests for labeled frame and bout counts per identity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from jabs.io.labels import (
    TRAINING_FILTER,
    Bout,
    Editor,
    LabelDocument,
    LabelFilter,
    LabelValue,
    TrackLabelCounts,
    bout_counts,
    count_document,
    count_v1_blocks,
    count_v1_document,
)

B = LabelValue.BEHAVIOR
NB = LabelValue.NOT_BEHAVIOR

CLAUDE = "claude-code/claude-opus-5-5"
ALICE = Editor("alice")
BOB = Editor("bob")
AGENT = Editor.agent_for(agent=CLAUDE, user="alice")

NUM_FRAMES = 100


def _block(start: int, end: int, present: bool = True) -> dict[str, Any]:
    """Return a format 1 label block."""
    return {"start": start, "end": end, "present": present}


@pytest.fixture
def document() -> LabelDocument:
    """A document with grooming labels on identities 0, 1 and 2, and rearing on identity 0.

    Identity 0: behavior 10-19 alice and 20-24 by the agent (one bout of two editors),
    not-behavior 40-49 bob. Identity 1: behavior 0-4 by the agent only. Identity 2: a
    behavior label 60-69 by alice that bob cleared, leaving only a marker.
    """
    document = LabelDocument.new("v.mp4", NUM_FRAMES)
    document.set_label("grooming", 0, 10, 19, B, ALICE)
    document.set_label("grooming", 0, 20, 24, B, AGENT)
    document.set_label("grooming", 0, 40, 49, NB, BOB)
    document.set_label("grooming", 1, 0, 4, B, AGENT)
    document.set_label("grooming", 2, 60, 69, B, ALICE)
    document.clear("grooming", 2, 60, 69, BOB)
    document.set_label("rearing", 0, 80, 89, B, BOB)
    return document


# ---- TrackLabelCounts -------------------------------------------------------------------


def test_track_label_counts_as_dict_uses_the_project_keys() -> None:
    """as_dict returns the four keys Project.load_counts has always used."""
    counts = TrackLabelCounts((1, 2), (3, 4), (5, 6), (7, 8))

    assert counts.as_dict() == {
        "fragmented_frame_counts": (1, 2),
        "fragmented_bout_counts": (3, 4),
        "unfragmented_frame_counts": (5, 6),
        "unfragmented_bout_counts": (7, 8),
    }


def test_track_label_counts_list_round_trip() -> None:
    """to_list and from_list keep the eight counts in order."""
    counts = TrackLabelCounts((1, 2), (3, 4), (5, 6), (7, 8))

    assert counts.to_list() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert TrackLabelCounts.from_list(counts.to_list()) == counts


def test_track_label_counts_from_list_converts_numbers() -> None:
    """from_list accepts numpy integers and numeric strings, as a JSON cache may hold."""
    counts = TrackLabelCounts.from_list([np.int64(1), "2", 3, 4, 5, 6, 7, 8])

    assert counts.fragmented_frames == (1, 2)
    assert all(type(n) is int for n in counts.to_list())


@pytest.mark.parametrize("values", [[], [1] * 7, [1] * 9], ids=["empty", "seven", "nine"])
def test_track_label_counts_from_list_needs_eight_values(values: list[int]) -> None:
    """A list that is not eight counts is refused."""
    with pytest.raises(ValueError, match="eight"):
        TrackLabelCounts.from_list(values)


# ---- bout_counts ------------------------------------------------------------------------


def test_bout_counts() -> None:
    """Frames and bouts are counted separately for behavior and not behavior."""
    editors = frozenset({ALICE})
    bouts = [
        Bout("grooming", 0, 0, 9, B, editors),
        Bout("grooming", 0, 20, 24, B, editors),
        Bout("grooming", 0, 30, 32, NB, editors),
    ]

    assert bout_counts(bouts) == ((15, 3), (2, 1))


def test_bout_counts_of_no_bouts() -> None:
    """No bouts count as zero."""
    assert bout_counts([]) == ((0, 0), (0, 0))


# ---- count_document ---------------------------------------------------------------------


def test_count_document_without_masks(document: LabelDocument) -> None:
    """Without identity masks the fragmented counts are zero: the pose is not available."""
    counts = count_document(document, "grooming")

    assert counts == {
        0: TrackLabelCounts((0, 0), (0, 0), (15, 10), (1, 1)),
        1: TrackLabelCounts((0, 0), (0, 0), (5, 0), (1, 0)),
    }


def test_count_document_joins_runs_of_different_editors_into_one_bout(
    document: LabelDocument,
) -> None:
    """A bout spanning a person's and an agent's runs is one bout, as in format 1."""
    counts = count_document(document, "grooming")

    assert counts[0].unfragmented_frames == (15, 10)
    assert counts[0].unfragmented_bouts == (1, 1)


def test_count_document_leaves_out_cleared_frames(document: LabelDocument) -> None:
    """An identity whose only frames are cleared markers has no counts."""
    counts = count_document(document, "grooming")

    assert 2 not in counts


def test_count_document_with_full_masks_matches_unfragmented(document: LabelDocument) -> None:
    """Where the identity is present in every frame, both sets of counts agree."""
    masks = {identity: np.ones(NUM_FRAMES, dtype=bool) for identity in range(3)}

    counts = count_document(document, "grooming", identity_masks=masks)

    for identity_counts in counts.values():
        assert identity_counts.fragmented_frames == identity_counts.unfragmented_frames
        assert identity_counts.fragmented_bouts == identity_counts.unfragmented_bouts


def test_count_document_fragments_bouts_where_the_identity_is_missing(
    document: LabelDocument,
) -> None:
    """A frame where the identity is missing splits its bout and is not counted."""
    mask = np.ones(NUM_FRAMES, dtype=bool)
    mask[15] = False
    mask[40:50] = False

    counts = count_document(document, "grooming", identity_masks={0: mask})

    assert counts[0] == TrackLabelCounts((14, 0), (2, 0), (15, 10), (1, 1))


def test_count_document_identity_without_a_mask_has_zero_fragmented_counts(
    document: LabelDocument,
) -> None:
    """An identity missing from the masks has fragmented counts of zero."""
    masks = {0: np.ones(NUM_FRAMES, dtype=bool)}

    counts = count_document(document, "grooming", identity_masks=masks)

    assert counts[0].fragmented_frames == (15, 10)
    assert counts[1].fragmented_frames == (0, 0)
    assert counts[1].unfragmented_frames == (5, 0)


def test_count_document_identity_masked_out_everywhere_is_still_counted(
    document: LabelDocument,
) -> None:
    """Labels on frames without the identity still count as labels, unfragmented."""
    masks = {1: np.zeros(NUM_FRAMES, dtype=bool)}

    counts = count_document(document, "grooming", identity_masks=masks)

    assert counts[1] == TrackLabelCounts((0, 0), (0, 0), (5, 0), (1, 0))


def test_count_document_training_filter_leaves_out_unconfirmed_ai_labels(
    document: LabelDocument,
) -> None:
    """With the training filter, agent labels are not counted, and the bout shrinks."""
    masks = {identity: np.ones(NUM_FRAMES, dtype=bool) for identity in range(3)}

    counts = count_document(
        document, "grooming", identity_masks=masks, label_filter=TRAINING_FILTER
    )

    assert counts == {0: TrackLabelCounts((10, 10), (1, 1), (10, 10), (1, 1))}


def test_count_document_counts_a_confirmed_proposal_for_training(
    document: LabelDocument,
) -> None:
    """Once a person confirms an agent's proposal, the training filter counts it."""
    document.confirm("grooming", 1, 0, 4, ALICE)

    counts = count_document(document, "grooming", label_filter=TRAINING_FILTER)

    assert counts[1].unfragmented_frames == (5, 0)


def test_count_document_with_a_filter_selecting_one_person(document: LabelDocument) -> None:
    """A filter for one person counts only that person's labels, and agents' made for them."""
    counts = count_document(document, "grooming", label_filter=LabelFilter(users={"bob"}))

    assert counts == {0: TrackLabelCounts((0, 0), (0, 0), (0, 10), (0, 1))}


def test_count_document_of_another_behavior(document: LabelDocument) -> None:
    """Counts are per behavior; a behavior without labels has none."""
    assert count_document(document, "rearing") == {
        0: TrackLabelCounts((0, 0), (0, 0), (10, 0), (1, 0))
    }
    assert count_document(document, "walking") == {}


def test_count_document_refuses_a_mask_of_the_wrong_length(document: LabelDocument) -> None:
    """A mask must have one value per frame."""
    with pytest.raises(ValueError, match="mask"):
        count_document(document, "grooming", identity_masks={0: np.ones(5, dtype=bool)})


# ---- format 1 -----------------------------------------------------------------------------


def test_count_v1_blocks() -> None:
    """Format 1 blocks are counted by frames and bouts, behavior and not."""
    blocks = {
        "grooming": [_block(0, 9), _block(20, 24), _block(30, 32, present=False)],
        "rearing": [_block(50, 59)],
    }

    assert count_v1_blocks(blocks, "grooming") == ((15, 3), (2, 1))
    assert count_v1_blocks(blocks, "walking") == ((0, 0), (0, 0))


def test_count_v1_blocks_skips_blocks_it_cannot_count() -> None:
    """A block that is not an object, or is reversed, is skipped."""
    blocks = {"grooming": [_block(0, 9), "not a block", _block(20, 10)]}

    assert count_v1_blocks(blocks, "grooming") == ((10, 0), (1, 0))


def test_count_v1_document_reads_both_block_lists() -> None:
    """Fragmented counts come from labels, unfragmented from unfragmented_labels."""
    document = {
        "file": "v.mp4",
        "num_frames": NUM_FRAMES,
        "labels": {"0": {"grooming": [_block(10, 14), _block(16, 19)]}},
        "unfragmented_labels": {"0": {"grooming": [_block(10, 19)]}},
    }

    assert count_v1_document(document, "grooming") == {
        0: TrackLabelCounts((9, 0), (2, 0), (10, 0), (1, 0))
    }


def test_count_v1_document_without_unfragmented_labels() -> None:
    """A file older than unfragmented_labels has the same counts for both."""
    document = {"labels": {"1": {"grooming": [_block(0, 4, present=False)]}}}

    assert count_v1_document(document, "grooming") == {
        1: TrackLabelCounts((0, 5), (0, 1), (0, 5), (0, 1))
    }


def test_count_v1_document_lists_every_identity_in_the_file() -> None:
    """Every readable identity in the file is listed, with zeros where it lacks the behavior."""
    document = {
        "labels": {"0": {"grooming": [_block(0, 4)]}, "1": {"rearing": [_block(0, 4)]}},
        "unfragmented_labels": {
            "0": {"grooming": [_block(0, 4)]},
            "1": {"rearing": [_block(0, 4)]},
            "not-an-identity": {"grooming": [_block(0, 4)]},
        },
    }

    counts = count_v1_document(document, "grooming")

    assert counts == {
        0: TrackLabelCounts((5, 0), (1, 0), (5, 0), (1, 0)),
        1: TrackLabelCounts((0, 0), (0, 0), (0, 0), (0, 0)),
    }


def test_count_v1_document_of_an_empty_document() -> None:
    """A document with no label sections has no counts."""
    assert count_v1_document({"labels": None, "unfragmented_labels": None}, "grooming") == {}
    assert count_v1_document({}, "grooming") == {}


def test_counts_leave_out_what_the_conversion_drops() -> None:
    """Otherwise the counts promise labels that training does not get."""
    blocks = [_block(0, 0), _block(5, 4), _block(9, 3)]
    v1 = {"labels": {"0": {"g": blocks}, "-1": {"g": blocks}, "mouse": {"g": blocks}}}
    counts = count_v1_document(v1, "g")
    assert list(counts) == [0]
    assert counts[0].unfragmented_frames == (1, 0)
    assert counts[0].unfragmented_bouts == (1, 0)
    assert count_v1_document({"labels": {"0": {"a\nb": blocks}}}, "a\nb") == {}
