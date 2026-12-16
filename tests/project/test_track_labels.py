import unittest

import numpy as np
import pytest

from jabs.project.project_merge import MergeStrategy
from jabs.project.track_labels import TrackLabels


class TestTrackLabels(unittest.TestCase):
    """test project.track_labels.TrackLabels"""

    def test_create(self):
        """test initializing new TrackLabels

        ensures all frames initialized to no label
        """
        labels = TrackLabels(100)
        self.assertEqual(len(labels.get_labels()), 100)
        for i in range(100):
            self.assertEqual(labels.get_frame_label(i), labels.Label.NONE)

    def test_add_behavior_label(self):
        """test adding a label for a positive observation of the behavior"""
        labels = TrackLabels(1000)
        labels.label_behavior(50, 100)

        # the end frame is inclusive
        for i in range(50, 101):
            self.assertEqual(labels.get_frame_label(i), labels.Label.BEHAVIOR)

        # test before and after the block we labeled to make sure it is
        # still unlabeled
        self.assertEqual(labels.get_frame_label(49), labels.Label.NONE)
        self.assertEqual(labels.get_frame_label(101), labels.Label.NONE)

    def test_add_not_behavior_label(self):
        """test adding a label for a confirmed absence of the behavior"""
        labels = TrackLabels(1000)
        labels.label_not_behavior(50, 100)

        # the end frame is inclusive
        for i in range(50, 101):
            self.assertEqual(labels.get_frame_label(i), labels.Label.NOT_BEHAVIOR)

        # frames before and after the block we labeled are still unlabeled
        self.assertEqual(labels.get_frame_label(49), labels.Label.NONE)
        self.assertEqual(labels.get_frame_label(101), labels.Label.NONE)

    def test_clear_labels(self):
        """test clearing labels"""
        labels = TrackLabels(100)

        # apply some labels so we can clear them
        labels.label_behavior(10, 40)

        # clear part of the labels we just set, [15, 30] inclusive
        labels.clear_labels(15, 30)

        # frames in the cleared range, including its end frame, no longer have labels
        for i in range(15, 31):
            self.assertEqual(labels.get_frame_label(i), labels.Label.NONE)

        # frames on either side of the cleared range keep their labels
        for i in [*range(10, 15), *range(31, 41)]:
            self.assertEqual(labels.get_frame_label(i), labels.Label.BEHAVIOR)

    def test_export_behavior_blocks(self):
        """test exporting to list of label block dicts"""
        labels = TrackLabels(1000)
        labels.label_behavior(50, 100)
        labels.label_behavior(195, 205)
        labels.label_not_behavior(215, 250)
        labels.label_behavior(300, 325)

        expected_blocks = [
            {"start": 50, "end": 100, "present": True},
            {"start": 195, "end": 205, "present": True},
            {"start": 215, "end": 250, "present": False},
            {"start": 300, "end": 325, "present": True},
        ]

        self.assertListEqual(labels.get_blocks(), expected_blocks)

    def test_export_behavior_block_slice(self):
        """test exporting to list of label block dicts"""
        labels = TrackLabels(1000)
        labels.label_behavior(0, 100)
        labels.label_behavior(250, 500)

        expected_blocks = [{"start": 0, "end": 25, "present": True}]
        self.assertListEqual(labels.get_slice_blocks(0, 25), expected_blocks)

        # block frame numbers are relative to the slice start, and the slice end is inclusive
        expected_blocks = [
            {"start": 0, "end": 20, "present": True},
            {"start": 170, "end": 190, "present": True},
        ]
        self.assertListEqual(labels.get_slice_blocks(80, 270), expected_blocks)

    def test_labeling_single_frame(self):
        """test labeling a single frame"""
        labels = TrackLabels(100)
        labels.label_behavior(25, 25)

        # make sure exactly one frame was labeled
        self.assertEqual(labels.get_frame_label(24), labels.Label.NONE)
        self.assertEqual(labels.get_frame_label(25), labels.Label.BEHAVIOR)
        self.assertEqual(labels.get_frame_label(26), labels.Label.NONE)

        # make sure the block is exported properly
        exported_blocks = labels.get_blocks()
        self.assertEqual(len(exported_blocks), 1)
        self.assertDictEqual({"start": 25, "end": 25, "present": True}, exported_blocks[0])

    def test_label_with_mask(self):
        """test labeling with a mask"""
        labels = TrackLabels(10)
        # labels should only get applied where mask value is 1
        mask = np.asarray([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        labels.label_behavior(0, 9, mask=mask)

        # make sure locations with mask 0 were not labeled
        expected_val = np.full(10, labels.Label.NONE.value, dtype="int")
        expected_val[5:10] = labels.Label.BEHAVIOR
        self.assertListEqual(list(expected_val), list(labels.get_labels()))


def _labelled_track(num_frames: int = 6) -> TrackLabels:
    """Return a track with the first half behavior and the second half not-behavior."""
    track = TrackLabels(num_frames)
    track.label_behavior(0, num_frames // 2 - 1)
    track.label_not_behavior(num_frames // 2, num_frames - 1)
    return track


def test_labels_masked_to_identity_clears_absent_frames() -> None:
    """Frames the identity is missing from cannot carry a label."""
    track = _labelled_track(6)
    identity_mask = np.array([1, 1, 0, 0, 1, 1])

    masked = track.labels_masked_to_identity(identity_mask)

    assert masked.tolist() == [
        TrackLabels.Label.BEHAVIOR,
        TrackLabels.Label.BEHAVIOR,
        TrackLabels.Label.NONE,
        TrackLabels.Label.NONE,
        TrackLabels.Label.NOT_BEHAVIOR,
        TrackLabels.Label.NOT_BEHAVIOR,
    ]


def test_labels_masked_to_identity_does_not_mutate_the_stored_labels() -> None:
    """The result is a copy, so callers cannot clear the stored labels by accident.

    ``get_labels()`` returns the underlying array by reference, so masking in
    place through it used to rewrite the annotations the caller was reading.
    """
    track = _labelled_track(6)
    before = track.get_labels().copy()

    masked = track.labels_masked_to_identity(np.zeros(6, dtype=bool))

    assert masked.tolist() == [TrackLabels.Label.NONE] * 6
    assert track.get_labels().tolist() == before.tolist()
    assert masked is not track.get_labels()


def test_labels_masked_to_identity_accepts_an_integer_mask() -> None:
    """``PoseLike.identity_mask`` yields integers, not booleans."""
    track = _labelled_track(4)
    as_int = track.labels_masked_to_identity(np.array([1, 0, 1, 0], dtype=np.int64))
    as_bool = track.labels_masked_to_identity(np.array([True, False, True, False]))

    assert as_int.tolist() == as_bool.tolist()


def test_labels_masked_to_identity_leaves_a_fully_present_identity_alone() -> None:
    """An identity present in every frame keeps all of its labels."""
    track = _labelled_track(6)

    masked = track.labels_masked_to_identity(np.ones(6, dtype=bool))

    assert masked.tolist() == track.get_labels().tolist()


def test_get_blocks_without_a_mask_returns_what_the_user_labeled() -> None:
    """With no mask the blocks are the stored labels, unsplit."""
    track = TrackLabels(6)
    track.label_behavior(1, 4)

    assert track.get_blocks() == [{"start": 1, "end": 4, "present": True}]


def test_get_blocks_splits_a_block_where_the_identity_is_absent() -> None:
    """A labeled run is broken up by the frames the identity is missing from."""
    track = TrackLabels(6)
    track.label_behavior(0, 5)
    identity_mask = np.array([1, 1, 0, 0, 1, 1])

    assert track.get_blocks(mask=identity_mask) == [
        {"start": 0, "end": 1, "present": True},
        {"start": 4, "end": 5, "present": True},
    ]


def test_get_blocks_applies_the_same_rule_as_labels_masked_to_identity() -> None:
    """The masked blocks are the blocks of the masked label array, not a second rule."""
    track = _labelled_track(6)
    identity_mask = np.array([1, 0, 1, 1, 0, 1])

    expected = TrackLabels._array_to_blocks(track.labels_masked_to_identity(identity_mask))

    assert track.get_blocks(mask=identity_mask) == expected


def test_get_blocks_does_not_mutate_the_stored_labels() -> None:
    """Masking for export must not clear the annotations being exported."""
    track = _labelled_track(6)
    before = track.get_labels().copy()

    track.get_blocks(mask=np.zeros(6, dtype=bool))

    assert track.get_labels().tolist() == before.tolist()


def _merged(destination_label: int, source_label: int, strategy: MergeStrategy) -> int:
    """Merge one single-frame track into another and return the resulting label."""
    destination = TrackLabels(1)
    source = TrackLabels(1)
    for track, label in ((destination, destination_label), (source, source_label)):
        if label == TrackLabels.Label.BEHAVIOR:
            track.label_behavior(0, 0)
        elif label == TrackLabels.Label.NOT_BEHAVIOR:
            track.label_not_behavior(0, 0)

    destination.merge(source, strategy)
    return int(destination.get_labels()[0])


@pytest.mark.parametrize(
    "strategy",
    [
        MergeStrategy.BEHAVIOR_WINS,
        MergeStrategy.NOT_BEHAVIOR_WINS,
        MergeStrategy.DESTINATION_WINS,
    ],
    ids=["behavior_wins", "not_behavior_wins", "destination_wins"],
)
@pytest.mark.parametrize(
    "source_label",
    [TrackLabels.Label.BEHAVIOR, TrackLabels.Label.NOT_BEHAVIOR],
    ids=["source_behavior", "source_not_behavior"],
)
def test_merge_fills_unlabeled_frames_whatever_the_strategy(
    strategy: MergeStrategy, source_label: int
) -> None:
    """A frame the destination left unlabeled takes the source's label under every strategy."""
    assert _merged(TrackLabels.Label.NONE, source_label, strategy) == source_label


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (MergeStrategy.BEHAVIOR_WINS, TrackLabels.Label.BEHAVIOR),
        (MergeStrategy.NOT_BEHAVIOR_WINS, TrackLabels.Label.NOT_BEHAVIOR),
        (MergeStrategy.DESTINATION_WINS, TrackLabels.Label.BEHAVIOR),
    ],
    ids=["behavior_wins", "not_behavior_wins", "destination_wins"],
)
def test_merge_resolves_a_conflicting_frame_by_strategy(
    strategy: MergeStrategy, expected: int
) -> None:
    """A frame both tracks label is resolved by the strategy, not by merge order."""
    destination_wins_label = _merged(
        TrackLabels.Label.BEHAVIOR, TrackLabels.Label.NOT_BEHAVIOR, strategy
    )
    source_wins_label = _merged(
        TrackLabels.Label.NOT_BEHAVIOR, TrackLabels.Label.BEHAVIOR, strategy
    )

    assert destination_wins_label == expected
    if strategy is MergeStrategy.DESTINATION_WINS:
        assert source_wins_label == TrackLabels.Label.NOT_BEHAVIOR
    else:
        assert source_wins_label == expected


@pytest.mark.parametrize(
    "strategy",
    [
        MergeStrategy.BEHAVIOR_WINS,
        MergeStrategy.NOT_BEHAVIOR_WINS,
        MergeStrategy.DESTINATION_WINS,
    ],
    ids=["behavior_wins", "not_behavior_wins", "destination_wins"],
)
def test_merge_preserves_the_stored_label_dtype(strategy: MergeStrategy) -> None:
    """Merging must not widen the label array.

    ``labels_masked_to_identity`` is documented to return ``int8``, and the labels are
    stored as ``np.byte``. Selecting a ``Label`` member with ``np.where`` promoted the
    whole array to the platform integer type.
    """
    destination = _labelled_track(6)
    source = _labelled_track(6)

    destination.merge(source, strategy)

    assert destination.get_labels().dtype == np.dtype(np.int8)
    assert destination.labels_masked_to_identity(np.ones(6, dtype=bool)).dtype == np.dtype(np.int8)


def test_merge_rejects_tracks_of_different_lengths() -> None:
    """Two tracks of different videos cannot be merged frame by frame."""
    with pytest.raises(ValueError, match="different sizes"):
        TrackLabels(6).merge(TrackLabels(7), MergeStrategy.BEHAVIOR_WINS)


if __name__ == "__main__":
    unittest.main()
