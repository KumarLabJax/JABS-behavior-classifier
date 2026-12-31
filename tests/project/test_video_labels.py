import unittest
from unittest.mock import MagicMock

import numpy as np
import pytest

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.io.labels import Editor, TimelineAnnotation
from jabs.project import TimelineAnnotations, VideoLabels
from jabs.project.project_merge import MergeStrategy
from jabs.project.video_labels import SERIALIZED_VERSION

mock_pose_est = MagicMock()
mock_pose_est.identity_mask.return_value = np.full(100, 1, dtype=bool)
mock_pose_est.num_frames = 100
mock_pose_est.external_identities = None


class TestVideoLabels(unittest.TestCase):
    """test project.video_labels.VideoLabels"""

    def test_getting_new_track(self):
        """a new track covers every frame of the video and starts with no labels"""
        labels = VideoLabels("filename.avi", 100)
        track = labels.get_track_labels("0", "behavior name")

        self.assertEqual(len(track.get_labels()), 100)
        for i in range(100):
            self.assertEqual(track.get_frame_label(i), track.Label.NONE)

    def test_identity_must_be_string(self):
        """Test that identity must be a string."""
        labels = VideoLabels("filename.avi", 100)

        with self.assertRaises(ValueError):
            _ = labels.get_track_labels(1, "behavior name")

    def test_load_from_dict(self):
        """Test creating new VideoLabels object from dict representation."""
        video_label_dict = {
            "version": SERIALIZED_VERSION,
            "file": "filename.avi",
            "num_frames": 100,
            "labels": {"0": {"behavior name": [{"start": 25, "end": 50, "present": True}]}},
            "unfragmented_labels": {
                "0": {"behavior name": [{"start": 25, "end": 50, "present": True}]}
            },
            "metadata": {
                "project": {},
                "video": {},
            },
        }

        # create a VideoLabels object from a dict representation
        labels = VideoLabels.load(video_label_dict)

        # check some values of a label track
        track = labels.get_track_labels("0", "behavior name")
        self.assertEqual(track.get_frame_label(25), track.Label.BEHAVIOR)
        self.assertEqual(track.get_frame_label(24), track.Label.NONE)
        self.assertEqual(track.get_frame_label(51), track.Label.NONE)

        # make sure exported dict is the same as the one we used to create it
        self.assertDictEqual(labels.as_dict(mock_pose_est), video_label_dict)

    def test_iter_identity_behavior_labels(self):
        """Iterating labels should yield each identity/behavior track exactly once."""
        labels = VideoLabels("filename.avi", 100)
        walk_track = labels.get_track_labels("0", "Walk")
        groom_track = labels.get_track_labels("1", "Groom")

        entries = {
            (identity, behavior): track
            for identity, behavior, track in labels.iter_identity_behavior_labels()
        }

        self.assertEqual(set(entries), {("0", "Walk"), ("1", "Groom")})
        self.assertIs(entries[("0", "Walk")], walk_track)
        self.assertIs(entries[("1", "Groom")], groom_track)

    def test_label_fragmentation_with_identity_gaps(self):
        """test that label blocks are fragmented when there are identity gaps"""
        # Create a mask with a gap in the interval 100-200
        identity_mask = np.full(1000, True, dtype=bool)
        identity_mask[150:160] = False  # gap from 150 to 159

        mock_pose = MagicMock()
        mock_pose.identity_mask.return_value = identity_mask
        mock_pose.num_frames = 1000

        labels = VideoLabels("test.avi", 1000)
        walking_labels = labels.get_track_labels("0", "Walking")
        walking_labels.label_behavior(100, 200)

        labels_dict = labels.as_dict(mock_pose)
        label_blocks = labels_dict["labels"]["0"]

        # Should be two blocks: 100-149 and 160-200
        expected_blocks = [
            {"start": 100, "end": 149, "present": True},
            {"start": 160, "end": 200, "present": True},
        ]
        self.assertEqual(label_blocks["Walking"], expected_blocks)

    def test_unfragmented_labels_not_split_by_identity_gaps(self):
        """test that unfragmented_labels are not fragmented by identity gaps"""
        identity_mask = np.full(1000, True, dtype=bool)
        identity_mask[150:160] = False  # gap from 150 to 159

        mock_pose = MagicMock()
        mock_pose.identity_mask.return_value = identity_mask
        mock_pose.num_frames = 1000

        labels = VideoLabels("test.avi", 1000)
        walking_labels = labels.get_track_labels("0", "Walking")
        walking_labels.label_behavior(100, 200)

        labels_dict = labels.as_dict(mock_pose)
        unfragmented_blocks = labels_dict["unfragmented_labels"]["0"]["Walking"]

        # Should be a single block: 100-200
        expected_unfragmented = [
            {"start": 100, "end": 200, "present": True},
        ]
        self.assertEqual(unfragmented_blocks, expected_unfragmented)

    def test_rename_behavior(self):
        """renaming a behavior should update both labels and unfragmented_labels"""
        labels = VideoLabels("filename.avi", 100)

        # Create an initial behavior with one block
        track = labels.get_track_labels("0", "Walk")
        track.label_behavior(10, 20)

        # Sanity check before rename
        d_before = labels.as_dict(mock_pose_est)
        self.assertIn("Walk", d_before["labels"]["0"])  # old name present
        self.assertIn("Walk", d_before["unfragmented_labels"]["0"])  # old name present

        # Rename the behavior
        labels.rename_behavior("Walk", "Walking")

        # After rename, old key should be gone and new key present in both structures
        d_after = labels.as_dict(mock_pose_est)
        self.assertNotIn("Walk", d_after["labels"]["0"])  # old name removed
        self.assertNotIn("Walk", d_after["unfragmented_labels"]["0"])  # old name removed
        self.assertIn("Walking", d_after["labels"]["0"])  # new name present
        self.assertIn("Walking", d_after["unfragmented_labels"]["0"])  # new name present

        # Ensure the intervals were preserved under the new name
        self.assertEqual(
            d_before["labels"]["0"]["Walk"],
            d_after["labels"]["0"]["Walking"],
        )
        self.assertEqual(
            d_before["unfragmented_labels"]["0"]["Walk"],
            d_after["unfragmented_labels"]["0"]["Walking"],
        )

    def test_rename_behavior_missing_old_name_is_a_no_op(self):
        """renaming a behavior an identity has no labels for should leave it untouched"""
        labels = VideoLabels("filename.avi", 100)
        track = labels.get_track_labels("0", "Walk")
        track.label_behavior(10, 20)

        labels.rename_behavior("Groom", "Grooming")

        behaviors = {behavior for _, behavior, _ in labels.iter_identity_behavior_labels()}
        self.assertEqual(behaviors, {"Walk"})

    def test_rename_behavior_raises_if_new_name_exists(self):
        """renaming onto a behavior name that already has labels should raise"""
        labels = VideoLabels("filename.avi", 100)
        labels.get_track_labels("0", "Walk").label_behavior(0, 5)
        labels.get_track_labels("0", "Walking").label_behavior(10, 15)

        with self.assertRaises(KeyError):
            labels.rename_behavior("Walk", "Walking")

    def test_rename_behavior_with_only_new_name_counts_as_renamed(self):
        """labels only under the new name are left alone, so a rename can be run again"""
        labels = VideoLabels("filename.avi", 100)
        labels.get_track_labels("0", "Walking").label_behavior(10, 15)

        labels.rename_behavior("Walk", "Walking")

        self.assertEqual(labels.get_track_labels("0", "Walking").get_frame_label(12), 1)


def _annotation_label_dict() -> dict:
    """Return a serialized VideoLabels dict containing one timeline annotation."""
    return {
        "version": SERIALIZED_VERSION,
        "file": "filename.avi",
        "num_frames": 100,
        "labels": {},
        "unfragmented_labels": {},
        "metadata": {"project": {}, "video": {}},
        "annotations": [
            {"start": 10, "end": 20, "tag": "tag1", "color": "#FF0000", "identity": 0}
        ],
    }


def test_load_annotations_without_pose() -> None:
    """Loading timeline annotations without a pose file falls back to the identity index."""
    labels = VideoLabels.load(_annotation_label_dict())

    annotations = labels.timeline_annotations
    assert len(annotations) == 1
    interval = next(iter(annotations[10:21]))
    assert interval.data["identity"] == 0
    assert interval.data["display_identity"] == "0"


def test_load_annotations_with_pose_uses_display_identity() -> None:
    """A pose file supplies the display identity for a timeline annotation."""
    pose = MagicMock()
    pose.identity_index_to_display.return_value = "mouse-A"

    labels = VideoLabels.load(_annotation_label_dict(), pose)

    interval = next(iter(labels.timeline_annotations[10:21]))
    assert interval.data["display_identity"] == "mouse-A"
    pose.identity_index_to_display.assert_called_once_with(0)


# ---------------------------------------------------------------------------
# build_multiclass_label_array
# ---------------------------------------------------------------------------

N_FRAMES = 100


@pytest.fixture()
def empty_video_labels() -> VideoLabels:
    """Return a fresh VideoLabels with no annotations."""
    return VideoLabels("test.avi", N_FRAMES)


def test_multiclass_all_unlabeled(empty_video_labels):
    """All frames are 0 when no labels have been applied."""
    result = empty_video_labels.build_multiclass_label_array("0", ["walk", "groom"])
    assert result.shape == (N_FRAMES,)
    assert (result == 0).all()


def test_multiclass_none_label_maps_to_index_1(empty_video_labels):
    """BEHAVIOR on the None track should produce class index 1."""
    track = empty_video_labels.get_track_labels("0", MULTICLASS_NONE_BEHAVIOR)
    track.label_behavior(10, 20)
    result = empty_video_labels.build_multiclass_label_array("0", ["walk", "groom"])
    assert (result[10:21] == 1).all()
    assert (result[:10] == 0).all()
    assert (result[21:] == 0).all()


def test_multiclass_behavior_maps_to_offset_index(empty_video_labels):
    """Behaviors start at index 2 because 0=unlabeled and 1=None are reserved."""
    walk_track = empty_video_labels.get_track_labels("0", "walk")
    walk_track.label_behavior(30, 40)
    groom_track = empty_video_labels.get_track_labels("0", "groom")
    groom_track.label_behavior(60, 70)
    result = empty_video_labels.build_multiclass_label_array("0", ["walk", "groom"])
    assert (result[30:41] == 2).all()
    assert (result[60:71] == 3).all()
    assert (result[:30] == 0).all()


def test_multiclass_only_behavior_frames_labeled(empty_video_labels):
    """NOT_BEHAVIOR frames are treated as unlabeled (class index 0)."""
    track = empty_video_labels.get_track_labels("0", "walk")
    track.label_not_behavior(0, 49)
    track.label_behavior(50, 59)
    result = empty_video_labels.build_multiclass_label_array("0", ["walk"])
    assert (result[:50] == 0).all()
    assert (result[50:60] == 2).all()


def test_multiclass_identity_with_no_labels(empty_video_labels):
    """An identity with no tracks returns an all-zero array, even if another identity has labels."""
    empty_video_labels.get_track_labels("0", "walk").label_behavior(10, 20)
    result = empty_video_labels.build_multiclass_label_array("1", ["walk", "groom"])
    assert (result == 0).all()


def test_multiclass_behavior_not_in_list_ignored(empty_video_labels):
    """A labeled behavior absent from behavior_names contributes nothing."""
    track = empty_video_labels.get_track_labels("0", "rear")
    track.label_behavior(5, 15)
    result = empty_video_labels.build_multiclass_label_array("0", ["walk", "groom"])
    assert (result == 0).all()


def test_multiclass_dtype_is_int16(empty_video_labels):
    """Return dtype is int16 regardless of input."""
    result = empty_video_labels.build_multiclass_label_array("0", [])
    assert result.dtype == np.int16


def test_multiclass_reserved_name_raises(empty_video_labels):
    """Passing the reserved MULTICLASS_NONE_BEHAVIOR name raises ValueError."""
    with pytest.raises(ValueError, match="reserved"):
        empty_video_labels.build_multiclass_label_array("0", [MULTICLASS_NONE_BEHAVIOR])


def test_multiclass_duplicate_names_raises(empty_video_labels):
    """Duplicate entries in behavior_names raises ValueError."""
    with pytest.raises(ValueError, match="duplicate"):
        empty_video_labels.build_multiclass_label_array("0", ["walk", "walk"])


def test_video_labels_merge_merges_timeline_annotations_and_keeps_extras() -> None:
    """VideoLabels.merge() combines behavior tracks and timeline annotations."""
    dest = VideoLabels("v.avi", 100)
    dest.get_track_labels("0", "walk").label_behavior(10, 15)
    dest.add_annotation(
        TimelineAnnotations.Annotation(
            start=5,
            end=6,
            tag="note",
            color="#111111",
            description="dest note",
            id="id-1",
            extras={"author": "dest"},
        )
    )

    src = VideoLabels("v.avi", 100)
    src.get_track_labels("0", "walk").label_behavior(30, 35)
    src.add_annotation(
        TimelineAnnotations.Annotation(
            start=5,
            end=6,
            tag="note",
            color="#222222",
            description="src conflict",
            id="id-1",
        )
    )
    src.add_annotation(
        TimelineAnnotations.Annotation(
            start=5,
            end=6,
            tag="note",
            color="#333333",
            description="src distinct id",
            id="id-2",
            extras={"author": "src"},
        )
    )

    dest.merge(src, MergeStrategy.BEHAVIOR_WINS)

    assert dest.get_track_labels("0", "walk").get_frame_label(12) == 1
    assert dest.get_track_labels("0", "walk").get_frame_label(32) == 1
    by_id = {entry["id"]: entry for entry in dest.timeline_annotations.serialize()}
    assert set(by_id) == {"id-1", "id-2"}
    assert by_id["id-1"]["description"] == "dest note"
    assert by_id["id-2"]["author"] == "src"


def test_merging_a_copy_of_a_project_does_not_repeat_its_annotations() -> None:
    """Format 1 files hold annotations without an id, and one copy's was edited since."""

    def labels(description: str) -> VideoLabels:
        entry = {"start": 5, "end": 8, "tag": "note", "color": "#FF0000", "identity": 0}
        block = {"start": 1, "end": 4, "present": True}
        return VideoLabels.load(
            {
                "file": "v.avi",
                "num_frames": 100,
                "unfragmented_labels": {"0": {"walk": [block]}},
                "annotations": [{**entry, "description": description}],
            }
        )

    destination = labels("mine")

    destination.merge(labels("theirs"), MergeStrategy.DESTINATION_WINS)

    assert [a.description for a in destination.document.annotations()] == ["mine"]
    assert len(destination.timeline_annotations) == 1


def test_video_labels_merge_failure_leaves_timeline_annotations_unchanged() -> None:
    """A track-merge ValueError aborts before mutating destination timeline annotations."""
    dest = VideoLabels("v.avi", 100)
    dest.get_track_labels("0", "walk").label_behavior(0, 5)
    dest.add_annotation(TimelineAnnotations.Annotation(start=1, end=2, tag="dest", color="#000"))

    src = VideoLabels("v.avi", 50)
    src.get_track_labels("0", "walk").label_behavior(0, 5)
    src.add_annotation(TimelineAnnotations.Annotation(start=10, end=12, tag="src", color="#fff"))

    with pytest.raises(ValueError, match="different sizes"):
        dest.merge(src, MergeStrategy.BEHAVIOR_WINS)

    assert [entry["tag"] for entry in dest.timeline_annotations.serialize()] == ["dest"]


@pytest.mark.parametrize(
    ("source_frames", "source_has_labels"),
    [(100, True), (100, False), (120, False)],
    ids=["labels", "annotations-only", "another-length"],
)
def test_merge_keeps_who_made_each_annotation(source_frames: int, source_has_labels: bool) -> None:
    """Whoever runs a merge does not become the author of what it copies."""
    alice, bob = Editor("alice"), Editor("bob")
    agent = Editor("bob", agent="claude-code/claude-opus-5-5")
    destination = VideoLabels("v.avi", 100, editor=alice)
    destination.get_track_labels("0", "walk").label_behavior(10, 15)
    source = VideoLabels("v.avi", source_frames, editor=bob)
    if source_has_labels:
        source.get_track_labels("0", "walk").label_behavior(30, 35)
    for annotation_id, end, editor in (("by-bob", 8, bob), ("by-agent", source_frames - 1, agent)):
        source.document.upsert_annotation(
            TimelineAnnotation(annotation_id, 5, end, "note", "#FF0000"), editor
        )
    source.replace_document(source._document)
    source.document.set_editor_id("bob", "0b6c2f9e-5f0e-4a7c-9a39-2f1b4c8f2d11")

    destination.merge(source, MergeStrategy.DESTINATION_WINS)

    assert destination.document.editor_ids == source.document.editor_ids
    merged = {a.id: (a.end, a.editor) for a in destination.document.annotations()}
    assert merged == {"by-bob": (8, bob), "by-agent": (99, agent)}
