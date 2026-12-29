"""Tests for converting SLEAP tracking to a JABS pose file."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

sleap_io = pytest.importorskip("sleap_io")

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import KeypointIndex
from jabs.io.external.sleap import (
    KEYPOINT_PRESETS,
    SleapConversionError,
    convert_sleap,
    load_keypoint_mapping,
    load_track_map,
)
from jabs.io.internal.pose_file import read_component, read_manifest, read_pose_file, validate

NAMES = [keypoint.name for keypoint in KeypointIndex]
MICE_HC = ["nose1", "earL1", "earR1", "tailstart1", "tailend1"]


def _xy(node: int, frame: int, track: int) -> tuple[float, float]:
    """A coordinate that identifies its node, frame and track."""
    return 100.0 * track + 10 * node + 0.25, 300.0 + frame + 0.5 * node


def _labels(
    nodes: list[str],
    tracks: dict[str, range],
    *,
    skeleton_name: str = "Skeleton-0",
    score: float = 0.9,
) -> "sleap_io.Labels":
    """Predicted tracking with each track present over a range of frames."""
    skeleton = sleap_io.Skeleton(nodes=[sleap_io.Node(n) for n in nodes], name=skeleton_name)
    video = sleap_io.Video(filename=r"C:\data\mice.mp4", open_backend=False)
    track_objects = [sleap_io.Track(name) for name in tracks]
    frames = []
    for frame in sorted({f for span in tracks.values() for f in span}):
        instances = [
            sleap_io.PredictedInstance.from_numpy(
                np.array([_xy(n, frame, t) for n in range(len(nodes))]),
                skeleton=skeleton,
                point_scores=np.full(len(nodes), score),
                score=score,
                track=track_objects[t],
            )
            for t, span in enumerate(tracks.values())
            if frame in span
        ]
        frames.append(sleap_io.LabeledFrame(video=video, frame_idx=frame, instances=instances))
    return sleap_io.Labels(frames, videos=[video], skeletons=[skeleton], tracks=track_objects)


def _save(labels: "sleap_io.Labels", tmp_path: Path) -> Path:
    """Write labels to a ``.slp`` file and return its path."""
    path = tmp_path / "mice.slp"
    sleap_io.save_slp(labels, str(path))
    return path


def _points(path: Path) -> npt.NDArray[np.float32]:
    """Return the points of a pose file."""
    return read_component(path, "jabs.pose.points")


def test_mice_hc_round_trip(tmp_path: Path) -> None:
    """Coordinates, scores and metadata survive, and the file is valid."""
    slp = _save(_labels(MICE_HC, {"a": range(4), "b": range(4)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(
        slp,
        out,
        num_animals=2,
        frame_count=6,
        fps=40,
        cm_per_pixel=0.0526,
        frame_size=(1280, 1024),
    )

    assert validate(out, deep=True) == []
    points = _points(out)
    confidence = read_component(out, "jabs.pose.confidence")
    assert points.shape == (6, 2, 12, 2)
    for node, keypoint in enumerate(("NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_TAIL", "TIP_TAIL")):
        k = NAMES.index(keypoint)
        for track in range(2):
            expected = [_xy(node, frame, track) for frame in range(4)]
            np.testing.assert_array_equal(points[:4, track, k], np.float32(expected))
        np.testing.assert_allclose(confidence[:4, :, k], 0.9)
    assert np.isnan(points[4:]).all()
    assert not read_component(out, "jabs.pose.slot_occupied")[4:].any()
    paw = NAMES.index("LEFT_FRONT_PAW")
    assert np.isnan(points[:, :, paw]).all()
    assert not read_component(out, "jabs.pose.point_valid")[:, :, paw].any()

    video = read_manifest(out)["video"]
    assert (video["frame_count"], video["fps"], video["width"], video["height"]) == (
        6,
        40,
        1280,
        1024,
    )
    assert video["cm_per_pixel"] == 0.0526
    assert video["filename"] == "mice.mp4"
    assert report.identities == (("a",), ("b",))
    assert set(report.missing_keypoints) == set(NAMES) - set(KEYPOINT_PRESETS["mice_hc"])
    assert report.warnings == ()


def test_nodes_are_matched_by_name_not_order(tmp_path: Path) -> None:
    """A skeleton in another order, with any name, reaches the right body parts."""
    slp = _save(_labels(NAMES[::-1], {"a": range(2)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    convert_sleap(slp, out)

    for node, keypoint in enumerate(NAMES[::-1]):
        np.testing.assert_array_equal(
            _points(out)[1, 0, NAMES.index(keypoint)], np.float32(_xy(node, 1, 0))
        )


@pytest.mark.parametrize("preset", sorted(KEYPOINT_PRESETS))
def test_presets_are_detected(tmp_path: Path, preset: str) -> None:
    """Each preset is found from the node names alone."""
    mapping = KEYPOINT_PRESETS[preset]
    slp = _save(_labels(list(mapping.values()), {"a": range(1)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(slp, out)

    assert set(report.missing_keypoints) == set(NAMES) - set(mapping)
    for node, keypoint in enumerate(mapping):
        np.testing.assert_array_equal(
            _points(out)[0, 0, NAMES.index(keypoint)], np.float32(_xy(node, 0, 0))
        )


def test_negative_coordinates_are_kept(tmp_path: Path) -> None:
    """A point just outside the image does not wrap around."""
    labels = _labels(MICE_HC, {"a": range(1)})
    labels[0].instances[0].points["xy"][0] = (-3.2, 5)
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_save(labels, tmp_path), out)

    np.testing.assert_allclose(_points(out)[0, 0, 0], (-3.2, 5))


def test_scores(tmp_path: Path) -> None:
    """Scores are kept as they are; only a score of 0 removes a coordinate."""
    labels = _labels(MICE_HC, {"a": range(1)})
    labels[0].instances[0].points["score"][:4] = (1.35, 0.2, 0, 0.9)
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_save(labels, tmp_path), out)

    k = [NAMES.index(name) for name in ("NOSE", "LEFT_EAR", "RIGHT_EAR")]
    np.testing.assert_allclose(
        read_component(out, "jabs.pose.confidence")[0, 0, k], (1.35, 0.2, 0)
    )
    assert read_component(out, "jabs.pose.point_valid")[0, 0, k].tolist() == [True, False, False]
    assert np.isnan(_points(out)[0, 0, k]).any(axis=-1).tolist() == [False, False, True]


def test_user_instance_replaces_prediction(tmp_path: Path) -> None:
    """A corrected instance wins over the prediction of the same track."""
    labels = _labels(MICE_HC, {"a": range(2)})
    corrected = sleap_io.Instance.from_numpy(
        np.full((5, 2), 7.0), skeleton=labels.skeletons[0], track=labels.tracks[0]
    )
    labels[0].instances.append(corrected)
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_save(labels, tmp_path), out)

    np.testing.assert_array_equal(_points(out)[0, 0, 0], (7, 7))
    assert read_component(out, "jabs.pose.confidence")[0, 0, 0] == 1
    np.testing.assert_array_equal(_points(out)[1, 0, 0], np.float32(_xy(0, 1, 0)))


@pytest.mark.parametrize("num_animals", [None, 1])
def test_more_tracks_than_animals_is_refused(tmp_path: Path, num_animals: int | None) -> None:
    """Fragmented tracking stops with the list of tracks and writes nothing."""
    slp = _save(_labels(MICE_HC, {"a": range(5), "b": range(6, 9)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    with pytest.raises(SleapConversionError, match=r"'b': 3 frames, 6 to 8"):
        convert_sleap(slp, out, num_animals=num_animals)

    assert not out.exists()


def test_track_map_joins_and_drops_tracks(tmp_path: Path) -> None:
    """Named tracks are joined, others are dropped and recorded."""
    tracks = {"a": range(3), "b": range(8), "noise": range(1, 2), "c": range(4, 8)}
    slp = _save(_labels(MICE_HC, tracks), tmp_path)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(slp, out, track_map={"male": ["a", "c"], "female": ["b"]})

    nose = _points(out)[:, 0, 0]
    np.testing.assert_array_equal(nose[2], np.float32(_xy(0, 2, 0)))
    assert np.isnan(nose[3]).all()
    np.testing.assert_array_equal(nose[4], np.float32(_xy(0, 4, 3)))
    assert report.identities == (("a", "c"), ("b",))
    assert report.dropped_tracks == ("noise",)
    assert list(read_component(out, "jabs.identity.external_ids")) == ["male", "female"]
    entry = read_pose_file(out).provenance.history[0]
    assert "SLEAP track noise" in entry.dropped
    assert entry.extra["identity_tracks"] == [["a", "c"], ["b"]]


@pytest.mark.parametrize(
    ("track_map", "message"),
    [
        ({"m": ["a", "b"]}, "overlap"),
        ({"m": ["a"], "f": ["a"]}, "used twice"),
        ({"m": ["zzz"]}, "no track is named"),
        ({"m": []}, "no tracks"),
        ({}, "names no animals"),
    ],
)
def test_bad_track_map(tmp_path: Path, track_map: dict[str, list[str]], message: str) -> None:
    """A track map that cannot be right is refused."""
    slp = _save(_labels(MICE_HC, {"a": range(3), "b": range(3)}), tmp_path)

    with pytest.raises(SleapConversionError, match=message):
        convert_sleap(slp, tmp_path / "mice_pose.h5", track_map=track_map)


@pytest.mark.parametrize(
    ("keypoints", "message"),
    [
        (None, "no built-in keypoint mapping"),
        ({"NOZE": "head"}, "not JABS keypoints: NOZE"),
        ({"NOSE": "snout"}, "no node named snout"),
        ({"NOSE": "head", "LEFT_EAR": "head"}, "more than one keypoint: head"),
        ({"NOSE": "head", "TIP_TAIL": "wingL"}, "JABS needs 3"),
    ],
)
def test_unusable_skeleton(tmp_path: Path, keypoints: dict[str, str] | None, message: str) -> None:
    """A skeleton that cannot be mapped is refused, whatever its node count."""
    slp = _save(_labels(["head", "thorax", "abdomen", "wingL"], {"a": range(2)}), tmp_path)

    with pytest.raises(SleapConversionError, match=message):
        convert_sleap(slp, tmp_path / "mice_pose.h5", keypoints=keypoints)


def test_untracked_single_animal(tmp_path: Path) -> None:
    """One untracked instance per frame can only be one animal."""
    labels = _labels(MICE_HC, {"a": range(3)})
    for frame in labels:
        frame.instances[0].track = None
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(_save(labels, tmp_path), out)

    assert report.identities == (("untracked",),)
    assert read_manifest(out)["dimensions"]["identity"] == 1


@pytest.mark.parametrize(("cleared", "message"), [(1, "have no track"), (2, "Run tracking")])
def test_untracked_animals_are_refused(tmp_path: Path, cleared: int, message: str) -> None:
    """Untracked instances of several animals cannot be told apart."""
    labels = _labels(MICE_HC, {"a": range(3), "b": range(3)})
    for frame in labels:
        for instance in frame.instances[:cleared]:
            instance.track = None

    with pytest.raises(SleapConversionError, match=message):
        convert_sleap(_save(labels, tmp_path), tmp_path / "mice_pose.h5", num_animals=2)


def test_untracked_predictions_beside_a_user_instance_are_refused(tmp_path: Path) -> None:
    """A user instance does not hide that a frame has predictions of several animals."""
    labels = _labels(MICE_HC, {"a": range(2), "b": range(1)})
    for frame in labels:
        for instance in frame.instances:
            instance.track = None
    labels[0].instances.append(
        sleap_io.Instance.from_numpy(np.full((5, 2), 7.0), skeleton=labels.skeletons[0])
    )

    with pytest.raises(SleapConversionError, match="frame 0 has 2 instances"):
        convert_sleap(_save(labels, tmp_path), tmp_path / "mice_pose.h5")


def _split_first_frame(labels: "sleap_io.Labels", instance: "sleap_io.Instance") -> None:
    """Add a second record of the first frame, holding only ``instance``."""
    frame = labels[0]
    labels.labeled_frames.append(
        sleap_io.LabeledFrame(video=frame.video, frame_idx=frame.frame_idx, instances=[instance])
    )


def test_correction_in_a_second_record_of_a_frame_is_kept(tmp_path: Path) -> None:
    """Records of the same frame are treated as one frame."""
    labels = _labels(MICE_HC, {"a": range(2)})
    corrected = sleap_io.Instance.from_numpy(
        np.full((5, 2), 7.0), skeleton=labels.skeletons[0], track=labels.tracks[0]
    )
    _split_first_frame(labels, corrected)
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_save(labels, tmp_path), out)

    np.testing.assert_array_equal(_points(out)[0, 0, 0], (7, 7))


@pytest.mark.parametrize(("tracked", "message"), [(True, "'a' twice"), (False, "2 instances")])
def test_two_records_of_a_frame_are_checked_together(
    tmp_path: Path, tracked: bool, message: str
) -> None:
    """Two animals cannot pass as one by being in separate records of a frame."""
    labels = _labels(MICE_HC, {"a": range(2)})
    second = _labels(MICE_HC, {"a": range(1)})[0].instances[0]
    second.skeleton = labels.skeletons[0]
    second.track = labels.tracks[0]
    _split_first_frame(labels, second)
    if not tracked:
        for frame in labels:
            frame.instances[0].track = None

    with pytest.raises(SleapConversionError, match=message):
        convert_sleap(_save(labels, tmp_path), tmp_path / "mice_pose.h5")


def _record_video(labels: "sleap_io.Labels", **metadata: object) -> None:
    """Make the SLEAP file record these details of its video."""
    labels.videos[0].backend_metadata.update(metadata)


def test_recorded_video_details_are_used(tmp_path: Path) -> None:
    """The frame count, size and rate in the SLEAP file are used when none are given."""
    labels = _labels(MICE_HC, {"a": range(2)})
    _record_video(labels, type="MediaVideo", shape=[9, 480, 640, 1], fps=12.5)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(_save(labels, tmp_path), out)

    video = read_manifest(out)["video"]
    assert (video["frame_count"], video["width"], video["height"]) == (9, 640, 480)
    assert video["fps"] == 12.5
    assert report.warnings == ()


def test_recorded_size_of_zero_is_unknown(tmp_path: Path) -> None:
    """SLEAP records zeros for a video it could not open; the file is still usable."""
    labels = _labels(MICE_HC, {"a": range(2)})
    _record_video(labels, type="MediaVideo", shape=[3, 0, 0, 1], fps=0.0)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(_save(labels, tmp_path), out)

    video = read_manifest(out)["video"]
    assert video["frame_count"] == 3
    assert video.get("width") is None
    assert any("frame rate is unknown" in warning for warning in report.warnings)


def test_other_video_is_noticed(tmp_path: Path) -> None:
    """A size that is not the tracked video's is refused; another length is a warning."""
    labels = _labels(MICE_HC, {"a": range(2)})
    _record_video(labels, type="MediaVideo", shape=[9, 512, 640, 1], fps=30.0)
    slp = _save(labels, tmp_path)
    out = tmp_path / "mice_pose.h5"

    with pytest.raises(SleapConversionError, match=r"1280x1024.*640x512"):
        convert_sleap(slp, out, frame_size=(1280, 1024))
    assert not out.exists()

    report = convert_sleap(slp, out, frame_size=(640, 512), frame_count=10)
    assert report.frame_count == 10
    assert len(report.warnings) == 1
    assert "9 frames" in report.warnings[0]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -1.0])
@pytest.mark.parametrize("option", ["fps", "cm_per_pixel"])
def test_rate_and_scale_must_be_usable(tmp_path: Path, option: str, value: float) -> None:
    """A rate or scale the pose file cannot hold is a conversion error."""
    slp = _save(_labels(MICE_HC, {"a": range(2)}), tmp_path)

    with pytest.raises(SleapConversionError, match="finite and positive"):
        convert_sleap(slp, tmp_path / "mice_pose.h5", **{option: value})


@pytest.mark.parametrize("keypoints", [None, KEYPOINT_PRESETS["jabs"]], ids=["detected", "preset"])
def test_jabs_names_may_be_incomplete(tmp_path: Path, keypoints: dict[str, str] | None) -> None:
    """A skeleton with JABS names does not need all 12 of them."""
    nodes = [name for name in NAMES if name != "MID_TAIL"]
    slp = _save(_labels(nodes, {"a": range(1)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(slp, out, keypoints=keypoints)

    assert report.missing_keypoints == ("MID_TAIL",)
    np.testing.assert_array_equal(
        _points(out)[0, 0, NAMES.index("TIP_TAIL")], np.float32(_xy(10, 0, 0))
    )


def test_repeated_skeleton_and_video_entries_are_one(tmp_path: Path) -> None:
    """The same skeleton or video listed twice is still one."""
    labels = _labels(MICE_HC, {"a": range(2)})
    skeleton = sleap_io.Skeleton(nodes=[sleap_io.Node(n) for n in MICE_HC], name="Skeleton-1")
    video = sleap_io.Video(filename=labels.videos[0].filename, open_backend=False)
    labels.skeletons.append(skeleton)
    labels.videos.append(video)
    labels[1].instances[0].skeleton = skeleton
    labels[1].video = video
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_save(labels, tmp_path), out)

    np.testing.assert_array_equal(_points(out)[1, 0, 0], np.float32(_xy(0, 1, 0)))


def test_different_skeletons_are_refused(tmp_path: Path) -> None:
    """The same nodes in another order are another skeleton: points are stored by position."""
    labels = _labels(MICE_HC, {"a": range(2)})
    skeleton = sleap_io.Skeleton(nodes=[sleap_io.Node(n) for n in MICE_HC[::-1]], name="other")
    labels.skeletons.append(skeleton)
    labels[1].instances[0].skeleton = skeleton

    with pytest.raises(SleapConversionError, match="more than one skeleton"):
        convert_sleap(_save(labels, tmp_path), tmp_path / "mice_pose.h5")


def test_fewer_tracks_than_animals_is_a_warning(tmp_path: Path) -> None:
    """An animal that was never tracked is reported."""
    slp = _save(_labels(MICE_HC, {"a": range(2)}), tmp_path)

    report = convert_sleap(slp, tmp_path / "mice_pose.h5", num_animals=3)

    assert any("1 track for 3 animals" in warning for warning in report.warnings)


def test_frame_count(tmp_path: Path) -> None:
    """An unknown frame count is a warning; one that is too small is an error."""
    slp = _save(_labels(MICE_HC, {"a": range(2, 5)}), tmp_path)
    out = tmp_path / "mice_pose.h5"

    report = convert_sleap(slp, out)

    assert report.frame_count == 5
    assert any("frame count is unknown" in warning for warning in report.warnings)
    assert any("frame rate is unknown" in warning for warning in report.warnings)
    with pytest.raises(SleapConversionError, match="has 4 frames"):
        convert_sleap(slp, out, frame_count=4)


def test_several_videos_are_refused(tmp_path: Path) -> None:
    """A pose file describes one video."""
    labels = _labels(MICE_HC, {"a": range(2)})
    other = sleap_io.Video(filename="other.mp4", open_backend=False)
    labels.videos.append(other)
    labels[1].video = other

    with pytest.raises(SleapConversionError, match="2 videos"):
        convert_sleap(_save(labels, tmp_path), tmp_path / "mice_pose.h5")


def _set_video_records(path: Path, records: list[dict[str, object]]) -> None:
    """Replace the videos' records in a ``.slp`` file, to match how SLEAP writes them."""
    with h5py.File(path, "r+") as f:
        del f["videos_json"]
        f["videos_json"] = [np.bytes_(json.dumps({"backend": record})) for record in records]


def _package(tmp_path: Path, sources: list[str]) -> Path:
    """Write a package as SLEAP does, with a labeled frame embedded from each source video.

    Unlike sleap-io, SLEAP doesn't record that the videos have embedded images.
    """
    labels = _labels(MICE_HC, {"a": range(len(sources))})
    labels.videos[:] = [sleap_io.Video(filename=name, open_backend=False) for name in sources]
    for labeled_frame, video in zip(labels, labels.videos, strict=True):
        labeled_frame.video = video
    path = _save(labels, tmp_path).rename(tmp_path / "mice.pkg.slp")
    datasets = [f"video{i}" for i in range(len(sources))]
    _set_video_records(path, [{"filename": ".", "dataset": f"{d}/video"} for d in datasets])
    with h5py.File(path, "r+") as f:
        for dataset, name in zip(datasets, sources, strict=True):
            source = f.require_group(f"{dataset}/source_video")
            source.attrs["json"] = json.dumps({"backend": {"filename": name}})
    return path


def test_video_of_a_sleap_package_is_its_source(tmp_path: Path) -> None:
    """The pose file names the video the embedded frames came from, not the package."""
    out = tmp_path / "mice_pose.h5"

    convert_sleap(_package(tmp_path, ["mouse_a.mp4"]), out)

    assert read_manifest(out)["video"]["filename"] == "mouse_a.mp4"


def test_several_videos_in_a_sleap_package_are_refused(tmp_path: Path) -> None:
    """Every video of a package is in the same file, but they are still different videos."""
    path = _package(tmp_path, ["mouse_a.mp4", "mouse_b.mp4"])

    with pytest.raises(SleapConversionError, match="2 videos"):
        convert_sleap(path, tmp_path / "mice_pose.h5")


def test_several_datasets_of_one_file_are_different_videos(tmp_path: Path) -> None:
    """An HDF5 file can hold several videos."""
    labels = _labels(MICE_HC, {"a": range(2)})
    labels.videos.append(sleap_io.Video(filename="other.mp4", open_backend=False))
    labels[1].video = labels.videos[1]
    path = _save(labels, tmp_path)
    _set_video_records(
        path, [{"filename": "recordings.h5", "dataset": f"/camera{i}"} for i in range(2)]
    )

    with pytest.raises(SleapConversionError, match="2 videos"):
        convert_sleap(path, tmp_path / "mice_pose.h5")


def test_not_a_sleap_file(tmp_path: Path) -> None:
    """A file sleap-io cannot read is reported as a conversion error."""
    bad = tmp_path / "bad.slp"
    bad.write_bytes(b"not hdf5")

    with pytest.raises(SleapConversionError, match=r"bad\.slp"):
        convert_sleap(bad, tmp_path / "mice_pose.h5")


def test_missing_sleap_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without sleap-io the error names the extra that provides it."""
    monkeypatch.setitem(sys.modules, "sleap_io", None)

    with pytest.raises(MissingOptionalDependencyError) as raised:
        convert_sleap(tmp_path / "mice.slp", tmp_path / "mice_pose.h5")

    assert raised.value.extra == "sleap"


def test_json_options(tmp_path: Path) -> None:
    """Presets load by name, files as JSON, and malformed files are refused."""
    path = tmp_path / "options.json"
    assert load_keypoint_mapping("mice_hc") == KEYPOINT_PRESETS["mice_hc"]
    path.write_text(json.dumps({"NOSE": "snout"}))
    assert load_keypoint_mapping(str(path)) == {"NOSE": "snout"}
    with pytest.raises(SleapConversionError, match="list of track names"):
        load_track_map(path)
    path.write_text(json.dumps({"m": ["a"]}))
    assert load_track_map(path) == {"m": ["a"]}
    with pytest.raises(SleapConversionError, match="one node name"):
        load_keypoint_mapping(str(path))
    path.write_text('{"m": ["a"], "m": ["b"]}')
    with pytest.raises(SleapConversionError, match="'m' is repeated"):
        load_track_map(path)
    path.write_text('{"NOSE": "snout", "NOSE": "head"}')
    with pytest.raises(SleapConversionError, match="'NOSE' is repeated"):
        load_keypoint_mapping(str(path))
    path.write_text("[1]")
    with pytest.raises(SleapConversionError, match="JSON object"):
        load_track_map(path)
    with pytest.raises(SleapConversionError, match="cannot read"):
        load_keypoint_mapping(str(tmp_path / "absent.json"))
