import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

import jabs.pose_estimation
from jabs.core.exceptions import PoseIdEmbeddingException

_TEST_FILES = [
    "sample_pose_est_v3.h5",
    "sample_pose_est_v4.h5",
    "sample_pose_est_v5.h5",
]


@pytest.fixture(scope="module")
def tmpdir_with_pose_files():
    """Setup temporary directory and copy pose files to it."""
    test_data_dir = Path(__file__).parent.parent / "data"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        # copy pose files to tempdir
        for f in _TEST_FILES:
            shutil.copy(test_data_dir / f, tmpdir_path / f)

        yield tmpdir_path


@pytest.fixture(scope="module")
def pose_est_v3(tmpdir_with_pose_files):
    """Fixture for PoseEstimationV3 object."""
    return jabs.pose_estimation.open_pose_file(tmpdir_with_pose_files / "sample_pose_est_v3.h5")


@pytest.fixture(scope="module")
def pose_est_v4(tmpdir_with_pose_files):
    """Fixture for PoseEstimationV4 object."""
    return jabs.pose_estimation.open_pose_file(tmpdir_with_pose_files / "sample_pose_est_v4.h5")


@pytest.fixture(scope="module")
def pose_est_v5(tmpdir_with_pose_files):
    """Fixture for PoseEstimationV5 object."""
    return jabs.pose_estimation.open_pose_file(tmpdir_with_pose_files / "sample_pose_est_v5.h5")


def test_open_pose_est_v3(pose_est_v3):
    """test that open_pose_file can open a V3 pose file"""
    assert isinstance(pose_est_v3, jabs.pose_estimation.PoseEstimationV3)
    assert pose_est_v3.format_major_version == 3


def test_open_pose_est_v4(pose_est_v4):
    """test that open_pose_file can open a V4 pose file"""
    assert isinstance(pose_est_v4, jabs.pose_estimation.PoseEstimationV4)
    assert pose_est_v4.format_major_version == 4


def test_open_pose_est_v5(pose_est_v5):
    """test that open_pose_file can open a V5 pose file"""
    assert isinstance(pose_est_v5, jabs.pose_estimation.PoseEstimationV5)
    assert pose_est_v5.format_major_version == 5

    # the test v5 pose file has 'corners' in static objects dataset
    static_objs = pose_est_v5.static_objects
    assert "corners" in static_objs
    assert static_objs["corners"].shape == (4, 2)


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("sample_pose_est_v2.h5", 2),
        ("sample_pose_est_v6.h5", 6),
        ("sample_pose_est_v10.h5", 10),
        ("sample_pose_est_v123.h5", 123),
    ],
    ids=["v2", "v6", "two-digit", "three-digit"],
)
def test_get_pose_file_major_version(filename: str, expected: int) -> None:
    """multi-digit major versions are parsed in full, not just the last digit"""
    assert jabs.pose_estimation.get_pose_file_major_version(Path(filename)) == expected


def test_get_pose_file_major_version_ignores_directories() -> None:
    """only the file name supplies the version, never a parent directory name"""
    path = Path("/projects/archive_v3.h5_backup/sample_pose_est_v6.h5")
    assert jabs.pose_estimation.get_pose_file_major_version(path) == 6


@pytest.mark.parametrize(
    "filename",
    ["sample.h5", "sample_pose_est.h5", "sample_pose_est_v6.h5.bak", "sample_pose_est_vN.h5"],
    ids=["no-suffix", "no-version", "trailing-extension", "non-numeric"],
)
def test_get_pose_file_major_version_invalid(filename: str) -> None:
    """a name without a version suffix raises ValueError, not AttributeError"""
    with pytest.raises(ValueError, match="not a valid pose file name"):
        jabs.pose_estimation.get_pose_file_major_version(Path(filename))


@pytest.mark.parametrize(
    "filename",
    ["sample.h5", "sample_pose_est.h5", "samplev3.h5", "sample_pose_est_v6.h5.bak"],
    ids=["no-suffix", "no-version", "no-underscore", "trailing-extension"],
)
def test_open_pose_file_rejects_invalid_name(filename: str) -> None:
    """open_pose_file accepts exactly the names get_pose_file_major_version accepts

    Both derive the version from the ``_v<major version>.h5`` suffix, so a name the
    rest of JABS treats as unversioned is not opened here either.
    """
    with pytest.raises(ValueError, match="not a valid pose file name"):
        jabs.pose_estimation.open_pose_file(Path(filename))


def test_open_pose_file_rejects_unsupported_version() -> None:
    """a well-formed name with a version JABS has no reader for names that version"""
    with pytest.raises(ValueError, match="major version 99 is not supported"):
        jabs.pose_estimation.open_pose_file(Path("sample_pose_est_v99.h5"))


def test_get_points(pose_est_v4):
    """test getting pose points from PoseEstimation instance"""
    points, point_mask = pose_est_v4.get_identity_poses(0)
    nframes = pose_est_v4.num_frames

    assert points.shape == (nframes, 12, 2)
    assert point_mask.shape == (nframes, 12)


def test_get_points_single_frame(pose_est_v4):
    """test getting pose points for single frame from PoseEstimation instance"""
    # get points for the 10th frame for identity 0
    points, point_mask = pose_est_v4.get_points(10, 0)

    assert points.shape == (12, 2)
    assert point_mask.shape == (12,)

    # compare to getting all points
    points_all_frame, point_mask_all_frames = pose_est_v4.get_identity_poses(0)
    # May contain NaNs which assert_equal handles
    np.testing.assert_equal(points, points_all_frame[10, :])
    assert (point_mask == point_mask_all_frames[10, :]).all()


def test_get_points_out_of_range(pose_est_v4):
    """test that get_points raises IndexError when frame index is out of range"""
    with pytest.raises(IndexError):
        _, _ = pose_est_v4.get_points(1000000, 0)


def test_v4_zero_instance_embed_id_raises(tmpdir_with_pose_files):
    """test that an unmasked instance_embed_id value of 0 raises PoseIdEmbeddingException

    instance_embed_id values are 1-based. A value of 0 on unmasked (id_mask ==
    False) data would wrap around when 1 is subtracted to build a 0-based
    identity index.
    """
    corrupt_path = tmpdir_with_pose_files / "corrupt_pose_est_v4.h5"
    shutil.copy(tmpdir_with_pose_files / "sample_pose_est_v4.h5", corrupt_path)

    with h5py.File(corrupt_path, "r+") as f:
        id_mask = f["poseest/id_mask"][:]
        instance_embed_id = f["poseest/instance_embed_id"][:]
        # find an unmasked entry and corrupt it to 0
        frame, instance = np.argwhere(id_mask == 0)[0]
        instance_embed_id[frame, instance] = 0
        f["poseest/instance_embed_id"][:] = instance_embed_id

    with pytest.raises(PoseIdEmbeddingException):
        jabs.pose_estimation.open_pose_file(corrupt_path)


def test_v4_read_from_cache(tmpdir_with_pose_files):
    """
    test that we can open a V4 pose file from its cached h5 file

    Converting v4/v5 pose files to the format used by JABS is expensive
    enough that we don't want to have to do it every time a pose file is
    opened. The JABS UI will cache data after it's been structured in the
    way JABS expects as an h5 file. This tests that we can open the file
    after it's been cached and get the expected results.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        cache_dir_path = Path(temp_dir)

        # this will be uncached, so it will read raw data from the pose file
        # and manipulate it to generate data in the form we need, and then
        # will write it back out to the cache directory
        pose_v4 = jabs.pose_estimation.open_pose_file(
            tmpdir_with_pose_files / "sample_pose_est_v4.h5", cache_dir=cache_dir_path
        )

        # open it again, this time it should be read from the cached
        # file
        pose_v4_from_cache = jabs.pose_estimation.open_pose_file(
            tmpdir_with_pose_files / "sample_pose_est_v4.h5", cache_dir=cache_dir_path
        )

    # make sure the list of identities is the same
    assert pose_v4.identities == pose_v4_from_cache.identities

    # they should have the same number of frames
    assert pose_v4.num_frames == pose_v4_from_cache.num_frames

    # make sure the points and point masks are equal for all identities
    # nans need to be handled differently
    for ident in pose_v4.identities:
        poses, mask = pose_v4.get_identity_poses(ident)
        poses[np.isnan(poses)] = 0
        poses_cached, mask_cached = pose_v4_from_cache.get_identity_poses(ident)
        poses_cached[np.isnan(poses_cached)] = 0
        assert np.all(poses == poses_cached)
        assert np.all(mask == mask_cached)


@pytest.mark.parametrize(
    "pose_file",
    ["sample_pose_est_v3.h5", "sample_pose_est_v4.h5"],
    ids=["v3", "v4"],
)
def test_stale_cache_file_version_is_regenerated(
    tmpdir_with_pose_files: Path, tmp_path: Path, pose_file: str
) -> None:
    """a cache written by an older _CACHE_FILE_VERSION is discarded, not read

    The version check lives in PoseEstimation.__init__, which deletes a cache
    file whose "cache_file_version" attribute does not match the class's
    _CACHE_FILE_VERSION. The version-specific readers never see the stale file,
    so they carry no version check of their own.
    """
    source_pose = tmpdir_with_pose_files / pose_file
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    pose = jabs.pose_estimation.open_pose_file(source_pose, cache_dir=cache_dir)
    cache_file = cache_dir / source_pose.name.replace(".h5", "_cache.h5")
    assert cache_file.exists()

    # make the cache look like it was written by an older version of JABS, and
    # add a marker that only survives if the stale file is reused
    with h5py.File(cache_file, "r+") as f:
        current_version = f.attrs["cache_file_version"]
        f.attrs["cache_file_version"] = current_version - 1
        f["poseest"].create_dataset("stale_marker", data=[1])

    pose_from_regenerated_cache = jabs.pose_estimation.open_pose_file(
        source_pose, cache_dir=cache_dir
    )

    with h5py.File(cache_file, "r") as f:
        assert f.attrs["cache_file_version"] == current_version
        assert "stale_marker" not in f["poseest"]

    assert pose_from_regenerated_cache.identities == pose.identities
    assert pose_from_regenerated_cache.num_frames == pose.num_frames


def test_segmentation_data_by_identity_is_an_identity_first_view():
    """get_segmentation_data_by_identity returns every identity's contours without copying."""
    pose = jabs.pose_estimation.open_pose_file(
        Path(__file__).parent.parent / "data" / "sample_pose_est_v6.h5"
    )

    all_contours = pose.get_segmentation_data_by_identity()

    # spare storage slots beyond the file's identities are not exposed
    assert all_contours.shape[0] == len(pose.identities)
    assert all_contours.shape[1] == pose.num_frames
    for identity in pose.identities:
        np.testing.assert_array_equal(all_contours[identity], pose.get_segmentation_data(identity))
        assert np.shares_memory(all_contours[identity], pose.get_segmentation_data(identity))


def test_segmentation_data_by_identity_is_none_without_segmentation(monkeypatch):
    """A pose file with no seg_data has nothing to hand out."""
    pose = jabs.pose_estimation.open_pose_file(
        Path(__file__).parent.parent / "data" / "sample_pose_est_v6.h5"
    )
    monkeypatch.setitem(pose._segmentation_dict, "seg_data", None)

    assert pose.get_segmentation_data_by_identity() is None


@pytest.mark.parametrize(
    ("lixit_shape", "expected"),
    [
        ((2, 3, 2), 3),
        ((2, 2), 1),
        ((0, 3, 2), 0),
        ((0, 2), 0),
    ],
    ids=["three-keypoint", "one-keypoint", "empty-three-keypoint", "empty-one-keypoint"],
)
def test_get_points_per_lixit(tmp_path: Path, lixit_shape: tuple[int, ...], expected: int) -> None:
    """An empty lixit dataset counts as no lixit, as it does for the v5+ readers.

    Args:
        tmp_path: Temporary directory to write the pose file copy into.
        lixit_shape: Shape of the ``static_objects/lixit`` dataset to store.
        expected: Keypoint count the helper should report.
    """
    pose_path = tmp_path / "vid_pose_est_v5.h5"
    shutil.copy(Path(__file__).parent.parent / "data" / "sample_pose_est_v5.h5", pose_path)
    with h5py.File(pose_path, "r+") as pose_h5:
        pose_h5.create_dataset("static_objects/lixit", data=np.zeros(lixit_shape, dtype=np.uint16))

    assert jabs.pose_estimation.get_points_per_lixit(pose_path) == expected


def test_get_points_per_lixit_without_a_lixit(tmpdir_with_pose_files) -> None:
    """A pose file with no lixit static object reports zero keypoints."""
    pose_path = tmpdir_with_pose_files / "sample_pose_est_v5.h5"
    assert jabs.pose_estimation.get_points_per_lixit(pose_path) == 0


def test_v6_segmentation_is_loaded_lazily() -> None:
    """PoseEstimationV6 reports has_segmentation in __init__ without reading seg_data."""
    pose = jabs.pose_estimation.open_pose_file(
        Path(__file__).parent.parent / "data" / "sample_pose_est_v6.h5"
    )
    assert pose.has_segmentation is True
    assert pose._seg_loaded is False

    seg0 = pose.get_segmentation_data(0)
    assert pose._seg_loaded is True
    assert seg0 is not None
    assert pose.has_segmentation is True


def test_v6_without_seg_data_reports_false_without_loading(tmp_path: Path) -> None:
    """PoseEstimationV6 without seg_data skips seg loading and handles on-demand access cleanly."""
    pose_path = tmp_path / "no_seg_pose_est_v6.h5"
    shutil.copy(Path(__file__).parent.parent / "data" / "sample_pose_est_v6.h5", pose_path)
    with h5py.File(pose_path, "r+") as pose_h5:
        del pose_h5["poseest/seg_data"]

    pose = jabs.pose_estimation.open_pose_file(pose_path)
    assert pose.has_segmentation is False
    assert pose._seg_loaded is False
    assert pose.get_segmentation_data(0) is None
    assert pose.get_segmentation_data_per_frame(0, 0) is None
    assert pose._seg_loaded is True


def test_v8_atomic_bbox_cache_roundtrip_and_zero_tmp_files(tmp_path: Path) -> None:
    """PoseEstimationV8 writes atomic pose + bbox caches and reloads without .tmp leftovers."""
    src_v6 = Path(__file__).parent.parent / "data" / "sample_pose_est_v6.h5"

    no_bbox_v8 = tmp_path / "nobbox_pose_est_v8.h5"
    shutil.copy(src_v6, no_bbox_v8)
    cache_empty = tmp_path / "cache_empty"
    p_empty = jabs.pose_estimation.open_pose_file(no_bbox_v8, cache_dir=cache_empty)
    assert p_empty.has_bounding_boxes is False
    assert (cache_empty / "nobbox_pose_est_v8_cache.h5").is_file()
    assert list(cache_empty.glob("*.tmp")) == []
    p_empty_cached = jabs.pose_estimation.open_pose_file(no_bbox_v8, cache_dir=cache_empty)
    assert p_empty_cached.has_bounding_boxes is False

    with_bbox_v8 = tmp_path / "withbbox_pose_est_v8.h5"
    shutil.copy(src_v6, with_bbox_v8)
    with h5py.File(with_bbox_v8, "r+") as f:
        n_frames, max_inst = f["poseest/id_mask"].shape
        bbox_arr = np.ones((n_frames, max_inst, 2, 2), dtype=np.float32) * 12.5
        ds = f["poseest"].create_dataset("bbox", data=bbox_arr)
        ds.attrs["bboxes_generated"] = True

    cache_bbox = tmp_path / "cache_bbox"
    p_bbox = jabs.pose_estimation.open_pose_file(with_bbox_v8, cache_dir=cache_bbox)
    assert p_bbox.has_bounding_boxes is True
    assert (cache_bbox / "withbbox_pose_est_v8_cache.h5").is_file()
    assert list(cache_bbox.glob("*.tmp")) == []

    p_bbox_cached = jabs.pose_estimation.open_pose_file(with_bbox_v8, cache_dir=cache_bbox)
    assert p_bbox_cached.has_bounding_boxes is True
    np.testing.assert_array_equal(p_bbox_cached.get_bounding_boxes(0), p_bbox.get_bounding_boxes(0))
