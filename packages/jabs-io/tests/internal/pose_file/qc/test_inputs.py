"""``load_qc_input`` reads identity 0's confidence and validity, the corners and the frame rate."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from jabs.io.internal.pose_file.qc import PoseQCError, load_qc_input
from jabs.io.internal.pose_file.reader import ComponentReader, PoseFileError

from ..conftest import MOUSE12
from .conftest import KEYPOINTS, fecal_boli, write_single_pose


def test_reads_identity_zero(tmp_path: Path) -> None:
    """Confidence and point_valid come from slot 0; tail slots are ignored."""
    frames, slots = 5, 3
    confidence = np.random.default_rng(1).uniform(0, 1, (frames, slots, KEYPOINTS))
    point_valid = confidence > 0.5
    path = write_single_pose(
        tmp_path / "pose.h5",
        frames=frames,
        slots=slots,
        confidence=confidence.astype(np.float32),
        point_valid=point_valid,
    )

    qc_input = load_qc_input(path)

    assert qc_input.frame_count == frames
    assert qc_input.fps == 30.0
    assert qc_input.keypoints == tuple(MOUSE12.body_parts)
    np.testing.assert_array_equal(qc_input.confidence, confidence[:, 0, :].astype(np.float32))
    np.testing.assert_array_equal(qc_input.point_valid, point_valid[:, 0, :])


def test_unknown_fps(tmp_path: Path) -> None:
    """A null ``video.fps`` reads as None."""
    assert load_qc_input(write_single_pose(tmp_path / "pose.h5", fps=None)).fps is None


def test_no_confidence(tmp_path: Path) -> None:
    """A file without ``jabs.pose.confidence`` has no confidence and no keypoint names."""
    qc_input = load_qc_input(write_single_pose(tmp_path / "pose.h5", with_confidence=False))

    assert qc_input.confidence is None
    assert qc_input.keypoints == ()


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        (None, 0),
        (np.zeros((4, 1, 2), dtype=np.float32), 4),
        (np.array([[[1, 2]], [[np.nan, 3]], [[4, np.inf]], [[5, 6]]], dtype=np.float32), 2),
        (np.zeros((2, 1, 2), dtype=np.float32), 2),
    ],
    ids=["absent", "four", "two-non-finite", "two"],
)
def test_corner_count(
    tmp_path: Path, corners: npt.NDArray[np.float64] | None, expected: int
) -> None:
    """Corners count their finite points; an absent corners component counts 0."""
    path = write_single_pose(tmp_path / "pose.h5", corners=corners)

    assert load_qc_input(path).corner_count == expected


def test_refuses_multi_identity(tmp_path: Path) -> None:
    """A file with more than one identity is refused rather than guessed at."""
    path = write_single_pose(tmp_path / "pose.h5", slots=2, identities=2)

    with pytest.raises(PoseQCError, match="2 identities"):
        load_qc_input(path)


def test_no_identity_has_no_confidence(tmp_path: Path) -> None:
    """A file where pose found no mouse (no identity, no slot) reads as having no confidence."""
    path = write_single_pose(tmp_path / "pose.h5", slots=0, identities=0)

    qc_input = load_qc_input(path)

    assert qc_input.confidence is None
    assert qc_input.point_valid is None
    assert qc_input.frame_count == 6


def test_refuses_mismatched_point_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A point_valid that is not one row per frame is refused rather than broadcast."""
    path = write_single_pose(tmp_path / "pose.h5", frames=6)
    read = ComponentReader.read

    def short_point_valid(
        self: ComponentReader, component_id: str, frames: slice | None = None
    ) -> npt.NDArray[np.generic]:
        data = read(self, component_id, frames)
        return data[:5] if component_id == "jabs.pose.point_valid" else data

    monkeypatch.setattr(ComponentReader, "read", short_point_valid)

    with pytest.raises(PoseFileError, match="point_valid"):
        load_qc_input(path)


def test_reads_fecal_boli(tmp_path: Path) -> None:
    """Fecal boli come back as frame index, counts and ``(x, y)`` points."""
    boli = fecal_boli([[(10.0, 20.0)], [(10.0, 20.0), (30.0, 40.0)]])
    path = write_single_pose(tmp_path / "pose.h5", frames=3600, boli=boli)

    loaded = load_qc_input(path).fecal_boli

    assert loaded is not None
    assert loaded.frame_index.tolist() == [1799, 3599]
    assert loaded.counts.tolist() == [1, 2]
    np.testing.assert_array_equal(loaded.points, boli.points)


def test_no_fecal_boli(tmp_path: Path) -> None:
    """A file without fecal-boli components has none."""
    assert load_qc_input(write_single_pose(tmp_path / "pose.h5")).fecal_boli is None


def test_corner_points(tmp_path: Path) -> None:
    """Corners come back as their finite ``(x, y)`` points."""
    corners = np.array([[[1, 2]], [[np.nan, 3]], [[4, 5]]], dtype=np.float32)

    loaded = load_qc_input(write_single_pose(tmp_path / "pose.h5", corners=corners))

    assert loaded.corners.tolist() == [[1.0, 2.0], [4.0, 5.0]]


def test_yx_points_are_flipped(tmp_path: Path) -> None:
    """Corners and fecal boli declared ``coord_order: "yx"`` come back as ``(x, y)``."""
    corners_yx = np.array([[[2, 1]], [[5, 4]]], dtype=np.float32)
    boli_yx = fecal_boli([[(20.0, 10.0)]])
    path = write_single_pose(
        tmp_path / "pose.h5", frames=1800, corners=corners_yx, boli=boli_yx, coord_order="yx"
    )

    loaded = load_qc_input(path)

    assert loaded.corners.tolist() == [[1.0, 2.0], [4.0, 5.0]]
    assert loaded.fecal_boli is not None
    assert loaded.fecal_boli.points[0, 0].tolist() == [10.0, 20.0]


def test_refuses_a_component_without_the_axes_qc_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corners component without a ``point`` axis is a PoseFileError, not a ValueError."""
    path = write_single_pose(tmp_path / "pose.h5", corners=np.zeros((4, 1, 2), np.float32))
    manifest_property = ComponentReader.manifest

    def without_point(self: ComponentReader) -> dict:
        manifest = manifest_property.fget(self)
        for spec in manifest["components"]:
            if spec["id"] == "jabs.static_objects.corners":
                spec["axes"] = ["object", "coord"]
        return manifest

    monkeypatch.setattr(ComponentReader, "manifest", property(without_point))

    with pytest.raises(PoseFileError, match="QC needs"):
        load_qc_input(path)
