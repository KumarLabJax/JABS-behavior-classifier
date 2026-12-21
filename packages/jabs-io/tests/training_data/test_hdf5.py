"""Tests for writing and reading training data files."""

import os
import stat
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from jabs.core.constants import MULTICLASS_NONE_BEHAVIOR
from jabs.core.enums import ClassifierType, PoseCapability, ProjectDistanceUnit
from jabs.io.training_data import (
    FORMAT_VERSION,
    TrainingFileFormatError,
    hdf5,
    read_multiclass_training_data,
    read_training_data,
    write_multiclass_training_data,
    write_training_data,
)

_FEATURE_VERSION = 21
_APP_VERSION = "1.2.3"
_SEED = 42


def _write_binary(
    path: Path,
    group_mapping: dict[int, dict[str, Any]],
    *,
    settings: dict[str, Any] | None = None,
    capabilities: frozenset[PoseCapability] = frozenset(),
    feature_version: int = _FEATURE_VERSION,
) -> Path:
    """Write a binary training file with two rows per group."""
    n_rows = 2 * len(group_mapping)
    write_training_data(
        path,
        behavior="Walk",
        per_frame={"feat_a": np.arange(n_rows, dtype=np.float32)},
        window={"feat_b": np.arange(n_rows, dtype=np.float32) * 0.1},
        labels=np.tile(np.array([1, 0], dtype=np.int8), len(group_mapping)),
        groups=np.repeat(np.array(sorted(group_mapping), dtype=np.int32), 2),
        group_mapping=group_mapping,
        settings={"window_size": 5, "balance_labels": False} if settings is None else settings,
        capabilities=capabilities,
        classifier_type=ClassifierType.RANDOM_FOREST,
        training_seed=_SEED,
        feature_version=feature_version,
        app_version=_APP_VERSION,
    )
    return path


def _write_multiclass(path: Path) -> Path:
    """Write a multi-class training file with a None class and two behaviors."""
    class_names = [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    write_multiclass_training_data(
        path,
        class_names=class_names,
        per_frame={"feat_a": np.arange(4, dtype=np.float32)},
        window={"feat_b": np.arange(4, dtype=np.float32) * 0.1},
        labels_by_behavior={
            name: np.roll(np.array([1, -1, -1, -1], dtype=np.int8), i)
            for i, name in enumerate(class_names)
        },
        groups=np.array([0, 0, 1, 1], dtype=np.int32),
        group_mapping={
            0: {"video": "vid_a.mp4", "identity": 0},
            1: {"video": "vid_b.mp4", "identity": None},
        },
        settings={"window_size": 5},
        capabilities=frozenset({PoseCapability.SOCIAL}),
        classifier_type=ClassifierType.XGBOOST,
        training_seed=_SEED,
        feature_version=_FEATURE_VERSION,
        app_version=_APP_VERSION,
    )
    return path


def test_binary_round_trip(tmp_path: Path) -> None:
    """Every value written to a binary file reads back."""
    out = _write_binary(tmp_path / "t.h5", {0: {"video": "a.mp4", "identity": 0}})

    features, _ = read_training_data(out)

    assert features["behavior"] == "Walk"
    np.testing.assert_array_equal(features["per_frame"]["feat_a"], [0.0, 1.0])
    np.testing.assert_allclose(features["window"]["feat_b"], [0.0, 0.1])
    np.testing.assert_array_equal(features["labels"], [1, 0])
    np.testing.assert_array_equal(features["groups"], [0, 0])
    assert features["classifier_type"] == ClassifierType.RANDOM_FOREST
    assert features["training_seed"] == _SEED
    assert features["settings"] == {"window_size": 5, "balance_labels": False}
    assert features["extended_features"] is None
    with h5py.File(out, "r") as h5:
        assert h5.attrs["app_version"] == _APP_VERSION
        assert h5.attrs["format_version"] == FORMAT_VERSION
        assert h5.attrs["feature_version"] == _FEATURE_VERSION
        # the deprecated duplicate, for releases that read only it
        assert h5.attrs["file_version"] == _FEATURE_VERSION


def test_read_training_data_decodes_group_mapping(tmp_path: Path) -> None:
    """Group identities and video names decode to plain Python values.

    A group with no identity round-trips back to None, not the -1 sentinel; an
    identity-specific group decodes to a builtin int, as documented; and video
    names decode to str rather than the bytes h5py hands back.
    """
    out = _write_binary(
        tmp_path / "t.h5",
        {
            0: {"video": "vid_a.mp4", "identity": 0},
            1: {"video": "vid_b.mp4", "identity": None},
            2: {"video": "vid_c.mp4", "identity": 2},
        },
    )

    _, group_mapping = read_training_data(out)

    assert group_mapping[0]["identity"] == 0
    assert group_mapping[1]["identity"] is None
    assert group_mapping[2]["identity"] == 2
    assert isinstance(group_mapping[2]["identity"], int)
    assert group_mapping[0]["video"] == "vid_a.mp4"
    assert isinstance(group_mapping[0]["video"], str)


def test_read_training_data_uses_filename_pattern_label(tmp_path: Path) -> None:
    """A FILENAME_PATTERN group reports its regex-extracted label as the video."""
    out = _write_binary(
        tmp_path / "t.h5",
        {
            0: {
                "video": None,
                "identity": None,
                "label": "cage_1234",
                "videos": ["cage_1234_a.mp4", "cage_1234_b.mp4"],
            },
        },
    )

    _, group_mapping = read_training_data(out)

    assert group_mapping[0]["identity"] is None
    assert group_mapping[0]["video"] == "cage_1234"


@pytest.mark.parametrize(
    ("cm_units", "expected"),
    [
        (True, ProjectDistanceUnit.CM),
        (False, ProjectDistanceUnit.PIXEL),
        (ProjectDistanceUnit.CM, ProjectDistanceUnit.CM),
        (ProjectDistanceUnit.PIXEL, ProjectDistanceUnit.PIXEL),
    ],
    ids=["bool-cm", "bool-pixel", "enum-cm", "enum-pixel"],
)
def test_read_training_data_reads_distance_unit_from_settings(
    tmp_path: Path, cm_units: bool | ProjectDistanceUnit, expected: ProjectDistanceUnit
) -> None:
    """The reported unit follows the written ``cm_units`` setting.

    ``write_training_data`` writes no top-level ``distance_unit`` attribute, so a
    reader that consults only the attribute reports PIXEL for every file it
    writes - including exports of a cm-unit project. ``cm_units`` is a bool, but
    files exported by older releases may hold a ``ProjectDistanceUnit`` from the
    project defaults, so both spellings are checked.
    """
    out = _write_binary(
        tmp_path / "t.h5",
        {0: {"video": "vid_a.mp4", "identity": 0}},
        settings={"window_size": 5, "cm_units": cm_units},
    )

    features, _ = read_training_data(out)

    assert features["distance_unit"] == expected


def test_read_training_data_prefers_legacy_distance_unit_attr(tmp_path: Path) -> None:
    """A file that carries the old attribute still reads back from it.

    Older JABS releases stored the unit as a top-level ``distance_unit``
    attribute. Such a file keeps reading back as it used to, even when the
    settings it also carries disagree.
    """
    out = _write_binary(
        tmp_path / "t.h5",
        {0: {"video": "vid_a.mp4", "identity": 0}},
        settings={"window_size": 5, "cm_units": False},
    )
    with h5py.File(out, "r+") as h5:
        h5.attrs["distance_unit"] = ProjectDistanceUnit.CM.name

    features, _ = read_training_data(out)

    assert features["distance_unit"] == ProjectDistanceUnit.CM


@pytest.mark.parametrize(
    "capabilities",
    [
        frozenset(),
        frozenset({PoseCapability.SOCIAL}),
        frozenset(
            {PoseCapability.SOCIAL, PoseCapability.SEGMENTATION, PoseCapability.BOUNDING_BOXES}
        ),
    ],
    ids=["none", "social", "all"],
)
def test_pose_capabilities_round_trip(
    tmp_path: Path, capabilities: frozenset[PoseCapability]
) -> None:
    """The writer stores sorted capability values and the reader returns them."""
    out = _write_binary(
        tmp_path / "t.h5", {0: {"video": "vid_a.mp4", "identity": 0}}, capabilities=capabilities
    )

    with h5py.File(out, "r") as h5:
        stored = [v.decode() if isinstance(v, bytes) else v for v in h5.attrs["pose_capabilities"]]
        assert "min_pose_version" not in h5.attrs
    assert stored == sorted(c.value for c in capabilities)

    features, _ = read_training_data(out)

    assert features["pose_capabilities"] == capabilities
    assert "min_pose_version" not in features


@pytest.mark.parametrize(
    ("min_pose_version", "expected"),
    [
        (2, frozenset()),
        (3, frozenset({PoseCapability.SOCIAL})),
        (5, frozenset({PoseCapability.SOCIAL})),
        (6, frozenset({PoseCapability.SOCIAL, PoseCapability.SEGMENTATION})),
        (
            8,
            frozenset(
                {
                    PoseCapability.SOCIAL,
                    PoseCapability.SEGMENTATION,
                    PoseCapability.BOUNDING_BOXES,
                }
            ),
        ),
    ],
)
def test_old_export_min_pose_version_maps_to_capabilities(
    tmp_path: Path, min_pose_version: int, expected: frozenset[PoseCapability]
) -> None:
    """An export from an older release records a pose version; it maps to capabilities."""
    out = _write_binary(tmp_path / "t.h5", {0: {"video": "vid_a.mp4", "identity": 0}})
    with h5py.File(out, "r+") as h5:
        del h5.attrs["pose_capabilities"]
        h5.attrs["min_pose_version"] = min_pose_version

    features, _ = read_training_data(out)

    assert features["pose_capabilities"] == expected


def test_read_training_data_returns_feature_version(tmp_path: Path) -> None:
    """The feature version the file was written with is returned with the data."""
    out = _write_binary(
        tmp_path / "t.h5", {0: {"video": "vid_a.mp4", "identity": 0}}, feature_version=19
    )

    features, _ = read_training_data(out)

    assert features["feature_version"] == 19
    assert type(features["feature_version"]) is int


def test_multiclass_round_trip(tmp_path: Path) -> None:
    """Every value written to a multi-class file reads back."""
    out = _write_multiclass(tmp_path / "t.h5")

    features, group_mapping = read_multiclass_training_data(out)

    assert features["class_names"] == [MULTICLASS_NONE_BEHAVIOR, "Walk", "Run"]
    assert features["behavior_names"] == ["Walk", "Run"]
    np.testing.assert_array_equal(features["labels_by_behavior"]["Walk"], [-1, 1, -1, -1])
    np.testing.assert_array_equal(features["labels_by_behavior"]["Run"], [-1, -1, 1, -1])
    np.testing.assert_array_equal(features["per_frame"]["feat_a"], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(features["groups"], [0, 0, 1, 1])
    assert features["classifier_type"] == ClassifierType.XGBOOST
    assert features["training_seed"] == _SEED
    assert features["pose_capabilities"] == frozenset({PoseCapability.SOCIAL})
    assert features["feature_version"] == _FEATURE_VERSION
    assert group_mapping[1]["identity"] is None
    assert group_mapping[0]["video"] == "vid_a.mp4"
    with h5py.File(out, "r") as h5:
        assert h5.attrs["classifier_mode"] == "multiclass"
        assert h5.attrs["format_version"] == FORMAT_VERSION
        assert "behavior" not in h5.attrs


def test_read_multiclass_rejects_binary_file(tmp_path: Path) -> None:
    """Reading a binary file as multi-class raises ValueError."""
    out = _write_binary(tmp_path / "t.h5", {0: {"video": "vid_a.mp4", "identity": 0}})

    with pytest.raises(ValueError, match="not a multi-class training file"):
        read_multiclass_training_data(out)


_KINDS = {
    "binary": (
        lambda path: _write_binary(path, {0: {"video": "vid_a.mp4", "identity": 0}}),
        read_training_data,
    ),
    "multiclass": (_write_multiclass, read_multiclass_training_data),
}


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_file_without_format_version_is_read(tmp_path: Path, kind: str) -> None:
    """A file written before format_version existed reads as format 1."""
    write, read = _KINDS[kind]
    out = write(tmp_path / "t.h5")
    with h5py.File(out, "r+") as h5:
        del h5.attrs["format_version"]

    features, _ = read(out)

    assert features["feature_version"] == _FEATURE_VERSION


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_newer_format_version_is_refused(tmp_path: Path, kind: str) -> None:
    """A file in a format newer than this reader knows is refused, not misread."""
    write, read = _KINDS[kind]
    out = write(tmp_path / "t.h5")
    with h5py.File(out, "r+") as h5:
        h5.attrs["format_version"] = FORMAT_VERSION + 1

    with pytest.raises(
        TrainingFileFormatError, match=f"training file format {FORMAT_VERSION + 1}"
    ):
        read(out)


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_feature_version_attr_is_preferred_over_file_version(tmp_path: Path, kind: str) -> None:
    """When the two attributes differ, the feature version comes from ``feature_version``."""
    write, read = _KINDS[kind]
    out = write(tmp_path / "t.h5")
    with h5py.File(out, "r+") as h5:
        h5.attrs["feature_version"] = 19
        h5.attrs["file_version"] = 18

    features, _ = read(out)

    assert features["feature_version"] == 19


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_feature_version_falls_back_to_legacy_file_version(tmp_path: Path, kind: str) -> None:
    """A file from an older release, with only ``file_version``, reads its feature version."""
    write, read = _KINDS[kind]
    out = write(tmp_path / "t.h5")
    with h5py.File(out, "r+") as h5:
        del h5.attrs["feature_version"]
        h5.attrs["file_version"] = 19

    features, _ = read(out)

    assert features["feature_version"] == 19


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_non_integer_format_version_is_refused(tmp_path: Path, kind: str) -> None:
    """A format version that is not an integer raises the format error, not a bare ValueError."""
    write, read = _KINDS[kind]
    out = write(tmp_path / "t.h5")
    with h5py.File(out, "r+") as h5:
        h5.attrs["format_version"] = "2.0"

    with pytest.raises(TrainingFileFormatError, match="does not recognize"):
        read(out)


def test_export_with_no_labeled_rows_reads_back(tmp_path: Path) -> None:
    """A file with no rows (no labels yet) writes and reads back as empty."""
    out = tmp_path / "t.h5"
    write_training_data(
        out,
        behavior="Walk",
        per_frame={},
        window={},
        labels=np.array([], dtype=np.int8),
        groups=np.array([], dtype=np.int32),
        group_mapping={},
        settings={"window_size": 5},
        capabilities=frozenset(),
        classifier_type=ClassifierType.RANDOM_FOREST,
        training_seed=_SEED,
        feature_version=_FEATURE_VERSION,
        app_version=_APP_VERSION,
    )

    features, group_mapping = read_training_data(out)

    assert features["per_frame"] == {}
    assert features["window"] == {}
    assert features["labels"].size == 0
    assert group_mapping == {}


def test_training_seed_reads_back_as_int(tmp_path: Path) -> None:
    """Both readers return the training seed as a Python int, not a NumPy scalar."""
    binary, _ = read_training_data(
        _write_binary(tmp_path / "b.h5", {0: {"video": "a.mp4", "identity": 0}})
    )
    multiclass, _ = read_multiclass_training_data(_write_multiclass(tmp_path / "m.h5"))

    assert type(binary["training_seed"]) is int
    assert type(multiclass["training_seed"]) is int


def test_failed_write_leaves_existing_file_unchanged(tmp_path: Path) -> None:
    """A write that fails partway leaves the earlier file in place and no temporary file."""
    out = _write_binary(tmp_path / "t.h5", {0: {"video": "a.mp4", "identity": 0}})
    before = out.read_bytes()

    with pytest.raises(TypeError):
        _write_binary(out, {0: {"video": "a.mp4", "identity": 0}}, settings={"bad": object()})

    assert out.read_bytes() == before
    assert list(tmp_path.iterdir()) == [out]


def test_overwrite_follows_symlink_and_keeps_mode(tmp_path: Path) -> None:
    """Overwriting through a symlink replaces its target and keeps the target's mode."""
    target = _write_binary(tmp_path / "target.h5", {0: {"video": "a.mp4", "identity": 0}})
    target.chmod(0o640)
    link = tmp_path / "link.h5"
    link.symlink_to(target)

    _write_binary(
        link, {0: {"video": "a.mp4", "identity": 0}, 1: {"video": "b.mp4", "identity": 1}}
    )

    assert link.is_symlink()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert len(read_training_data(target)[1]) == 2


def test_long_file_name_is_written(tmp_path: Path) -> None:
    """A file name near the usual 255-byte limit still fits its temporary file."""
    out = _write_binary(tmp_path / f"{'a' * 245}.h5", {0: {"video": "a.mp4", "identity": 0}})
    assert out.exists()
    assert list(tmp_path.iterdir()) == [out]


def test_unwritable_directory_overwrites_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no temporary file can be created beside it, the file is overwritten in place."""
    out = _write_binary(tmp_path / "t.h5", {0: {"video": "a.mp4", "identity": 0}})
    inode = out.stat().st_ino
    real_access = os.access
    monkeypatch.setattr(
        hdf5.os, "access", lambda p, mode: False if Path(p) == tmp_path else real_access(p, mode)
    )

    _write_binary(
        out, {0: {"video": "a.mp4", "identity": 0}, 1: {"video": "b.mp4", "identity": 1}}
    )

    assert out.stat().st_ino == inode
    assert len(read_training_data(out)[1]) == 2
