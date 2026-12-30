"""Converting a parquet pose table to a ``jabs.pose-file``."""

import os
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from jabs.core.exceptions import MissingOptionalDependencyError
from jabs.core.pose_skeleton import KeypointIndex
from jabs.io.internal.pose_file import read_pose_file, validate
from jabs.io.internal.pose_file.cli import main
from jabs.io.internal.pose_file.convert import (
    ParquetConversionError,
    VideoOverrides,
    convert_parquet,
    parquet,
    read_lixit,
)

NOSE = KeypointIndex.NOSE.value
TIP_TAIL = KeypointIndex.TIP_TAIL.value


def _rows(**overrides: list) -> dict[str, list]:
    """Return a pose table's columns: two identified animals and two unidentified rows.

    ``B2`` is in frames 0 and 1, with every keypoint missing in frame 1;
    ``A1`` is in frame 0 only. A null code and ``"00"`` are not identified.
    """
    rows: dict[str, list] = {
        "frame": [0, 0, 1, 1, 2],
        "animal_id": [1, 2, 1, 2, 3],
        "eartag_code": [" B2 ", "A1", "B2", None, "00"],
    }
    for k in range(1, 6):
        rows[f"kpt_{k}_x"] = [10.5 + k, 20.0 + k, np.nan, 30.0, 1.0]
        rows[f"kpt_{k}_y"] = [100.25 + k, 200.0 + k, 5.0, 300.0, 1.0]
    rows["bb_left"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    rows["bb_top"] = [1.5, 2.5, 3.5, 4.5, 5.5]
    rows["bb_right"] = [9.0, 9.0, 9.0, 9.0, 9.0]
    rows["bb_bottom"] = [8.0, 8.0, np.nan, 8.0, 8.0]
    rows.update(overrides)
    return rows


def _table(path: Path, rows: dict[str, list]) -> Path:
    """Write columns as a parquet file."""
    pq.write_table(pa.table(rows), path)
    return path


def _lixit(path: Path, keypoints: list) -> Path:
    """Write a lixit summary table with one row."""
    pq.write_table(pa.table({"keypoints": [keypoints]}), path)
    return path


def _components(path: Path) -> dict:
    """Read a pose file's components, by id."""
    return {component.id: component.data for component in read_pose_file(path).components}


@pytest.fixture
def poses(tmp_path: Path) -> Path:
    """A pose table with two identified animals."""
    return _table(tmp_path / "poses.parquet", _rows())


def test_converts_to_a_valid_pose_file(poses: Path, tmp_path: Path) -> None:
    """The output passes a deep check and puts each identity in its own slot."""
    out = tmp_path / "poses_pose.h5"

    result = convert_parquet(
        poses, out, frame_count=5, video=VideoOverrides(width=640, height=480, fps=30)
    )

    assert [f for f in validate(out, deep=True) if f.severity == "error"] == []
    assert result.identities == ("A1", "B2")
    assert result.dropped_rows == 2
    assert result.lixits == 0
    pose = read_pose_file(out)
    assert pose.dimensions == {"frame": 5, "slot": 2, "identity": 2}
    assert (pose.video.frame_count, pose.video.width, pose.video.fps) == (5, 640, 30)
    components = _components(out)
    assert components["jabs.identity.external_ids"].tolist() == ["A1", "B2"]
    assert "jabs.static_objects.lixit" not in components


def test_points_are_float_xy_in_their_slots(poses: Path, tmp_path: Path) -> None:
    """Coordinates keep their fractions, in (x, y); missing keypoints are NaN and invalid."""
    out = tmp_path / "out.h5"
    convert_parquet(poses, out, frame_count=5)
    components = _components(out)
    points = components["jabs.pose.points"]
    valid = components["jabs.pose.point_valid"]
    confidence = components["jabs.pose.confidence"]

    # B2 is slot 1, A1 slot 0
    np.testing.assert_array_equal(points[0, 1, NOSE], [11.5, 101.25])
    np.testing.assert_array_equal(points[0, 0, TIP_TAIL], [25.0, 205.0])
    assert valid[0, 1, NOSE] and confidence[0, 1, NOSE] == 1.0
    # keypoints the table has no column for are missing
    assert np.isnan(points[0, 1, KeypointIndex.BASE_NECK.value]).all()
    assert not valid[0, 1, KeypointIndex.BASE_NECK.value]
    # B2's frame 1 row has no x for any keypoint
    assert np.isnan(points[1, 1]).all()
    assert not valid[1, 1].any()
    assert (confidence[1, 1] == 0).all()


def test_occupancy_and_bbox(poses: Path, tmp_path: Path) -> None:
    """A slot is occupied where its animal has a row, and the bbox keeps a missing corner NaN."""
    out = tmp_path / "out.h5"
    convert_parquet(poses, out, frame_count=5)
    components = _components(out)
    occupied = components["jabs.pose.slot_occupied"]
    bbox = components["jabs.pose.bbox"]

    np.testing.assert_array_equal(occupied[:3], [[True, True], [False, True], [False, False]])
    np.testing.assert_array_equal(bbox[0, 1], [[1.0, 1.5], [9.0, 8.0]])
    assert bbox[1, 1, 0].tolist() == [3.0, 3.5]
    assert bbox[1, 1, 1, 0] == 9.0
    assert np.isnan(bbox[1, 1, 1, 1])


def test_history_records_the_sources(poses: Path, tmp_path: Path) -> None:
    """The convert entry names the pose table and the lixit table, with their hashes."""
    out = tmp_path / "out.h5"
    lixit = _lixit(tmp_path / "lixit.parquet", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    convert_parquet(poses, out, frame_count=5, lixit=lixit)

    (entry,) = read_pose_file(out).provenance.history
    assert entry.operation == "convert"
    assert entry.source["format"] == parquet.PARQUET_SOURCE_FORMAT
    assert entry.source["filename"] == "poses.parquet"
    assert entry.source["content_hash"].startswith("blake2b:")
    assert entry.extra["dropped_rows"] == 2
    assert entry.extra["lixit_source"]["filename"] == "lixit.parquet"
    assert "jabs.pose.confidence" in entry.synthesized
    assert "video.fps" not in entry.synthesized
    assert entry.dropped == ("animal_id",)


def test_lixit_is_written_xy(poses: Path, tmp_path: Path) -> None:
    """Lixit points keep the table's (x, y) order, three per lixit."""
    out = tmp_path / "out.h5"
    points = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
    lixit = _lixit(tmp_path / "lixit.parquet", points)

    result = convert_parquet(poses, out, frame_count=5, lixit=lixit)

    assert result.lixits == 2
    stored = _components(out)["jabs.static_objects.lixit"]
    np.testing.assert_array_equal(stored, np.array(points).reshape(2, 3, 2))


@pytest.mark.parametrize(
    ("keypoints", "message"),
    [
        ([[1.0, 2.0], [3.0, 4.0]], "not a multiple of 3"),
        ([[1.0, 2.0, 3.0]], "expected (x, y) pairs"),
    ],
    ids=["partial-lixit", "not-pairs"],
)
def test_malformed_lixit_refused(tmp_path: Path, keypoints: list, message: str) -> None:
    """Lixit points that are not (x, y) pairs, three per lixit, are refused."""
    with pytest.raises(
        ParquetConversionError, match=message.replace("(", r"\(").replace(")", r"\)")
    ):
        read_lixit(_lixit(tmp_path / "lixit.parquet", keypoints))


def test_lixit_without_keypoints_column_refused(tmp_path: Path) -> None:
    """A lixit table with no ``keypoints`` column is refused, naming the column."""
    path = _table(tmp_path / "lixit.parquet", {"points": [1.0]})
    with pytest.raises(ParquetConversionError, match="keypoints"):
        read_lixit(path)


def test_empty_lixit_refused(tmp_path: Path) -> None:
    """A lixit table with no row is refused."""
    path = tmp_path / "lixit.parquet"
    pq.write_table(
        pa.table({"keypoints": pa.array([], type=pa.list_(pa.list_(pa.float64())))}), path
    )
    with pytest.raises(ParquetConversionError, match="empty"):
        read_lixit(path)


def test_lixit_with_no_keypoints(poses: Path, tmp_path: Path) -> None:
    """A lixit row with an empty list means no lixit was found, and the poses convert."""
    out = tmp_path / "out.h5"
    lixit = tmp_path / "lixit.parquet"
    pq.write_table(
        pa.table({"keypoints": pa.array([[]], type=pa.list_(pa.list_(pa.float64())))}), lixit
    )

    assert convert_parquet(poses, out, frame_count=5, lixit=lixit).lixits == 0
    assert "jabs.static_objects.lixit" not in _components(out)


@pytest.mark.parametrize("missing", [np.nan, None], ids=["nan", "null"])
def test_lixit_without_a_coordinate_refused(tmp_path: Path, missing: float | None) -> None:
    """A lixit keypoint with no coordinate is refused, not written as a real point."""
    path = _lixit(tmp_path / "lixit.parquet", [[1.0, missing], [2.0, 3.0], [4.0, 5.0]])
    with pytest.raises(ParquetConversionError, match="no coordinate"):
        read_lixit(path)


def test_lixit_with_two_rows_refused(tmp_path: Path) -> None:
    """A lixit table with a second row is refused rather than cut to its first."""
    points = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    path = _table(tmp_path / "lixit.parquet", {"keypoints": [points, points]})
    with pytest.raises(ParquetConversionError, match="has 2 rows; expected one"):
        read_lixit(path)


def test_missing_column_refused(tmp_path: Path) -> None:
    """A table without a required column is refused, naming it, and nothing is written."""
    rows = _rows()
    del rows["bb_bottom"]
    out = tmp_path / "out.h5"

    with pytest.raises(ParquetConversionError, match="bb_bottom"):
        convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    assert not out.exists()


def test_frame_outside_video_refused(poses: Path, tmp_path: Path) -> None:
    """A frame at or past the frame count is refused, naming it."""
    with pytest.raises(ParquetConversionError, match="frame 1 is outside the video's 1 frames"):
        convert_parquet(poses, tmp_path / "out.h5", frame_count=1)


def test_negative_frame_refused(tmp_path: Path) -> None:
    """A negative frame is refused as that: no frame count would admit it."""
    rows = _rows(frame=[0, 0, -1, 1, 2])
    with pytest.raises(ParquetConversionError, match="frame -1 is negative"):
        convert_parquet(
            _table(tmp_path / "poses.parquet", rows), tmp_path / "out.h5", frame_count=5
        )


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("kpt_1_x", ["1", "b", "2", "3", "4"]),
        ("bb_left", [[1.0]] * 5),
        ("eartag_code", [["A1"]] * 5),
        ("frame", [[0], [0], [1], [1], [2]]),
        ("frame", [0.5, 0.0, 1.0, 1.0, 2.0]),
    ],
    ids=["text-coordinate", "list-bbox", "list-code", "list-frame", "fractional-frame"],
)
def test_wrong_column_type_refused(tmp_path: Path, column: str, values: list) -> None:
    """A column that does not hold what it should is refused, naming the file and column."""
    path = _table(tmp_path / "poses.parquet", _rows(**{column: values}))
    with pytest.raises(ParquetConversionError, match=f"poses.parquet: column {column} "):
        convert_parquet(path, tmp_path / "out.h5", frame_count=5)


@pytest.mark.parametrize("value", [np.inf, 1e300], ids=["infinite", "past-float32"])
def test_non_finite_coordinate_is_missing(tmp_path: Path, value: float) -> None:
    """A coordinate float32 cannot hold is a missing keypoint, not a valid one at infinity."""
    out = tmp_path / "out.h5"
    rows = _rows(kpt_1_x=[value, 1.0, 1.0, 1.0, 1.0])
    convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    components = _components(out)
    assert np.isnan(components["jabs.pose.points"][0, 1, NOSE]).all()
    assert not components["jabs.pose.point_valid"][0, 1, NOSE]


@pytest.mark.parametrize("identified", [True, False])
def test_absurd_frame_count_refused(tmp_path: Path, identified: bool) -> None:
    """A mistyped frame count is refused before its arrays are allocated."""
    rows = _rows() if identified else _rows(eartag_code=["00"] * 5)
    path = _table(tmp_path / "poses.parquet", rows)
    with pytest.raises(ParquetConversionError, match="GiB of memory"):
        convert_parquet(path, tmp_path / "out.h5", frame_count=100_000_000_000)


def test_unidentified_frames_are_not_checked(tmp_path: Path) -> None:
    """A dropped row's frame does not have to be inside the video."""
    rows = _rows(frame=[0, 0, 1, 1, 99])
    out = tmp_path / "out.h5"
    convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    assert out.exists()


def test_animal_twice_in_a_frame_refused(tmp_path: Path) -> None:
    """Two rows for one animal in one frame are refused, naming both."""
    rows = _rows(eartag_code=["B2", "A1", "B2", "B2", "00"])
    with pytest.raises(ParquetConversionError, match="'B2' has more than one row in frame 1"):
        convert_parquet(
            _table(tmp_path / "poses.parquet", rows), tmp_path / "out.h5", frame_count=5
        )


def test_numeric_eartag_codes(tmp_path: Path) -> None:
    """Integer codes are read as decimal text; 0 and 1 are the no-reads "00" and "01"."""
    rows = _rows(eartag_code=[7, 3, 7, 1, 0])
    out = tmp_path / "out.h5"
    result = convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    assert result.identities == ("3", "7")
    assert result.dropped_rows == 2


@pytest.mark.parametrize(
    ("codes", "identities"),
    [
        ([98200000123456.0, 7.0, 98200000123456.0, None, 0.0], ("7", "98200000123456")),
        ([7.5, 3.0, 7.5, None, np.inf], ("3", "7.5")),
    ],
    ids=["whole", "fractional"],
)
def test_float_eartag_codes(tmp_path: Path, codes: list, identities: tuple[str, ...]) -> None:
    """A long code reads the same from a floating-point column as from an integer one."""
    rows = _rows(eartag_code=pa.array(codes, type=pa.float64()))
    out = tmp_path / "out.h5"
    result = convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    assert result.identities == identities


def test_nan_eartag_codes_are_unidentified(tmp_path: Path) -> None:
    """In a floating-point column, NaN is a missing code like null, not an animal."""
    codes = pa.array([7.0, 3.0, 7.0, float("nan"), None], from_pandas=False)
    rows = _rows(eartag_code=codes)
    out = tmp_path / "out.h5"
    result = convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)
    assert result.identities == ("3", "7")
    assert result.dropped_rows == 2


def test_no_identified_animal(tmp_path: Path) -> None:
    """A table with no identified animal gives a valid file with no slots."""
    rows = _rows(eartag_code=["", "00", "01", None, " "])
    out = tmp_path / "out.h5"

    result = convert_parquet(_table(tmp_path / "poses.parquet", rows), out, frame_count=5)

    assert result.identities == ()
    assert result.dropped_rows == 5
    assert [f for f in validate(out, deep=True) if f.severity == "error"] == []
    assert read_pose_file(out).dimensions["slot"] == 0


def test_unreadable_table_refused(tmp_path: Path) -> None:
    """A file that is not parquet is refused."""
    path = tmp_path / "poses.parquet"
    path.write_text("frame,eartag_code\n0,A1\n")
    with pytest.raises(ParquetConversionError, match="not a readable parquet file"):
        convert_parquet(path, tmp_path / "out.h5", frame_count=5)


def test_missing_table_named(tmp_path: Path) -> None:
    """A table that does not exist is reported as that, naming it."""
    with pytest.raises(ParquetConversionError, match="absent.parquet: no such file"):
        convert_parquet(tmp_path / "absent.parquet", tmp_path / "out.h5", frame_count=5)


def test_destination_is_source_refused(poses: Path) -> None:
    """The pose table is never overwritten by its own conversion."""
    with pytest.raises(ParquetConversionError, match="destination is an input"):
        convert_parquet(poses, poses, frame_count=5)


def test_destination_linked_to_an_input_refused(poses: Path, tmp_path: Path) -> None:
    """Another name for an input is refused too, as on a case-insensitive file system."""
    lixit = _lixit(tmp_path / "lixit.parquet", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    for table in (poses, lixit):
        alias = tmp_path / f"{table.stem}_alias.h5"
        os.link(table, alias)
        with pytest.raises(ParquetConversionError, match="destination is an input"):
            convert_parquet(poses, alias, frame_count=5, lixit=lixit)


def test_same_created_gives_the_same_file(poses: Path, tmp_path: Path) -> None:
    """With ``created`` given, converting a table again gives a byte-identical file."""
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    for out in (first, second):
        convert_parquet(poses, out, frame_count=5, created="2026-01-31T12:00:00")

    assert first.read_bytes() == second.read_bytes()
    (entry,) = read_pose_file(first).provenance.history
    assert entry.time == "2026-01-31T12:00:00+00:00"


def test_bad_created_refused(poses: Path, tmp_path: Path) -> None:
    """A creation time that is not ISO 8601 is refused."""
    with pytest.raises(ParquetConversionError, match="not an ISO 8601 time: 'yesterday'"):
        convert_parquet(poses, tmp_path / "out.h5", frame_count=5, created="yesterday")


def test_writer_refusal_names_the_table(tmp_path: Path) -> None:
    """A table the writer refuses, here for a NUL in an ear tag, is a conversion error."""
    rows = _rows(eartag_code=["B\x002", "A1", "A1", None, "00"])
    path = _table(tmp_path / "poses.parquet", rows)
    with pytest.raises(ParquetConversionError, match="poses.parquet: "):
        convert_parquet(path, tmp_path / "out.h5", frame_count=5)


def test_missing_pyarrow(poses: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without pyarrow the conversion names the extra that provides it."""
    monkeypatch.setattr(parquet, "pq", None)
    with pytest.raises(MissingOptionalDependencyError, match="parquet") as raised:
        convert_parquet(poses, tmp_path / "out.h5", frame_count=5)
    assert raised.value.extra == "parquet"


def test_command(poses: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``jabs-pose-file convert-parquet`` writes a valid file and reports it on stdout."""
    out = tmp_path / "out.h5"
    lixit = _lixit(tmp_path / "lixit.parquet", [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    code = main(
        [
            "convert-parquet",
            str(poses),
            str(out),
            "--num-frames",
            "5",
            "--lixit-parquet",
            str(lixit),
            "--fps",
            "30",
            "--created",
            "2026-01-31T12:00:00Z",
        ]
    )

    assert code == 0
    assert [f for f in validate(out, deep=True) if f.severity == "error"] == []
    written = read_pose_file(out)
    assert written.video.fps == 30
    assert written.provenance.history[0].time == "2026-01-31T12:00:00+00:00"
    captured = capsys.readouterr()
    assert "identities A1, B2, 1 lixit(s)" in captured.out
    assert captured.err == ""


def test_command_refusal_exits_1(
    poses: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refusal prints one ``error:`` line, with no traceback."""
    code = main(["convert-parquet", str(poses), str(tmp_path / "out.h5"), "--num-frames", "1"])

    assert code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert "outside the video" in captured.err
    assert captured.out == ""
