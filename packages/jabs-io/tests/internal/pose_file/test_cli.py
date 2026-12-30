"""The ``jabs-pose-file`` command converts and validates, and exits with a meaningful code."""

import importlib.metadata
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from jabs.io.internal.pose_file import cli
from jabs.io.internal.pose_file.cli import main
from jabs.io.internal.pose_file.convert import memory
from jabs.io.internal.pose_file.validate import validate

from .conftest import add_outside_reference
from .convert.conftest import legacy
from .qc.conftest import KEYPOINTS, fecal_boli, write_single_pose

POSE_FORMAT = Path(__file__).parents[2] / "data" / "pose-format"


def _convert(source: Path, out: Path) -> int:
    """Run ``convert`` with the video facts the legacy file does not record."""
    return main(
        ["convert", str(source), str(out), "--width", "800", "--height", "800", "--fps", "30"]
    )


def test_convert_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``convert`` writes a valid file, reports it on stdout and exits 0."""
    out = tmp_path / "out.h5"

    assert _convert(legacy("v8-edge-cases.h5"), out) == 0

    assert [f for f in validate(out, deep=True) if f.severity == "error"] == []
    captured = capsys.readouterr()
    assert str(out) in captured.out
    assert "0 tracklet id(s) cleared" in captured.out
    assert captured.err == ""


def test_convert_block_mb(tmp_path: Path) -> None:
    """``--block-mb`` is accepted and the result is still valid."""
    out = tmp_path / "out.h5"

    assert main(["convert", str(legacy("v8-with-centers.h5")), str(out), "--block-mb", "1"]) == 0
    assert [f for f in validate(out, deep=True) if f.severity == "error"] == []


def test_convert_max_memory_gb(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--max-memory-gb`` caps the estimate in GiB: a tiny cap refuses in one line, 1 converts."""
    out = tmp_path / "out.h5"
    source = str(legacy("v8-with-centers.h5"))

    assert main(["convert", source, str(out), "--max-memory-gb", "0.0001"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert "estimated" in captured.err
    assert f"({int(0.0001 * 2**30)} bytes)" in captured.err
    assert not out.exists()

    assert main(["convert", source, str(out), "--max-memory-gb", "1"]) == 0
    assert out.exists()


def test_convert_refusal_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A refusal prints one ``error:`` line naming the frame, with no traceback."""
    out = tmp_path / "out.h5"

    assert _convert(legacy("v8-duplicate-embed.h5"), out) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "frame 100" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert not out.exists()


def test_convert_external_link_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A legacy file linking outside itself is one ``error:`` line naming the link."""
    src = tmp_path / "legacy.h5"
    shutil.copyfile(legacy("v8-with-centers.h5"), src)
    with h5py.File(src, "r+") as h5:
        del h5["poseest/bbox"]
        add_outside_reference(h5, "poseest/bbox", "external-link", tmp_path)
    out = tmp_path / "out.h5"

    assert _convert(src, out) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert "/poseest/bbox is an external link" in captured.err
    assert not out.exists()


def test_convert_malformed_dynamic_object_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dynamic object with more counts than samples is one ``error:`` line naming it."""
    src = tmp_path / "boli.h5"
    shutil.copyfile(legacy("v7-dynamic-objects.h5"), src)
    with h5py.File(src, "r+") as h5:
        obj = h5["dynamic_objects/fecal_boli"]
        counts = obj["counts"][()]
        del obj["counts"]
        obj.create_dataset("counts", data=np.append(counts, counts[:1]))
    out = tmp_path / "out.h5"

    assert _convert(src, out) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert "dynamic_objects/fecal_boli" in captured.err
    assert "Traceback" not in captured.err
    assert not out.exists()


def test_convert_attributes_over_the_cap_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy attributes over the cap are one ``error:`` line naming the attribute."""
    monkeypatch.setattr(memory, "MAX_ATTRIBUTE_BYTES", 4096)
    src = tmp_path / "attributes.h5"
    shutil.copyfile(legacy("v8-with-centers.h5"), src)
    with h5py.File(src, "r+") as h5:
        for index in range(80):
            h5["poseest"].attrs[f"note{index:02d}"] = "x" * 64
    out = tmp_path / "out.h5"

    assert _convert(src, out) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert "legacy attributes" in captured.err
    assert "Traceback" not in captured.err
    assert not out.exists()


def test_convert_missing_source_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A source that cannot be opened is an ``error:`` line, not a traceback."""
    assert _convert(tmp_path / "absent.h5", tmp_path / "out.h5") == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "Traceback" not in captured.err


def test_convert_onto_the_source_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Converting a file onto itself is refused with an ``error:`` line, leaving it as it was."""
    src = tmp_path / "v8-with-centers.h5"
    shutil.copyfile(legacy("v8-with-centers.h5"), src)
    before = src.read_bytes()

    assert _convert(src, src) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "is the source" in captured.err
    assert src.read_bytes() == before


def test_convert_into_a_missing_directory_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A destination whose directory does not exist is an ``error:`` line, not a traceback."""
    out = tmp_path / "absent" / "out.h5"

    assert _convert(legacy("v8-with-centers.h5"), out) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "Traceback" not in captured.err
    assert not out.parent.exists()


def test_convert_error_is_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal whose message spans lines, as the deep check's findings do, prints as one line."""
    deep_check = importlib.import_module("jabs.io.internal.pose_file.validate")
    finding = deep_check.Finding(
        deep_check.ERROR, "alternate_decodes", "first line\n  second line\nthird"
    )
    monkeypatch.setattr(deep_check, "validate", lambda path, deep=False, **_: [finding])

    assert _convert(legacy("v8-with-centers.h5"), tmp_path / "out.h5") == 1

    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert err.count("\n") == 1
    assert "first line second line third" in err


def test_validate_findings_are_one_line_each(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finding whose message spans lines prints as one line."""
    deep_check = importlib.import_module("jabs.io.internal.pose_file.validate")
    finding = deep_check.Finding(deep_check.ERROR, "manifest_schema", "bad\nmanifest:\n  here")
    monkeypatch.setattr(cli, "validate", lambda path, deep=False, **_: [finding])

    assert main(["validate", "any.h5"]) == 1

    assert capsys.readouterr().out == "error manifest_schema: bad manifest: here\n"


@pytest.mark.parametrize(
    "extra",
    [
        ["--block-mb", "0"],
        ["--block-mb", "1.5"],
        ["--width", "-800"],
        ["--height", "0"],
        ["--fps", "0"],
        ["--fps", "nan"],
        ["--fps", "thirty"],
        ["--max-memory-gb", "0"],
        ["--max-memory-gb", "-1"],
        ["--max-memory-gb", "inf"],
    ],
)
def test_convert_usage_errors_exit_2(tmp_path: Path, extra: list[str]) -> None:
    """A malformed option is a usage error: argparse exits 2 before anything is read."""
    with pytest.raises(SystemExit) as raised:
        main(["convert", str(legacy("v8-edge-cases.h5")), str(tmp_path / "out.h5"), *extra])
    assert raised.value.code == 2
    assert not (tmp_path / "out.h5").exists()


def test_missing_subcommand_exits_2() -> None:
    """The command needs a subcommand."""
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2


def test_validate_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``validate`` exits 0 on a converted file and 1 on one with an error, naming it."""
    out = tmp_path / "out.h5"
    assert _convert(legacy("v8-edge-cases.h5"), out) == 0
    capsys.readouterr()

    assert main(["validate", str(out), "--deep"]) == 0
    assert "error" not in capsys.readouterr().out

    assert main(["validate", str(POSE_FORMAT / "invalid-mask-dtype.h5")]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert any("error mask_reference:" in line for line in lines)


@pytest.mark.parametrize("name", ["invalid-not-hdf5.h5", "invalid-not-a-pose-file.h5"])
def test_validate_non_pose_file_exits_1(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A file that is not HDF5, or not a pose file, prints its findings and exits 1."""
    assert main(["validate", str(POSE_FORMAT / name)]) == 1

    captured = capsys.readouterr()
    assert captured.out.startswith("error ")
    assert "Traceback" not in captured.err


def test_console_script_is_declared() -> None:
    """jabs-io declares ``jabs-pose-file``, and JABS, which declares it too, agrees."""
    try:
        own = importlib.metadata.distribution("jabs-io").entry_points
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("jabs-io is not installed with metadata")

    target = "jabs.io.internal.pose_file.cli:main"
    assert [ep.value for ep in own if ep.name == "jabs-pose-file"] == [target]
    # Installing both writes one script, so every declaration has to be the same.
    scripts = importlib.metadata.entry_points(group="console_scripts")
    assert {ep.value for ep in scripts if ep.name == "jabs-pose-file"} == {target}


def test_qc_writes_a_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``qc`` writes a strict-JSON verdict, summarizes it on stdout and exits 0."""
    pose = write_single_pose(
        tmp_path / "pose.h5",
        confidence=np.full((6, 1, KEYPOINTS), 0.9, dtype=np.float32),
        corners=np.array([[[100, 100]], [[500, 100]], [[500, 500]], [[100, 500]]], np.float32),
    )
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out), "--corners"]) == 0

    verdict = json.loads(out.read_text(), parse_constant=pytest.fail)
    assert verdict["pass"] is True
    assert [check["name"] for check in verdict["checks"]] == [
        "frames_major_loss",
        "unreliable_keypoints",
        "corners_present",
    ]
    assert verdict["metrics"]["grade"] == "Good"
    captured = capsys.readouterr()
    assert captured.out == f"QC grade Good, pass; wrote {out}\n"
    assert captured.err == ""
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_qc_failed_checks_still_exit_0(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Failed checks are written in the verdict, never turned into a failed run."""
    pose = write_single_pose(
        tmp_path / "pose.h5", confidence=np.full((6, 1, KEYPOINTS), 0.5, dtype=np.float32)
    )
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out), "--corners"]) == 0

    verdict = json.loads(out.read_text())
    assert verdict["pass"] is False
    assert "failed: frames_major_loss, unreliable_keypoints, corners_present" in (
        capsys.readouterr().out
    )


def test_qc_threshold_option(tmp_path: Path) -> None:
    """``--threshold`` sets the confidence threshold the checks use."""
    pose = write_single_pose(
        tmp_path / "pose.h5", confidence=np.full((6, 1, KEYPOINTS), 0.5, dtype=np.float32)
    )
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out), "--threshold", "0.5"]) == 0

    verdict = json.loads(out.read_text())
    assert verdict["pass"] is True
    assert verdict["metrics"]["threshold"] == 0.5


@pytest.mark.parametrize("threshold", ["0", "1.5", "nan", "high"])
def test_qc_bad_threshold_exits_2(tmp_path: Path, threshold: str) -> None:
    """A threshold outside (0, 1] is a usage error."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(["qc", str(pose), "-o", str(tmp_path / "v.json"), "--threshold", threshold])

    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "name", ["invalid-not-hdf5.h5", "invalid-not-a-pose-file.h5", "absent.h5"]
)
def test_qc_unreadable_file_exits_1(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file ``qc`` cannot read gets one ``error:`` line, exit 1 and no verdict."""
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(POSE_FORMAT / name), "-o", str(out)]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert not out.exists()


def test_qc_no_mouse_writes_a_failing_verdict(tmp_path: Path) -> None:
    """A file where pose found no mouse gets a verdict whose keypoint checks fail."""
    pose = write_single_pose(tmp_path / "pose.h5", slots=0, identities=0)
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out)]) == 0

    verdict = json.loads(out.read_text())
    assert verdict["pass"] is False
    assert [check["value"] for check in verdict["checks"]] == [None, None]


def test_qc_multi_identity_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A multi-identity file is refused in one line, with no verdict."""
    pose = write_single_pose(tmp_path / "pose.h5", slots=2, identities=2)
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out)]) == 1

    assert "2 identities" in capsys.readouterr().err
    assert not out.exists()


def test_qc_into_a_missing_directory_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An output path whose directory does not exist is an error, not a traceback."""
    pose = write_single_pose(tmp_path / "pose.h5")

    assert main(["qc", str(pose), "-o", str(tmp_path / "absent" / "v.json")]) == 1

    assert capsys.readouterr().err.startswith("error:")


def test_qc_fecal_boli(tmp_path: Path) -> None:
    """``--fecal-boli`` adds the three fecal-boli checks; their options reach the checks."""
    pose = write_single_pose(
        tmp_path / "pose.h5",
        frames=3 * 900,
        confidence=np.full((3 * 900, 1, KEYPOINTS), 0.9, dtype=np.float32),
        corners=np.array([[[100, 100]], [[500, 100]], [[500, 500]], [[100, 500]]], np.float32),
        boli=fecal_boli([[(300.0, 300.0)] * 3, [(300.0, 300.0)], [(900.0, 900.0)]], 900),
    )
    out = tmp_path / "qc_verdict.json"
    options = ["--fecal-boli-interval", "900", "--fecal-boli-max-outside", "0.5"]

    assert main(["qc", str(pose), "-o", str(out), "--fecal-boli", *options]) == 0

    checks = {check["name"]: check for check in json.loads(out.read_text())["checks"]}
    assert (checks["fecal_boli_complete"]["passed"], checks["fecal_boli_complete"]["value"]) == (
        True,
        0,
    )
    assert checks["fecal_boli_in_arena"]["value"] == pytest.approx(1 / 5)
    assert checks["fecal_boli_in_arena"]["threshold"] == 0.5
    assert checks["fecal_boli_count_drops"]["value"] == 2
    assert checks["fecal_boli_count_drops"]["threshold"] == 10

    assert (
        main(["qc", str(pose), "-o", str(out), "--fecal-boli", "--fecal-boli-max-decrease", "1"])
        == 0
    )
    checks = {check["name"]: check for check in json.loads(out.read_text())["checks"]}
    assert checks["fecal_boli_count_drops"]["passed"] is False


@pytest.mark.parametrize(
    "extra",
    [
        ["--fecal-boli-interval", "0"],
        ["--fecal-boli-max-outside", "1.5"],
        ["--fecal-boli-max-outside", "x"],
        ["--fecal-boli-max-decrease", "-1"],
    ],
)
def test_qc_bad_fecal_boli_options_exit_2(tmp_path: Path, extra: list[str]) -> None:
    """Out-of-range fecal-boli options are usage errors."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(["qc", str(pose), "-o", str(tmp_path / "v.json"), "--fecal-boli", *extra])

    assert excinfo.value.code == 2


def test_qc_corners_shape(tmp_path: Path) -> None:
    """``--corners-aspect-ratio`` adds the shape check; ``--corners-max-deviation`` sets its limit."""
    # One corner 20 pixels off a 400-pixel square.
    pose = write_single_pose(
        tmp_path / "pose.h5",
        corners=np.array([[[100, 100]], [[520, 100]], [[500, 500]], [[100, 500]]], np.float32),
    )
    out = tmp_path / "qc_verdict.json"

    for limit, passed in (("0.05", True), ("0.01", False)):
        args = ["qc", str(pose), "-o", str(out), "--corners", "--corners-aspect-ratio", "1"]
        assert main([*args, "--corners-max-deviation", limit]) == 0
        checks = {check["name"]: check for check in json.loads(out.read_text())["checks"]}
        assert checks["corners_shape"]["passed"] is passed
        assert checks["corners_shape"]["threshold"] == float(limit)
    verdict = json.loads(out.read_text())
    assert verdict["metrics"]["corners"]["expected_aspect_ratio"] == 1.0


@pytest.mark.parametrize(
    "extra",
    [["--corners-aspect-ratio", "1"], ["--corners", "--corners-aspect-ratio", "0"]],
    ids=["without-corners", "zero"],
)
def test_qc_bad_corner_options_exit_2(tmp_path: Path, extra: list[str]) -> None:
    """An aspect ratio without ``--corners``, or one that is not positive, is a usage error."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(["qc", str(pose), "-o", str(tmp_path / "v.json"), *extra])

    assert excinfo.value.code == 2


def test_qc_refuses_to_overwrite_the_pose_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``-o`` naming the pose file itself is refused; the pose file is left alone."""
    pose = write_single_pose(tmp_path / "pose.h5")
    before = pose.read_bytes()

    assert main(["qc", str(pose), "-o", str(tmp_path / "." / "pose.h5")]) == 1

    assert capsys.readouterr().err.startswith("error:")
    assert pose.read_bytes() == before


def test_qc_verdict_has_the_umask_mode(tmp_path: Path) -> None:
    """The verdict gets the mode a plain open would give it, not mkstemp's owner-only 0600."""
    pose = write_single_pose(tmp_path / "pose.h5")
    out = tmp_path / "qc_verdict.json"
    umask = os.umask(0o022)
    try:
        assert main(["qc", str(pose), "-o", str(out)]) == 0
    finally:
        os.umask(umask)

    assert out.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--fecal-boli-interval", "900"], "--fecal-boli"),
        (["--fecal-boli-max-outside", "0.1"], "--fecal-boli"),
        (["--fecal-boli-max-decrease", "3"], "--fecal-boli"),
        (["--corners", "--corners-max-deviation", "0.1"], "--corners-aspect-ratio"),
        (["--max-label-candidates", "5"], "--label-candidates"),
        (["--label-candidates-skip-seconds", "60"], "--label-candidates"),
    ],
    ids=[
        "interval",
        "max-outside",
        "max-decrease",
        "max-deviation",
        "max-label-candidates",
        "label-candidates-skip",
    ],
)
def test_qc_options_without_their_check_exit_2(
    tmp_path: Path, extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A setting for a check that is not run is a usage error, not silently ignored."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(["qc", str(pose), "-o", str(tmp_path / "v.json"), *extra])

    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_qc_missing_pose_with_existing_output_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing pose file is one error line even when the output is left from an earlier run."""
    out = tmp_path / "qc_verdict.json"
    out.write_text("{}")

    assert main(["qc", str(tmp_path / "missing.h5"), "-o", str(out)]) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.err.count("\n") == 1
    assert out.read_text() == "{}"


def test_qc_leaves_the_umask_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Writing the verdict never changes the process-wide umask, even briefly."""
    pose = write_single_pose(tmp_path / "pose.h5")
    calls: list[int] = []
    real_umask = os.umask

    def spy(mask: int) -> int:
        calls.append(mask)
        return real_umask(mask)

    monkeypatch.setattr(os, "umask", spy)

    assert main(["qc", str(pose), "-o", str(tmp_path / "qc_verdict.json")]) == 0

    assert calls == []


def _pose_with_points(path: Path) -> Path:
    """Write a 600-frame pose with points and two separate partial-loss events."""
    frames = 600
    confidence = np.full((frames, 1, KEYPOINTS), 0.9, dtype=np.float32)
    confidence[100:130, 0, :2] = 0.1
    confidence[450, 0, 6:] = 0.1
    points = np.zeros((frames, 1, KEYPOINTS, 2), dtype=np.float32)
    points[..., 0] = 200.0
    points[..., 1] = 300.0
    return write_single_pose(path, frames=frames, confidence=confidence, points=points)


def test_qc_label_candidates(tmp_path: Path) -> None:
    """``--label-candidates`` adds ranked candidates; ``--max-label-candidates`` bounds them."""
    pose = _pose_with_points(tmp_path / "pose.h5")
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out), "--label-candidates"]) == 0
    candidates = json.loads(out.read_text(), parse_constant=pytest.fail)["metrics"][
        "label_candidates"
    ]
    assert [candidate["frame"] for candidate in candidates] == [450, 100]
    assert candidates[0]["predictions"]["0"]["points"][0] == [200.0, 300.0]

    assert (
        main(
            ["qc", str(pose), "-o", str(out), "--label-candidates", "--max-label-candidates", "1"]
        )
        == 0
    )
    assert len(json.loads(out.read_text())["metrics"]["label_candidates"]) == 1

    skip = ["--label-candidates", "--label-candidates-skip-seconds", "10"]
    assert main(["qc", str(pose), "-o", str(out), *skip]) == 0
    assert [c["frame"] for c in json.loads(out.read_text())["metrics"]["label_candidates"]] == [
        450
    ]


def test_qc_without_label_candidates_has_no_key(tmp_path: Path) -> None:
    """Without the flag the verdict has no ``label_candidates``."""
    pose = _pose_with_points(tmp_path / "pose.h5")
    out = tmp_path / "qc_verdict.json"

    assert main(["qc", str(pose), "-o", str(out)]) == 0

    assert "label_candidates" not in json.loads(out.read_text())["metrics"]


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_qc_bad_max_label_candidates_exits_2(tmp_path: Path, value: str) -> None:
    """``--max-label-candidates`` must be a positive integer."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "qc",
                str(pose),
                "-o",
                str(tmp_path / "v.json"),
                "--label-candidates",
                "--max-label-candidates",
                value,
            ]
        )

    assert excinfo.value.code == 2


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "soon"])
def test_qc_bad_label_candidates_skip_exits_2(tmp_path: Path, value: str) -> None:
    """``--label-candidates-skip-seconds`` must be a non-negative, finite number."""
    pose = write_single_pose(tmp_path / "pose.h5")

    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "qc",
                str(pose),
                "-o",
                str(tmp_path / "v.json"),
                "--label-candidates",
                "--label-candidates-skip-seconds",
                value,
            ]
        )

    assert excinfo.value.code == 2
