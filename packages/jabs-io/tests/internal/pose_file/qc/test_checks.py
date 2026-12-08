"""``make_check`` builds one ``checks`` entry of a verdict."""

from jabs.io.internal.pose_file.qc.checks import make_check


def test_make_check() -> None:
    """The entry carries the name, outcome, value and threshold, and nothing else."""
    assert make_check("corners_present", False, 3, 4) == {
        "name": "corners_present",
        "passed": False,
        "value": 3,
        "threshold": 4,
    }


def test_make_check_null_value() -> None:
    """A check that could not measure anything has a null value."""
    assert make_check("corners_shape", False, None, 0.05)["value"] is None
