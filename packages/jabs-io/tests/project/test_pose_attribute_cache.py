"""Tests for jabs.io.project.pose_attribute_cache."""

import json
import os
from pathlib import Path

import pytest

from jabs.core.enums import PoseCapability
from jabs.io.project import pose_attribute_cache
from jabs.io.project.pose_attribute_cache import PoseAttributes


def _bump_mtime(path: Path) -> None:
    """Advance a file's modification time by one second (changes its token)."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


# --- pose_attribute_cache module unit tests --------------------------------


def test_pose_token_changes_with_mtime(tmp_path):
    """The stat token changes when the file's modification time changes."""
    f = tmp_path / "x.h5"
    f.write_bytes(b"abc")
    before = pose_attribute_cache.pose_token(f)
    _bump_mtime(f)
    assert pose_attribute_cache.pose_token(f) != before


def test_load_none_returns_empty():
    """Caching disabled (None path) loads an empty map."""
    assert pose_attribute_cache.load(None) == {}


def test_load_missing_returns_empty(tmp_path):
    """A missing cache file loads an empty map."""
    assert pose_attribute_cache.load(tmp_path / "nope.json") == {}


def test_load_corrupt_returns_empty(tmp_path):
    """An unparseable cache file is treated as empty (triggers rescan)."""
    p = tmp_path / "c.json"
    p.write_text("{ not valid json")
    assert pose_attribute_cache.load(p) == {}


def test_load_invalid_encoding_returns_empty(tmp_path):
    """A cache file with invalid text encoding is treated as empty (rescan).

    ``UnicodeDecodeError`` is a subclass of ``ValueError``, so the decode failure
    raised while reading is caught like any other unreadable cache.
    """
    p = tmp_path / "c.json"
    p.write_bytes(b"\xff\xfe not valid utf-8")
    assert pose_attribute_cache.load(p) == {}


def test_load_schema_mismatch_returns_empty(tmp_path):
    """A cache written by a different schema version is ignored."""
    p = tmp_path / "c.json"
    p.write_text(
        json.dumps(
            {"schema_version": pose_attribute_cache.SCHEMA_VERSION + 1, "videos": {"a.avi": {}}}
        )
    )
    assert pose_attribute_cache.load(p) == {}


def test_save_load_roundtrip(tmp_path):
    """A saved map is returned verbatim by load."""
    p = tmp_path / "c.json"
    videos = {"v.avi": {"token": "1:2", "pose_file": "v_pose_est_v3.h5", "hdf5_frame_count": 10}}
    pose_attribute_cache.save(p, videos)
    assert pose_attribute_cache.load(p) == videos


def test_save_none_is_noop():
    """Saving with a None path does nothing and does not raise."""
    pose_attribute_cache.save(None, {"v.avi": {}})


# --- entry_matches unit tests ----------------------------------


def _valid_entry() -> dict:
    """Return a well-formed cache entry for token ``"1:2"`` / pose ``"v.h5"``."""
    return {
        "token": "1:2",
        "pose_file": "v.h5",
        "hdf5_frame_count": 10,
        "identity_count": 2,
        "static_objects": ["lixit", "food_hopper"],
        "lixit_keypoints": 3,
        "has_cm_per_pixel": True,
        "capabilities": ["social"],
    }


def test_matches_well_formed_entry():
    """A complete, correctly-typed entry with matching token/pose is a hit."""
    assert pose_attribute_cache.entry_matches(_valid_entry(), "1:2", "v.h5")


def test_matches_empty_static_objects():
    """An empty static_objects list is valid (no static objects in the pose file)."""
    entry = _valid_entry()
    entry["static_objects"] = []
    assert pose_attribute_cache.entry_matches(entry, "1:2", "v.h5")


@pytest.mark.parametrize(
    ("token", "pose_file"),
    [("9:9", "v.h5"), ("1:2", "other.h5")],
    ids=["stale-token", "different-pose-file"],
)
def test_no_match_on_token_or_pose_mismatch(token, pose_file):
    """A mismatched token or pose filename is a miss."""
    assert not pose_attribute_cache.entry_matches(_valid_entry(), token, pose_file)


def test_no_match_when_not_dict():
    """A non-dict entry (e.g. None for a missing video) is a miss."""
    assert not pose_attribute_cache.entry_matches(None, "1:2", "v.h5")


def test_matches_empty_capabilities():
    """An empty capabilities list is valid (a single-identity file without extras)."""
    entry = _valid_entry()
    entry["capabilities"] = []
    assert pose_attribute_cache.entry_matches(entry, "1:2", "v.h5")


def test_no_match_on_missing_field():
    """An entry missing a required field is a miss."""
    entry = _valid_entry()
    del entry["identity_count"]
    assert not pose_attribute_cache.entry_matches(entry, "1:2", "v.h5")


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("hdf5_frame_count", "10"),
        ("identity_count", 2.0),
        ("lixit_keypoints", True),
        ("has_cm_per_pixel", 1),
        ("static_objects", {"lixit": 1}),
        ("static_objects", "lixit"),
        ("static_objects", [1, 2]),
        ("capabilities", "social"),
        ("capabilities", ["telepathy"]),
    ],
    ids=[
        "count-as-str",
        "count-as-float",
        "int-field-as-bool",
        "bool-field-as-int",
        "static-objects-as-dict",
        "static-objects-as-str",
        "static-objects-non-str-items",
        "capabilities-as-str",
        "capabilities-unknown-value",
    ],
)
def test_no_match_on_wrong_type(field, bad_value):
    """A parseable-but-wrong-typed field is a miss so the video is rescanned."""
    entry = _valid_entry()
    entry[field] = bad_value
    assert not pose_attribute_cache.entry_matches(entry, "1:2", "v.h5")


# --- PoseAttributes and current_attributes -----------------------------------


def test_pose_attributes_from_entry():
    """An accepted entry is read into typed attributes."""
    attributes = PoseAttributes.from_entry(_valid_entry())
    assert attributes == PoseAttributes(
        frame_count=10,
        identity_count=2,
        static_objects=("lixit", "food_hopper"),
        lixit_keypoints=3,
        has_cm_per_pixel=True,
        capabilities=frozenset({PoseCapability.SOCIAL}),
    )


def _cache_for(cache_path: Path, pose_files: dict[str, Path]) -> None:
    """Write a cache whose entries match each pose file as it is now."""
    entries = {}
    for video, pose in pose_files.items():
        entry = _valid_entry()
        entry["token"] = pose_attribute_cache.pose_token(pose)
        entry["pose_file"] = pose.name
        entries[video] = entry
    pose_attribute_cache.save(cache_path, entries)


def test_current_attributes_returns_only_current_entries(tmp_path):
    """A changed pose file, a video without an entry and a missing file are left out."""
    poses = {}
    for name in ("a", "b", "c"):
        poses[f"{name}.avi"] = tmp_path / f"{name}_pose_est_v3.h5"
        poses[f"{name}.avi"].write_bytes(b"pose")
    cache = tmp_path / "cache.json"
    _cache_for(cache, {"a.avi": poses["a.avi"], "b.avi": poses["b.avi"]})
    _bump_mtime(poses["b.avi"])
    missing = {"d.avi": tmp_path / "d_pose_est_v3.h5"}

    attributes = pose_attribute_cache.current_attributes(cache, poses | missing)

    assert set(attributes) == {"a.avi"}
    assert attributes["a.avi"].identity_count == 2


def test_current_attributes_writes_nothing(tmp_path):
    """Reading the cache leaves the cache file untouched, even with stale entries."""
    pose = tmp_path / "a_pose_est_v3.h5"
    pose.write_bytes(b"pose")
    cache = tmp_path / "cache.json"
    _cache_for(cache, {"a.avi": pose})
    _bump_mtime(pose)
    before = cache.read_bytes(), cache.stat().st_mtime_ns

    assert pose_attribute_cache.current_attributes(cache, {"a.avi": pose}) == {}
    assert (cache.read_bytes(), cache.stat().st_mtime_ns) == before


def test_current_attributes_without_cache():
    """A project without a cache directory has no cached attributes."""
    assert pose_attribute_cache.current_attributes(None, {"a.avi": Path("a_pose.h5")}) == {}
