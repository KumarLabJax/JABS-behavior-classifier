"""Tests for the per-video pose attribute cache (KLAUS-506)."""

import json
import os
import shutil
from pathlib import Path

from jabs.io.project import pose_attribute_cache
from jabs.project import Project

DATA_DIR = Path(__file__).parent.parent / "data"
SAMPLE_POSE = DATA_DIR / "sample_pose_est_v3.h5"
CACHE_RELPATH = Path("jabs") / "cache" / "pose_attribute_cache.json"


def _make_project(project_dir: Path, video_names: list[str]) -> Path:
    """Create a minimal project dir: stub ``.avi`` videos + copied v3 pose files."""
    project_dir.mkdir(parents=True, exist_ok=True)
    for name in video_names:
        (project_dir / name).touch()
        base = Path(name).with_suffix("").name
        shutil.copy(SAMPLE_POSE, project_dir / f"{base}_pose_est_v3.h5")
    return project_dir


def _open(project_dir: Path) -> Project:
    """Open a project on the deferred (cached) scan path."""
    return Project(project_dir, enable_video_check=False, enable_session_tracker=False)


def _spy_scan(monkeypatch) -> list[str]:
    """Spy on ``scan_video_metadata`` as Project uses it; returns scanned videos."""
    import jabs.project.project as project_mod

    real = project_mod.scan_video_metadata
    calls: list[str] = []

    def spy(job):
        calls.append(job["video"])
        return real(job)

    monkeypatch.setattr(project_mod, "scan_video_metadata", spy)
    return calls


def _bump_mtime(path: Path) -> None:
    """Advance a file's modification time by one second (changes its token)."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))


# --- Project-level caching behavior ----------------------------------------


def test_second_load_uses_cache_no_scan(tmp_path, monkeypatch):
    """A second load of an unchanged project rescans no pose files."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)  # first load populates the cache
    assert (project_dir / CACHE_RELPATH).exists()

    calls = _spy_scan(monkeypatch)
    _open(project_dir)
    assert calls == []


def test_changed_pose_file_is_rescanned(tmp_path, monkeypatch):
    """A pose file whose token changed is rescanned on the next load."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)
    _bump_mtime(project_dir / "v1_pose_est_v3.h5")

    calls = _spy_scan(monkeypatch)
    _open(project_dir)
    assert calls == ["v1.avi"]


def test_new_video_only_scans_new(tmp_path, monkeypatch):
    """Adding a video rescans only the new video; cached ones are reused."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)
    _make_project(project_dir, ["v2.avi"])  # add a second video + pose

    calls = _spy_scan(monkeypatch)
    _open(project_dir)
    assert calls == ["v2.avi"]


def test_malformed_cache_entry_is_rescanned(tmp_path, monkeypatch):
    """A parseable cache whose entry has a wrong-typed field is rescanned."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)  # populate the cache

    cache_file = project_dir / CACHE_RELPATH
    data = json.loads(cache_file.read_text())
    # Corrupt a field's type: identity_count stored as a string.
    data["videos"]["v1.avi"]["identity_count"] = "not-an-int"
    cache_file.write_text(json.dumps(data))

    calls = _spy_scan(monkeypatch)
    _open(project_dir)
    assert calls == ["v1.avi"]


def test_use_cache_false_writes_no_cache(tmp_path):
    """With use_cache=False the project loads but persists no cache file."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    project = Project(
        project_dir,
        use_cache=False,
        enable_video_check=False,
        enable_session_tracker=False,
    )
    assert project.video_manager.videos == ["v1.avi"]
    assert not (project_dir / CACHE_RELPATH).exists()


def test_cached_load_matches_fresh_scan(tmp_path):
    """Values reconstructed from the cache match a full scan of the same project."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi", "v2.avi"])
    fresh = _open(project_dir)  # full scan (no cache yet)
    cached = _open(project_dir)  # cache hits

    assert cached.total_project_identities == fresh.total_project_identities
    assert cached.feature_manager.capabilities == fresh.feature_manager.capabilities
    assert cached.feature_manager.static_objects == fresh.feature_manager.static_objects
    assert cached.feature_manager.is_cm_unit == fresh.feature_manager.is_cm_unit


def test_schema_version_is_5():
    """Capabilities from schema 3 on, legacy hashes from 4, format-based SOCIAL from 5."""
    assert pose_attribute_cache.SCHEMA_VERSION == 5


def test_cache_entry_records_capabilities(tmp_path):
    """A scanned video's cache entry records its capabilities."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)
    data = json.loads((project_dir / CACHE_RELPATH).read_text())
    assert data["schema_version"] == 5
    # the v3 sample is a pose_est_v3 file, so it is social
    assert data["videos"]["v1.avi"]["capabilities"] == ["social"]


def test_schema_2_entries_are_rescanned(tmp_path, monkeypatch):
    """A cache written by schema 2 (no capabilities) is ignored and rescanned."""
    project_dir = _make_project(tmp_path / "proj", ["v1.avi"])
    _open(project_dir)
    cache_file = project_dir / CACHE_RELPATH
    data = json.loads(cache_file.read_text())
    data["schema_version"] = 2
    del data["videos"]["v1.avi"]["capabilities"]
    cache_file.write_text(json.dumps(data))

    calls = _spy_scan(monkeypatch)
    _open(project_dir)
    assert calls == ["v1.avi"]
    assert json.loads(cache_file.read_text())["schema_version"] == 5
