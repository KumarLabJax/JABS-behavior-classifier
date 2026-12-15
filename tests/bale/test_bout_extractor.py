"""Video-name rules in BALE's bout extraction (``jabs.bale.bout_extractor``)."""

from unittest.mock import MagicMock

import pytest

from jabs.bale.bout_extractor import (
    clear_bout_extractor_cache,
    resolve_project_video_name,
    strip_known_video_suffix,
)


@pytest.fixture(autouse=True)
def _fresh_video_name_index() -> None:
    """Start each test without a cached video-name index."""
    clear_bout_extractor_cache()


def _project(*videos: str) -> MagicMock:
    """Build a stand-in project whose video scan found ``videos``."""
    project = MagicMock()
    project.video_manager.videos = list(videos)
    return project


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("clip.mp4", "clip"),
        ("clip.avi", "clip"),
        ("clip.MP4", "clip"),
        ("clip.json", "clip"),
        ("clip.h5", "clip"),
        ("clip.mov", "clip.mov"),
        ("clip.mkv", "clip.mkv"),
        ("clip.21.08", "clip.21.08"),
    ],
    ids=["mp4", "avi", "upper-case", "json", "h5", "mov", "mkv", "multi-dot"],
)
def test_strip_known_video_suffix(name: str, expected: str) -> None:
    """Only the project's video extensions and BALE's sidecar extensions are stripped."""
    assert strip_known_video_suffix(name) == expected


def test_resolve_prefers_a_project_video_over_an_unscanned_extension() -> None:
    """A document naming a video the project can't contain resolves to the project's video."""
    project = _project("x.mp4")
    assert resolve_project_video_name(project, "x.json", {"file": "x.mov"}) == "x.mp4"


def test_resolve_keeps_a_project_video_extension_from_the_document() -> None:
    """A document's .avi or .mp4 file name is used even when the scan has not found it."""
    project = _project("other.mp4")
    assert resolve_project_video_name(project, "x.json", {"file": "x.avi"}) == "x.avi"


def test_resolve_falls_back_to_mp4() -> None:
    """With no match, a document's stem gets the .mp4 extension."""
    project = _project("other.mp4")
    assert resolve_project_video_name(project, "x.json", {"file": "x.mov"}) == "x.mp4"
