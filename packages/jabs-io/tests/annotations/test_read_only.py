"""Tests for jabs.io.annotations.ReadOnlyAnnotationStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jabs.core.exceptions import ProjectReadOnlyError
from jabs.io.annotations import LocalAnnotationStore, ReadOnlyAnnotationStore

_VIDEO = "video1.avi"
_DOCUMENT = {"version": 1, "file": _VIDEO, "num_frames": 100, "labels": {}}


@pytest.fixture
def annotations_dir(tmp_path: Path) -> Path:
    """An annotations directory holding one document."""
    path = tmp_path / "jabs" / "annotations"
    path.mkdir(parents=True)
    (path / "video1.json").write_text(json.dumps(_DOCUMENT))
    return path


@pytest.fixture
def store(annotations_dir: Path) -> ReadOnlyAnnotationStore:
    """A read-only store over the local store of ``annotations_dir``."""
    return ReadOnlyAnnotationStore(LocalAnnotationStore(annotations_dir))


def test_reads_pass_through(store: ReadOnlyAnnotationStore, annotations_dir: Path) -> None:
    """Every read gives what the wrapped store gives."""
    document = store.load_document(_VIDEO)

    assert document is not None
    assert document.content == _DOCUMENT
    assert store.load_document("other.avi") is None
    assert store.document_filenames() == ["video1.json"]
    assert store.has_document(_VIDEO)
    assert store.document_path(_VIDEO) == annotations_dir / "video1.json"
    assert store.ensure_local(_VIDEO) == annotations_dir / "video1.json"


def test_save_raises_and_writes_nothing(
    store: ReadOnlyAnnotationStore, annotations_dir: Path
) -> None:
    """A save raises, leaving the stored document and the directory as they were."""
    before = sorted(annotations_dir.iterdir())

    with pytest.raises(ProjectReadOnlyError, match="video2.avi"):
        store.save_document("video2.avi", _DOCUMENT)
    with pytest.raises(ProjectReadOnlyError):
        store.save_document(_VIDEO, {**_DOCUMENT, "num_frames": 1})

    assert sorted(annotations_dir.iterdir()) == before
    assert json.loads((annotations_dir / "video1.json").read_text()) == _DOCUMENT


def test_delete_raises_and_keeps_the_document(
    store: ReadOnlyAnnotationStore, annotations_dir: Path
) -> None:
    """A delete raises and the document stays."""
    with pytest.raises(ProjectReadOnlyError):
        store.delete_document(_VIDEO)

    assert (annotations_dir / "video1.json").exists()
