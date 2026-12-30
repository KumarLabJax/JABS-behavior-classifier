"""Tests for reading, writing and merging a project's settings file."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from jabs.core.enums import CacheFormat, ClassifierMode, CrossValidationGroupingStrategy
from jabs.io.project import (
    load_project_settings,
    merge_project_data,
    read_project_file,
    save_project_file,
    write_project_file,
)

_RECENT_FILE: dict[str, Any] = {
    "behavior": {
        "Grooming": {
            "balance_labels": False,
            "cm_units": True,
            "fft": True,
            "postprocessing": [
                {"enabled": True, "parameters": {"min_duration": 3}, "stage_name": "X"}
            ],
            "segmentation": True,
            "social": True,
            "static_objects": {"corners": True, "food_hopper": True, "lixit": True},
            "symmetric_behavior": False,
            "window": True,
            "window_size": 5,
        }
    },
    "defaults": {"cm_units": True, "window_size": 5},
    "selected_behavior": "Grooming",
    "settings": {"cache_format": "parquet", "classifier_mode": "binary", "cv_grouping": "Video"},
    "version": "0.53.0",
    "video_files": {"a.mp4": {"identities": 3, "metadata": {"exclude_from_training": True}}},
    "window_sizes": [2, 5, 10],
}

# shaped like a file an older release wrote: integer cm_units, no cache_format choice
_OLDER_FILE: dict[str, Any] = {
    "behavior": {"Unsupported": {"cm_units": 1, "evaluate_postprocessing_in_cv": True}},
    "defaults": {"cm_units": 1},
    "selected_behavior": "Unsupported",
    "settings": {"cache_format": "hdf5"},
    "version": "0.40.0",
    "video_files": {"b.avi": {"identities": 1}},
    "window_sizes": [5],
}

# holds keys no release defines, and a non-ASCII behavior name
_UNKNOWN_KEYS_FILE: dict[str, Any] = {
    "behavior": {"Säugen": {"window_size": 3, "future_option": [1, 2]}},
    "label_format": 2,
    "settings": {"classifier_mode": "multiclass", "future_setting": {"a": None}},
    "window_sizes": [3],
}


@pytest.mark.parametrize(
    "content", [_RECENT_FILE, _OLDER_FILE, _UNKNOWN_KEYS_FILE], ids=["recent", "older", "unknown"]
)
def test_files_round_trip_unchanged(tmp_path: Path, content: dict[str, Any]) -> None:
    """Writing what was read reproduces the file byte for byte."""
    original = tmp_path / "original.json"
    original.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")
    copy_path = tmp_path / "copy.json"

    write_project_file(copy_path, read_project_file(original))

    assert copy_path.read_bytes() == original.read_bytes()


@pytest.mark.parametrize(
    "content", [_RECENT_FILE, _OLDER_FILE, _UNKNOWN_KEYS_FILE], ids=["recent", "older", "unknown"]
)
def test_representative_files_have_no_problems(tmp_path: Path, content: dict[str, Any]) -> None:
    """Files written by current and older releases hold nothing JABS cannot use."""
    path = tmp_path / "project.json"
    write_project_file(path, content)

    assert load_project_settings(path).problems == ()


def test_load_project_settings_reads_the_typed_view(tmp_path: Path) -> None:
    """load_project_settings reads the file into ProjectSettings."""
    path = tmp_path / "project.json"
    write_project_file(path, _UNKNOWN_KEYS_FILE)

    settings = load_project_settings(path)

    assert settings.classifier_mode is ClassifierMode.MULTICLASS
    assert settings.behavior_settings("Säugen").window_size == 3
    assert settings.extra == {"label_format": 2}


def test_read_project_file_returns_empty_for_a_missing_file(tmp_path: Path) -> None:
    """A project without a settings file yet reads as empty."""
    assert read_project_file(tmp_path / "project.json") == {}


def test_read_project_file_raises_for_invalid_json(tmp_path: Path) -> None:
    """A damaged file is reported, not read as empty."""
    path = tmp_path / "project.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        read_project_file(path)


def test_write_project_file_leaves_no_temporary_file(tmp_path: Path) -> None:
    """The temporary file is renamed over the settings file."""
    path = tmp_path / "project.json"

    write_project_file(path, _RECENT_FILE)
    write_project_file(path, _OLDER_FILE)

    assert [p.name for p in path.parent.iterdir()] == ["project.json"]
    assert read_project_file(path) == _OLDER_FILE


def test_write_project_file_keeps_the_previous_file_on_failure(tmp_path: Path) -> None:
    """A value JSON cannot represent fails the write and leaves the file as it was."""
    path = tmp_path / "project.json"
    write_project_file(path, _RECENT_FILE)

    with pytest.raises(TypeError):
        write_project_file(path, {"behavior": {"Grooming": {"window_size": object()}}})

    assert read_project_file(path) == _RECENT_FILE
    assert [p.name for p in tmp_path.iterdir()] == ["project.json"]


def test_save_writes_as_is_when_the_file_is_unchanged(tmp_path: Path) -> None:
    """With no other writer, the content is written exactly."""
    path = tmp_path / "project.json"
    write_project_file(path, _RECENT_FILE)
    ours = copy.deepcopy(_RECENT_FILE)
    ours["selected_behavior"] = None

    written = save_project_file(path, ours, base=_RECENT_FILE)

    assert written == ours
    assert read_project_file(path) == ours


def test_save_without_a_base_overwrites_the_file(tmp_path: Path) -> None:
    """base=None writes the content whatever the file holds."""
    path = tmp_path / "project.json"
    write_project_file(path, _RECENT_FILE)

    save_project_file(path, _OLDER_FILE, base=None)

    assert read_project_file(path) == _OLDER_FILE


def test_save_keeps_another_writers_changes(tmp_path: Path) -> None:
    """Changes another program saved since this one read the file are kept."""
    path = tmp_path / "project.json"
    write_project_file(path, _RECENT_FILE)
    base = copy.deepcopy(_RECENT_FILE)

    theirs = copy.deepcopy(base)
    theirs["behavior"]["Rearing"] = {"window_size": 9}
    theirs["video_files"]["a.mp4"]["metadata"]["exclude_from_training"] = False
    write_project_file(path, theirs)

    ours = copy.deepcopy(base)
    ours["behavior"]["Grooming"]["window_size"] = 16
    ours["selected_behavior"] = "Grooming2"
    written = save_project_file(path, ours, base=base)

    on_disk = read_project_file(path)
    assert on_disk == written
    assert on_disk["behavior"]["Rearing"] == {"window_size": 9}
    assert on_disk["behavior"]["Grooming"]["window_size"] == 16
    assert on_disk["selected_behavior"] == "Grooming2"
    assert on_disk["video_files"]["a.mp4"]["metadata"]["exclude_from_training"] is False


def test_save_replaces_a_damaged_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A file that is not valid JSON is replaced with the writer's content, with a warning."""
    path = tmp_path / "project.json"
    path.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        save_project_file(path, _RECENT_FILE, base={})

    assert read_project_file(path) == _RECENT_FILE
    assert "not valid JSON" in caplog.text


@pytest.mark.parametrize(
    ("base", "ours", "theirs", "expected"),
    [
        ({"a": 1}, {"a": 2}, {"a": 1}, {"a": 2}),
        ({"a": 1}, {"a": 1}, {"a": 3}, {"a": 3}),
        ({"a": 1}, {"a": 2}, {"a": 2}, {"a": 2}),
        ({"a": 1, "b": 1}, {"b": 1}, {"a": 1, "b": 2}, {"b": 2}),
        ({"a": 1, "b": 1}, {"a": 1, "b": 2}, {"b": 1}, {"b": 2}),
        ({}, {"a": 1}, {"b": 2}, {"b": 2, "a": 1}),
        ({"a": {"x": 1}}, {"a": {"x": 2}}, {"a": {"x": 1, "y": 3}}, {"a": {"x": 2, "y": 3}}),
        ({}, {"a": {"x": 1}}, {"a": {"y": 2}}, {"a": {"y": 2, "x": 1}}),
        ({"a": [1, 2]}, {"a": [1, 2, 3]}, {"a": [1]}, {"a": [1, 2, 3]}),
        ({"a": 1}, {"a": 1}, {"a": True}, {"a": True}),
        ({"a": {"x": 1}}, {"a": {"x": True}}, {"a": {"x": 1}, "b": 2}, {"a": {"x": True}, "b": 2}),
        ({"a": [{"x": 0}]}, {"a": [{"x": False}]}, {"a": [{"x": 0}]}, {"a": [{"x": False}]}),
    ],
    ids=[
        "ours-changed",
        "theirs-changed",
        "same-change",
        "we-removed",
        "they-removed",
        "both-added-different-keys",
        "nested",
        "both-added-the-same-object",
        "lists-replace-whole",
        "true-is-not-1",
        "true-is-not-1-in-an-object",
        "false-is-not-0-in-a-list",
    ],
)
def test_merge_project_data(
    base: dict[str, Any], ours: dict[str, Any], theirs: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Changes on either side are kept, key by key."""
    merged = merge_project_data(base, ours, theirs)

    # compared as JSON, where true and 1 differ
    assert json.dumps(merged, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_merge_conflict_keeps_ours_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    """When both sides change a value differently, this writer's value wins."""
    with caplog.at_level(logging.WARNING):
        merged = merge_project_data(
            {"behavior": {"Grooming": {"window_size": 5}}},
            {"behavior": {"Grooming": {"window_size": 16}}},
            {"behavior": {"Grooming": {"window_size": 9}}},
        )

    assert merged == {"behavior": {"Grooming": {"window_size": 16}}}
    assert "behavior.Grooming.window_size" in caplog.text


@pytest.mark.parametrize(
    ("base", "ours", "theirs", "expected"),
    [
        ([5], [5, 20], [5, 10], [5, 10, 20]),
        ([5, 7], [5, 7, 20], [5], [5, 20]),
        ([5, 7], [5], [5, 7, 10], [5, 10]),
        ([5], "bad", [5, 10], "bad"),
    ],
    ids=["both-added", "they-removed-one", "we-removed-one", "not-a-list"],
)
def test_merge_keeps_window_sizes_from_both_sides(
    base: Any, ours: Any, theirs: Any, expected: Any
) -> None:
    """Window sizes are merged one by one, because either side only adds or removes some."""
    merged = merge_project_data(
        {"window_sizes": base}, {"window_sizes": ours}, {"window_sizes": theirs}
    )

    assert merged == {"window_sizes": expected}


@pytest.mark.parametrize("section", ["behavior", "video_files"])
@pytest.mark.parametrize("removed_by", ["us", "them"])
def test_merge_does_not_bring_back_a_removed_behavior_or_video(
    section: str, removed_by: str, caplog: pytest.LogCaptureFixture
) -> None:
    """An edit to a behavior or video that the other side removed is dropped, with a warning."""
    base = {section: {"a": {"x": 1}, "b": {"x": 1}}}
    edited = {section: {"a": {"x": 2}, "b": {"x": 1}}}
    removed = {section: {"b": {"x": 1}, "c": {"x": 1}}}
    ours, theirs = (removed, edited) if removed_by == "us" else (edited, removed)

    with caplog.at_level(logging.WARNING):
        merged = merge_project_data(base, ours, theirs)

    assert merged == removed
    assert f"{section}.a" in caplog.text


def test_merge_keeps_a_value_we_changed_that_they_removed() -> None:
    """A change on one side and a removal on the other is a conflict; ours wins."""
    assert merge_project_data({"a": 1}, {"a": 2}, {}) == {"a": 2}


@pytest.mark.parametrize(
    "found",
    [None, "{}", "[]", "null", '{"behavior": {"S\xe4ugen": {}}}'.encode("cp1252")],
    ids=["missing", "empty-object", "list", "null", "not-utf-8"],
)
def test_save_restores_settings_the_file_lost(
    tmp_path: Path, found: str | bytes | None, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing or unusable file is not read as another program deleting every setting."""
    path = tmp_path / "project.json"
    if found is not None:
        path.write_bytes(found.encode() if isinstance(found, str) else found)
    ours = {**_RECENT_FILE, "selected_behavior": None}

    with caplog.at_level(logging.WARNING):
        written = save_project_file(path, ours, base=_RECENT_FILE)

    assert written == ours
    assert read_project_file(path) == ours
    assert "Replacing" in caplog.text


def test_save_does_not_recreate_a_project_folder_that_was_moved(tmp_path: Path) -> None:
    """Saving to a folder that is gone fails, rather than starting a second project there."""
    path = tmp_path / "jabs" / "project.json"
    path.parent.mkdir()
    write_project_file(path, _RECENT_FILE)
    path.parent.rename(tmp_path / "moved")

    with pytest.raises(FileNotFoundError):
        save_project_file(path, _OLDER_FILE, base=_RECENT_FILE)

    assert not path.parent.exists()


def test_save_treats_an_enum_as_the_string_the_file_holds(tmp_path: Path) -> None:
    """An enum this session did not change doesn't undo another program's change."""
    path = tmp_path / "project.json"
    base = {"settings": {"cache_format": "hdf5", "cv_grouping": "Video"}}
    write_project_file(path, {"settings": {"cache_format": "parquet", "cv_grouping": "Video"}})
    ours = {
        "settings": {
            "cache_format": CacheFormat.HDF5,
            "cv_grouping": CrossValidationGroupingStrategy.INDIVIDUAL,
        }
    }

    written = save_project_file(path, ours, base=base)

    assert written["settings"] == {
        "cache_format": "parquet",
        "cv_grouping": CrossValidationGroupingStrategy.INDIVIDUAL.value,
    }
    assert type(written["settings"]["cv_grouping"]) is str


@pytest.mark.parametrize("ours", [{"window_sizes": [5]}, {}], ids=["filled-in", "left-out"])
def test_a_filled_in_window_size_does_not_replace_saved_ones(
    tmp_path: Path, ours: dict[str, Any]
) -> None:
    """The default window size a session assumes is not a change it made."""
    path = tmp_path / "project.json"
    write_project_file(path, {"window_sizes": [5, 10, 20]})

    written = save_project_file(path, {**ours, "selected_behavior": "Walk"}, base={})

    assert written == {"selected_behavior": "Walk", "window_sizes": [5, 10, 20]}


def test_save_checks_the_merged_content_before_writing(tmp_path: Path) -> None:
    """The check sees what would be written and what the file holds, and can refuse it."""
    path = tmp_path / "project.json"
    write_project_file(path, {"a": 2, "b": 1})
    seen: list[tuple[Any, Any]] = []

    def check(content: Any, on_disk: Any) -> None:
        seen.append((dict(content), dict(on_disk)))
        raise ValueError("refused")

    with pytest.raises(ValueError, match="refused"):
        save_project_file(
            path,
            {"a": 1, "b": 3, "window_sizes": [5]},
            base={"a": 1, "b": 1},
            check=check,
        )

    assert seen == [({"a": 2, "b": 3, "window_sizes": [5]}, {"a": 2, "b": 1})]
    assert read_project_file(path) == {"a": 2, "b": 1}
